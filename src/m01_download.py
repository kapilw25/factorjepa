"""
Download the source YouTube videos at 480p listed in a source-video json (YT_videos_raw.json schema).
CPU-only script (M1 compatible). Skips existing files. Uses aria2c when present, browser cookies when asked.

A video entry may carry "window": [start_sec, end_sec]; then only that window is fetched
(yt-dlp --download-sections), as for the Western reference set (src/utils/western_ref.py), whose
"western" block ({city: {mode: [videos]}}) maps to section western/<city>/<mode>.
--workers > 1 runs that many yt-dlp processes at once (network-bound subprocesses).

USAGE (common flags: --js-runtime node --cookies-browser chrome --workers 1 --timeout-s 600 --retries 0
        --section-ffmpeg-args none, as COMMON below):
    python -u src/m01_download.py --SANITY --input-json src/data/YT_videos_raw.json --videos-dir src/data/videos \\
        COMMON 2>&1 | tee logs/m01_download_sanity_$(date +%Y%m%d_%H%M%S).log
    python -u src/m01_download.py --FULL --input-json src/data/YT_videos_raw.json --videos-dir src/data/videos \\
        COMMON 2>&1 | tee logs/m01_download_full_$(date +%Y%m%d_%H%M%S).log
    python -u src/m01_download.py --FULL --res 720 --input-json src/data/YT_videos_raw.json --videos-dir src/data/videos \\
        COMMON 2>&1 | tee logs/m01_download_720p_$(date +%Y%m%d_%H%M%S).log
    # Western reference set on a GPU box (no browser; deno from the data-prep venv; values from
    # configs/western_ref.yaml download.*, read by scripts/western_ref_prep.sh):
    python -u src/m01_download.py --FULL --input-json data/western_ref/western_sources.json \\
        --videos-dir /dev/shm/fj_western/videos --js-runtime deno --cookies-browser none --workers 4 --hls-first \\
        --timeout-s 900 --retries 2 --section-ffmpeg-args "-reconnect 1 -reconnect_streamed 1 \\
        -reconnect_on_network_error 1 -reconnect_delay_max 5 -rw_timeout 15000000" \\
        2>&1 | tee logs/m01_download_western_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# Add src to path for utils import
sys.path.insert(0, str(Path(__file__).parent))
from utils.progress import make_pbar
from utils.config import OUTPUTS_DATA_PREP_DIR
from utils.config import get_sanity_clip_limit, get_pipeline_config
from utils.data_paths import artifact  # iter18 W4: canonical artifact names (pipeline.yaml)

# iter18 W7 (PLR2004): semantic named constants.
_STALE_DOWNLOAD_DAYS = 90
_SANITY_SECONDS = 30   # SANITY fetches this many seconds per video

# Paths
DURATIONS_JSON = OUTPUTS_DATA_PREP_DIR / artifact("video_durations")

# Defaults
# 480p for prototyping: fits on M1 Mac (70 GB) + HF Private (100 GB limit)
# V-JEPA input=256x256, Qwen3-VL input=360x420 → 480p is sufficient for model accuracy
# Switch to 2160 (4K) for final HF Public release after arxiv
DEFAULT_RESOLUTION = get_pipeline_config()["data"]["download_resolution"]
SANITY_LIMIT = get_sanity_clip_limit("download")


def check_ytdlp_version():
    """Warn if yt-dlp is older than 90 days."""
    try:
        result = subprocess.run(["yt-dlp", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            version_str = result.stdout.strip()
            try:
                version_date = datetime.strptime(version_str, "%Y.%m.%d")
                age_days = (datetime.now() - version_date).days
                if age_days > _STALE_DOWNLOAD_DAYS:
                    print(f"WARNING: yt-dlp version {version_str} is {age_days} days old")
                    print("         Update with: pip install -U yt-dlp")
                else:
                    print(f"yt-dlp version: {version_str} (OK)")
            except ValueError:
                print(f"yt-dlp version: {version_str}")
    except FileNotFoundError:
        print("ERROR: yt-dlp not found. Install with: pip install yt-dlp")
        sys.exit(1)


def check_aria2c():
    """Check if aria2c is available for fast parallel downloads."""
    if shutil.which("aria2c"):
        print("aria2c: available (fast parallel downloads enabled)")
        return True
    else:
        print("aria2c: not found (using default downloader)")
        print("        Install for faster downloads: brew install aria2")
        return False


def extract_all_videos(data: dict) -> list:
    """Extract all (id, url, section) from parsed JSON. Deduplicates by ID."""
    videos = []
    seen_ids = set()

    def add_videos(vids, section):
        for v in vids:
            vid_id = v.get("id", "")
            if vid_id and vid_id not in seen_ids:
                seen_ids.add(vid_id)
                entry = {"id": vid_id, "url": v["url"], "title": v["title"], "section": section}
                if "window" in v:   # western_ref.py entries: fetch only [start, end] seconds
                    entry["window"] = v["window"]
                videos.append(entry)

    # Window-schema blocks (pipeline.yaml data.window_source_blocks: western_ref.py, retention_ref.py)
    for block in get_pipeline_config()["data"]["window_source_blocks"]:
        for city, modes in data.get(block, {}).items():
            for mode, vids in modes.items():
                add_videos(vids, f"{block}/{city}/{mode}")
    for city, vids in data.get("drive_tours", {}).items():
        add_videos(vids, f"tier1/{city}/drive")
    for city, vids in data.get("drone_views", {}).items():
        add_videos(vids, f"tier1/{city}/drone")
    for city, vids in data.get("walking_tours", {}).items():
        section = f"tier1/{city}/walking" if city != "goa" else "goa/walking"
        add_videos(vids, section)
    for city, city_data in data.get("tier2_cities", {}).items():
        for tour_type in ["drive", "walking", "drone", "rain"]:
            add_videos(city_data.get(tour_type, []), f"tier2/{city}/{tour_type}")
    for m in data.get("monuments", []):
        for tour_type in ["walking_tours", "drive_tours", "drone_views"]:
            add_videos(m.get(tour_type, []), f"monument/{m.get('name', '')}")

    return videos


def download_video(url: str, output_path: Path, max_resolution: int,  # iter18 H6: caller passes (no silent 480)
                   section: tuple, use_aria2c: bool, force: bool,
                   js_runtime: str, cookies_browser: str, section_ffmpeg_args: str,
                   timeout_s: int, retries: int, hls_first: bool) -> bool:
    """Download a video at specified max resolution.

    section: None for the whole video, else (start_sec, end_sec) fetched via --download-sections.
    cookies_browser: a browser name for --cookies-from-browser, or "none" (headless box).
    section_ffmpeg_args: ffmpeg input options for section downloads, or "none".
    timeout_s / retries: per-attempt wall-clock limit and extra attempts after a failure or timeout.
    hls_first: try the HLS (m3u8) H.264 format at the same height cap before the DASH selector.
    """
    if output_path.exists() and not force:
        print(f"  SKIP: {output_path.name} (exists)")
        return True

    # Format string: best video up to max_resolution + best audio, fallback to combined
    fmt = (f"bestvideo[height<={max_resolution}][ext=mp4]+bestaudio[ext=m4a]/"
           f"bestvideo[height<={max_resolution}]+bestaudio/"
           f"best[height<={max_resolution}]/best")
    if hls_first:
        # Same height cap, H.264 first, from YouTube's HLS playlists: ffmpeg then fetches only the window's
        # segments. A window read from the single-file DASH stream is throttled to about playback speed per IP
        # (240 s window: 130 s alone, 10+ min with 4 at once; HLS: 13 s, Nov 29 2026). DASH stays the fallback.
        fmt = (f"bestvideo[protocol^=m3u8][height<={max_resolution}][vcodec^=avc1]+bestaudio[protocol^=m3u8]/"
               + fmt)

    # yt-dlp writes into <videos_dir>/_incoming/ (its .part / .fNNN.mp4 pieces stay there) and the
    # finished file is moved into place with os.replace, so m02 (which polls <videos_dir>/*.mp4
    # while m01 runs) only ever sees complete videos.
    staging_path = output_path.parent / "_incoming" / output_path.name
    staging_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["yt-dlp", "-f", fmt, "-o", str(staging_path), "--merge-output-format", "mp4",
           "--js-runtimes", js_runtime, "--print", "after_move:format %(format_id)s %(vcodec)s %(height)sp"]

    # Read fresh cookies from the browser's cookie store (avoids YouTube cookie rotation)
    if cookies_browser != "none":
        cmd.extend(["--cookies-from-browser", cookies_browser])

    if use_aria2c and shutil.which("aria2c"):
        cmd.extend(["--downloader", "aria2c", "--downloader-args", "aria2c:-x 16 -s 16 -k 1M"])

    if section is not None:
        cmd.extend(["--download-sections", f"*{section[0]}-{section[1]}"])
        # Section downloads stream through ffmpeg. Several at once from one IP stalled at ~15 MiB for 10+ min
        # (Nov 29 2026, GPU box); ffmpeg input options such as -reconnect / -rw_timeout turn a stall into a
        # resumed range request (https://ffmpeg.org/ffmpeg-protocols.html#http).
        if section_ffmpeg_args != "none":
            cmd.extend(["--downloader-args", f"ffmpeg_i:{section_ffmpeg_args}"])

    cmd.append(url)

    for attempt in range(retries + 1):
        # Own process group, so a timeout kills yt-dlp AND its ffmpeg child (subprocess.run's timeout kills only
        # the direct child and left stalled ffmpeg readers running).
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            print(f"  TIMEOUT: {output_path.name} (>{timeout_s} s, attempt {attempt + 1}/{retries + 1})")
            continue
        if proc.returncode == 0 and staging_path.exists():
            os.replace(staging_path, output_path)
            size_mb = output_path.stat().st_size / (1024 * 1024)
            fmt_line = [ln for ln in stdout.splitlines() if ln.startswith("format ")]
            print(f"  OK: {output_path.name} ({size_mb:.0f} MB, attempt {attempt + 1}, "
                  f"{fmt_line[-1] if fmt_line else 'format not printed'})")
            return True
        stderr_short = stderr[-200:] if stderr else "unknown error"
        print(f"  FAIL (attempt {attempt + 1}/{retries + 1}): {stderr_short}")
    return False


def estimate_disk_usage(videos: list, max_resolution: int) -> float:
    """Estimate total download size in GB using duration data if available."""
    if not DURATIONS_JSON.exists():
        return 0

    with open(DURATIONS_JSON, 'r') as f:
        durations = json.load(f)

    # Build ID → filesize map (durations is {"summary":..., "videos":[...]})
    id_to_info = {d["id"]: d for d in durations.get("videos", []) if d.get("status") == "ok"}

    # Bitrate ratios relative to best quality (from real data: 4K avg = 2.3 MB/s)
    res_ratio = {360: 0.07, 480: 0.12, 720: 0.25, 1080: 0.5, 1440: 0.75, 2160: 1.0}
    ratio = res_ratio.get(max_resolution, 0.12)

    total_mb = 0
    for v in videos:
        info = id_to_info.get(v["id"])
        if info and info.get("filesize_approx_mb", 0) > 0:   # audit-ok: yt-dlp external schema — field optional upstream
            total_mb += info["filesize_approx_mb"] * ratio
        elif info and info.get("duration_sec", 0) > 0:   # audit-ok: yt-dlp external schema — field optional upstream
            # Fallback: estimate from duration
            total_mb += info["duration_sec"] * 2.3 * ratio
    return total_mb / 1024


def main():
    parser = argparse.ArgumentParser(description="Download the listed YouTube source videos at specified resolution")
    parser.add_argument("--SANITY", action="store_true",
                        help=f"Download {SANITY_LIMIT} videos ({_SANITY_SECONDS}s each) for testing")
    parser.add_argument("--POC", action="store_true", help="10K subset")
    parser.add_argument("--FULL", action="store_true", help="Download all videos (full length)")
    parser.add_argument("--res", type=int, default=DEFAULT_RESOLUTION, help=f"Max resolution height (default: {DEFAULT_RESOLUTION})")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    parser.add_argument("--no-aria2c", action="store_true", help="Disable aria2c acceleration")
    parser.add_argument("--start", type=int, default=0, help="Start from video index N (for resuming)")
    parser.add_argument("--input-json", type=Path, required=True,
                        help="source-video json (YT_videos_raw.json schema, or western_ref.py's western_sources.json)")
    parser.add_argument("--videos-dir", type=Path, required=True, help="where <video_id>.mp4 files are written")
    parser.add_argument("--js-runtime", required=True, choices=["node", "deno"],
                        help="JavaScript runtime yt-dlp uses for YouTube (--js-runtimes)")
    parser.add_argument("--cookies-browser", required=True,
                        help="browser for --cookies-from-browser (e.g. chrome), or 'none' on a headless box")
    parser.add_argument("--workers", type=int, required=True, help="parallel yt-dlp processes (network-bound)")
    parser.add_argument("--timeout-s", type=int, required=True, help="wall-clock limit per download attempt")
    parser.add_argument("--retries", type=int, required=True, help="extra attempts after a failed or timed-out one")
    parser.add_argument("--section-ffmpeg-args", required=True,
                        help="ffmpeg input options for window downloads (yt-dlp --downloader-args ffmpeg_i:...), "
                             "or 'none'")
    parser.add_argument("--hls-first", action="store_true",
                        help="try YouTube's HLS H.264 format (same height cap) before the DASH selector; window "
                             "downloads then fetch only their segments")
    args = parser.parse_args()

    if not (args.SANITY or args.POC or args.FULL):
        parser.print_help()
        print("\nERROR: Specify --SANITY, --POC, or --FULL")
        sys.exit(1)

    # Load input JSON
    if not args.input_json.exists():
        print(f"ERROR: {args.input_json} not found. Run m00_data_prep.py --FULL (or western_ref.py discover) first.")
        sys.exit(1)

    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    videos_dir = args.videos_dir

    videos = extract_all_videos(data)
    print(f"Total unique videos: {len(videos)}")

    # Check dependencies
    print("\n=== Checking dependencies ===")
    check_ytdlp_version()
    has_aria2c = check_aria2c()
    use_aria2c = has_aria2c and not args.no_aria2c

    videos_dir.mkdir(parents=True, exist_ok=True)

    # Count existing
    existing = sum(1 for v in videos if (videos_dir / f"{v['id']}.mp4").exists())
    print(f"\nAlready downloaded: {existing}/{len(videos)}")

    # Estimate disk usage
    est_gb = estimate_disk_usage(videos, args.res)
    if est_gb > 0:
        print(f"Estimated total size at {args.res}p: ~{est_gb:.0f} GB")

    if args.SANITY:
        print(f"\n=== SANITY MODE: Download {SANITY_LIMIT} videos ({_SANITY_SECONDS}s each, {args.res}p) ===")
        videos = videos[:SANITY_LIMIT]
    else:
        print(f"\n=== FULL MODE: Download {len(videos)} videos at {args.res}p ===")
        if args.start > 0:
            print(f"Resuming from index {args.start}")
            videos = videos[args.start:]

    def section_for(video: dict):
        """(start, end) seconds to fetch, or None for the whole video."""
        start = video["window"][0] if "window" in video else 0
        if args.SANITY:
            return (start, start + _SANITY_SECONDS)
        return tuple(video["window"]) if "window" in video else None

    # Download loop (args.workers yt-dlp subprocesses at once; threads only wait on subprocesses)
    ok_count = 0
    fail_count = 0
    skip_count = 0
    start_time = time.time()
    pbar = make_pbar(total=len(videos), desc="m01_download", unit="video")

    def fetch(video: dict) -> tuple:
        output_path = videos_dir / f"{video['id']}.mp4"
        existed = output_path.exists() and not args.force
        print(f"\n[start] {video['title'][:60]}\n  Section: {video['section']} | ID: {video['id']} "
              f"| window: {section_for(video)}", flush=True)
        success = download_video(
            video["url"], output_path,
            max_resolution=args.res,
            section=section_for(video),
            use_aria2c=use_aria2c,
            force=args.force,
            js_runtime=args.js_runtime,
            cookies_browser=args.cookies_browser,
            section_ffmpeg_args=args.section_ffmpeg_args,
            timeout_s=args.timeout_s,
            retries=args.retries,
            hls_first=args.hls_first,
        )
        return success, existed

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for success, existed in ex.map(fetch, videos):
            if success and existed:
                skip_count += 1
            elif success:
                ok_count += 1
            else:
                fail_count += 1
            pbar.update(1)
            elapsed = time.time() - start_time
            done = ok_count + skip_count + fail_count
            print(f"  progress: {done}/{len(videos)} (ok {ok_count}, skip {skip_count}, fail {fail_count}) "
                  f"after {elapsed / 60:.1f} min", flush=True)

    pbar.close()

    # Summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"DOWNLOAD SUMMARY ({args.res}p)")
    print(f"{'='*60}")
    print(f"Downloaded: {ok_count}")
    print(f"Skipped:    {skip_count} (already existed)")
    print(f"Failed:     {fail_count}")
    print(f"Time:       {elapsed/60:.1f} min")

    # Check actual disk usage
    total_size = sum(f.stat().st_size for f in videos_dir.glob("*.mp4"))
    print(f"Disk usage: {total_size / (1024**3):.1f} GB in {videos_dir}")

    if fail_count > 0:
        print("\nFailed videos (re-run with same command to retry):")
        for v in videos:
            if not (videos_dir / f"{v['id']}.mp4").exists():
                print(f"  [{v['id']}] {v['title'][:50]}")

    mode = "SANITY" if args.SANITY else ("POC" if args.POC else "FULL")
    print(f"\n{mode} {'COMPLETED' if fail_count == 0 else 'COMPLETED WITH ERRORS'}")


if __name__ == "__main__":
    main()
