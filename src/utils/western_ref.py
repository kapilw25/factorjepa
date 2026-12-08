"""Western reference clip set: find source videos, pack m02 clips into m12-reader shards, free raw videos. CPU-only.

Owner order (Sat Nov 28 2026, FactorJEPA workshop drafts): Western street video with DENSEWORLD-115k's capture modes
(walking, driving, a few aerial) and its exact clip pipeline, evaluated with the saved 1B 10k models next to the Indian
video-disjoint held-out set. The download and the cut are the corpus scripts themselves (src/m01_download.py,
src/m02_scene_detect.py); this file only adds what they lack for a new city list:

  discover  yt-dlp search per (city, mode) from configs/western_ref.yaml, title / duration / channel filters, one
            contiguous window per video; writes <out> in the YT_videos_raw.json schema m01 and m02 read
            ({"western": {city: {mode: [{id, url, title, window, ...}]}}}) plus the search provenance.
  pack      (any window-schema set: --config's prep.block names the sources block, e.g. "western", or "kinetics"
            from src/utils/retention_ref.py build)
            m02 clips (<clips-dir>/<section>/<id>-NNN.mp4) -> <local-data>/m00d_download_subset/subset-NNNNN.tar
            (<index>.mp4 + <index>.json sidecar, the m03 sidecar schema), <local-data>/manifest.json,
            the subset json ({"clip_keys"}) and the release metadata json (clip key, video, city, mode, timestamps).
  free      guarded_delete (--cache-policy 2) of the raw source videos and of the loose clips once packed.

Metadata + rebuild only: the release json lists video ids, windows and clip timestamps; no video is redistributed.

USAGE (on the box; discover needs yt-dlp + deno from `bash setup_env_uv.sh --data-prep-min <venv>`):
    python -u src/utils/western_ref.py discover --config configs/western_ref.yaml --js-runtime deno \\
        --out data/western_ref/western_sources.json 2>&1 | tee logs/western_discover_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/western_ref.py pack --config configs/western_ref.yaml \\
        --sources data/western_ref/western_sources.json \\
        --clips-dir /dev/shm/fj_western/clips --local-data /dev/shm/fj_western/western_ref_local \\
        --subset-out data/western_ref/western_ref.json --metadata-out data/western_ref/western_ref_clips.json \\
        --clips-per-shard 50 2>&1 | tee logs/western_pack_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/western_ref.py free --config configs/western_ref.yaml \\
        --sources data/western_ref/western_sources.json \\
        --videos-dir /dev/shm/fj_western/videos --clips-dir /dev/shm/fj_western/clips \\
        --local-data /dev/shm/fj_western/western_ref_local --cache-policy 2
"""
import argparse
import io
import json
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.cache_policy import add_cache_policy_arg, guarded_delete, resolve_cache_policy_interactive  # noqa: E402
from utils.config import get_pipeline_config, get_video_duration  # noqa: E402
from utils.data_paths import artifact, shards_dir  # noqa: E402

_MB = 1024 * 1024


def search(query: str, n: int, js_runtime: str) -> list:
    """yt-dlp flat search; one dict per result (id, title, duration, channel ...). Fails loud on a yt-dlp error."""
    cmd = ["yt-dlp", "--flat-playlist", "--dump-json", "--js-runtimes", js_runtime, f"ytsearch{n}:{query}"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp search failed for {query!r}: {res.stderr[-400:]}")
    return [json.loads(line) for line in res.stdout.splitlines() if line.strip()]


def channel_of(entry: dict, js_runtime: str) -> str:
    """Uploader channel id of a search result. Flat search entries carry it for most results; some search pages
    return entries without any uploader field, and then the video's own metadata is read (one extra request)."""
    for f in ("channel_id", "channel", "uploader", "channel_url", "uploader_url"):
        if entry.get(f):  # audit-ok: yt-dlp external schema, absent fields are None
            return entry[f]
    cmd = ["yt-dlp", "--skip-download", "--print", "channel_id", "--js-runtimes", js_runtime,
           f"https://www.youtube.com/watch?v={entry['id']}"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    chan = res.stdout.strip()
    if res.returncode != 0 or not chan or chan == "NA":
        raise RuntimeError(f"cannot read the channel of {entry['id']}: {res.stderr[-300:]}")
    return chan


def window_for(duration: float, wcfg: dict) -> list:
    """[start, end] seconds of the one window fetched from a video, or None when the usable window is too short."""
    start = max(wcfg["min_start_sec"], wcfg["start_frac"] * duration)
    end = min(start + wcfg["length_sec"], duration - wcfg["tail_sec"])
    if end - start < wcfg["min_length_sec"]:
        return None
    return [int(start), int(end)]


def discover(a) -> None:
    cfg = yaml.safe_load(a.config.read_text())
    scfg, wcfg = cfg["search"], cfg["window"]
    excl = [re.compile(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])") for w in scfg["exclude_title_words"]]
    block = cfg["prep"]["block"]
    out = {block: {}, "provenance": {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": str(a.config),
        "method": "yt-dlp ytsearch per (city, mode); title must name the city and the mode; first results that pass "
                  "the filters, in search order", "queries": {}, "skipped": {}}}
    seen = set()
    for city, ccfg in cfg["cities"].items():
        channels = {}
        out[block][city] = {}
        for mode, n_want in cfg["videos_per_city"].items():
            q = scfg["query_templates"][mode].format(city=ccfg["name"])
            lo, hi = scfg["duration_sec"][mode]
            picked, skipped = [], {}
            for e in search(q, scfg["results_per_query"], a.js_runtime):
                if len(picked) == n_want:
                    break
                title = e["title"]
                t = title.lower()
                dur = e.get("duration")  # audit-ok: yt-dlp external schema (absent for live / upcoming entries)
                reason = None
                if e["id"] in seen:
                    reason = "already picked"
                elif dur is None or not (lo <= dur <= hi):
                    reason = f"duration {dur}"
                elif not any(al in t for al in ccfg["aliases"]):
                    reason = "title does not name the city"
                elif not any(k in t for k in scfg["mode_keywords"][mode]):
                    reason = "title does not name the mode"
                elif any(rx.search(t) for rx in excl):
                    reason = "excluded word in title"
                chan = channel_of(e, a.js_runtime) if reason is None else None
                if reason is None and channels.get(chan, 0) >= scfg["max_per_channel_per_city"]:
                    reason = "channel already used for this city"
                win = window_for(dur, wcfg) if reason is None else None
                if reason is None and win is None:
                    reason = "usable window too short"
                if reason:
                    skipped[e["id"]] = reason
                    continue
                seen.add(e["id"])
                channels[chan] = channels.get(chan, 0) + 1
                picked.append({"id": e["id"], "url": f"https://www.youtube.com/watch?v={e['id']}", "title": title,
                               "channel": chan, "duration_sec": dur, "window": win, "city": city, "mode": mode,
                               "query": q})
            if len(picked) < n_want:
                print(f"  NOTE {city}/{mode}: {len(picked)} of {n_want} videos passed the filters for {q!r}")
            out[block][city][mode] = picked
            out["provenance"]["queries"][f"{city}/{mode}"] = q
            out["provenance"]["skipped"][f"{city}/{mode}"] = skipped
            print(f"{city:14s} {mode:8s} {len(picked)} picked: " + ", ".join(v["id"] for v in picked), flush=True)
    n = sum(len(v) for m in out[block].values() for v in m.values())
    if n == 0:
        sys.exit("FATAL: discover found no video")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {n} source videos to {a.out}")


def iter_videos(sources: dict, block: str):
    if block not in sources:
        raise RuntimeError(f"sources json has no {block!r} block (top-level keys: {list(sources)})")
    for city, modes in sources[block].items():
        for mode, vids in modes.items():
            for v in vids:
                yield city, mode, v


def prep_cfg(config: Path) -> dict:
    """prep block of a reference-set config (configs/western_ref.yaml, configs/retention_ref.yaml): the sources
    block name, the release name and the step that wrote the sources json."""
    return yaml.safe_load(config.read_text())["prep"]


def pack(a) -> None:
    pcfg = prep_cfg(a.config)
    block = pcfg["block"]
    sources = json.loads(a.sources.read_text())
    out_dir = shards_dir(a.local_data)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries, meta, no_clips = [], [], []
    for city, mode, v in iter_videos(sources, block):
        section = f"{block}/{city}/{mode}"
        plan_f = a.clips_dir / section / f"{v['id']}.intervals.json"
        if not plan_f.exists():
            no_clips.append(v["id"])
            continue
        plan = json.loads(plan_f.read_text())["intervals"]
        for i, (s, e) in enumerate(plan):
            clip = a.clips_dir / section / f"{v['id']}-{i:03d}.mp4"
            if not clip.exists():
                raise RuntimeError(f"m02 planned {clip.name} but it is not on disk (failed encode?)")
            dur = get_video_duration(clip)
            if dur <= 0:
                raise RuntimeError(f"ffprobe cannot read {clip}")
            side = {"video_id": v["id"], "section": section, "tier": block, "city": city, "tour_type": mode,
                    "duration_sec": round(dur, 2), "size_mb": round(clip.stat().st_size / _MB, 2),
                    "source_file": clip.name}
            key = f"{section}/{v['id']}/{clip.name}"
            entries.append((clip, side))
            # m01 fetched [window_start, window_end] of the source; m02 times are seconds into that file. With
            # --download-sections the file can start up to one keyframe interval before window_start.
            meta.append({"clip_key": key, "video_id": v["id"], "city": city, "mode": mode,
                         "clip_start_sec_in_window": s, "clip_end_sec_in_window": e,
                         "approx_source_start_sec": round(v["window"][0] + s, 2),
                         "approx_source_end_sec": round(v["window"][0] + e, 2), "duration_sec": side["duration_sec"]})
    if no_clips:
        print(f"  NOTE {len(no_clips)} source videos have no m02 clips (download failed or not cut): {no_clips}")
    if not entries:
        sys.exit("FATAL: no clips to pack")
    shards = []
    for b in range(0, len(entries), a.clips_per_shard):
        name = f"subset-{b // a.clips_per_shard:05d}.tar"
        with tarfile.open(out_dir / name, "w") as tar:
            for j, (clip, side) in enumerate(entries[b:b + a.clips_per_shard]):
                prefix = f"{b + j:06d}"
                tar.add(str(clip), arcname=f"{prefix}.mp4")
                data = json.dumps(side, ensure_ascii=False).encode("utf-8")
                info = tarfile.TarInfo(name=f"{prefix}.json")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        shards.append(name)
    keys = [m["clip_key"] for m in meta]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate clip keys")
    (Path(a.local_data) / artifact("manifest")).write_text(json.dumps(
        {"shards": shards, "n_clips": len(keys), "subset": str(a.subset_out), "method": f"western_ref pack ({block})",
         "sources": str(a.sources)}, indent=2))
    a.subset_out.parent.mkdir(parents=True, exist_ok=True)
    a.subset_out.write_text(json.dumps({"clip_keys": keys, "n": len(keys), "sources": str(a.sources),
                                        "sampling": "every m02 clip of each source window"}, indent=1))
    n_vid = len({m["video_id"] for m in meta})
    a.metadata_out.write_text(json.dumps({
        "name": pcfg["release_name"], "n_clips": len(keys), "n_videos": n_vid,
        "pipeline": {"download_resolution": get_pipeline_config()["data"]["download_resolution"],
                     "scene_detection": get_pipeline_config()["scene_detection"],
                     "reencode_crf": get_pipeline_config()["data_prep"]["reencode_crf"],
                     "scene_detector": "PySceneDetect ContentDetector threshold 15.0 (src/m02_scene_detect.py)",
                     "scripts": [pcfg["sources_step"], "src/m01_download.py", "src/m02_scene_detect.py",
                                 "src/utils/western_ref.py pack"]},
        "videos": [v for _, _, v in iter_videos(sources, block)], "clips": meta}, indent=1, ensure_ascii=False))
    print(f"packed {len(keys)} clips from {n_vid} videos into {len(shards)} shards in {out_dir}")


def free(a) -> None:
    a.cache_policy = resolve_cache_policy_interactive(a.cache_policy)
    manifest = json.loads((Path(a.local_data) / artifact("manifest")).read_text())
    missing = [s for s in manifest["shards"] if not (shards_dir(a.local_data) / s).exists()]
    if missing:
        sys.exit(f"FATAL: packed shards missing {missing[:3]}; not deleting the clips they came from")
    block = prep_cfg(a.config)["block"]
    for _, _, v in iter_videos(json.loads(a.sources.read_text()), block):
        guarded_delete(a.videos_dir / f"{v['id']}.mp4", a.cache_policy,
                       label=f"{block} raw source video (window already cut into clips by m02)")
    guarded_delete(a.videos_dir / "_incoming", a.cache_policy, label="m01 staging dir (unfinished downloads)")
    guarded_delete(a.clips_dir, a.cache_policy,
                   label=f"loose {block} m02 clips (all {manifest['n_clips']} are in the packed shards)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("discover")
    d.add_argument("--config", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--js-runtime", required=True, choices=["node", "deno"], help="yt-dlp --js-runtimes")
    k = sub.add_parser("pack")
    k.add_argument("--config", type=Path, required=True, help="reference-set config; its prep block names the set")
    k.add_argument("--sources", type=Path, required=True)
    k.add_argument("--clips-dir", type=Path, required=True)
    k.add_argument("--local-data", type=Path, required=True)
    k.add_argument("--subset-out", type=Path, required=True)
    k.add_argument("--metadata-out", type=Path, required=True)
    k.add_argument("--clips-per-shard", type=int, required=True, help="small shards = more parallel TAR readers")
    f = sub.add_parser("free")
    f.add_argument("--config", type=Path, required=True, help="reference-set config; its prep block names the set")
    f.add_argument("--sources", type=Path, required=True)
    f.add_argument("--videos-dir", type=Path, required=True)
    f.add_argument("--clips-dir", type=Path, required=True)
    f.add_argument("--local-data", type=Path, required=True)
    add_cache_policy_arg(f)
    a = p.parse_args()
    {"discover": discover, "pack": pack, "free": free}[a.cmd](a)


if __name__ == "__main__":
    main()
