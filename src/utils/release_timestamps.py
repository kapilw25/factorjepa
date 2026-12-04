"""Release list of DENSEWORLD-115k: YouTube id plus approximate start and end second of every clip. CPU-only.

The released manifest (src/hf_denseworld_115k/clips.csv) gives each clip's encoded duration but no timestamps. The
corpus clips are a contiguous greedy split of each downloaded source video (src/hf_denseworld_115k/reconstruct.py
greedy_split_plan: the first clip starts at 0 s and each clip starts where the previous one ends), so a clip's start
is the sum of the earlier clips' durations in clip-index order; utils/human_label_kit.py load_release_offsets uses the
same rule for the v0 rating links. This module computes the timestamps ONCE; consumers (the datasheet, the human check
v1 sampler) read its csv.

Precision: clips.csv durations are rounded to 0.01 s, and an encode is quantised to whole frames, so a 10 s cut is
stored as 10.01 s at 29.97 fps. A non-last clip longer than scene_detection.clip_max_duration (configs/pipeline.yaml)
therefore marks an encode overrun the next clip does not start after; the sum of those overruns per video bounds the
forward drift of the start times, reported per run (max and median over videos). reconstruct.py rebuilds the exact
boundaries.

basis per row:
  cumsum             the normal case
  cumsum_unverified  every clip of the sources.json "chunked_videos": clips.csv lists their clips from index 1000 on
                     under a chunk id equal to the clip index, and README.md says these videos were cut in fixed
                     windows, which the repo cannot confirm.

Fails loud on a gap or a duplicate in any video's clip indexes, or a clip count that differs from sources.json.
Output columns: youtube_id, clip_index, start_sec, end_sec, basis. (youtube_id, clip_index) joins clips.csv
(base_video_id, clip_index); the clip key, section and duration stay in clips.csv only.

USAGE:
    python -u src/utils/release_timestamps.py --clips-csv src/hf_denseworld_115k/clips.csv \\
        --sources-json src/hf_denseworld_115k/sources.json \\
        --output overleaf/v6_ICML_2027/release/clip_timestamps.csv \\
        2>&1 | tee logs/release_timestamps_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import CLIP_MAX_DURATION  # noqa: E402

BASIS_OK = "cumsum"
BASIS_UNVERIFIED = "cumsum_unverified"
COLUMNS = ["youtube_id", "clip_index", "start_sec", "end_sec", "basis"]


def clip_timestamps(clips_csv: Path, sources_json: Path) -> tuple:
    """(rows in clips.csv order with start/end/basis, per-video drift bounds in seconds). Each row also carries its
    clip_key for in-memory joins; the csv written by main() leaves it out (clips.csv holds it)."""
    src = json.loads(Path(sources_json).read_text())
    unverified = set(src["chunked_videos"])
    n_expected = {v["id"]: v["n_clips"] for v in src["videos"]}
    with open(clips_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    by_video = defaultdict(list)
    for i, r in enumerate(rows):
        by_video[r["base_video_id"]].append((int(r["clip_index"]), float(r["duration_sec"]), i))
    if set(by_video) != set(n_expected):
        raise RuntimeError(f"clips.csv and sources.json list different videos: "
                           f"{sorted(set(by_video) ^ set(n_expected))[:5]}")
    out = [None] * len(rows)
    drift = {}
    for vid, clips in by_video.items():
        clips.sort()
        if [c[0] for c in clips] != list(range(len(clips))):
            raise RuntimeError(f"video {vid}: clip indexes are not 0..{len(clips) - 1} without gaps")
        if len(clips) != n_expected[vid]:
            raise RuntimeError(f"video {vid}: {len(clips)} clips in clips.csv, sources.json says {n_expected[vid]}")
        basis = BASIS_UNVERIFIED if vid in unverified else BASIS_OK
        t = 0.0
        for j, (idx, dur, i) in enumerate(clips):
            out[i] = {"clip_key": rows[i]["clip_key"], "youtube_id": vid, "clip_index": idx,
                      "start_sec": round(t, 2), "end_sec": round(t + dur, 2), "basis": basis}
            t += dur
        drift[vid] = sum(max(0.0, d - CLIP_MAX_DURATION) for _, d, _ in clips[:-1])
    return out, drift


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clips-csv", type=Path, required=True)
    p.add_argument("--sources-json", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows, drift = clip_timestamps(a.clips_csv, a.sources_json)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_unv = sum(r["basis"] == BASIS_UNVERIFIED for r in rows)
    worst = max(drift, key=drift.get)
    q = statistics.quantiles(drift.values(), n=20)
    print(f"clips {len(rows)}, videos {len(drift)}, {BASIS_UNVERIFIED} rows {n_unv}")
    print(f"start-time drift bound per video (sum of non-last encode overruns past {CLIP_MAX_DURATION} s): "
          f"median {statistics.median(drift.values()):.2f} s, 95th percentile {q[-1]:.2f} s, "
          f"max {drift[worst]:.2f} s ({worst}); videos with any overrun {sum(v > 0 for v in drift.values())}")
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
