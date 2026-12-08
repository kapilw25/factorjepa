"""Video-stratified subset of an action_labels.json (owner, Mon Dec 7 2026 ~7:20 PM PST: "if possible complete small
[stratified subset] of each GPU task"). CPU only.

Keeps every source video of the test split and at most --max-per-video of its test clips (a seeded draw per video),
so video-clustered intervals still see every video while the GPU cost drops with the clip count. The output is an
action_labels.json with the kept entries copied unchanged (labels, split, every other field), written into a new
probe root that the eval wrappers take as <probe_root>; the class_counts.json next to the input is copied with it.
Clips outside the test split are dropped (the eval scripts read only split == "test").

USAGE (repo root; the seed is the project default, configs/pipeline.yaml data_prep.default_seed):
    python -u src/utils/label_subset.py --labels outputs/heldout_video/probe_action/action_labels.json \\
        --out-dir outputs/heldout_video_g6sub/probe_action --max-per-video 5 \\
        --seed "$(python scripts/lib/yaml_extract.py configs/pipeline.yaml data_prep.default_seed)" \\
        2>&1 | tee logs/label_subset_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.action_labels import _extract_video_id, load_action_labels  # noqa: E402


def subset(labels: dict, max_per_video: int, seed: int) -> dict:
    """Seeded draw of at most max_per_video test clips per source video; every test video is kept."""
    by_video = defaultdict(list)
    for key, info in labels.items():
        if info["split"] == "test":
            by_video[_extract_video_id(key)].append(key)
    if not by_video:
        raise RuntimeError("no clip has split == 'test'; nothing to subset")
    rng = np.random.default_rng(seed)
    kept = {}
    for vid in sorted(by_video):
        keys = sorted(by_video[vid])
        pick = keys if len(keys) <= max_per_video else sorted(rng.choice(keys, size=max_per_video, replace=False))
        for k in pick:
            kept[k] = labels[k]
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-per-video", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    args = ap.parse_args()
    if args.max_per_video < 1:
        raise ValueError(f"--max-per-video must be >= 1, got {args.max_per_video}")
    labels = load_action_labels(args.labels)
    kept = subset(labels, args.max_per_video, args.seed)
    n_test = sum(1 for v in labels.values() if v["split"] == "test")
    n_vid = len({_extract_video_id(k) for k in kept})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / args.labels.name
    out.write_text(json.dumps(kept, indent=1))
    counts = args.labels.parent / "class_counts.json"
    if not counts.exists():
        raise FileNotFoundError(f"{counts} missing next to {args.labels}")
    shutil.copy2(counts, args.out_dir / counts.name)
    print(f"kept {len(kept)} of {n_test} test clips over {n_vid} source videos (max {args.max_per_video} per video, "
          f"seed {args.seed}) -> {out}")


if __name__ == "__main__":
    main()
