"""Put two paired_ladder.py results side by side (same arms, pairs and metrics on two clip sets) and say, per metric
and arm pair, whether the sign and the verdict agree. CPU-only, reads json only.

Built Sat Nov 28 2026 for the FactorJEPA workshop drafts: the Western reference set (src/utils/western_ref.py) next to
the Indian video-disjoint held-out set (overleaf/v4_AAAI_workshop/common/results/heldout_video_1B10k_paired.json).
Display names for arms and metrics come from --names-config (a yaml with report.arms and report.metrics).

USAGE:
    python -u src/utils/paired_compare_sets.py \\
        --set western=outputs/western_ref/western_1B10k_paired_raw.json \\
        --set indian_heldout=overleaf/v4_AAAI_workshop/common/results/heldout_video_1B10k_paired.json \\
        --names-config configs/western_ref.yaml \\
        --direction future=lower --direction forward=lower --direction maskratio=lower --direction motion_cos=higher \\
        --out overleaf/v4_AAAI_workshop/common/results/western_1B10k_paired.json
Delta is B minus A for a pair A:B (paired_ladder.py convention); "B better" means lower for lower-is-better metrics.
"""
import argparse
import json
from pathlib import Path

import yaml


def verdict(entry: dict, ci: str, lower_better: bool) -> str:
    """'B better' / 'B worse' / 'not separable' from one interval (ci = clip_bca or video_clustered)."""
    lo, hi = entry[ci]["ci_lo"], entry[ci]["ci_hi"]
    if (hi < 0) if lower_better else (lo > 0):
        return "B better"
    if (lo > 0) if lower_better else (hi < 0):
        return "B worse"
    return "not separable"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="NAME=paired_ladder json; first one is the new set")
    ap.add_argument("--names-config", type=Path, required=True)
    ap.add_argument("--direction", action="append", required=True, help="METRIC=lower|higher (as in paired_ladder)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    names = yaml.safe_load(a.names_config.read_text())["report"]
    sets = {}
    for s in a.set:
        k, p = s.split("=", 1)
        sets[k] = {"path": p, **json.loads(Path(p).read_text())}
    direction = dict(d.split("=", 1) for d in a.direction)
    first, *rest = list(sets)
    comparison, lines = {}, []
    for metric, pairs in sets[first]["pairs"].items():
        lower = direction[metric] == "lower"
        for pair, e in pairs.items():
            arm_a, arm_b = pair.split(":")
            row = {}
            for k in sets:
                r = sets[k]["pairs"][metric][pair]
                row[k] = {"delta_mean": r["delta_mean"], "relative_pct": r["relative_pct"],
                          "clip_ci": [r["clip_bca"]["ci_lo"], r["clip_bca"]["ci_hi"]],
                          "video_ci": [r["video_clustered"]["ci_lo"], r["video_clustered"]["ci_hi"]],
                          "n_clips": r["clip_bca"]["n"], "n_videos": r["video_clustered"]["n_videos"],
                          "verdict_clip": verdict(r, "clip_bca", lower),
                          "verdict_video": verdict(r, "video_clustered", lower)}
            for k in rest:
                row[f"same_sign_{first}_vs_{k}"] = (row[first]["delta_mean"] > 0) == (row[k]["delta_mean"] > 0)
                row[f"same_video_verdict_{first}_vs_{k}"] = row[first]["verdict_video"] == row[k]["verdict_video"]
            comparison.setdefault(metric, {})[pair] = row
            b_name, a_name, m_name = names["arms"][arm_b], names["arms"][arm_a], names["metrics"][metric]
            parts = [f"{k}: {row[k]['verdict_video'].replace('B ', '')} ({row[k]['relative_pct']:+.1f}%)" for k in sets]
            agree = all(row[f"same_sign_{first}_vs_{k}"] for k in rest)
            lines.append(f"{m_name}, {b_name} vs {a_name}: " + "; ".join(parts)
                         + ("; same sign" if agree else "; SIGN FLIPS"))
    n_rows = len(lines)
    n_same = sum(1 for m in comparison.values() for r in m.values()
                 if all(r[f"same_sign_{first}_vs_{k}"] for k in rest))
    out = {"sets": {k: v["path"] for k, v in sets.items()},
           "means": {k: v["means"] for k, v in sets.items()},
           "n_resamples": sets[first]["n_resamples"], "ci_level": sets[first]["ci_level"],
           "verdict_rule": "better/worse = the 95% interval of B minus A excludes 0 (video_clustered = source videos "
                           "resampled); relative_pct = mean delta over A's mean",
           "comparison": comparison,
           "summary": [f"{n_same} of {n_rows} metric and arm-pair deltas have the same sign on {first} and "
                       + ", ".join(rest) + "."] + lines}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print("\n".join(out["summary"]))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
