"""Part (ii) of the preregistered dispersion fix (plan task L9b, G15): does the fix shrink the coherence cost? CPU only.

Built Wed Dec 30 2026. The rule (M2 appendix, written before any run of the fix): over the nine coherence and semantics
rows of the diagnosis table, the gap between the frozen encoder and the fixed model shrinks or reverses, relative to the
same gap for RAW, in more rows than it widens, each row with its video-clustered interval.

Per row (configs/eval/fix_coherence_rows.yaml) and per fix seed s, on the clips all arms share:
    delta_s = fix_s - RAW   (clip means; RAW is seed 1, the only RAW seed scored on these rows at 1B 10k)
The signed gap of a model M to frozen, oriented so that positive means frozen is ahead, is
    g(M) = F - M (higher is better) or M - F (lower is better),
so g(fix) < g(RAW) exactly when the fix is better than RAW on the row: the gap shrinks, or reverses once the fix passes
frozen. Per seed, utils.shrinkage_tests.verdict on (clip BCa, video-clustered) intervals with the predicted side "fix
better than RAW": held = shrinks or reverses, contradicted = widens, otherwise not separable; seeds combined by
utils.shrinkage_tests.family_verdict. Part (ii) passes when the rows that hold outnumber the rows that are contradicted.
Every arm's per-clip mean is checked against its saved aggregate first (alignment guard).

Usage (from the folder that holds the outputs/ tree, so the root stays repo-relative):
  python -u src/utils/fix_coherence_rows.py --root outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k \
      --config configs/eval/fix_coherence_rows.yaml --out knowledge-base/results/l9b_fix_coherence_1B10k.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.paired_ladder import video_clustered_ci  # noqa: E402
from utils.shrinkage_tests import verdict, family_verdict  # noqa: E402


def load_row(root: Path, row: dict, arm: str) -> dict:
    """{clip_key: value} for one arm and row; K-per-clip key files are collapsed to unique keys in order."""
    vals = np.load(root / row["values"].format(arm=arm), allow_pickle=False).astype(np.float64)
    keys = [str(k) for k in np.load(root / row["keys"].format(arm=arm), allow_pickle=True)]
    if row["dedup_keys"]:
        seen, dedup = set(), []
        for k in keys:
            if k not in seen:
                seen.add(k)
                dedup.append(k)
        if len(keys) % len(dedup) or [k for k in keys[::len(keys) // len(dedup)]] != dedup:
            raise RuntimeError(f"{arm} {row['name']}: keys are not K contiguous copies per clip")
        keys = dedup
    if len(vals) != len(keys):
        raise RuntimeError(f"{arm} {row['name']}: {len(vals)} values vs {len(keys)} keys")
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"{arm} {row['name']}: duplicate clip keys")
    return dict(zip(keys, vals))


def saved_mean(root: Path, spec: list, arm: str) -> float:
    path, field = spec
    d = json.loads((root / path.format(arm=arm)).read_text())
    for part in field.split("."):
        d = d[part]
    return float(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load(a.config.read_text())
    pre = cfg["arm_prefix"]
    arms = {"frozen": pre + cfg["frozen"], "RAW": pre + cfg["raw"]}
    fix = [pre + x for x in cfg["fix"]]
    rows, counts = [], {"held": 0, "contradicted": 0, "other": 0}
    for row in cfg["rows"]:
        sign = 1 if row["direction"] == "higher" else -1
        data = {n: load_row(a.root, row, arm) for n, arm in arms.items()}
        data.update({arm: load_row(a.root, row, arm) for arm in fix})
        for arm, d in [(arms[n], data[n]) for n in arms] + [(f, data[f]) for f in fix]:
            want = saved_mean(a.root, cfg["parity"]["aggregates"][row["name"]], arm)
            got = float(np.mean(list(d.values())))
            if abs(want - got) > cfg["parity"]["abs_tol"]:
                raise RuntimeError(f"{arm} {row['name']}: per-clip mean {got:.6f} vs saved {want:.6f}")
        shared = sorted(set.intersection(*[set(d) for d in data.values()]))
        mean = {k: float(np.mean([d[c] for c in shared])) for k, d in data.items()}
        g = lambda m: sign * (mean["frozen"] - m)  # noqa: E731  positive = frozen ahead
        per_seed = []
        for f in fix:
            delta = np.array([data[f][c] - data["RAW"][c] for c in shared])
            cb = paired_bca(delta, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
            vc = video_clustered_ci(delta, shared, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
            clip_ci, vid_ci = [cb["ci_lo"], cb["ci_hi"]], [vc["ci_lo"], vc["ci_hi"]]
            per_seed.append({"arm": f[len(pre):], "delta_fix_minus_raw": round(float(delta.mean()), 7),
                             "clip_bca": clip_ci, "video_clustered": vid_ci,
                             "gap_fix": round(g(mean[f]), 7), "verdict": verdict(clip_ci, vid_ci, sign)})
        fv = family_verdict([p["verdict"] for p in per_seed])
        counts[fv if fv in ("held", "contradicted") else "other"] += 1
        gap_raw = g(mean["RAW"])
        fix_mean_gap = float(np.mean([p["gap_fix"] for p in per_seed]))
        rows.append({"row": row["name"], "label": row["label"], "direction": row["direction"], "n_clips": len(shared),
                     "means": {k[len(pre):] if k.startswith(pre) else k: round(v, 7) for k, v in mean.items()},
                     "gap_raw": round(gap_raw, 7), "gap_fix_seed_mean": round(fix_mean_gap, 7),
                     "frozen_ahead_of_raw": gap_raw > 0,
                     "shrink_share_of_raw_gap": round(1 - fix_mean_gap / gap_raw, 4) if gap_raw > 0 else None,
                     "per_seed": per_seed, "row_verdict": fv,
                     "reads": {"held": "shrinks or reverses", "contradicted": "widens"}.get(fv, fv)})
        print(f"{row['name']:9s} n={len(shared)} frozen {mean['frozen']:.4f} RAW {mean['RAW']:.4f} "
              f"fix {[round(mean[f], 4) for f in fix]} gapRAW {gap_raw:+.4f} -> {fv}")
    out = {"what": "part (ii) of the preregistered dispersion fix (plan task L9b, G15): the nine coherence rows",
           "root": str(a.root), "config": str(a.config), "arms": {**{k: v[len(pre):] for k, v in arms.items()},
                                                                   "fix": [f[len(pre):] for f in fix]},
           "ci_level": CI_LEVEL, "n_resamples": N_BOOTSTRAP, "bootstrap_seed": _DEFAULT_SEED,
           "rule": "pass when the rows whose gap to frozen shrinks or reverses (fix better than RAW in every seed, "
                   "both intervals) outnumber the rows whose gap widens (video-clustered interval on the worse side "
                   "in every seed)",
           "rows": rows, "counts": {"shrinks_or_reverses": counts["held"], "widens": counts["contradicted"],
                                    "neither": counts["other"], "rows": len(rows)},
           "part_ii": "passes" if counts["held"] > counts["contradicted"] else "fails",
           "seconds": round(time.time() - t0, 1)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"part (ii): {out['part_ii']} {out['counts']}  wrote {a.out}")


if __name__ == "__main__":
    main()
