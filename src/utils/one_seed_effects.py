"""M1 at the other scales (plan row T2): paired effects of one-seed runs with clip BCa and video-clustered 95%
intervals, the ratio of the two interval widths, and the 1B 10k seed SD from the M1 variance split as the reference
for the seed term that a one-seed run cannot estimate. CPU-only; reads the per-clip arrays the eval modules save.

Built Thu Dec 3 2026 for FactorJEPA plan row T2 (overleaf/TODOs.md, ICML math gate M1), next to
src/utils/variance_split.py (which needs several seeds per recipe; the 115k and 2B runs have one).

Per scale, per pair A:B (delta = B minus A) and metric, on the clips both arms share:
  delta mean, clip BCa interval (utils.bootstrap.paired_bca), video-clustered interval
  (utils.paired_ladder.video_clustered_ci, video id = utils.action_labels._extract_video_id),
  width ratio video / clip, and, when the M1 json has the same family pair and metric, the 1B 10k seed SD of the
  delta with |delta| in those SDs and the half-width a seed term of that size would add (a projection that assumes
  the 1B 10k seed SD carries over to this scale; it is not a measurement).
When some clip keys use a scene folder as the video folder (<...>/<video>-<scene>/<video>-<scene>.mp4, seen in the
115k test split), _extract_video_id makes each such clip its own video; a second video-clustered interval groups
those clips by the source video (folder name without the trailing -<scene number>) as a sensitivity check.
--partial NAME:METRIC=NPZ:FIELD:KEYFIELD reads an arm's values from an eval resume checkpoint (an eval that stopped
before writing its per-clip arrays); --parity NAME:METRIC=NPZ:FIELD:KEYFIELD first checks, on an arm that has both,
that such a checkpoint equals the final per-clip array (stops on any difference above --parity-tol).

Usage (run from the folder that holds the downloaded outputs/ tree, so the root stays repo-relative):
  python -u src/utils/one_seed_effects.py --scale-label "2B 10k" \
      --root outputs/poc/vjepa_2_1_vitG_2B/eval/eval_10k --arm-prefix vjepa_2_1_ \
      --arm plain=pretrain_encoder --arm RAW=surgery_raw_encoder \
      --arm FactorJEPA=surgical_3stage_DI_diheavy_encoder --arm LoRA=peft_lora_encoder \
      --pairs plain:RAW RAW:FactorJEPA plain:FactorJEPA LoRA:FactorJEPA LoRA:RAW plain:LoRA \
      --metric future=probe_future_mse/{arm}/per_clip_mse.npy:probe_future_mse/{arm}/clip_keys.npy:lower \
      --metric forward=predictor_temporal/{arm}/per_clip_causal.npy:predictor_temporal/{arm}/clip_keys_causal.npy:lower \
      --metric maskratio=predictor_temporal/{arm}/per_clip_maskratio.npy:predictor_temporal/{arm}/clip_keys_maskratio.npy:lower \
      --metric motion_cos=probe_motion_cos/{arm}/per_clip_motion_cos.npy:probe_motion_cos/{arm}/clip_keys_test.npy:higher \
      --m1-json overleaf/v4_AAAI_workshop/common/results/m1_variance_split_1B10k_heldout.json --parity-tol 0 \
      --out overleaf/v4_AAAI_workshop/common/results/m1_one_seed_2B10k.json
  115k adds, for the plain arm whose eval stopped half way:
      --partial plain:forward=predictor_temporal/vjepa_2_1_vitg_pretrain_encoder/.m12e_ckpt_all.npz:causal:keys \
      --parity frozen:forward=predictor_temporal/vjepa_2_1_vitg_frozen/.m12e_ckpt_all.npz:causal:keys
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.paired_ladder import load_metric, aligned_delta, video_clustered_ci  # noqa: E402
from utils.variance_split import _r  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
_SCENE_SUFFIX = re.compile(r"-\d+$")   # <video>-<scene number> folder names in the 115k split


def _rel(p: Path) -> str:
    rp = Path(p).resolve()
    return str(rp.relative_to(_REPO)) if rp.is_relative_to(_REPO) else str(p)


def load_npz_metric(root: Path, spec: str) -> dict:
    """{clip_key: value} from an eval resume checkpoint, spec NPZ:FIELD:KEYFIELD."""
    path, field, keyfield = spec.split(":")
    z = np.load(root / path, allow_pickle=True)   # our own eval checkpoints store clip keys as object arrays
    vals, keys = z[field], z[keyfield]
    if len(vals) != len(keys):
        raise RuntimeError(f"{path}: {len(vals)} {field} values vs {len(keys)} keys")
    return {str(k): float(v) for k, v in zip(keys, vals)}


def source_video_keys(keys: list) -> tuple:
    """Keys rewritten so that parts[-2] is the source video for scene-folder keys; and how many were rewritten."""
    out, n = [], 0
    for k in keys:
        parts = k.split("/")
        if parts[-2] == parts[-1].rsplit(".", 1)[0] and _SCENE_SUFFIX.search(parts[-2]):
            parts[-2] = _SCENE_SUFFIX.sub("", parts[-2])
            n += 1
        out.append("/".join(parts))
    return out, n


def verdict(lo: float, hi: float, direction: str) -> str:
    if lo > 0:
        return "B worse" if direction == "lower" else "B better"
    if hi < 0:
        return "B better" if direction == "lower" else "B worse"
    return "not separable"


def parse_named(items: list) -> dict:
    """['NAME:METRIC=SPEC', ...] -> {(NAME, METRIC): SPEC}."""
    out = {}
    for it in items or []:
        lhs, spec = it.split("=", 1)
        name, metric = lhs.split(":")
        out[(name, metric)] = spec
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale-label", required=True)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm-prefix", required=True)
    ap.add_argument("--arm", action="append", required=True, help="NAME=arm (one seed per name)")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B names, delta = B - A")
    ap.add_argument("--metric", action="append", required=True, help="NAME=PERCLIP:KEYS:lower|higher")
    ap.add_argument("--partial", action="append", help="NAME:METRIC=NPZ:FIELD:KEYFIELD (values from a checkpoint)")
    ap.add_argument("--parity", action="append", help="NAME:METRIC=NPZ:FIELD:KEYFIELD (checkpoint vs final array)")
    ap.add_argument("--parity-tol", required=True, type=float)
    ap.add_argument("--m1-json", required=True, type=Path, help="M1 variance split json (1B 10k seed SDs)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    arms = dict(x.split("=", 1) for x in a.arm)
    partial = parse_named(a.partial)
    parity = parse_named(a.parity)
    m1 = json.loads(a.m1_json.read_text())
    z = float(stats.norm.ppf(1 - (1 - CI_LEVEL) / 2))
    metrics = {}
    for spec_arg in a.metric:
        name, spec = spec_arg.split("=", 1)
        if spec.split(":")[2] not in ("lower", "higher"):
            raise ValueError(f"{name}: direction must be lower or higher")
        metrics[name] = spec

    parity_out = {}
    for (name, m), spec in parity.items():
        ck = load_npz_metric(a.root, spec)
        final = load_metric(a.root, metrics[m], a.arm_prefix + arms[name])
        shared = sorted(set(ck) & set(final))
        if not shared:
            raise RuntimeError(f"parity {name}:{m}: no shared clips between checkpoint and final array")
        diff = max(abs(ck[k] - final[k]) for k in shared)
        if diff > a.parity_tol:
            raise RuntimeError(f"parity {name}:{m}: checkpoint differs from the final array by {diff:.3g}")
        parity_out[f"{name}:{m}"] = {"checkpoint": spec, "n_checkpoint": len(ck), "n_final": len(final),
                                     "n_shared": len(shared), "max_abs_diff": diff}
        print(f"parity {name}:{m}: {len(shared)} shared clips, max |diff| {diff:.3g}")

    out = {"scale": a.scale_label, "root": str(a.root), "arm_prefix": a.arm_prefix, "arms": arms,
           "ci_level": CI_LEVEL, "n_resamples": N_BOOTSTRAP, "bootstrap_seed": _DEFAULT_SEED,
           "seed_term": "not estimable: one trained seed per recipe at this scale",
           "seed_reference": {"source": _rel(a.m1_json), "scale": m1["root"],
                              "note": "SD across 3 seeds of the paired delta at 1B 10k (unseen-video clips); "
                                      "a projection, not a measurement, at this scale"},
           "checkpoint_parity": parity_out, "metrics": {}}
    for m, spec in metrics.items():
        direction = spec.split(":")[2]
        data = {}
        for name, arm in arms.items():
            if (name, m) in partial:
                data[name] = load_npz_metric(a.root, partial[(name, m)])
            else:
                path = a.root / spec.split(":")[0].format(arm=a.arm_prefix + arm)
                if not path.exists():
                    print(f"  {m}: no per-clip array for {name} ({arm}); pairs with it are skipped")
                    continue
                data[name] = load_metric(a.root, spec, a.arm_prefix + arm)
        mo = {"direction": direction, "arm_means": {n: _r(np.mean(list(v.values()))) for n, v in data.items()},
              "arm_n_clips": {n: len(v) for n, v in data.items()}, "pairs": {}}
        for p in a.pairs:
            na, nb = p.split(":")
            if na not in data or nb not in data:
                mo["pairs"][p] = {"status": "not available at this scale",
                                  "missing": [x for x in (na, nb) if x not in data]}
                continue
            d, keys = aligned_delta(data[na], data[nb])
            clip = paired_bca(d)
            vid = video_clustered_ci(d, keys, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
            cw, vw = clip["ci_hi"] - clip["ci_lo"], vid["ci_hi"] - vid["ci_lo"]
            row = {"delta": f"{nb} minus {na}", "n_clips": len(keys), "n_videos": vid["n_videos"],
                   "partial": (na, m) in partial or (nb, m) in partial,
                   "delta_mean": _r(d.mean()),
                   "relative_pct": round(100 * float(d.mean()) / float(np.mean([data[na][k] for k in keys])), 3),
                   "clip_bca": [_r(clip["ci_lo"]), _r(clip["ci_hi"])],
                   "video_clustered": [vid["ci_lo"], vid["ci_hi"]],
                   "video_over_clip_width": _r(vw / cw) if cw > 0 else None,
                   "verdict_clip": verdict(clip["ci_lo"], clip["ci_hi"], direction),
                   "verdict_video": verdict(vid["ci_lo"], vid["ci_hi"], direction)}
            src_keys, n_scene = source_video_keys(keys)
            if n_scene:
                vs = video_clustered_ci(d, src_keys, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
                row["scene_folder_keys"] = n_scene
                row["video_clustered_source_id"] = {"ci": [vs["ci_lo"], vs["ci_hi"]], "n_videos": vs["n_videos"],
                                                    "verdict": verdict(vs["ci_lo"], vs["ci_hi"], direction)}
            m1m = m1["metrics"][m] if m in m1["metrics"] else None
            if m1m is not None and p in m1m["pairs"]:
                ref = m1m["pairs"][p]
                sd = ref["seed_level"]["sd"]
                vid_se = (vid["ci_hi"] - vid["ci_lo"]) / 2 / z
                half = z * float(np.sqrt(vid_se ** 2 + sd ** 2))
                row["seed_reference_1B10k"] = {
                    "seed_sd_of_delta": sd, "seed_sd_over_video_se_1B10k": ref["one_seed_view"]["seed_sd_over_video_se"],
                    "abs_delta_in_seed_sds": _r(abs(d.mean()) / sd),
                    "projected_interval_with_seed_term": [_r(d.mean() - half), _r(d.mean() + half)],
                    "projected_verdict": verdict(d.mean() - half, d.mean() + half, direction)}
            else:
                fams = m1m["families"] if m1m is not None else {}
                fam_sd = {n: (fams[n]["seed_sd"] if n in fams else "no seeds in M1") for n in (na, nb)}
                row["seed_reference_1B10k"] = {"pair_not_in_M1": True, "family_seed_sd_of_mean": fam_sd}
            mo["pairs"][p] = row
            print(f"{a.scale_label:8s} {m:10s} {p:22s} n={len(keys):6d} delta {d.mean():+.5f} "
                  f"clip[{clip['ci_lo']:+.5f},{clip['ci_hi']:+.5f}] video[{vid['ci_lo']:+.5f},{vid['ci_hi']:+.5f}] "
                  f"w {row['video_over_clip_width']} {'PARTIAL' if row['partial'] else ''}")
        out["metrics"][m] = mo
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
