"""M2v2 contraction tests: do adapted encoders contract their pooled features (C1) and lose motion-class structure in
their encoder features (C2)? Secondary S1: does B's prediction gain over A rise with motion magnitude? CPU-only.

Built Thu Dec 3 2026 for FactorJEPA plan row N5 (ICML math gate M2), after the first M2 account (L1 median shrinkage,
src/utils/shrinkage_tests.py) failed its preregistered gate. The restated claim and its pass rule are written before
the data in a preregistration json (--prereg) and copied into the output. Motion cosine is encoder-only here (owner
decision Thu Dec 3 2026): the motion-aux head outputs that m12b appends to the pooled vector are dropped.

Per pair A:B (delta = B minus A), per seed pairing (as in shrinkage_tests.pair_arms):
  C1  mean per-clip delta of dispersion (squared distance of the L2-normalised encoder feature to the arm centroid) < 0
  C2  mean per-clip delta of encoder-only Motion cosine < 0 (m12b formula on the encoder dims, whole test set)
  S1  Spearman rho(gain, motion magnitude) > 0, gain = L1_A - L1_B per clip, for every --l1-metric
Statistics, intervals and per-pair verdicts are the ones in shrinkage_tests.py (paired_bca and video_clustered_ci for
means; scipy BCa and a whole-video recompute for rank correlations). The full-vector Motion cosine is recomputed and
checked against the saved per_clip_motion_cos.npy first (--recompute-tol), which pins the label alignment.
Data-set verdict (from the preregistration): survives when no core pair contradicts C1 or C2 and each holds in at least
--survive-min-held core pairs; fails when a core pair contradicts either, or either holds in fewer than
--fail-below-held core pairs; otherwise weak.

Usage (run from the folder that holds the downloaded outputs/ and data/ trees, so roots stay repo-relative):
  python -u src/utils/contraction_tests.py --root outputs/western_ref --arm-prefix vjepa_2_1_vitg_ \
      --family plain=pretrain_encoder --family RAW=surgery_raw_encoder \
      --family FactorJEPA=surgical_3stage_DI_diheavy_encoder --family LoRA=peft_lora_encoder \
      --pairs plain:RAW plain:FactorJEPA RAW:FactorJEPA LoRA:FactorJEPA --c1-only-pairs plain:LoRA \
      --l1-metric future=probe_future_mse/{arm}/per_clip_mse.npy:probe_future_mse/{arm}/clip_keys.npy:lower \
      --l1-metric forward=predictor_temporal/{arm}/per_clip_causal.npy:predictor_temporal/{arm}/clip_keys_causal.npy:lower \
      --mcos-metric probe_motion_cos/{arm}/per_clip_motion_cos.npy:probe_motion_cos/{arm}/clip_keys_test.npy:higher \
      --pooled probe_motion_cos/{arm}/pooled_features_test.npy:probe_motion_cos/{arm}/clip_keys_test.npy \
      --action-labels outputs/western_ref/probe_action/action_labels.json \
      --model-config configs/model/vjepa2_1_vitg.yaml \
      --motion-features data/western_ref/m04d_motion_features/motion_features.npy \
      --motion-paths data/western_ref/m04d_motion_features/motion_features.paths.npy \
      --motion-meta data/western_ref/m04d_motion_features/motion_features.meta.json --motion-feature fg_mean_mag \
      --survive-min-held 3 --fail-below-held 2 --recompute-tol 1e-4 --workers 12 --boot-batch 200 \
      --prereg overleaf/v4_AAAI_workshop/common/results/m2v2_preregistration.json \
      --scale-label "1B 10k arms on the Western reference set" \
      --out overleaf/v4_AAAI_workshop/common/results/m2v2_western.json
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import shrinkage_tests as st  # noqa: E402
from utils.bootstrap import N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED, _BCA_MAX_N  # noqa: E402
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.paired_ladder import load_metric  # noqa: E402
from utils.variance_split import shared_keys, _r  # noqa: E402


def per_clip_dispersion(feats):
    """THE M2 dispersion (C1 here, the G9 part 1 D, the G15 penalty's D): one value per clip, the squared
    distance of the clip's L2-normalised pooled encoder feature to the centroid of the normalised features of
    all rows passed in. Its mean over the rows is the arm's (or the batch's) dispersion D.

    feats: (N, D) pooled encoder features, unnormalised. Written with array methods only, so the same code
    runs on numpy (float64, this script) and on torch tensors with autograd (utils.dispersion_penalty, the
    G15 training penalty): one definition, not a second one."""
    u = feats / (feats * feats).sum(axis=1, keepdims=True) ** 0.5
    return ((u - u.mean(axis=0)) ** 2).sum(axis=1)


def claim_verdict(per_pair: dict, survive_min: int, fail_below: int) -> str:
    """per_pair: {pair: family verdict} for one prediction over the core pairs. A pair contradicts when any of its
    seed pairs does (family verdict contradicted, mixed, or partial with a contradicted count above 0); a pair holds
    only when every seed pair holds."""
    vs = list(per_pair.values())
    held = sum(v == "held" for v in vs)
    contra = [v for v in vs if v in ("contradicted", "mixed") or (v.startswith("partial") and "contradicted 0/" not in v)]
    if contra:
        return "fails (a core pair contradicts)"
    if held < fail_below:
        return f"fails (held in {held}/{len(vs)} core pairs)"
    if held >= survive_min:
        return f"survives (held in {held}/{len(vs)} core pairs)"
    return f"weak (held in {held}/{len(vs)} core pairs)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm-prefix", required=True)
    ap.add_argument("--family", action="append", required=True, help="NAME=arm_seed1,arm_seed2,... (seed order)")
    ap.add_argument("--pairs", nargs="+", required=True, help="core pairs A:B (C1, C2 and S1 predicted)")
    ap.add_argument("--c1-only-pairs", nargs="+", required=True, help="pairs with C1 predicted, C2 reported only")
    ap.add_argument("--l1-metric", action="append", required=True, help="NAME=PERCLIP:KEYS:lower")
    ap.add_argument("--mcos-metric", required=True, help="PERCLIP:KEYS:higher (saved full-vector Motion cosine)")
    ap.add_argument("--pooled", required=True, help="POOLED_NPY:KEYS_NPY templates with {arm}")
    ap.add_argument("--action-labels", required=True, type=Path)
    ap.add_argument("--model-config", required=True, type=Path)
    ap.add_argument("--motion-features", required=True, type=Path)
    ap.add_argument("--motion-paths", required=True, type=Path)
    ap.add_argument("--motion-meta", required=True, type=Path)
    ap.add_argument("--motion-feature", required=True)
    ap.add_argument("--survive-min-held", required=True, type=int)
    ap.add_argument("--fail-below-held", required=True, type=int)
    ap.add_argument("--recompute-tol", required=True, type=float)
    ap.add_argument("--workers", required=True, type=int)
    ap.add_argument("--boot-batch", required=True, type=int)
    ap.add_argument("--prereg", required=True, type=Path)
    ap.add_argument("--scale-label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    t0 = time.time()

    fams = {}
    for f in a.family:
        name, arms = f.split("=", 1)
        fams[name] = arms.split(",")
    all_pairs = list(a.pairs) + list(a.c1_only_pairs)
    pairings = {p: st.pair_arms(fams, p) for p in all_pairs}
    all_arms = sorted({x for arms in fams.values() for x in arms})
    embed_dim = int(yaml.safe_load(a.model_config.read_text())["model"]["embed_dim"])
    labels = json.loads(a.action_labels.read_text())

    tables = {}
    l1_names = []
    for spec_arg in a.l1_metric:
        name, spec = spec_arg.split("=", 1)
        if spec.split(":")[2] != "lower":
            raise ValueError(f"{name}: an L1 metric must be lower-is-better")
        l1_names.append(name)
        tables[name] = {arm: load_metric(a.root, spec, a.arm_prefix + arm) for arm in all_arms}
    saved_mcos = {arm: load_metric(a.root, a.mcos_metric, a.arm_prefix + arm) for arm in all_arms}

    pooled_t, pkeys_t = a.pooled.split(":")
    enc_by_key, mcos_enc_by_key, check = {}, {}, {}
    for arm in all_arms:
        feats = np.load(a.root / pooled_t.format(arm=a.arm_prefix + arm))
        pk = [str(k) for k in np.load(a.root / pkeys_t.format(arm=a.arm_prefix + arm), allow_pickle=True)]
        if len(pk) != len(feats) or feats.shape[1] < embed_dim:
            raise RuntimeError(f"{arm}: pooled {feats.shape} vs {len(pk)} keys, embed_dim {embed_dim}")
        y = np.array([labels[k]["class_id"] for k in pk])
        full = st.motion_score(feats, y)
        diff = max(abs(full[i] - saved_mcos[arm][k]) for i, k in enumerate(pk))
        if diff > a.recompute_tol:
            raise RuntimeError(f"{arm}: recomputed full-vector Motion cosine differs from the saved one by {diff:.3g}")
        enc = feats[:, :embed_dim].astype(np.float64)
        menc = st.motion_score(enc, y)
        enc_by_key[arm] = dict(zip(pk, enc))          # unnormalised: per_clip_dispersion normalises
        mcos_enc_by_key[arm] = dict(zip(pk, menc))
        check[arm] = {"pooled_shape": list(feats.shape), "encoder_dims": embed_dim,
                      "full_vector_recompute_max_abs_diff": float(f"{diff:.3g}")}
        print(f"  {arm}: pooled {feats.shape}, full-vector recompute max |diff| {diff:.2e}")

    keys = shared_keys([tables[m][arm] for m in tables for arm in all_arms] + [enc_by_key[arm] for arm in all_arms])
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, vid_index = np.unique(vids, return_inverse=True)
    names = json.loads(a.motion_meta.read_text())["feature_names"]
    if a.motion_feature not in names:
        raise ValueError(f"{a.motion_feature} not in {a.motion_meta}")
    mf = np.load(a.motion_features)
    mrow = {str(k): i for i, k in enumerate(np.load(a.motion_paths, allow_pickle=True))}
    missing = [k for k in keys if k not in mrow]
    if missing:
        raise RuntimeError(f"{len(missing)} clips have no motion features, e.g. {missing[0]}")
    arr = {"motion_mag": np.array([mf[mrow[k], names.index(a.motion_feature)] for k in keys], dtype=np.float64)}
    for arm in all_arms:
        for m in l1_names:
            arr[f"{m}|{arm}"] = np.array([tables[m][arm][k] for k in keys], dtype=np.float64)
        arr[f"disp|{arm}"] = per_clip_dispersion(np.stack([enc_by_key[arm][k] for k in keys]))
        arr[f"mcos_enc|{arm}"] = np.array([mcos_enc_by_key[arm][k] for k in keys], dtype=np.float64)
    st._G.update({"arr": arr, "keys": keys, "boot_batch": a.boot_batch,
                  "clips_by_video": [np.flatnonzero(vid_index == v) for v in range(len(uniq))]})

    units = []
    for p in all_pairs:
        core = p in a.pairs
        for s, (xa, xb) in enumerate(pairings[p]):
            base = {"pair": p, "seed": s + 1, "arm_a": xa, "arm_b": xb}
            units.append({**base, "test": "C1", "metric": "encoder features", "stat": "mean delta B-A dispersion",
                          "kind": "mean", "x": ("diff", f"disp|{xb}", f"disp|{xa}"), "sign": -1})
            units.append({**base, "test": "C2", "metric": "Motion cosine, encoder only", "stat": "mean delta B-A",
                          "kind": "mean", "x": ("diff", f"mcos_enc|{xb}", f"mcos_enc|{xa}"), "sign": -1 if core else 0})
            if core:
                for m in l1_names:
                    units.append({**base, "test": "S1", "metric": m, "stat": "rho(gain, motion magnitude)",
                                  "kind": "spearman", "x": ("diff", f"{m}|{xa}", f"{m}|{xb}"),
                                  "y": ("arr", "motion_mag"), "sign": 1})
    print(f"{a.scale_label}: {len(keys)} clips, {len(uniq)} videos, {len(units)} statistics")
    with mp.get_context("fork").Pool(a.workers) as pool:
        results = pool.map(st.run_unit, units, chunksize=1)

    out = {"scale": a.scale_label, "root": str(a.root), "arm_prefix": a.arm_prefix, "ci_level": CI_LEVEL,
           "n_resamples": N_BOOTSTRAP, "bootstrap_seed": _DEFAULT_SEED, "bca_max_n": _BCA_MAX_N,
           "preregistered": json.loads(a.prereg.read_text()),
           "inputs": {"families": fams, "core_pairs": a.pairs, "c1_only_pairs": a.c1_only_pairs,
                      "l1_metrics": a.l1_metric, "pooled": a.pooled, "action_labels": str(a.action_labels),
                      "model_config": st._rel(a.model_config), "embed_dim": embed_dim,
                      "motion_features": str(a.motion_features), "motion_feature": a.motion_feature,
                      "survive_min_held": a.survive_min_held, "fail_below_held": a.fail_below_held},
           "n_clips": len(keys), "n_videos": int(len(uniq)), "pooled_check": check,
           "arm_means": {arm: {**{m: _r(arr[f"{m}|{arm}"].mean()) for m in l1_names},
                               "dispersion": _r(arr[f"disp|{arm}"].mean()),
                               "motion_cos_encoder_only": _r(arr[f"mcos_enc|{arm}"].mean())} for arm in all_arms},
           "statistics": results, "summary": [], "claim": {}}
    groups = {}
    for r in results:
        groups.setdefault((r["pair"], r["test"], r["metric"], r["stat"]), []).append(r)
    fam_v = {}
    for (p, test, metric, stat), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        v = st.family_verdict([r["verdict"] for r in rs])
        fam_v[(p, test, metric)] = v
        out["summary"].append({"pair": p, "test": test, "metric": metric, "stat": stat,
                               "predicted": {-1: "< 0", 1: "> 0", 0: "none (reported only)"}[rs[0]["sign"]],
                               "per_seed_value": [r["value"] for r in rs],
                               "per_seed_clip_bca": [r["clip_bca"] for r in rs],
                               "per_seed_video_clustered": [r["video_clustered"] for r in rs], "verdict": v})
        print(f"{p:22s} {test} {metric:28s} {str([r['value'] for r in rs]):30s} "
              f"video {[r['video_clustered'] for r in rs]} {v}")
    for test in ("C1", "C2"):
        per_pair = {p: fam_v[(p, test, m)] for (p, t, m) in fam_v if t == test and p in a.pairs}
        out["claim"][test] = {"core_pairs": per_pair,
                              "verdict": claim_verdict(per_pair, a.survive_min_held, a.fail_below_held)}
    c = [out["claim"][t]["verdict"] for t in ("C1", "C2")]
    out["claim"]["data_set_verdict"] = ("fails" if any(x.startswith("fails") for x in c)
                                        else "survives" if all(x.startswith("survives") for x in c) else "weak")
    out["claim"]["S2_arm_ordering"] = f"not testable here: {len(all_arms)} arms"
    print(f"claim: C1 {c[0]} | C2 {c[1]} | data set: {out['claim']['data_set_verdict']}")
    out["seconds"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
