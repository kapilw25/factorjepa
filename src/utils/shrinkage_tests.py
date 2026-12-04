"""M2 L1 median-shrinkage tests: does the pull of an L1 objective toward typical content account for the
prediction vs motion trade-off in the saved per-clip eval arrays? CPU-only; reads the arrays the eval modules save.

Built Thu Dec 3 2026 for FactorJEPA plan row N5 (overleaf/TODOs.md, ICML math gate M2). The predictions and the
verdict rule are written BEFORE the numbers in a preregistration json (--prereg) and copied into the output.

Per pair A:B (delta = B minus A; B is the arm the account calls more shrunk), per seed pairing (seeds paired by
position as in variance_split.py; a one-arm family is paired with every arm of the other family):
  P0  mean delta of each L1 metric and of Motion cosine (known before the preregistration)
  P1  Spearman rho(gain, motion magnitude) and mean gain on --low-bin clips minus mean gain on --high-bin clips,
      gain = L1_A - L1_B per clip (positive = B predicts better); mean gain per motion bin as context
  P2  Spearman rho(gain, Motion cosine_B - Motion cosine_A)
  P3  mean delta of each clip's squared distance to the arm centroid of the L2-normalised encoder features
  P4  mean delta of Motion cosine recomputed on the encoder dims only (head-only delta reported as context)
  P5  across --ordering-arms: Spearman rho(arm mean L1, arm dispersion) and rho(arm mean L1, arm Motion cosine)
95% intervals (n_resamples, ci_level, seed and the BCa size switch all come from configs/pipeline.yaml through
utils.bootstrap):
  * means of per-clip values: utils.bootstrap.paired_bca (clips) and utils.paired_ladder.video_clustered_ci
    (whole source videos resampled, percentile);
  * correlations and bin contrasts: scipy.stats.bootstrap over clips (BCa, percentile above eval.bca_max_n clips,
    the same switch as paired_bca) and the statistic recomputed on whole source videos drawn with replacement
    (percentile, the same draw scheme as video_clustered_ci);
  * P5 (one value per arm): percentile, all arm values recomputed on clips or on videos drawn with replacement.
Motion cosine is recomputed from the pooled features with the m12b_motion_cos formula (pos mean cosine to the
other clips of the same motion class minus mean cosine to clips of other classes, over the arm's whole test set)
and checked against the saved per_clip_motion_cos.npy; beyond --recompute-tol the script stops. The pooled vector
is [encoder dims | motion-aux head outputs, zero padded]; the encoder width is model.embed_dim of --model-config.

Usage (run from the folder that holds the downloaded outputs/ and data/ trees, so roots stay repo-relative):
  python -u src/utils/shrinkage_tests.py --root outputs/heldout_video --arm-prefix vjepa_2_1_vitg_ \
      --family plain=pretrain_encoder \
      --family RAW=surgery_raw_encoder,surgery_raw_seed2_encoder,surgery_raw_seed3_encoder \
      --family FactorJEPA=surgical_3stage_DI_diheavy_encoder,surgical_3stage_DI_diheavy_seed2_encoder,surgical_3stage_DI_diheavy_seed3_encoder \
      --family LoRA=peft_lora_encoder,peft_lora_seed2_encoder,peft_lora_seed3_encoder \
      --pairs plain:RAW plain:FactorJEPA RAW:FactorJEPA LoRA:FactorJEPA \
      --ordering-arms pretrain_encoder surgery_raw_encoder surgical_3stage_DI_diheavy_encoder peft_lora_encoder ... \
      --l1-metric future=probe_future_mse/{arm}/per_clip_mse.npy:probe_future_mse/{arm}/clip_keys.npy:lower \
      --l1-metric forward=predictor_temporal/{arm}/per_clip_causal.npy:predictor_temporal/{arm}/clip_keys_causal.npy:lower \
      --mcos-metric probe_motion_cos/{arm}/per_clip_motion_cos.npy:probe_motion_cos/{arm}/clip_keys_test.npy:higher \
      --pooled probe_motion_cos/{arm}/pooled_features_test.npy:probe_motion_cos/{arm}/clip_keys_test.npy \
      --action-labels outputs/heldout_video/probe_action/action_labels.json \
      --model-config configs/model/vjepa2_1_vitg.yaml \
      --motion-features data/full_local/m04d_motion_features/motion_features.npy \
      --motion-paths data/full_local/m04d_motion_features/motion_features.paths.npy \
      --motion-meta data/full_local/m04d_motion_features/motion_features.meta.json --motion-feature fg_mean_mag \
      --low-bin still --high-bin fast --recompute-tol 1e-4 --workers 12 --boot-batch 200 \
      --prereg overleaf/v4_AAAI_workshop/common/results/m2_shrinkage_preregistration.json \
      --scale-label "1B 10k unseen-video clips" \
      --out overleaf/v4_AAAI_workshop/common/results/m2_shrinkage_1B10k_heldout.json
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import bootstrap as scipy_bootstrap
from scipy.stats import norm, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED, _BCA_MAX_N  # noqa: E402
from utils.action_labels import _extract_video_id, MOTION_SEPARATOR, MOTION_MAGNITUDE_BINS  # noqa: E402
from utils.paired_ladder import load_metric, video_clustered_ci  # noqa: E402
from utils.variance_split import shared_keys, _r  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
_G = {}   # arrays shared with forked workers (read-only)
_MIN_ARMS_FOR_RANK = 3   # a rank correlation over 2 arms is always +1 or -1, so P5 needs at least 3 arms
# Fieller, Hartley & Pearson (1957, Biometrika 44:470): var(arctanh(Spearman rho)) ~ 1.06 / (n - 3)
_FHP_SPEARMAN_VAR = 1.06
_FISHER_DF_OFFSET = 3


def _rel(p: Path) -> str:
    """Repo-relative string when the path sits inside the repo, else the path as given."""
    rp = Path(p).resolve()
    return str(rp.relative_to(_REPO)) if rp.is_relative_to(_REPO) else str(p)


# ── statistics ────────────────────────────────────────────────────────

def motion_score(emb: np.ndarray, y: np.ndarray) -> np.ndarray:
    """m12b_motion_cos._per_clip_motion_score without the N x N matrix: per clip, mean cosine to the other clips of
    its class minus mean cosine to the clips of other classes (counts floored at 1 as in m12b)."""
    e = emb.astype(np.float64)
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise RuntimeError(f"{int(np.sum(norms == 0))} zero-norm feature vectors")
    e = e / norms
    classes, yi = np.unique(y, return_inverse=True)
    sums = np.stack([e[yi == c].sum(axis=0) for c in range(len(classes))])
    counts = np.bincount(yi, minlength=len(classes))[yi]
    same = np.einsum("ij,ij->i", e, sums[yi])
    self_dot = np.einsum("ij,ij->i", e, e)
    pos = (same - self_dot) / np.maximum(counts - 1, 1)
    neg = (e @ e.sum(axis=0) - same) / np.maximum(len(e) - counts, 1)
    return pos - neg


def spearman(x, y, axis=-1):
    """Spearman rho (average ranks) along an axis; vectorised for scipy.stats.bootstrap."""
    rx = rankdata(x, axis=axis)
    ry = rankdata(y, axis=axis)
    rx = rx - rx.mean(axis=axis, keepdims=True)
    ry = ry - ry.mean(axis=axis, keepdims=True)
    return (rx * ry).sum(axis=axis) / np.sqrt((rx * rx).sum(axis=axis) * (ry * ry).sum(axis=axis))


def bin_contrast(g, lo, hi, axis=-1):
    """Mean of g on the low-motion clips minus mean of g on the high-motion clips (lo, hi are 0/1 masks)."""
    return (g * lo).sum(axis=axis) / lo.sum(axis=axis) - (g * hi).sum(axis=axis) / hi.sum(axis=axis)


def clip_boot(stat, arrays: list, batch: int) -> list:
    """Clip-level interval of stat(*arrays); BCa up to eval.bca_max_n clips, percentile above (as paired_bca)."""
    method = "BCa" if len(arrays[0]) <= _BCA_MAX_N else "percentile"
    res = scipy_bootstrap(tuple(arrays), statistic=stat, paired=True, vectorized=True, n_resamples=N_BOOTSTRAP,
                          confidence_level=CI_LEVEL, method=method, batch=batch,
                          random_state=np.random.default_rng(_DEFAULT_SEED))
    return [_r(res.confidence_interval.low), _r(res.confidence_interval.high)]


def video_boot(stat, arrays: list) -> list:
    """Percentile interval of stat(*arrays) recomputed on whole source videos drawn with replacement."""
    by_video = _G["clips_by_video"]
    rng = np.random.default_rng(_DEFAULT_SEED)
    draws = rng.integers(0, len(by_video), size=(N_BOOTSTRAP, len(by_video)))
    vals = np.empty(N_BOOTSTRAP)
    for i, d in enumerate(draws):
        idx = np.concatenate([by_video[v] for v in d])
        vals[i] = stat(*[a[idx] for a in arrays])
    lo, hi = np.nanquantile(vals, [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2])
    return [_r(lo), _r(hi)]


def verdict(clip_ci: list, vid_ci: list, sign: int) -> str:
    """Preregistered rule: held = both intervals on the predicted side of 0; contradicted = the video-clustered
    interval wholly on the other side; otherwise not separable. sign 0 = no prediction (context only)."""
    if sign == 0:
        return "context"
    on = (lambda ci: ci[0] > 0) if sign > 0 else (lambda ci: ci[1] < 0)
    off = (lambda ci: ci[1] < 0) if sign > 0 else (lambda ci: ci[0] > 0)
    if on(clip_ci) and on(vid_ci):
        return "held"
    if off(vid_ci):
        return "contradicted"
    return "not separable"


def family_verdict(vs: list) -> str:
    n_h, n_c = vs.count("held"), vs.count("contradicted")
    if vs and all(v == "context" for v in vs):
        return "context"
    if n_h == len(vs):
        return "held"
    if n_c == len(vs):
        return "contradicted"
    if n_h and n_c:
        return "mixed"
    if n_h == 0 and n_c == 0:
        return "not separable"
    return f"partial (held {n_h}/{len(vs)}, contradicted {n_c}/{len(vs)})"


# ── one statistic per worker call ─────────────────────────────────────

def _operand(op):
    """('arr', name) -> array; ('diff', x, y) -> arr[x] - arr[y]; ('reldiff', x, y) -> (arr[x] - arr[y]) / arr[x]."""
    if op[0] == "arr":
        return _G["arr"][op[1]]
    if op[0] == "diff":
        return _G["arr"][op[1]] - _G["arr"][op[2]]
    if op[0] == "reldiff":
        return (_G["arr"][op[1]] - _G["arr"][op[2]]) / _G["arr"][op[1]]
    raise ValueError(f"unknown operand {op}")


def run_unit(u: dict) -> dict:
    t0 = time.time()
    batch = _G["boot_batch"]
    keys = _G["keys"]
    if u["kind"] == "mean":
        d = _operand(u["x"])
        clip = paired_bca(d)
        vid = video_clustered_ci(d, keys, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
        out = {"value": _r(d.mean()), "clip_bca": [_r(clip["ci_lo"]), _r(clip["ci_hi"])],
               "video_clustered": [vid["ci_lo"], vid["ci_hi"]]}
    elif u["kind"] == "spearman":
        x, y = _operand(u["x"]), _operand(u["y"])
        out = {"value": _r(spearman(x, y)), "clip_bca": clip_boot(spearman, [x, y], batch),
               "video_clustered": video_boot(spearman, [x, y])}
    elif u["kind"] == "contrast":
        g, lo, hi = _operand(u["x"]), _G["arr"]["low_mask"], _G["arr"]["high_mask"]
        out = {"value": _r(bin_contrast(g, lo, hi)), "clip_bca": clip_boot(bin_contrast, [g, lo, hi], batch),
               "video_clustered": video_boot(bin_contrast, [g, lo, hi])}
    else:
        raise ValueError(f"unknown unit kind {u['kind']}")
    out["verdict"] = verdict(out["clip_bca"], out["video_clustered"], u["sign"])
    out["seconds"] = round(time.time() - t0, 1)
    return {**{k: u[k] for k in ("pair", "seed", "test", "metric", "stat", "sign", "arm_a", "arm_b")}, **out}


# ── arm-level ordering (P5) ───────────────────────────────────────────

def arm_level_resamples(group_index: np.ndarray, n_groups: int, arms: list, l1: dict, mcos: dict,
                        unit: dict) -> dict:
    """Arm means of L1 and Motion cosine and arm dispersion (1 - |mean unit vector|^2) for N_BOOTSTRAP draws of
    whole groups (clips or videos) with replacement. Returns {name: (N_BOOTSTRAP, n_arms)}."""
    rng = np.random.default_rng(_DEFAULT_SEED)
    draws = rng.integers(0, n_groups, size=(N_BOOTSTRAP, n_groups))
    w = np.stack([np.bincount(d, minlength=n_groups) for d in draws]).astype(np.float64)   # (B, G)
    n = w @ np.bincount(group_index, minlength=n_groups).astype(np.float64)
    out = {f"l1|{m}": np.empty((N_BOOTSTRAP, len(arms))) for m in l1}
    out["mcos"] = np.empty((N_BOOTSTRAP, len(arms)))
    out["disp"] = np.empty((N_BOOTSTRAP, len(arms)))
    for j, arm in enumerate(arms):
        for m in l1:
            out[f"l1|{m}"][:, j] = (w @ np.bincount(group_index, weights=l1[m][arm], minlength=n_groups)) / n
        out["mcos"][:, j] = (w @ np.bincount(group_index, weights=mcos[arm], minlength=n_groups)) / n
        gs = np.zeros((n_groups, unit[arm].shape[1]))
        np.add.at(gs, group_index, unit[arm])
        mean_u = (w @ gs) / n[:, None]
        out["disp"][:, j] = 1.0 - np.sum(mean_u ** 2, axis=1)
    return out


def ordering_test(arms: list, l1: dict, mcos: dict, unit: dict, vid_index: np.ndarray, n_videos: int) -> dict:
    n_clips = len(vid_index)
    point = {f"l1|{m}": np.array([l1[m][a].mean() for a in arms]) for m in l1}
    point["mcos"] = np.array([mcos[a].mean() for a in arms])
    point["disp"] = np.array([1.0 - np.sum(unit[a].mean(axis=0) ** 2) for a in arms])
    boots = {"clip": arm_level_resamples(np.arange(n_clips), n_clips, arms, l1, mcos, unit),
             "video": arm_level_resamples(vid_index, n_videos, arms, l1, mcos, unit)}
    q = [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]
    zq = float(norm.ppf(q[1]))
    res = {"arms": arms, "arm_values": {k: [_r(x) for x in v] for k, v in point.items()}, "tests": {},
           "note": "clip and video intervals resample test clips with the arms held fixed, so they leave out "
                   "seed-to-seed variation; arm_level treats the arms as the sample (Fieller-Hartley-Pearson "
                   "z interval for Spearman, variance 1.06/(n_arms-3)); seeds of one recipe are not independent"}
    for m in l1:
        for other in ("disp", "mcos"):
            rho = float(spearman(point[f"l1|{m}"], point[other]))
            ci = {lvl: [_r(x) for x in np.nanquantile(spearman(b[f"l1|{m}"], b[other], axis=1), q)]
                  for lvl, b in boots.items()}
            if len(arms) > _FISHER_DF_OFFSET:
                se = np.sqrt(_FHP_SPEARMAN_VAR / (len(arms) - _FISHER_DF_OFFSET))
                arm_ci = [_r(np.tanh(np.arctanh(rho) - zq * se)), _r(np.tanh(np.arctanh(rho) + zq * se))]
                arm_v = verdict(arm_ci, arm_ci, 1)
            else:
                arm_ci, arm_v = None, f"not estimable with {len(arms)} arms"
            res["tests"][f"rho({m}, {other})"] = {
                "value": _r(rho), "clip_percentile": ci["clip"], "video_clustered": ci["video"],
                "verdict": verdict(ci["clip"], ci["video"], 1), "arm_level": arm_ci, "arm_level_verdict": arm_v}
    return res


# ── main ──────────────────────────────────────────────────────────────

def pair_arms(fams: dict, pair: str) -> list:
    a, b = pair.split(":")
    if a not in fams or b not in fams:
        raise ValueError(f"pair {pair} names a family that is not given with --family")
    xa, xb = fams[a], fams[b]
    if len(xa) == 1:
        return [(xa[0], y) for y in xb]
    if len(xb) == 1:
        return [(x, xb[0]) for x in xa]
    if len(xa) != len(xb):
        raise ValueError(f"pair {pair}: {len(xa)} vs {len(xb)} seeds; seeds are paired by position")
    return list(zip(xa, xb))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm-prefix", required=True)
    ap.add_argument("--family", action="append", required=True, help="NAME=arm_seed1,arm_seed2,... (seed order)")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B family names, delta = B - A")
    ap.add_argument("--ordering-arms", nargs="+", required=True, help="arms for the arm-level ordering test P5")
    ap.add_argument("--l1-metric", action="append", required=True, help="NAME=PERCLIP:KEYS:lower")
    ap.add_argument("--mcos-metric", required=True, help="PERCLIP:KEYS:higher (saved per-clip Motion cosine)")
    ap.add_argument("--pooled", required=True, help="POOLED_NPY:KEYS_NPY templates with {arm}")
    ap.add_argument("--action-labels", required=True, type=Path)
    ap.add_argument("--model-config", required=True, type=Path, help="yaml with model.embed_dim (encoder width)")
    ap.add_argument("--motion-features", required=True, type=Path)
    ap.add_argument("--motion-paths", required=True, type=Path)
    ap.add_argument("--motion-meta", required=True, type=Path)
    ap.add_argument("--motion-feature", required=True, help="feature name in the meta json, e.g. fg_mean_mag")
    ap.add_argument("--low-bin", required=True, choices=MOTION_MAGNITUDE_BINS)
    ap.add_argument("--high-bin", required=True, choices=MOTION_MAGNITUDE_BINS)
    ap.add_argument("--recompute-tol", required=True, type=float, help="max |recomputed - saved| Motion cosine")
    ap.add_argument("--workers", required=True, type=int)
    ap.add_argument("--boot-batch", required=True, type=int, help="resamples per vectorised bootstrap call")
    ap.add_argument("--prereg", required=True, type=Path)
    ap.add_argument("--scale-label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    t_start = time.time()

    prereg = json.loads(a.prereg.read_text())
    fams = {}
    for f in a.family:
        name, arms = f.split("=", 1)
        fams[name] = arms.split(",")
    pairings = {p: pair_arms(fams, p) for p in a.pairs}
    all_arms = sorted({x for arms in fams.values() for x in arms} | set(a.ordering_arms))
    embed_dim = int(yaml.safe_load(a.model_config.read_text())["model"]["embed_dim"])

    # per-clip metric tables, keyed by clip
    l1_names = []
    tables = {}
    for spec_arg in a.l1_metric:
        name, spec = spec_arg.split("=", 1)
        if spec.split(":")[2] != "lower":
            raise ValueError(f"{name}: an L1 metric must be lower-is-better")
        l1_names.append(name)
        tables[name] = {arm: load_metric(a.root, spec, a.arm_prefix + arm) for arm in all_arms}
    if a.mcos_metric.split(":")[2] != "higher":
        raise ValueError("--mcos-metric must be higher-is-better")
    tables["mcos"] = {arm: load_metric(a.root, a.mcos_metric, a.arm_prefix + arm) for arm in all_arms}

    # labels, recomputed Motion cosine (full / encoder-only / head-only) on each arm's whole pooled test set
    labels = json.loads(a.action_labels.read_text())
    pooled_t, pkeys_t = a.pooled.split(":")
    recompute = {}
    enc_unit = {}
    for arm in all_arms:
        feats = np.load(a.root / pooled_t.format(arm=a.arm_prefix + arm))
        pk = [str(k) for k in np.load(a.root / pkeys_t.format(arm=a.arm_prefix + arm), allow_pickle=True)]
        if len(pk) != len(feats):
            raise RuntimeError(f"{arm}: {len(feats)} pooled rows vs {len(pk)} keys")
        if feats.shape[1] < embed_dim:
            raise RuntimeError(f"{arm}: pooled width {feats.shape[1]} < embed_dim {embed_dim}")
        y = np.array([labels[k]["class_id"] for k in pk])
        full = motion_score(feats, y)
        saved = tables["mcos"][arm]
        diff = max(abs(full[i] - saved[k]) for i, k in enumerate(pk))
        if diff > a.recompute_tol:
            raise RuntimeError(f"{arm}: recomputed Motion cosine differs from the saved one by {diff:.3g}")
        enc = feats[:, :embed_dim].astype(np.float64)
        head_w = feats.shape[1] - embed_dim
        recompute[arm] = {"keys": pk, "max_abs_diff_vs_saved": float(f"{diff:.3g}"), "head_width": head_w,
                          "enc": motion_score(enc, y),
                          "head": motion_score(feats[:, embed_dim:], y) if head_w > 0 else None}
        enc_unit[arm] = dict(zip(pk, enc / np.linalg.norm(enc, axis=1, keepdims=True)))
        print(f"  {arm}: pooled {feats.shape}, recompute max |diff| {diff:.2e}, head width {head_w}")

    keys = shared_keys([tables[m][arm] for m in tables for arm in all_arms] + [enc_unit[arm] for arm in all_arms])
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, vid_index = np.unique(vids, return_inverse=True)
    mm_names = json.loads(a.motion_meta.read_text())["feature_names"]
    if a.motion_feature not in mm_names:
        raise ValueError(f"{a.motion_feature} not in {a.motion_meta}")
    mf = np.load(a.motion_features)
    mp_keys = {str(k): i for i, k in enumerate(np.load(a.motion_paths, allow_pickle=True))}
    missing = [k for k in keys if k not in mp_keys]
    if missing:
        raise RuntimeError(f"{len(missing)} clips have no motion features, e.g. {missing[0]}")
    motion_mag = np.array([mf[mp_keys[k], mm_names.index(a.motion_feature)] for k in keys], dtype=np.float64)
    speed = np.array([labels[k]["class"].split(MOTION_SEPARATOR)[0] for k in keys])

    arr = {"motion_mag": motion_mag, "low_mask": (speed == a.low_bin).astype(np.float64),
           "high_mask": (speed == a.high_bin).astype(np.float64)}
    unit = {}
    for arm in all_arms:
        for m in tables:
            arr[f"{m}|{arm}"] = np.array([tables[m][arm][k] for k in keys], dtype=np.float64)
        pos = {k: i for i, k in enumerate(recompute[arm]["keys"])}
        idx = np.array([pos[k] for k in keys])
        arr[f"mcos_enc|{arm}"] = recompute[arm]["enc"][idx]
        if recompute[arm]["head"] is not None:
            arr[f"mcos_head|{arm}"] = recompute[arm]["head"][idx]
        unit[arm] = np.stack([enc_unit[arm][k] for k in keys])
        del enc_unit[arm]
        arr[f"disp|{arm}"] = np.sum((unit[arm] - unit[arm].mean(axis=0)) ** 2, axis=1)
    # two arms with the same pooled features (e.g. stage checkpoints probed with one final encoder) would make the
    # dispersion and Motion cosine comparisons meaningless: stop and name them
    seen = {}
    for arm in all_arms:
        h = hashlib.sha1(unit[arm].tobytes()).hexdigest()
        if h in seen:
            raise RuntimeError(f"{arm} and {seen[h]} have identical pooled encoder features; drop one of them")
        seen[h] = arm
    _G.update({"arr": arr, "keys": keys, "boot_batch": a.boot_batch,
               "clips_by_video": [np.flatnonzero(vid_index == v) for v in range(len(uniq))]})

    # one unit per statistic
    units = []
    for p, prs in pairings.items():
        for s, (xa, xb) in enumerate(prs):
            base = {"pair": p, "seed": s + 1, "arm_a": xa, "arm_b": xb}
            for m in l1_names + ["mcos"]:
                units.append({**base, "test": "P0", "metric": m, "stat": "mean delta B-A", "kind": "mean",
                              "x": ("diff", f"{m}|{xb}", f"{m}|{xa}"), "sign": -1})
            for m in l1_names:
                gain = ("diff", f"{m}|{xa}", f"{m}|{xb}")
                units.append({**base, "test": "P1", "metric": m, "stat": "rho(gain, motion magnitude)",
                              "kind": "spearman", "x": gain, "y": ("arr", "motion_mag"), "sign": -1})
                units.append({**base, "test": "P1", "metric": m,
                              "stat": f"mean gain {a.low_bin} minus {a.high_bin}", "kind": "contrast",
                              "x": gain, "sign": 1})
                # context (not preregistered): is the gain a fixed fraction of A's error, which itself rises with motion?
                units.append({**base, "test": "P1", "metric": m, "stat": "context rho(L1_A, motion magnitude)",
                              "kind": "spearman", "x": ("arr", f"{m}|{xa}"), "y": ("arr", "motion_mag"),
                              "sign": 0})
                units.append({**base, "test": "P1", "metric": m, "stat": "context rho(gain / L1_A, motion magnitude)",
                              "kind": "spearman", "x": ("reldiff", f"{m}|{xa}", f"{m}|{xb}"),
                              "y": ("arr", "motion_mag"), "sign": 0})
                units.append({**base, "test": "P2", "metric": m, "stat": "rho(gain, Motion cosine B-A)",
                              "kind": "spearman", "x": gain, "y": ("diff", f"mcos|{xb}", f"mcos|{xa}"),
                              "sign": -1})
            units.append({**base, "test": "P3", "metric": "encoder features", "stat": "mean delta B-A dispersion",
                          "kind": "mean", "x": ("diff", f"disp|{xb}", f"disp|{xa}"), "sign": -1})
            units.append({**base, "test": "P4", "metric": "Motion cosine, encoder dims",
                          "stat": "mean delta B-A", "kind": "mean",
                          "x": ("diff", f"mcos_enc|{xb}", f"mcos_enc|{xa}"), "sign": -1})
            if f"mcos_head|{xa}" in arr and f"mcos_head|{xb}" in arr:
                units.append({**base, "test": "P4", "metric": "Motion cosine, head dims",
                              "stat": "mean delta B-A", "kind": "mean",
                              "x": ("diff", f"mcos_head|{xb}", f"mcos_head|{xa}"), "sign": 0})
            for m in l1_names:
                for b in sorted(set(speed)):
                    mask = (speed == b).astype(np.float64)
                    name = f"bin|{b}"
                    arr[name] = mask
                    units.append({**base, "test": "P1", "metric": m, "stat": f"mean gain on {b} clips",
                                  "kind": "mean_bin", "bin": name, "x": ("diff", f"{m}|{xa}", f"{m}|{xb}"),
                                  "sign": 0})
    # per-bin mean gains are means over a clip subset: run them as plain means on that subset
    bin_units = [u for u in units if u["kind"] == "mean_bin"]
    units = [u for u in units if u["kind"] != "mean_bin"]
    print(f"{a.scale_label}: {len(keys)} clips, {len(uniq)} videos, {len(units) + len(bin_units)} statistics, "
          f"{a.workers} workers")
    with mp.get_context("fork").Pool(a.workers) as pool:
        results = pool.map(run_unit, units, chunksize=1)
    for u in bin_units:
        sel = arr[u["bin"]] > 0
        d = _operand(u["x"])[sel]
        k_sel = [k for k, s in zip(keys, sel) if s]
        clip = paired_bca(d)
        vid = video_clustered_ci(d, k_sel, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
        results.append({**{k: u[k] for k in ("pair", "seed", "test", "metric", "stat", "sign", "arm_a", "arm_b")},
                        "value": _r(d.mean()), "n_clips": int(sel.sum()),
                        "clip_bca": [_r(clip["ci_lo"]), _r(clip["ci_hi"])],
                        "video_clustered": [vid["ci_lo"], vid["ci_hi"]], "verdict": "context"})

    # assemble
    out = {"scale": a.scale_label, "root": str(a.root), "arm_prefix": a.arm_prefix,
           "ci_level": CI_LEVEL, "n_resamples": N_BOOTSTRAP, "bootstrap_seed": _DEFAULT_SEED,
           "bca_max_n": _BCA_MAX_N, "preregistered": prereg,
           "inputs": {"families": fams, "pairs": a.pairs, "ordering_arms": a.ordering_arms,
                      "l1_metrics": a.l1_metric, "mcos_metric": a.mcos_metric, "pooled": a.pooled,
                      "action_labels": str(a.action_labels), "model_config": _rel(a.model_config),
                      "embed_dim": embed_dim, "motion_features": str(a.motion_features),
                      "motion_feature": a.motion_feature, "low_bin": a.low_bin, "high_bin": a.high_bin},
           "n_clips": len(keys), "n_videos": int(len(uniq)),
           "n_per_motion_bin": {b: int(np.sum(speed == b)) for b in sorted(set(speed))},
           "motion_cos_recompute": {arm: {"max_abs_diff_vs_saved": r["max_abs_diff_vs_saved"],
                                          "head_width": r["head_width"]} for arm, r in recompute.items()},
           "arm_means": {arm: {m: _r(arr[f"{m}|{arm}"].mean()) for m in l1_names + ["mcos"]} for arm in all_arms},
           "pairs": {}, "summary": []}
    for arm in all_arms:
        out["arm_means"][arm]["mcos_encoder_dims"] = _r(arr[f"mcos_enc|{arm}"].mean())
        if f"mcos_head|{arm}" in arr:
            out["arm_means"][arm]["mcos_head_dims"] = _r(arr[f"mcos_head|{arm}"].mean())
        out["arm_means"][arm]["dispersion"] = _r(arr[f"disp|{arm}"].mean())
    for p in a.pairs:
        rows = [r for r in results if r["pair"] == p]
        a_fam, b_fam = p.split(":")
        out["pairs"][p] = {"delta": f"{b_fam} minus {a_fam}", "seed_pairs": pairings[p], "statistics": rows}
        groups = {}
        for r in rows:
            groups.setdefault((r["test"], r["metric"], r["stat"]), []).append(r)
        for (test, metric, stat), rs in sorted(groups.items()):
            rs = sorted(rs, key=lambda r: r["seed"])
            row = {"pair": p, "test": test, "metric": metric, "stat": stat,
                   "predicted": {-1: "< 0", 1: "> 0", 0: "none (context)"}[rs[0]["sign"]],
                   "per_seed_value": [r["value"] for r in rs],
                   "per_seed_video_clustered": [r["video_clustered"] for r in rs],
                   "per_seed_verdict": [r["verdict"] for r in rs],
                   "verdict": family_verdict([r["verdict"] for r in rs])}
            out["summary"].append(row)
            if "mean gain on " not in stat:
                print(f"{p:22s} {test} {metric:28s} {stat:34s} {str(row['per_seed_value']):40s} {row['verdict']}")

    trained = list(a.ordering_arms)
    if len(trained) >= _MIN_ARMS_FOR_RANK:
        out["P5_arm_ordering"] = ordering_test(trained, {m: {x: arr[f"{m}|{x}"] for x in trained} for m in l1_names},
                                               {x: arr[f"mcos|{x}"] for x in trained}, {x: unit[x] for x in trained},
                                               vid_index, len(uniq))
        for k, v in out["P5_arm_ordering"]["tests"].items():
            print(f"P5 {k:28s} {v['value']:+.3f} clip{v['clip_percentile']} video{v['video_clustered']} "
                  f"{v['verdict']} | arm-level {v['arm_level']} {v['arm_level_verdict']}")
    else:
        out["P5_arm_ordering"] = {"verdict": "not testable", "reason": f"only {len(trained)} ordering arms"}
    # P6 and P7 need per-token predictor outputs; list what the predictor eval saved for one arm as the evidence
    fut_dir = (a.root / a.l1_metric[0].split("=", 1)[1].split(":")[0].format(arm=a.arm_prefix + all_arms[0])).parent
    out["not_testable_with_saved_arrays"] = {
        "P6_prediction_spread": "needs per-clip spread of the predictor outputs and of the target tokens",
        "P7_median_signature": "needs per-clip squared error on the same masks as the saved L1",
        "saved_by_the_predictor_eval": sorted(p.name for p in fut_dir.iterdir() if p.is_file()),
        "evidence_dir": str(fut_dir)}
    out["seconds"] = round(time.time() - t_start, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out} in {out['seconds']} s")


if __name__ == "__main__":
    main()
