"""Road-user forecasting probe, shared CPU parts: m10 to-do shards, labels, probe fitting, summary. CPU-only.

Built Mon Nov 30 2026 for the Human-Centric AgMS draft (judge item: "from the first half of each test clip, predict
the second-half occupancy grid of tracked road users and whether any road user enters the central lower region of
the frame (the camera's path) within 1 to 2 s; frozen embeddings", with intervals). Targets come from the m10
road-user masks (Grounding DINO + SAM 3) of the video-disjoint test clips; the GPU side
(src/m12h_road_user_forecast.py --stage features) encodes only the first-half frames with each frozen encoder, and
its --stage probe cross-fits linear probes with the folds written here, so every arm sees identical clips, targets
and folds. Every tunable lives in configs/eval/road_user_forecast.yaml.

Targets per clip (16 uniform frames, frames 0..7 observed, 8..15 future), all on the encoder's centre crop:
  occ_future   (rows*cols,)  mean road-user fraction of each grid cell over the future frames (probe target)
  occ_last     (rows*cols,)  the same grid at the last observed frame (persistence reference; the residual probe adds
                             its prediction to this grid, and the label-only reference probe uses it as its input)
  path_occ     (T,)          road-user fraction of the path region (central lower region) per frame
  entry[h]     0/1, or NaN   1 when the path is clear (< occupied_frac) at the last observed frame and occupied at
                             any future frame within horizon h seconds; NaN (not eligible) when the path is already
                             occupied or no future frame falls within h (frame times from the clip duration)
  occ_h[h]     (rows*cols,)  the grid h seconds after the last observed frame (config occupancy.horizons_s), linear
                             interpolation between the two sampled frames around that time; NaN when the clip ends
                             sooner. Added Tue Dec 8 2026 for the G16 forecasting head (src/m12i_forecast_head.py)

Clip set: --action-labels takes the test split of an action_labels.json (the Table 14 set); --clip-keys takes any
{"clip_keys": [...]} split file instead (G16: the 10k train_pool.json and val_split.json). Same targets either way.
Both subcommands keep only the listed clips that have a video in --local-data (a json sidecar in its video shards)
and print how many were left out: the 10k train_pool.json is built from eval_10k.json's 10,000 keys, but 703 of them
(all tier1) were never in the 9,297-clip download, so they can be neither masked nor encoded (the trainers' tar
readers skip them the same way). Before Wed Dec 9 2026 m10-todo sent such clips to m10, whose tar readers emitted 0
clips, and the m10 quality gate failed (G16 SANITY, exit 4). FATAL when no listed clip has a video there.

Subcommands (all paths are CLI args):
  m10-todo  shard files of the clips that still lack an m10 mask (m10 --subset format)
  labels    targets + video-grouped outer/inner folds for the clips -> labels.npz (shared by every arm)
  summary   per-arm means with clip BCa and video-clustered intervals, AUROC with cluster-bootstrap intervals,
            label-only reference rows, and between-arm differences (B minus A)

USAGE:
  python -u src/utils/road_user_forecast.py m10-todo --config configs/eval/road_user_forecast.yaml \\
      --action-labels outputs/heldout_video/probe_action/action_labels.json --local-data data/heldout_video_local \\
      --masks-dir data/heldout_video_local/m10_sam_segment/masks --todo-dir outputs/heldout_video/road_user_forecast/m10_todo_<ts>
  python -u src/utils/road_user_forecast.py labels --config configs/eval/road_user_forecast.yaml \\
      --model-config configs/model/vjepa2_1_vitg.yaml --action-labels outputs/heldout_video/probe_action/action_labels.json \\
      --masks-dir data/heldout_video_local/m10_sam_segment/masks --local-data data/heldout_video_local \\
      --out outputs/heldout_video/road_user_forecast/labels.npz
  python -u src/utils/road_user_forecast.py labels --config configs/eval/road_user_forecast.yaml \\
      --model-config configs/model/vjepa2_1_vitg.yaml --clip-keys data/eval_10k_local/train_pool.json \\
      --masks-dir data/eval_10k_local/m10_sam_segment/masks --local-data data/eval_10k_local \\
      --out outputs/heldout_video/forecast_head/labels_train.npz
  python -u src/utils/road_user_forecast.py summary --config configs/eval/road_user_forecast.yaml \\
      --labels outputs/heldout_video/road_user_forecast/labels.npz --root outputs/heldout_video/road_user_forecast \\
      --arms vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder vjepa_2_1_vitg_surgery_raw_encoder ... \\
      --pairs-of-arms vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder:vjepa_2_1_vitg_surgery_raw_encoder ... \\
      --out outputs/heldout_video/road_user_forecast/summary.json
  Add --sanity to m10-todo / labels for the smoke subset (config sanity block); m10-todo --sanity-labels instead
  lists the sanity.n_clips clips labels --sanity will read (a clip set with no masks yet, e.g. G16's test clips).
"""
import argparse
import json
import os
import sys
import tarfile
import warnings
from pathlib import Path

import numpy as np
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.background_swap import mask_path, token_agent_weight  # noqa: E402  (m10 mask naming + crop geometry)
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.cgroup_monitor import read_cgroup_cpu_limit  # noqa: E402
from utils.config import get_model_config  # noqa: E402
from utils.data_download import _get_clip_key  # noqa: E402
from utils.data_paths import find_video_shards  # noqa: E402
from utils.paired_ladder import video_clustered_ci  # noqa: E402

# per-arm arrays written by m12h --stage probe; the summary reads exactly these
PER_ARM_ARRAYS = ("occ_pred", "occ_l1", "occ_res_pred", "occ_res_l1", "entry_prob", "entry_brier")
# config blocks that define the targets and folds; m12h refuses a labels file built with other values for these
LABEL_KEYS = ("num_frames", "obs_frames", "geometry", "entry", "folds")


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def test_keys(action_labels: Path) -> list:
    labels = json.loads(Path(action_labels).read_text())
    keys = sorted(k for k, v in labels.items() if v["split"] == "test")
    if not keys:
        raise RuntimeError(f"no test clips in {action_labels}")
    return keys


def split_keys(clip_keys: Path) -> list:
    """Sorted keys of a {"clip_keys": [...]} split file (train_pool.json, val_split.json); FATAL when empty or
    when a key repeats."""
    keys = json.loads(Path(clip_keys).read_text())["clip_keys"]
    if not keys:
        raise RuntimeError(f"no clip keys in {clip_keys}")
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"{clip_keys}: {len(keys) - len(set(keys))} repeated clip keys")
    return sorted(keys)


def local_clip_meta(local_data: Path) -> dict:
    """{clip_key: json sidecar dict} of every clip in the video shards of local_data (the clips m10 and the encoders
    can read there); FATAL when it has no shards."""
    shards = find_video_shards(local_data)
    if not shards:
        raise RuntimeError(f"no video shards under {local_data}")
    out = {}
    for t in shards:
        with tarfile.open(t, "r") as tf:
            for m in tf.getmembers():
                if m.name.endswith(".json"):
                    raw = tf.extractfile(m).read()
                    out[_get_clip_key(raw)] = json.loads(raw)
    return out


def clip_set(action_labels, clip_keys, local_keys: set, local_data) -> tuple:
    """(sorted keys, source description, n left out) from exactly one of --action-labels (its test split) /
    --clip-keys, keeping only the clips with a video in local_data (local_keys = local_clip_meta keys). A listed clip
    without one can be neither masked by m10 nor encoded, so it is left out and counted; FATAL when none is left."""
    if (action_labels is None) == (clip_keys is None):
        raise ValueError("give exactly one of --action-labels / --clip-keys")
    if action_labels is not None:
        keys, src = test_keys(action_labels), f"test split of {action_labels}"
    else:
        keys, src = split_keys(clip_keys), f"clip keys of {clip_keys}"
    absent = [k for k in keys if k not in local_keys]
    if len(absent) == len(keys):
        raise RuntimeError(f"none of the {len(keys)} clips ({src}) has a video in {local_data} "
                           f"(first: {absent[0]}); wrong --local-data for this clip set?")
    if absent:
        print(f"clip set: {len(absent)} of {len(keys)} clips ({src}) have no video in {local_data} "
              f"(first: {absent[0]}) and are left out -> {len(keys) - len(absent)} clips")
        src += f", {len(absent)} clips without a video in {local_data} left out"
    return [k for k in keys if k in local_keys], src, len(absent)


def round_robin_by_video(keys: list, n: int) -> list:
    """Up to n clips taking one clip per source video in turn (sorted, deterministic): many videos, few clips."""
    by_vid = {}
    for k in sorted(keys):
        by_vid.setdefault(_extract_video_id(k), []).append(k)
    out, depth = [], 0
    while len(out) < n and any(len(v) > depth for v in by_vid.values()):
        for v in sorted(by_vid):
            if len(by_vid[v]) > depth and len(out) < n:
                out.append(by_vid[v][depth])
        depth += 1
    return sorted(out)


def video_folds(video_ids: np.ndarray, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Fold index per clip; whole source videos go to one fold (seeded shuffle of the videos, round-robin)."""
    uniq = np.unique(video_ids)
    if len(uniq) < n_folds:
        raise RuntimeError(f"{len(uniq)} source videos cannot fill {n_folds} folds")
    perm = rng.permutation(len(uniq))
    fold_of = {uniq[p]: i % n_folds for i, p in enumerate(perm)}
    return np.array([fold_of[v] for v in video_ids], dtype=np.int64)


def path_box(n_rows: int, n_cols: int, region: dict) -> tuple:
    """(y0, y1, x0, x1) of the path region on the patch grid; FATAL when it rounds to nothing."""
    y0, y1 = int(round(region["y_min"] * n_rows)), int(round(region["y_max"] * n_rows))
    x0, x1 = int(round(region["x_min"] * n_cols)), int(round(region["x_max"] * n_cols))
    if not (0 <= y0 < y1 <= n_rows and 0 <= x0 < x1 <= n_cols):
        raise ValueError(f"path region {region} gives an empty box ({y0}:{y1}, {x0}:{x1}) on {n_rows}x{n_cols}")
    return y0, y1, x0, x1


def clip_targets(agent_mask: np.ndarray, duration_s: float, cfg: dict, crop: int, patch: int) -> dict:
    """Targets of one clip from its m10 agent mask (T, H, W), on the encoder's centre crop (see module docstring)."""
    T, obs, g = cfg["num_frames"], cfg["obs_frames"], cfg["geometry"]
    if agent_mask.shape[0] != T:
        raise RuntimeError(f"mask has {agent_mask.shape[0]} frames, config num_frames is {T}")
    n = crop // patch
    fine = token_agent_weight(agent_mask.astype(np.float32), crop, 1, patch).reshape(T, n, n)
    R, C = g["grid_rows"], g["grid_cols"]
    if n % R or n % C:
        raise ValueError(f"patch grid {n} is not divisible by the occupancy grid {R}x{C}")
    grid = fine.reshape(T, R, n // R, C, n // C).mean(axis=(2, 4)).reshape(T, R * C)
    y0, y1, x0, x1 = path_box(n, n, g["path_region"])
    path = fine[:, y0:y1, x0:x1].mean(axis=(1, 2))
    thr = cfg["entry"]["occupied_frac"]
    last = obs - 1
    entry = []
    for h in cfg["entry"]["horizons_s"]:
        fut = [f for f in range(obs, T) if (f - last) * duration_s <= h * (T - 1)]   # frame time = f * D / (T-1)
        if not fut or path[last] >= thr:
            entry.append(np.nan)
        else:
            entry.append(float(path[fut].max() >= thr))
    occ_h = []
    for h in cfg["occupancy"]["horizons_s"]:
        if h * (T - 1) > (T - 1 - last) * duration_s:   # last + h seconds falls after the clip's last frame
            occ_h.append(np.full(R * C, np.nan))
            continue
        p = min(last + h * (T - 1) / duration_s, T - 1.0)  # fractional frame index of last + h seconds
        f0 = int(np.floor(p))
        f1 = min(f0 + 1, T - 1)
        w = p - f0
        occ_h.append((1.0 - w) * grid[f0] + w * grid[f1])
    return {"occ_future": grid[obs:].mean(axis=0), "occ_last": grid[last], "path_occ": path,
            "entry": np.array(entry, dtype=np.float64), "occ_h": np.stack(occ_h).astype(np.float64)}


def load_labels(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    lab = {k: z[k] for k in z.files}
    lab["meta"] = json.loads(str(lab["meta"]))
    return lab


def persistence_l1(occ_last: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-clip L1 of persistence (repeat the last observed grid): mean over grid cells of |occ_last - target|.
    The reference every grid forecast is scored against (Table 14's "Grid vs persistence", G16's heads)."""
    return np.abs(occ_last - target).mean(axis=-1)


def label_only_inputs(lab: dict) -> np.ndarray:
    """Label-only inputs (no encoder): the last observed grid plus the path occupancy at the last observed frame.
    Table 14's grid-alone probe reads exactly these; G16's heads take them as side inputs."""
    obs = lab["meta"]["config"]["obs_frames"]
    return np.concatenate([lab["occ_last"], lab["path_occ"][:, obs - 1:obs]], axis=1)


# ── probe fitting (used per arm by m12h --stage probe) ─────────────────────────────────────────────────────────

def standardize(x_tr: np.ndarray, x_te: np.ndarray) -> tuple:
    """Per-dim z-score on the training rows (constant dims dropped), then rows scaled to unit mean squared norm."""
    mu, sd = x_tr.mean(axis=0), x_tr.std(axis=0)
    keep = sd > 0
    if not keep.any():
        raise RuntimeError("every feature dimension is constant on the training rows")
    scale = np.sqrt(keep.sum())
    return ((x_tr[:, keep] - mu[keep]) / sd[keep] / scale, (x_te[:, keep] - mu[keep]) / sd[keep] / scale)


def row_space(x_tr: np.ndarray, x_te: np.ndarray) -> tuple:
    """Coordinates in the training rows' span. An L2-penalised linear model with an unpenalised intercept has its
    weights in that span, so fitting on these <= n_train-dim coordinates is exactly the fit on the raw features (same
    predictions, same penalty) and much cheaper when features outnumber rows. Computed from the Gram matrix
    (x_tr = U S V^T: Z_tr = U S, Z_te = x_te x_tr^T U / S) in float64; directions below numpy's rank tolerance
    (largest eigenvalue * n * eps) carry no training variance and are dropped."""
    a, b = x_tr.astype(np.float64), x_te.astype(np.float64)
    lam, u = np.linalg.eigh(a @ a.T)
    keep = lam > lam.max() * len(lam) * np.finfo(np.float64).eps
    s, u = np.sqrt(lam[keep]), u[:, keep]
    return u * s, (b @ a.T) @ (u / s)


def ridge_predict(z_tr: np.ndarray, y_tr: np.ndarray, z_te: np.ndarray, alphas: list) -> np.ndarray:
    """Ridge with an unpenalised intercept for every alpha at once -> (n_alpha, n_te, n_out)."""
    zm, ym = z_tr.mean(axis=0), y_tr.mean(axis=0)
    u, s, vt = np.linalg.svd(z_tr - zm, full_matrices=False)
    uty = u.T @ (y_tr - ym)
    zte = (z_te - zm) @ vt.T
    return np.stack([zte @ ((s / (s ** 2 + a))[:, None] * uty) + ym for a in alphas])


def logistic_predict(z_tr: np.ndarray, y_tr: np.ndarray, z_te: np.ndarray, c: float, pcfg: dict) -> np.ndarray:
    """L2 logistic regression P(y=1); FATAL on a one-class training set or a fit that does not converge."""
    if len(np.unique(y_tr)) < 2:
        raise RuntimeError(f"path-entry training rows hold one class only (n={len(y_tr)}, "
                           f"positives={int(y_tr.sum())}); too few clips for this fold")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        m = LogisticRegression(C=c, solver=pcfg["logistic_solver"], max_iter=pcfg["logistic_max_iter"])
        m.fit(z_tr, y_tr)
    return m.predict_proba(z_te)[:, 1]


def fit_fold(feats: np.ndarray, lab: dict, k: int, pcfg: dict) -> dict:
    """One outer fold: choose ridge alpha / logistic C on the inner folds, refit on the outer training rows, predict
    the outer test rows. feats (N, F) in labels order. Returns test indices, predictions and the chosen values."""
    outer = lab["outer_fold"]
    tr, te = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
    x_tr, x_te = standardize(feats[tr], feats[te])     # float32 (features are fp16 on disk)
    z_tr, z_te = row_space(x_tr, x_te)
    inner = lab["inner_fold"][k][tr]
    if (inner < 0).any():
        raise RuntimeError(f"outer fold {k}: a training clip has no inner fold")
    n_inner = int(inner.max()) + 1
    alphas, cs = pcfg["ridge_alphas"], pcfg["logistic_Cs"]

    y = lab["occ_future"]
    err = np.zeros(len(alphas))
    for j in range(n_inner):
        a, b = inner != j, inner == j
        pred = np.clip(ridge_predict(z_tr[a], y[tr][a], z_tr[b], alphas), 0.0, 1.0)   # occupancy lives in [0, 1]
        err += np.abs(pred - y[tr][b][None]).sum(axis=(1, 2))
    ia = int(np.argmin(err))
    occ_pred = np.clip(ridge_predict(z_tr, y[tr], z_te, [alphas[ia]])[0], 0.0, 1.0)

    # residual probe: the features predict only the change from the last observed grid (persistence offset), so its
    # L1 against persistence measures what the features add; as alpha grows it falls back to persistence + the
    # training rows' mean change (owner pick, Mon Nov 30 2026 ~10:20 PM PST: absolute probes all lost to persistence)
    last = lab["occ_last"]
    res = y - last
    err_r = np.zeros(len(alphas))
    for j in range(n_inner):
        a, b = inner != j, inner == j
        pred = np.clip(last[tr][b][None] + ridge_predict(z_tr[a], res[tr][a], z_tr[b], alphas), 0.0, 1.0)
        err_r += np.abs(pred - y[tr][b][None]).sum(axis=(1, 2))
    ir = int(np.argmin(err_r))
    occ_res_pred = np.clip(last[te] + ridge_predict(z_tr, res[tr], z_te, [alphas[ir]])[0], 0.0, 1.0)

    entry = lab["entry"]                               # (N, n_horizons), NaN = not eligible
    probs = np.full((len(te), entry.shape[1]), np.nan)
    chosen_c, c_edge = [], []
    for h in range(entry.shape[1]):
        e_tr, e_te = entry[tr, h], entry[te, h]
        ok_tr, ok_te = np.isfinite(e_tr), np.isfinite(e_te)
        loss = np.zeros(len(cs))
        for j in range(n_inner):
            a, b = ok_tr & (inner != j), ok_tr & (inner == j)
            if not b.any():
                continue
            za, zb = row_space(z_tr[a], z_tr[b])          # exact reduction to the fit rows' span, shared by every C
            for ic, c in enumerate(cs):
                p = logistic_predict(za, e_tr[a], zb, c, pcfg)
                loss[ic] += log_loss(e_tr[b], p, labels=[0, 1]) * b.sum()
        ic = int(np.argmin(loss))
        chosen_c.append(cs[ic])
        c_edge.append(ic in (0, len(cs) - 1))
        if ok_te.any():
            za, zb = row_space(z_tr[ok_tr], z_te[ok_te])
            probs[ok_te, h] = logistic_predict(za, e_tr[ok_tr], zb, cs[ic], pcfg)
    return {"te": te, "occ_pred": occ_pred, "occ_res_pred": occ_res_pred, "entry_prob": probs, "alpha": alphas[ia],
            "alpha_at_edge": ia in (0, len(alphas) - 1), "alpha_res": alphas[ir],
            "alpha_res_at_edge": ir in (0, len(alphas) - 1), "C": chosen_c, "C_at_edge": c_edge}


# ── AUROC with cluster bootstrap ───────────────────────────────────────────────────────────────────────────────

def weighted_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AUROC (ties count one half) for each row of clip weights w (n_draws, n); NaN for a draw with one class."""
    order = np.argsort(s, kind="stable")
    ss, yy, ww = s[order], y[order], w[:, order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    gp = np.add.reduceat(ww * yy, starts, axis=1)
    gn = np.add.reduceat(ww * (1.0 - yy), starts, axis=1)
    below = np.cumsum(gn, axis=1) - gn
    den = gp.sum(axis=1) * gn.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (gp * (below + 0.5 * gn)).sum(axis=1) / den, np.nan)


def cluster_weights(clusters: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_clips) weights: resample whole clusters with replacement, each clip weighted by its cluster's draws."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    m = len(uniq)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m, size=(n_boot, m))
    flat = (np.arange(n_boot)[:, None] * m + draws).ravel()
    counts = np.bincount(flat, minlength=n_boot * m).reshape(n_boot, m).astype(np.float64)
    return counts[:, inv]


def auc_interval(y: np.ndarray, scores: list, clusters: np.ndarray) -> dict:
    """Point AUROC per score vector (and the difference scores[1] - scores[0] when two are given) with percentile
    intervals over a cluster bootstrap that resamples the same clusters for every score vector (paired)."""
    w = cluster_weights(clusters, N_BOOTSTRAP, _DEFAULT_SEED)
    ones = np.ones((1, len(y)))
    pts = [float(weighted_auc(y, s, ones)[0]) for s in scores]
    boots = [weighted_auc(y, s, w) for s in scores]
    stat = boots[0] if len(scores) == 1 else boots[1] - boots[0]
    point = pts[0] if len(scores) == 1 else pts[1] - pts[0]
    ok = np.isfinite(stat)
    lo, hi = np.quantile(stat[ok], [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2])
    return {"value": round(point, 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6),
            "n_clusters": int(len(np.unique(clusters))), "n_draws_one_class": int((~ok).sum())}


def interval(values: np.ndarray, keys: np.ndarray) -> dict:
    """Mean of the finite per-clip values with a clip BCa and a video-clustered interval."""
    ok = np.isfinite(values)
    v, k = values[ok], [str(x) for x in keys[ok]]
    if len(v) == 0:
        raise RuntimeError("no finite per-clip values for an interval")
    return {"mean": round(float(v.mean()), 6), "n": int(len(v)), "clip_bca": paired_bca(v),
            "video_clustered": video_clustered_ci(v, k, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)}


# ── subcommands ────────────────────────────────────────────────────────────────────────────────────────────────

def cmd_m10_todo(a):
    """Round-robin m10 shard files (--subset format) of the clips without a mask; none when all exist.
    --sanity: only sanity.n_m10_clips of the unmasked clips (an m10 smoke). --sanity-labels: the sanity.n_clips
    clips (round-robin over source videos) that labels --sanity reads from a clip set with no mask yet, so a
    SANITY labels step finds its clips masked (G16 runner, scripts/forecast_head_eval.sh). Only clips with a video
    in --local-data are listed (clip_set), so every shard clip is one the m10 worker can read there."""
    cfg = load_config(a.config)
    keys, src, _n_out = clip_set(a.action_labels, a.clip_keys, set(local_clip_meta(a.local_data)), a.local_data)
    if a.sanity_labels:
        keys = round_robin_by_video(keys, cfg["sanity"]["n_clips"])
        src += f", sanity.n_clips={cfg['sanity']['n_clips']} round-robin"
    todo = [k for k in keys if not mask_path(a.masks_dir, k).exists()]
    if a.sanity:
        todo = round_robin_by_video(todo, cfg["sanity"]["n_m10_clips"])
    a.todo_dir.mkdir(parents=True, exist_ok=True)
    n_sh = cfg["m10"]["n_shards"]
    written = 0
    for w in range(n_sh):
        shard = todo[w::n_sh]
        if shard:
            (a.todo_dir / f"forecast_w{w}.json").write_text(json.dumps({"clip_keys": shard}, indent=1))
            written += 1
    print(f"m10 to-do: {len(keys)} clips ({src}), {len(todo)} {'(sanity) ' if a.sanity else ''}still need masks "
          f"-> {written} shard(s) in {a.todo_dir}")


def cmd_labels(a):
    cfg = load_config(a.config)
    mcfg = get_model_config(a.model_config)["model"]
    crop, patch = mcfg["crop_size"], mcfg["patch_size"]
    meta_local = local_clip_meta(a.local_data)
    keys, src, n_no_video = clip_set(a.action_labels, a.clip_keys, set(meta_local), a.local_data)
    if a.sanity:
        have = [k for k in keys if mask_path(a.masks_dir, k).exists()]
        keys = round_robin_by_video(have, cfg["sanity"]["n_clips"])
    missing = [k for k in keys if not mask_path(a.masks_dir, k).exists()]
    if missing:
        sys.exit(f"FATAL: {len(missing)} of {len(keys)} clips ({src}) have no m10 mask in {a.masks_dir} "
                 f"(first: {missing[0]}); run m10 on them first (m10-todo with the same clip set)")
    dur = {k: float(meta_local[k]["duration_sec"]) for k in keys}
    rows = []
    for k in keys:
        rows.append(clip_targets(np.load(mask_path(a.masks_dir, k))["agent_mask"], dur[k], cfg, crop, patch))
    vids = np.array([_extract_video_id(k) for k in keys])
    fcfg = cfg["folds"]
    rng = np.random.default_rng(fcfg["seed"])
    outer = video_folds(vids, fcfg["n_outer"], rng)
    inner = np.full((fcfg["n_outer"], len(keys)), -1, dtype=np.int64)
    for f in range(fcfg["n_outer"]):
        tr = outer != f
        inner[f, tr] = video_folds(vids[tr], fcfg["n_inner"], rng)
    entry = np.stack([r["entry"] for r in rows])
    occ_h = np.stack([r["occ_h"] for r in rows])                          # (N, n_occupancy_horizons, rows*cols)
    stats = {"n_clips": len(keys), "n_videos": int(len(np.unique(vids))), "sanity": bool(a.sanity),
             "n_listed_without_video": n_no_video,
             "crop": crop, "patch": patch, "horizons_s": cfg["entry"]["horizons_s"],
             "n_entry_eligible": [int(np.isfinite(entry[:, h]).sum()) for h in range(entry.shape[1])],
             "n_entry_positive": [int(np.nansum(entry[:, h])) for h in range(entry.shape[1])],
             "occ_future_mean": round(float(np.mean([r["occ_future"].mean() for r in rows])), 6),
             "occupancy_horizons_s": cfg["occupancy"]["horizons_s"],
             "n_occ_h_reachable": [int(np.isfinite(occ_h[:, h, 0]).sum()) for h in range(occ_h.shape[1])],
             "duration_s_min_median_max": [round(float(np.min(list(dur.values()))), 2),
                                           round(float(np.median(list(dur.values()))), 2),
                                           round(float(np.max(list(dur.values()))), 2)]}
    meta = {"config": cfg, "stats": stats, "clip_source": src, "masks_dir": str(a.masks_dir)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp.npz")
    np.savez(tmp, clip_keys=np.array(keys), video_ids=vids, duration_s=np.array([dur[k] for k in keys]),
             occ_future=np.stack([r["occ_future"] for r in rows]).astype(np.float64),
             occ_last=np.stack([r["occ_last"] for r in rows]).astype(np.float64),
             path_occ=np.stack([r["path_occ"] for r in rows]).astype(np.float64),
             occ_h=occ_h, occupancy_horizons_s=np.array(cfg["occupancy"]["horizons_s"], dtype=np.float64),
             entry=entry, horizons_s=np.array(cfg["entry"]["horizons_s"], dtype=np.float64),
             outer_fold=outer, inner_fold=inner, crop=np.array(crop), patch=np.array(patch),
             meta=np.array(json.dumps(meta)))
    tmp.replace(a.out)
    print(f"labels: {json.dumps(stats)}\nwrote {a.out}")


def label_probe(lab: dict, pcfg: dict) -> dict:
    """The same cross-fitted probes (same folds, same alpha / C grids) on label-only inputs: the last observed
    occupancy grid plus the path occupancy at the last observed frame. What an encoder adds is measured against this."""
    x = label_only_inputs(lab)
    occ = np.full(lab["occ_future"].shape, np.nan)
    occ_res = np.full(lab["occ_future"].shape, np.nan)
    ent = np.full(lab["entry"].shape, np.nan)
    for k in range(int(lab["outer_fold"].max()) + 1):
        r = fit_fold(x, lab, k, pcfg)
        occ[r["te"]], occ_res[r["te"]], ent[r["te"]] = r["occ_pred"], r["occ_res_pred"], r["entry_prob"]
    if np.isnan(occ).any() or np.isnan(occ_res).any():
        raise RuntimeError("label-only probe: some clips got no out-of-fold occupancy prediction")
    return {"occ_l1": np.abs(occ - lab["occ_future"]).mean(axis=1),
            "occ_res_l1": np.abs(occ_res - lab["occ_future"]).mean(axis=1), "entry_prob": ent}


def _reference_rows(lab: dict, lbl: dict) -> dict:
    """Label-only references (no encoder): persistence and training-fold mean for the grid, training-fold base rate
    for the entry Brier score, the last observed path occupancy as an entry score, and the label-only probes."""
    keys, y, outer = lab["clip_keys"], lab["occ_future"], lab["outer_fold"]
    train_mean = np.zeros_like(y)
    for f in np.unique(outer):
        train_mean[outer == f] = y[outer != f].mean(axis=0)
    out = {"persistence_occ_l1": interval(persistence_l1(lab["occ_last"], y), keys),
           "train_mean_occ_l1": interval(np.abs(train_mean - y).mean(axis=1), keys),
           "label_probe_occ_l1": interval(lbl["occ_l1"], keys),
           "label_probe_occ_res_l1": interval(lbl["occ_res_l1"], keys), "entry": []}
    obs = lab["meta"]["config"]["obs_frames"]
    for h in range(lab["entry"].shape[1]):
        e = lab["entry"][:, h]
        base = np.full_like(e, np.nan)
        for f in np.unique(outer):
            base[outer == f] = np.nanmean(e[outer != f])
        ok = np.isfinite(e)
        out["entry"].append({
            "horizon_s": float(lab["horizons_s"][h]),
            "base_rate_brier": interval((base - e) ** 2, keys),
            "last_path_occ_auroc": auc_interval(e[ok], [lab["path_occ"][ok, obs - 1]], lab["video_ids"][ok]),
            "label_probe_auroc": auc_interval(e[ok], [lbl["entry_prob"][ok, h]], lab["video_ids"][ok])})
    return out


def _load_arm(root: Path, arm: str, keys: np.ndarray) -> dict:
    d = root / arm
    got = np.load(d / "clip_keys.npy", allow_pickle=False)
    if not np.array_equal(got, keys):
        raise RuntimeError(f"{arm}: clip keys differ from the labels file (re-run its probe stage)")
    return {n: np.load(d / f"{n}.npy", allow_pickle=False) for n in PER_ARM_ARRAYS}


def cmd_summary(a):
    cfg = load_config(a.config)
    lab = load_labels(a.labels)
    keys, vids = lab["clip_keys"], lab["video_ids"]
    data = {arm: _load_arm(a.root, arm, keys) for arm in a.arms}
    # BLAS threads = the container's CPU quota (runtime discovery), as in m12h --stage probe
    with threadpool_limits(limits=read_cgroup_cpu_limit() or len(os.sched_getaffinity(0))):
        lbl = label_probe(lab, cfg["probe"])
    persist = persistence_l1(lab["occ_last"], lab["occ_future"])
    out = {"labels": str(a.labels), "stats": lab["meta"]["stats"], "n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL,
           "reference": _reference_rows(lab, lbl), "arms": {}, "between": {}}
    r = out["reference"]
    print(f"{'reference':52s} occupancy L1: persistence={r['persistence_occ_l1']['mean']:.5f} "
          f"train-mean={r['train_mean_occ_l1']['mean']:.5f} label-probe={r['label_probe_occ_l1']['mean']:.5f} "
          f"label-probe residual={r['label_probe_occ_res_l1']['mean']:.5f}  entry AUROC label-probe "
          + " ".join(f"{e['horizon_s']:.0f}s={e['label_probe_auroc']['value']:.3f}" for e in r["entry"]))
    n_h = lab["entry"].shape[1]
    for arm, d in data.items():
        row = {"occ_l1": interval(d["occ_l1"], keys), "occ_res_l1": interval(d["occ_res_l1"], keys),
               "occ_res_minus_persistence": interval(d["occ_res_l1"] - persist, keys),
               "occ_res_minus_label_probe_res": interval(d["occ_res_l1"] - lbl["occ_res_l1"], keys), "entry": []}
        for h in range(n_h):
            ok = np.isfinite(lab["entry"][:, h])
            y, p = lab["entry"][ok, h], d["entry_prob"][h][ok]
            row["entry"].append({"horizon_s": float(lab["horizons_s"][h]),
                                 "brier": interval(d["entry_brier"][h], keys),
                                 "auroc_video": auc_interval(y, [p], vids[ok]),
                                 "auroc_clip": auc_interval(y, [p], keys[ok]),
                                 "auroc_minus_label_probe": auc_interval(y, [lbl["entry_prob"][ok, h], p], vids[ok])})
        out["arms"][arm] = row
        ent = "  ".join(f"{e['horizon_s']:.0f}s AUROC={e['auroc_video']['value']:.3f}"
                        f"[{e['auroc_video']['ci_lo']:.3f},{e['auroc_video']['ci_hi']:.3f}] "
                        f"vs label-probe {e['auroc_minus_label_probe']['value']:+.3f}"
                        f"[{e['auroc_minus_label_probe']['ci_lo']:+.3f},{e['auroc_minus_label_probe']['ci_hi']:+.3f}] "
                        f"Brier={e['brier']['mean']:.4f}" for e in row["entry"])
        o, q, m = row["occ_l1"], row["occ_res_l1"], row["occ_res_minus_persistence"]
        print(f"{arm:52s} occupancy L1={o['mean']:.5f} video[{o['video_clustered']['ci_lo']:.5f},"
              f"{o['video_clustered']['ci_hi']:.5f}]  residual L1={q['mean']:.5f} minus persistence="
              f"{m['mean']:+.5f} video[{m['video_clustered']['ci_lo']:+.5f},{m['video_clustered']['ci_hi']:+.5f}]  {ent}")
    for pair in a.pairs_of_arms:
        x, z = pair.split(":")
        res = {"occ_l1": interval(data[z]["occ_l1"] - data[x]["occ_l1"], keys),
               "occ_res_l1": interval(data[z]["occ_res_l1"] - data[x]["occ_res_l1"], keys), "entry": []}
        for h in range(n_h):
            ok = np.isfinite(lab["entry"][:, h])
            y = lab["entry"][ok, h]
            res["entry"].append({
                "horizon_s": float(lab["horizons_s"][h]),
                "brier": interval(data[z]["entry_brier"][h] - data[x]["entry_brier"][h], keys),
                "auroc_video": auc_interval(y, [data[x]["entry_prob"][h][ok], data[z]["entry_prob"][h][ok]], vids[ok]),
                "auroc_clip": auc_interval(y, [data[x]["entry_prob"][h][ok], data[z]["entry_prob"][h][ok]], keys[ok])})
        out["between"][pair] = res
        o, q = res["occ_l1"], res["occ_res_l1"]
        ent = "  ".join(f"{e['horizon_s']:.0f}s dAUROC={e['auroc_video']['value']:+.3f}"
                        f"[{e['auroc_video']['ci_lo']:+.3f},{e['auroc_video']['ci_hi']:+.3f}]" for e in res["entry"])
        print(f"  {pair}: B-A occupancy L1={o['mean']:+.5f} video[{o['video_clustered']['ci_lo']:+.5f},"
              f"{o['video_clustered']['ci_hi']:+.5f}]  residual L1={q['mean']:+.5f} video["
              f"{q['video_clustered']['ci_lo']:+.5f},{q['video_clustered']['ci_hi']:+.5f}]  {ent}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("m10-todo")
    t.add_argument("--config", type=Path, required=True)
    ts = t.add_mutually_exclusive_group(required=True)
    ts.add_argument("--action-labels", type=Path, help="its test split = the clip set")
    ts.add_argument("--clip-keys", type=Path, help='{"clip_keys": [...]} split file = the clip set')
    t.add_argument("--local-data", type=Path, required=True,
                   help="video shards m10 will read (listed clips without a video there are left out)")
    t.add_argument("--masks-dir", type=Path, required=True, help="canonical m10 masks dir (existing masks skipped)")
    t.add_argument("--todo-dir", type=Path, required=True, help="fresh dir for this run's m10 shard files")
    tm = t.add_mutually_exclusive_group()
    tm.add_argument("--sanity", action="store_true", help="only config sanity.n_m10_clips clips")
    tm.add_argument("--sanity-labels", action="store_true",
                    help="only the config sanity.n_clips clips that labels --sanity reads (round-robin by video)")
    lb = sub.add_parser("labels")
    lb.add_argument("--config", type=Path, required=True)
    lb.add_argument("--model-config", required=True, help="crop_size / patch_size of the encoders' view")
    ls = lb.add_mutually_exclusive_group(required=True)
    ls.add_argument("--action-labels", type=Path, help="its test split = the clip set (Table 14, G16 test)")
    ls.add_argument("--clip-keys", type=Path, help='{"clip_keys": [...]} split file = the clip set (G16 train, val)')
    lb.add_argument("--masks-dir", type=Path, required=True)
    lb.add_argument("--local-data", type=Path, required=True,
                    help="video shards (clip durations from the sidecars; listed clips without a video are left out)")
    lb.add_argument("--out", type=Path, required=True)
    lb.add_argument("--sanity", action="store_true", help="config sanity.n_clips masked clips, round-robin by video")
    s = sub.add_parser("summary")
    s.add_argument("--config", type=Path, required=True, help="probe grids for the label-only reference probes")
    s.add_argument("--labels", type=Path, required=True)
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--pairs-of-arms", nargs="*", required=True, help="A:B, difference = B minus A; none with one arm")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"m10-todo": cmd_m10_todo, "labels": cmd_labels, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
