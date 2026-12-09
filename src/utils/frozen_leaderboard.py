"""Frozen-encoder leaderboard (G9 part 2): one loader interface for every row of configs/eval/frozen_leaderboard.yaml,
the per-clip feature heads src/m12j_frozen_leaderboard.py stores, and its CPU scoring helpers.

Built Tue Dec 8 2026 for plan row G9 part 2 (overleaf/TODOs.md): existing frozen video encoders scored on the 1,702
unseen-video test clips with the scores our arms get where they apply without our predictor.

LOADER INTERFACE
    load_frozen_encoder(name, spec, device, ckpt) -> FrozenEncoder
    enc.tokens(x)   x (B, T, 3, crop, crop) float32, normalised for this encoder (preprocess) ->
                    patch tokens on their grid (B, t, h, w, D) float32 on the device; prefix tokens (CLS, registers)
                    are dropped, t = T // tubelet (T for per-frame image encoders), h = w = crop // patch.
    Every kind returns that layout, so the heads below do not depend on the encoder. Kinds:
      vjepa_native      our V-JEPA 2.1 checkpoints, utils.frozen_features.load_encoder_by_kind (one model per frame
                        count, as m12h builds it), input (B, C, T, H, W), final-layer tokens
      hf_vjepa2         transformers VJEPA2Model, skip_predictor=True (encoder tokens only)
      hf_videomaev2     OpenGVLab VideoMAE v2 remote code: patch embed + fixed sin-cos table + blocks + final norm on
                        every token (its forward_features returns one token only)
      hf_image          transformers AutoModel per frame (DINOv2, DINOv3): last_hidden_state
      hf_siglip_vision  transformers SiglipVisionModel per frame: last_hidden_state (post-layernorm patch tokens)
    A yaml row with any other kind (InternVideo2, VideoPrism at transformers 5.5.4) is disabled with its reason, and
    load_frozen_encoder refuses it. Tests add a stand-in kind to LOADERS.

FEATURE HEADS (clip_outputs; definitions match our modules)
    pooled  (D,)            mean of every patch token of the 16-frame forward (m12b pooled vector: Motion cosine, D)
    tokens  (pool_tokens, D) the 16-frame tokens block-pooled along the flattened (t, h, w) order to pool_tokens
                            (utils.frozen_features._pool_tokens, the m12a attentive-probe input)
    ctx     (cells, D)      first-half frames ALONE through the encoder, tokens average-pooled to the road-user cells
                            (m12h features: configs/eval/road_user_forecast.yaml features.pool_t x pool_h x pool_w)
    tgt     (cells, D)      the 16-frame forward's tokens at the second-half temporal positions, pooled to the same cells
    A per-frame encoder's first-half tokens equal the first half of its 16-frame tokens, so ctx reuses them.

SCORING HELPERS (CPU unless noted)
    train_attentive_probe / probe_predict   m12a recipe (Meta AttentiveClassifier, AdamW, cosine LR with warmup,
                                            cross-entropy, best epoch and LR by validation accuracy); device given
    road_user_cross_fit     m12h --stage probe: utils.road_user_forecast.fit_fold over the labels' outer folds
    skill_cross_fit         forecast skill without a predictor: ridge from ctx to tgt (rows standardised and reduced to
                            the training rows' span as in road_user_forecast), alpha chosen on the inner folds by L1,
                            cross-fitted on the same video-grouped folds; per clip probe L1 and the L1 of the clip's
                            own token-median (channel-wise median of its target cells: the oracle constant prediction,
                            utils.predictor_eval M2_STAT_DEFINITIONS median_l1); skill = 1 - sum probe L1 / sum median L1
    skill_interval          that ratio with a video-cluster bootstrap (one encoder, or B minus A on the same draws)

CLI (for the thin runner scripts/frozen_leaderboard_eval.sh, so the row list lives only in the yaml):
    python -u src/utils/frozen_leaderboard.py enabled --config configs/eval/frozen_leaderboard.yaml
    -> the enabled rows, one per line, the reference row first
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.contraction_tests import per_clip_dispersion  # noqa: E402
from utils.frozen_features import (  # noqa: E402
    IMAGENET_MEAN, IMAGENET_STD, _pool_tokens, load_encoder_by_kind, resize_and_normalize)
from utils.road_user_forecast import cluster_weights, fit_fold, row_space, standardize  # noqa: E402
from utils.shrinkage_tests import motion_score  # noqa: E402
from utils.vjepa2_imports import get_attentive_classifier  # noqa: E402

try:  # only the hf_* kinds need it; their loaders stop with the installed version when a class is missing
    import transformers
except ImportError:
    transformers = None

SPEC_KEYS = ("enabled", "disabled_reason", "kind", "checkpoint_id", "revision", "licence", "package", "crop", "patch",
             "tubelet", "fixed_frames", "per_frame", "prefix_tokens", "embed_dim", "pixel_mean", "pixel_std", "dtype",
             "batch_tier")
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
BATCH_TIER_KEYS = {   # configs/pipeline.yaml gpu keys (initial, max), the envelopes utils.frozen_features uses
    "video": ("inference_vjepa_probe_initial_bs", "inference_adapted_probe_bs"),
    "image": ("inference_dinov2_initial_bs", "inference_dinov2_bs"),
}
FEATURE_FIELDS = ("pooled", "tokens", "ctx", "tgt")
PER_CLIP_FIELDS = ("action_pred", "action_correct", "motion_cos", "dispersion", "occ_l1", "occ_res_l1", "entry_prob",
                   "entry_brier", "skill_probe_l1", "skill_median_l1")


# ── config ────────────────────────────────────────────────────────────

def load_leaderboard_config(path: Path) -> dict:
    """The leaderboard yaml, checked: every row has every SPEC_KEYS key, an enabled row has no disabled_reason and a
    disabled row has one, and the reference row exists and is enabled."""
    cfg = yaml.safe_load(Path(path).read_text())
    for name, spec in cfg["encoders"].items():
        missing = [k for k in SPEC_KEYS if k not in spec]
        if missing:
            raise ValueError(f"{path}: encoder {name} lacks {missing}")
        if bool(spec["enabled"]) == bool(spec["disabled_reason"]):
            raise ValueError(f"{path}: encoder {name}: enabled rows carry disabled_reason null, disabled rows a reason")
        if spec["batch_tier"] not in BATCH_TIER_KEYS or spec["dtype"] not in DTYPES:
            raise ValueError(f"{path}: encoder {name}: batch_tier {spec['batch_tier']} / dtype {spec['dtype']} unknown")
    ref = cfg["reference"]
    if ref not in cfg["encoders"] or not cfg["encoders"][ref]["enabled"]:
        raise ValueError(f"{path}: reference {ref} is not an enabled encoder row")
    return cfg


def enabled_names(cfg: dict) -> list:
    """Enabled rows in yaml order with the reference first."""
    ref = cfg["reference"]
    return [ref] + [n for n, s in cfg["encoders"].items() if s["enabled"] and n != ref]


def leaderboard_rows(cfg: dict, rows: list) -> list:
    """The rows one leaderboard pass covers: the runner's row list (the rows it scored), in yaml order with the
    reference first. Each must be an enabled row, none twice, and the reference must be among them (every delta is
    against it). Enabled rows left out of the list are reported by the caller, never dropped silently."""
    bad = [r for r in rows if r not in cfg["encoders"] or not cfg["encoders"][r]["enabled"]]
    if bad:
        raise ValueError(f"leaderboard rows {bad} are not enabled rows of the config")
    if len(set(rows)) != len(rows):
        raise ValueError(f"leaderboard rows repeat a row: {rows}")
    if cfg["reference"] not in rows:
        raise ValueError(f"leaderboard rows {rows} leave out the reference {cfg['reference']} (deltas are against it)")
    return [n for n in enabled_names(cfg) if n in rows]


# ── preprocessing ─────────────────────────────────────────────────────

def frame_index(n_in: int, n_out: int) -> np.ndarray:
    """Indices resampling n_in frames to n_out (8 -> 16 repeats each frame twice; 16 -> 8 keeps every second one)."""
    return (np.arange(n_out) * n_in) // n_out


def preprocess(frames: np.ndarray, spec: dict) -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (T, 3, crop, crop) float32: our eval view (utils.frozen_features.resize_and_normalize,
    ImageNet statistics) re-normalised to the encoder's own pixel_mean / pixel_std when they differ."""
    x = resize_and_normalize(frames, spec["crop"])
    if tuple(spec["pixel_mean"]) == IMAGENET_MEAN and tuple(spec["pixel_std"]) == IMAGENET_STD:
        return x
    raw = x * torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) + torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    return (raw - torch.tensor(spec["pixel_mean"]).view(1, 3, 1, 1)) / torch.tensor(spec["pixel_std"]).view(1, 3, 1, 1)


# ── loader interface ──────────────────────────────────────────────────

class FrozenEncoder:
    """One frozen encoder behind one call: tokens(x) -> (B, t, h, w, D). forward_fn takes (B, T, 3, C, C) for video
    kinds and (N, 3, C, C) for per-frame kinds and returns (batch, prefix + patch tokens, D)."""

    def __init__(self, name: str, spec: dict, device: str, forward_fn):
        self.name, self.spec, self.device, self._fwd = name, spec, device, forward_fn
        self.dtype = DTYPES[spec["dtype"]]

    def grid(self, n_frames: int) -> tuple:
        """(t, h, w) token grid for a clip of n_frames frames (after any fixed_frames resampling)."""
        s = self.spec
        t_in = n_frames if s["fixed_frames"] is None else s["fixed_frames"]
        if s["per_frame"]:
            t = t_in
        else:
            if t_in % s["tubelet"]:
                raise ValueError(f"{self.name}: {t_in} frames do not split into tubelets of {s['tubelet']}")
            t = t_in // s["tubelet"]
        g = s["crop"] // s["patch"]
        return t, g, g

    @torch.no_grad()
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        s = self.spec
        if x.dim() != 5 or x.shape[2] != 3 or x.shape[3] != s["crop"] or x.shape[4] != s["crop"]:
            raise ValueError(f"{self.name}: input {tuple(x.shape)} is not (B, T, 3, {s['crop']}, {s['crop']})")
        b, n_frames = x.shape[:2]
        if s["fixed_frames"] is not None and n_frames != s["fixed_frames"]:
            x = x[:, torch.from_numpy(frame_index(n_frames, s["fixed_frames"]))]
        t, h, w = self.grid(n_frames)
        x = x.to(self.device, dtype=self.dtype)
        if s["per_frame"]:
            out = self._fwd(x.reshape(b * t, *x.shape[2:]))           # (B*T, prefix + h*w, D)
            per_step = h * w
        else:
            out = self._fwd(x)                                       # (B, prefix + t*h*w, D)
            per_step = t * h * w
        if out.shape[1] != s["prefix_tokens"] + per_step:
            raise RuntimeError(f"{self.name}: {out.shape[1]} tokens, expected prefix {s['prefix_tokens']} + "
                               f"{per_step} patch tokens (grid {t}x{h}x{w})")
        if out.shape[-1] != s["embed_dim"]:
            raise RuntimeError(f"{self.name}: width {out.shape[-1]}, yaml embed_dim {s['embed_dim']}")
        return out[:, s["prefix_tokens"]:].float().reshape(b, t, h, w, out.shape[-1])


def _hf_class(name: str):
    if transformers is None:
        sys.exit(f"FATAL: transformers is not installed; {name} needs it (requirements_gpu.txt)")
    try:
        return getattr(transformers, name)
    except (AttributeError, ImportError):
        sys.exit(f"FATAL: transformers {transformers.__version__} has no {name} (see the yaml row's package field)")


def _load_vjepa_native(name: str, spec: dict, device: str, ckpt):
    if device != "cuda":
        sys.exit(f"FATAL: {name} (vjepa_native) loads on CUDA only (utils.frozen_features.load_vjepa_frozen)")
    if ckpt is None:
        sys.exit(f"FATAL: {name} (vjepa_native) needs --encoder-ckpt")
    models = {}

    def fwd(x):
        n_frames = x.shape[1]
        if n_frames not in models:                       # m12h builds the model with the frame count it feeds
            model, crop, dim = load_encoder_by_kind(spec["registry_name"], Path(ckpt), n_frames)
            if crop != spec["crop"] or dim != spec["embed_dim"]:
                sys.exit(f"FATAL: {name}: registry crop/dim {crop}/{dim} differ from the yaml row")
            models[n_frames] = model
        out = models[n_frames](x.permute(0, 2, 1, 3, 4).contiguous())
        return out[-1] if isinstance(out, (list, tuple)) else out
    return fwd


def _hf_load(name: str, cls_name: str, spec: dict, device: str, **kw):
    """from_pretrained with the loading report: FATAL when any weight is missing or has another shape (transformers
    only warns and leaves those weights randomly initialised); unexpected keys (e.g. a text tower) are counted."""
    model, info = _hf_class(cls_name).from_pretrained(spec["checkpoint_id"], revision=spec["revision"],
                                                      dtype=DTYPES[spec["dtype"]], output_loading_info=True, **kw)
    bad = sorted(info["missing_keys"]) + sorted(str(k) for k in info["mismatched_keys"])
    if bad:
        sys.exit(f"FATAL: {name}: {len(bad)} weights missing or mismatched in {spec['checkpoint_id']} "
                 f"(first {bad[:3]}); they would be random")
    print(f"  {name}: every weight loaded ({len(info['unexpected_keys'])} unused checkpoint keys)")
    return model.to(device).eval()


def _load_hf_vjepa2(name: str, spec: dict, device: str, ckpt):
    model = _hf_load(name, "VJEPA2Model", spec, device)
    return lambda x: model(pixel_values_videos=x, skip_predictor=True).last_hidden_state


def _load_hf_videomaev2(name: str, spec: dict, device: str, ckpt):
    vit = _hf_load(name, "AutoModel", spec, device, trust_remote_code=True).model
    if vit.fc_norm is not None:     # mean-pooling layout: its final norm acts on the pooled vector, not on tokens
        sys.exit(f"FATAL: {name}: {spec['checkpoint_id']} is a mean-pooling VideoMAE v2 layout (fc_norm set, "
                 f"norm = Identity); this loader reads tokens after the final norm of the pretrain layout")

    def fwd(x):
        h = vit.patch_embed(x.permute(0, 2, 1, 3, 4).contiguous())
        h = vit.pos_drop(h + vit.pos_embed.to(device=h.device, dtype=h.dtype))   # fixed table, not a module buffer
        for blk in vit.blocks:
            h = blk(h)
        return vit.norm(h)
    return fwd


def _load_hf_image(name: str, spec: dict, device: str, ckpt):
    model = _hf_load(name, "AutoModel", spec, device)
    return lambda x: model(pixel_values=x).last_hidden_state


def _load_hf_siglip_vision(name: str, spec: dict, device: str, ckpt):
    model = _hf_load(name, "SiglipVisionModel", spec, device)
    return lambda x: model(pixel_values=x).last_hidden_state


LOADERS = {"vjepa_native": _load_vjepa_native, "hf_vjepa2": _load_hf_vjepa2, "hf_videomaev2": _load_hf_videomaev2,
           "hf_image": _load_hf_image, "hf_siglip_vision": _load_hf_siglip_vision}


def load_frozen_encoder(name: str, spec: dict, device: str, ckpt) -> FrozenEncoder:
    if not spec["enabled"]:
        sys.exit(f"FATAL: {name} is disabled in the leaderboard yaml: {spec['disabled_reason']}")
    if spec["kind"] not in LOADERS:
        sys.exit(f"FATAL: {name}: no loader for kind {spec['kind']} (known: {sorted(LOADERS)})")
    t0 = time.time()
    print(f"Loading {name} ({spec['kind']}: {spec['checkpoint_id']}, crop {spec['crop']}, {spec['dtype']}) ...")
    enc = FrozenEncoder(name, spec, device, LOADERS[spec["kind"]](name, spec, device, ckpt))
    print(f"  loaded in {time.time() - t0:.0f}s")
    return enc


# ── feature heads ─────────────────────────────────────────────────────

def pool_cells(grid_tokens: torch.Tensor, cells: tuple) -> torch.Tensor:
    """(B, t, h, w, D) -> (B, ct*ch*cw, D): average pool to the cells, the m12h layout (cell order t, h, w)."""
    pooled = F.adaptive_avg_pool3d(grid_tokens.permute(0, 4, 1, 2, 3), cells)
    return pooled.flatten(2).transpose(1, 2).contiguous()


@torch.no_grad()
def clip_outputs(enc: FrozenEncoder, x: torch.Tensor, obs_frames: int, cells: tuple, pool_tokens: int,
                 with_cells: bool) -> dict:
    """x (B, T, 3, crop, crop) -> numpy per-clip heads (module docstring): pooled (B, D) float32 and tokens
    (B, pool_tokens, D) float16; with_cells also ctx and tgt (B, cells, D) float16."""
    full = enc.tokens(x)
    b, t, h, w, d = full.shape
    out = {"pooled": full.mean(dim=(1, 2, 3)).cpu().numpy().astype(np.float32),
           "tokens": _pool_tokens(full.reshape(b, t * h * w, d), pool_tokens).cpu().numpy().astype(np.float16)}
    if with_cells:
        n_frames = x.shape[1]
        if (t * obs_frames) % n_frames:
            raise ValueError(f"{enc.name}: {t} temporal tokens cannot split at frame {obs_frames} of {n_frames}")
        t_obs = t * obs_frames // n_frames
        ctx = full[:, :t_obs] if enc.spec["per_frame"] else enc.tokens(x[:, :obs_frames])
        out["ctx"] = pool_cells(ctx, cells).cpu().numpy().astype(np.float16)
        out["tgt"] = pool_cells(full[:, t_obs:], cells).cpu().numpy().astype(np.float16)
    return out


# ── Action top-1: the m12a attentive probe on cached tokens ──────────

def make_attentive_probe(d_in: int, n_classes: int, hp: dict):
    return get_attentive_classifier()(embed_dim=d_in, num_classes=n_classes, depth=hp["depth"],
                                      num_heads=hp["num_heads"], mlp_ratio=hp["mlp_ratio"], complete_block=True,
                                      use_activation_checkpointing=False)


@torch.no_grad()
def probe_predict(probe, x: np.ndarray, batch_size: int, device: str) -> np.ndarray:
    probe.eval()
    preds = [probe(torch.from_numpy(x[i:i + batch_size]).float().to(device)).argmax(-1).cpu().numpy()
             for i in range(0, len(x), batch_size)]
    return np.concatenate(preds).astype(np.int64)


def train_attentive_probe(x_tr, y_tr, x_val, y_val, n_classes: int, hp: dict, device: str, log_path: Path) -> dict:
    """m12a recipe per LR of hp["lrs"]: AdamW (hp wd), LambdaLR warmup (hp warmup_pct of the steps) then cosine,
    cross-entropy, hp epochs, shuffled batches of hp batch_size seeded by hp seed; keeps the epoch with the best
    validation accuracy, then the LR with the best of those (m12a select_best_lr). Returns best_val_acc, lr, state."""
    best = {"best_val_acc": -1.0, "lr": None, "state": None}
    n_tr = len(y_tr)
    bs = min(hp["batch_size"], n_tr)
    steps = -(-n_tr // bs) * hp["epochs"]
    warm = int(steps * hp["warmup_pct"])
    xt, yt = torch.from_numpy(x_tr).float(), torch.from_numpy(y_tr).long()
    with open(log_path, "w") as log_f:
        for lr in hp["lrs"]:
            torch.manual_seed(hp["seed"])
            rng = np.random.default_rng(hp["seed"])
            probe = make_attentive_probe(x_tr.shape[-1], n_classes, hp).to(device)
            opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=hp["wd"])

            def lr_lambda(step, warm=warm, steps=steps):
                if warm > 0 and step < warm:
                    return step / warm
                return 0.5 * (1.0 + np.cos(np.pi * (step - warm) / max(1, steps - warm)))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
            for epoch in range(hp["epochs"]):
                probe.train()
                idx = rng.permutation(n_tr)
                loss_sum = 0.0
                for s in range(0, n_tr, bs):
                    sub = idx[s:s + bs]
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(probe(xt[sub].to(device)), yt[sub].to(device))
                    loss.backward()
                    opt.step()
                    sched.step()
                    loss_sum += float(loss.item()) * len(sub)
                val_acc = float((probe_predict(probe, x_val, bs, device) == y_val).mean())
                log_f.write(json.dumps({"lr": lr, "epoch": epoch, "train_loss": round(loss_sum / n_tr, 6),
                                        "val_acc": round(val_acc, 6)}) + "\n")
                log_f.flush()
                if val_acc > best["best_val_acc"]:
                    best = {"best_val_acc": val_acc, "lr": lr,
                            "state": {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}}
            print(f"  action probe lr={lr:g}: last val_acc={val_acc:.4f}, best so far {best['best_val_acc']:.4f} "
                  f"(lr {best['lr']:g})")
    return best


# ── road-user probes (m12h --stage probe) ─────────────────────────────

def road_user_cross_fit(feats: np.ndarray, lab: dict, pcfg: dict) -> dict:
    """feats (N, F) float32 in labels order -> per-clip occ_l1, occ_res_l1, entry_prob (N, H), entry_brier (N, H)
    and the per-fold choices, exactly m12h run_probe's loop over utils.road_user_forecast.fit_fold."""
    n_outer = int(lab["outer_fold"].max()) + 1
    occ = np.full(lab["occ_future"].shape, np.nan)
    occ_res = np.full(lab["occ_future"].shape, np.nan)
    prob = np.full((len(feats), lab["entry"].shape[1]), np.nan)
    folds = []
    for k in range(n_outer):
        r = fit_fold(feats, lab, k, pcfg)
        occ[r["te"]], occ_res[r["te"]], prob[r["te"]] = r["occ_pred"], r["occ_res_pred"], r["entry_prob"]
        folds.append({"fold": k, "alpha": r["alpha"], "alpha_res": r["alpha_res"], "C": r["C"],
                      "at_edge": bool(r["alpha_at_edge"] or r["alpha_res_at_edge"] or any(r["C_at_edge"]))})
    if np.isnan(occ).any() or np.isnan(occ_res).any():
        raise RuntimeError("some clips got no out-of-fold occupancy prediction")
    entry = lab["entry"]
    for j in range(entry.shape[1]):
        if not np.array_equal(np.isfinite(prob[:, j]), np.isfinite(entry[:, j])):
            raise RuntimeError(f"horizon {j}: path-entry predictions and eligible clips do not line up")
    return {"occ_l1": np.abs(occ - lab["occ_future"]).mean(axis=1),
            "occ_res_l1": np.abs(occ_res - lab["occ_future"]).mean(axis=1),
            "entry_prob": prob, "entry_brier": (prob - entry) ** 2, "folds": folds}


# ── forecast skill against the token median (no predictor) ──────────

def _ridge_parts(z: np.ndarray, y: np.ndarray) -> tuple:
    zm, ym = z.mean(axis=0), y.mean(axis=0)
    u, s, vt = np.linalg.svd(z - zm, full_matrices=False)
    return zm, ym, s, vt, u.T @ (y - ym)


def _ridge_apply(parts: tuple, z: np.ndarray, alpha: float) -> np.ndarray:
    zm, ym, s, vt, uty = parts
    return ((z - zm) @ vt.T) @ ((s / (s ** 2 + alpha))[:, None] * uty) + ym


def token_median_l1(tgt: np.ndarray) -> np.ndarray:
    """(N, cells, D) -> (N,): mean |target - the clip's channel-wise median over its own cells| (the L1 a constant
    prediction reaches at best; any value between the two middle cells gives the same L1, so numpy's midpoint median
    and torch's lower median agree)."""
    t = tgt.astype(np.float32)
    return np.abs(t - np.median(t, axis=1, keepdims=True)).mean(axis=(1, 2))


def skill_cross_fit(ctx: np.ndarray, tgt: np.ndarray, lab: dict, alphas: list) -> dict:
    """ctx (N, cells, D) first-half cells, tgt (N, cells, D) second-half cells, labels order. Per outer fold of the
    labels file: inputs standardised and reduced to the training rows' span (utils.road_user_forecast), ridge alpha
    chosen by summed L1 on the inner folds, refit on the outer training rows; per clip the out-of-fold L1 over cells
    and channels, and the clip's token-median L1."""
    n = len(ctx)
    x = ctx.reshape(n, -1).astype(np.float32)
    y = tgt.reshape(n, -1).astype(np.float32)
    outer = lab["outer_fold"]
    probe_l1 = np.full(n, np.nan)
    folds = []
    for k in range(int(outer.max()) + 1):
        tr, te = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
        x_tr, x_te = standardize(x[tr], x[te])
        z_tr, z_te = row_space(x_tr, x_te)
        inner = lab["inner_fold"][k][tr]
        if (inner < 0).any():
            raise RuntimeError(f"outer fold {k}: a training clip has no inner fold")
        err = np.zeros(len(alphas))
        for j in range(int(inner.max()) + 1):
            a, b = inner != j, inner == j
            parts = _ridge_parts(z_tr[a], y[tr][a])
            err += [np.abs(_ridge_apply(parts, z_tr[b], al) - y[tr][b]).sum() for al in alphas]
        ia = int(np.argmin(err))
        pred = _ridge_apply(_ridge_parts(z_tr, y[tr]), z_te, alphas[ia])
        probe_l1[te] = np.abs(pred - y[te]).mean(axis=1)
        folds.append({"fold": k, "alpha": alphas[ia], "alpha_at_edge": ia in (0, len(alphas) - 1)})
    if np.isnan(probe_l1).any():
        raise RuntimeError("some clips got no out-of-fold skill prediction")
    return {"probe_l1": probe_l1, "median_l1": token_median_l1(tgt), "folds": folds}


def skill_interval(num: list, den: list, clusters: np.ndarray, n_boot: int, ci: float, seed: int) -> dict:
    """Skill 1 - sum(num)/sum(den) with a percentile interval over whole-video draws. One (num, den) pair: that
    encoder's skill; two pairs: skill(B) - skill(A) with both computed on the same draws (paired)."""
    w = cluster_weights(clusters, n_boot, seed)
    vals = [1.0 - (w @ a) / (w @ b) for a, b in zip(num, den)]
    pts = [1.0 - a.sum() / b.sum() for a, b in zip(num, den)]
    stat, point = (vals[0], pts[0]) if len(vals) == 1 else (vals[1] - vals[0], pts[1] - pts[0])
    lo, hi = np.quantile(stat, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"value": round(float(point), 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6),
            "ci_half": round(float(hi - lo) / 2, 6), "n_clusters": int(len(np.unique(clusters)))}


def main() -> None:
    ap = argparse.ArgumentParser(description="frozen-leaderboard yaml helpers for the shell runner")
    ap.add_argument("command", choices=["enabled"])
    ap.add_argument("--config", type=Path, required=True)
    a = ap.parse_args()
    print("\n".join(enabled_names(load_leaderboard_config(a.config))))


__all__ = ["SPEC_KEYS", "FEATURE_FIELDS", "PER_CLIP_FIELDS", "BATCH_TIER_KEYS", "LOADERS", "FrozenEncoder",
           "load_leaderboard_config", "enabled_names", "frame_index", "preprocess", "load_frozen_encoder",
           "pool_cells", "clip_outputs", "make_attentive_probe", "train_attentive_probe", "probe_predict",
           "road_user_cross_fit", "token_median_l1", "skill_cross_fit", "skill_interval", "motion_score",
           "per_clip_dispersion"]


if __name__ == "__main__":
    main()
