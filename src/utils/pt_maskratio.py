"""Metric #5 — Mask-Ratio Robustness (predictor latent-L1).

Sweep the fraction of tokens hidden (mask ratio r ∈ {0.3,0.5,0.7,0.9}); per-clip OLS slope of
L1-vs-r = graceful degradation under sparse context (orthogonal to horizon: it's how MUCH
context, not how far ahead). A deterministic random partition (fixed seed) is reused across all
clips/batches so the only thing varying is r. Gold: VideoMAE high-masking-ratio robustness
(Tong 2022); MAE-ST (Feichtenhofer 2022).

N27 (Dec 3 2026): compute_steps also returns the per-clip L1 at each ratio (the curve behind the slope);
compute is compute_steps' first element, so the saved slope is unchanged.

GPU-VALIDATION REQUIRED post-eval (§3.1).
"""
import numpy as np
import torch

from utils.predictor_eval import (
    PT_MASK_RATIOS, PT_SEED, expand_mask, full_target_h, masked_predict_l1, perclip_slope,
    to_pixel, token_grid,
)

STEP_REDUCTION = ("per_clip_maskratio = utils.predictor_eval.perclip_slope(steps, axes[0].values): OLS slope of "
                  "the per-clip L1 against the mask ratio; steps[:, j] = L1 on the round(N*r_j) hidden tokens of "
                  "one fixed seeded token permutation")


def step_axes(num_frames) -> list:
    """[{name, values}] of compute_steps' step array after the clip axis."""
    return [{"name": "mask_ratio", "values": [float(r) for r in PT_MASK_RATIOS]}]


def compute_steps(encoder, predictor, batch, num_frames, h_full=None) -> tuple:
    """batch (B,T,3,H,W) cpu → (per-clip slope of L1 vs mask-ratio (B,), per-clip L1 per ratio (B, n_ratios)).

    h_full: optional batch-shared full_target_h(encoder, pixel) — when m12e runs --metric all it computes
    the mask-independent encode ONCE and passes it here so the 5 shareable metrics reuse it (bit-identical;
    full_target_h is a deterministic eval/no_grad forward). None → compute per-metric (current path)."""
    Tp, _, _, S = token_grid(num_frames)
    n_tok = Tp * S
    pixel = to_pixel(batch)
    b = pixel.shape[0]
    g = torch.Generator().manual_seed(PT_SEED)
    perm = torch.randperm(n_tok, generator=g)        # fixed partition, shared across clips
    if h_full is None:                               # iter19: reuse a batch-shared h across metrics if passed
        h_full = full_target_h(encoder, pixel)       # h-memo: one target encode reused across all r (None when off)
    cols = []
    for r in PT_MASK_RATIOS:
        k = max(1, int(round(n_tok * r)))            # # predicted (masked) tokens
        pred_idx = perm[:k].sort().values
        enc_idx = perm[k:].sort().values
        m_pred = expand_mask(pred_idx, b)
        m_enc = expand_mask(enc_idx, b)
        l1, _, _ = masked_predict_l1(encoder, predictor, pixel, m_enc, m_pred, h_full=h_full)
        cols.append(l1)
    L = np.stack(cols, axis=1)                       # (B, n_ratios)
    return perclip_slope(L, PT_MASK_RATIOS), L       # (B,), (B, n_ratios)


def compute(encoder, predictor, batch, num_frames, h_full=None) -> np.ndarray:
    """batch (B,T,3,H,W) cpu → per-clip slope of L1 vs mask-ratio (B,).

    h_full: see compute_steps. None → compute per-metric (current path)."""
    return compute_steps(encoder, predictor, batch, num_frames, h_full)[0]
