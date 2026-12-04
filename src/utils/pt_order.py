"""Metric #6 — Temporal-Order Sensitivity (predictor latent-L1).

Predict the LAST temporal slot from all earlier slots, twice: once with frames in correct
temporal order, once with the frames temporally SHUFFLED (same mask positions). Per-clip
ΔL1 = shuffled_L1 − ordered_L1 = how much the predictor RELIES on correct temporal order
(>0 → order-dependent; ~0 → order-blind). Discriminative-temporal, orthogonal to MSE.
Gold: Shuffle&Learn (Misra ECCV16); arrow-of-time insensitivity studies.

N27 (Dec 3 2026): compute_steps also returns both L1s; compute is its first element.

GPU-VALIDATION REQUIRED post-eval (§3.1).
"""
import numpy as np
import torch

from utils.predictor_eval import (
    PT_SEED, expand_mask, masked_predict_l1, temporal_token_idx, to_pixel, token_grid,
)

STEP_REDUCTION = "per_clip_order = steps[:, 1] - steps[:, 0]: shuffled minus ordered L1 of the last slot"


def step_axes(num_frames) -> list:
    """[{name, values}] of compute_steps' step array after the clip axis."""
    return [{"name": "frame_order", "values": ["ordered", "shuffled"]}]


def compute_steps(encoder, predictor, batch, num_frames) -> tuple:
    """batch (B,T,3,H,W) cpu → (per-clip ΔL1 shuffled − ordered (B,), per-clip [ordered, shuffled] L1 (B, 2))."""
    Tp, _, _, _ = token_grid(num_frames)
    pixel = to_pixel(batch)
    b = pixel.shape[0]
    m_enc = expand_mask(temporal_token_idx(num_frames, range(0, Tp - 1)), b)
    m_pred = expand_mask(temporal_token_idx(num_frames, [Tp - 1]), b)

    l1_ord, _, _ = masked_predict_l1(encoder, predictor, pixel, m_enc, m_pred)

    # Shuffle the temporal frame order (axis=2 of pixel (B,3,T,H,W)); fixed perm for determinism.
    g = torch.Generator().manual_seed(PT_SEED)
    perm_t = torch.randperm(pixel.shape[2], generator=g)
    pixel_sh = pixel[:, :, perm_t, :, :].contiguous()
    l1_sh, _, _ = masked_predict_l1(encoder, predictor, pixel_sh, m_enc, m_pred)

    return l1_sh - l1_ord, np.stack([l1_ord, l1_sh], axis=1)


def compute(encoder, predictor, batch, num_frames) -> "np.ndarray":
    """batch (B,T,3,H,W) cpu → per-clip ΔL1 (shuffled − ordered) (B,)."""
    return compute_steps(encoder, predictor, batch, num_frames)[0]
