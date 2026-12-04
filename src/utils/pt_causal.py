"""Metric #2 — Causal Future-Block prediction (predictor latent-L1).

Mask the FUTURE temporal half only (m_pred = slots [Tp/2, Tp)) and predict it from the PAST
half (m_enc = slots [0, Tp/2)). Strictly causal — orthogonal to future_mse's random spacetime
mask (direction-agnostic). Per-clip mean-L1; LOWER = better causal prediction.
Gold: Arrow-of-Time (Wei CVPR18); V-JEPA causal masking.

N27 (Dec 3 2026): compute_steps also returns the per-clip L1 of each predicted future slot (a horizon curve
from one causal forward: slot Tp/2 is 1 slot after the context, slot Tp-1 is Tp/2 slots after). compute is
compute_steps' first element, the unchanged mean over all predicted tokens.

GPU-VALIDATION REQUIRED post-eval (§3.1) — predicting a full temporal half is a larger m_pred
than future_mse's small blocks; confirm the predictor handles it + tune if OOM.
"""
import numpy as np

from utils.predictor_eval import (
    expand_mask, masked_predict_l1, temporal_token_idx, to_pixel, token_grid,
)

STEP_REDUCTION = ("per_clip_causal = mean over all predicted tokens = steps.mean(axis=1) up to float32 summation "
                  "order (every future slot has the same token count); steps[:, j] = L1 of future slot Tp/2 + j "
                  "from the same forward")


def step_axes(num_frames) -> list:
    """[{name, values}] of compute_steps' step array after the clip axis (1 slot = tubelet_size frames)."""
    Tp, _, _, _ = token_grid(num_frames)
    half = Tp // 2
    return [{"name": "slots_after_context", "values": list(range(1, Tp - half + 1))}]


def _forward(encoder, predictor, batch, num_frames, h_full):
    """The causal forward shared by compute and compute_steps → (l1 (B,), out, h_target, n_future_slots, S)."""
    Tp, _, _, S = token_grid(num_frames)
    half = Tp // 2
    pixel = to_pixel(batch)
    b = pixel.shape[0]
    m_enc = expand_mask(temporal_token_idx(num_frames, range(0, half)), b)
    m_pred = expand_mask(temporal_token_idx(num_frames, range(half, Tp)), b)
    l1, out, h_target = masked_predict_l1(encoder, predictor, pixel, m_enc, m_pred, h_full=h_full)
    return l1, out, h_target, Tp - half, S


def compute_steps(encoder, predictor, batch, num_frames, h_full=None) -> tuple:
    """batch (B,T,3,H,W) cpu → (per-clip causal-future L1 (B,), per-clip L1 per future slot (B, Tp - Tp/2)).

    The per-slot split reads the same (out, h_target) whose mean is the per-clip L1: m_pred lists the future
    slots slot-major (temporal_token_idx: index t*S + j), apply_masks gathers the targets in that order and the
    predictor returns its outputs in m_pred order (the alignment the L1 itself relies on), so tokens
    [j*S, (j+1)*S) of both tensors are future slot half + j.

    h_full: optional batch-shared full_target_h(encoder, pixel) (m12e --metric all reuses one encode across
    metrics; bit-identical). None → masked_predict_l1 encodes internally (current path)."""
    l1, out, h_target, n_slots, S = _forward(encoder, predictor, batch, num_frames, h_full)
    if out.shape[1] != n_slots * S:
        raise ValueError(f"causal: {out.shape[1]} predicted tokens != {n_slots} future slots x {S}")
    per_slot = (out.float() - h_target.float()).abs().reshape(out.shape[0], n_slots, S, -1).mean(dim=(2, 3))
    return l1, per_slot.cpu().numpy().astype(np.float32)


def compute(encoder, predictor, batch, num_frames, h_full=None) -> "np.ndarray":
    """batch (B,T,3,H,W) cpu → per-clip causal-future L1 (B,).

    h_full: see compute_steps. None → masked_predict_l1 encodes internally (current path)."""
    return _forward(encoder, predictor, batch, num_frames, h_full)[0]
