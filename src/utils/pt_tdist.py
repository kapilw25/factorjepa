"""Metric #3 — Temporal-Distance scaling (predictor latent-L1).

SINGLE-SHOT (not iterated): from a fixed 1-slot context (slot 0), predict the token slot at
increasing temporal offset Δt ∈ {1,2,4,8}; per-clip OLS slope of L1-vs-Δt = the predictability
horizon (how fast single-shot prediction degrades with temporal distance). Orthogonal to #1
rollout (which iterates / compounds). Gold: CPC long-horizon dependency (van den Oord 2018).

N27 (Dec 3 2026): compute_steps also returns the per-clip L1 at each Δt (the horizon curve behind the slope);
compute is compute_steps' first element, so the saved slope is unchanged.

GPU-VALIDATION REQUIRED post-eval (§3.1).
"""
import numpy as np

from utils.predictor_eval import (
    PT_DELTAS, expand_mask, full_target_h, masked_predict_l1, perclip_slope, temporal_token_idx,
    to_pixel, token_grid,
)

_MIN_SWEEP_POINTS = 2   # iter18 W7: slope needs ≥2 Δt points
_CTX_SLOT = 0           # the fixed 1-slot context (temporal slot 0)
STEP_REDUCTION = ("per_clip_tdist = utils.predictor_eval.perclip_slope(steps, axes[0].values): OLS slope of the "
                  "per-clip L1 against Δt; steps[:, j] = L1 of predicting temporal slot Δt_j from slot 0 alone")


def _valid_deltas(num_frames) -> list:
    """The Δt sweep (pipeline.yaml probe.predictor_temporal.deltas) that fits in the clip's temporal slots."""
    Tp, _, _, _ = token_grid(num_frames)
    deltas = [d for d in PT_DELTAS if _CTX_SLOT + d < Tp]
    if len(deltas) < _MIN_SWEEP_POINTS:
        raise ValueError(f"tdist needs ≥2 valid Δt for a slope; Tp={Tp} gave {deltas}")
    return deltas


def step_axes(num_frames) -> list:
    """[{name, values}] of compute_steps' step array after the clip axis (1 slot = tubelet_size frames)."""
    return [{"name": "delta_t_slots", "values": [int(d) for d in _valid_deltas(num_frames)]}]


def compute_steps(encoder, predictor, batch, num_frames, h_full=None) -> tuple:
    """batch (B,T,3,H,W) cpu → (per-clip slope of L1 vs Δt (B,), per-clip L1 per Δt (B, n_deltas)).

    h_full: optional batch-shared full_target_h (m12e --metric all reuses one encode across metrics;
    bit-identical). None → compute per-metric (current path)."""
    deltas = _valid_deltas(num_frames)
    pixel = to_pixel(batch)
    b = pixel.shape[0]
    m_enc = expand_mask(temporal_token_idx(num_frames, [_CTX_SLOT]), b)
    if h_full is None:                       # iter19: reuse a batch-shared h across metrics if passed
        h_full = full_target_h(encoder, pixel)  # h-memo: one target encode reused across all Δt (None when off)
    cols = []
    for d in deltas:
        m_pred = expand_mask(temporal_token_idx(num_frames, [_CTX_SLOT + d]), b)
        l1, _, _ = masked_predict_l1(encoder, predictor, pixel, m_enc, m_pred, h_full=h_full)
        cols.append(l1)
    L = np.stack(cols, axis=1)                       # (B, n_deltas)
    return perclip_slope(L, deltas), L               # (B,), (B, n_deltas)


def compute(encoder, predictor, batch, num_frames, h_full=None) -> np.ndarray:
    """batch (B,T,3,H,W) cpu → per-clip slope of L1 vs Δt (B,). Higher slope = faster decay.

    h_full: optional batch-shared full_target_h (m12e --metric all reuses one encode across metrics;
    bit-identical). None → compute per-metric (current path)."""
    return compute_steps(encoder, predictor, batch, num_frames, h_full)[0]
