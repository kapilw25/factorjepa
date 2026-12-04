"""Metric #4 — Teacher-vs-Free-run Gap (predictor latent-L1). ★ top surgery-win bet.

Run the rollout twice — teacher-forced (REAL context re-encoded each step) vs free-running
(the predictor's OWN predicted context) — and take the per-clip gap (free − teacher) averaged
over horizons = EXPOSURE BIAS: how much error inflates when the predictor must consume its own
mistakes. LOWER gap = recovers better / less compounding. Orthogonal to raw drift (#1 measures
the free-run growth rate; this ISOLATES the free-vs-teacher difference).
Gold: Scheduled Sampling (Bengio '15); BAgger (2025).

N27 (Dec 3 2026): compute_steps also returns both per-horizon curves; compute is its first element.

GPU-VALIDATION REQUIRED post-eval (§3.1).
"""
import numpy as np

from utils.predictor_eval import full_target_h, rollout_l1_per_horizon, to_pixel, token_grid

STEP_REDUCTION = ("per_clip_teacher_free = mean over axes[1] of (steps[:, 0, :] - steps[:, 1, :]): free-running "
                  "minus teacher-forced L1 per horizon, averaged over horizons")


def step_axes(num_frames) -> list:
    """[{name, values}] of compute_steps' step array after the clip axis (1 slot = tubelet_size frames)."""
    Tp, _, _, _ = token_grid(num_frames)
    return [{"name": "rollout", "values": ["free_running", "teacher_forced"]},
            {"name": "horizon_slots", "values": list(range(1, Tp))}]


def compute_steps(encoder, predictor, batch, num_frames, h_full=None) -> tuple:
    """batch (B,T,3,H,W) cpu → (per-clip mean(free − teacher) gap (B,), per-clip curves (B, 2, Tp-1)) with
    curves[:, 0] the free-running and curves[:, 1] the teacher-forced L1 per horizon.

    h_full: optional batch-shared full_target_h (m12e --metric all reuses one encode; bit-identical).
    None → compute per-metric (current path)."""
    pixel = to_pixel(batch)
    if h_full is None:                       # iter19: reuse a batch-shared h across metrics if passed
        h_full = full_target_h(encoder, pixel)  # h-memo: free + teacher rollouts share one target encode (None when off)
    free = rollout_l1_per_horizon(encoder, predictor, pixel, num_frames, free_running=True, h_full=h_full)
    teach = rollout_l1_per_horizon(encoder, predictor, pixel, num_frames, free_running=False, h_full=h_full)
    return (free - teach).mean(axis=1), np.stack([free, teach], axis=1)


def compute(encoder, predictor, batch, num_frames, h_full=None) -> np.ndarray:
    """batch (B,T,3,H,W) cpu → per-clip mean(free − teacher) gap over horizons (B,).

    h_full: see compute_steps. None → compute per-metric (current path)."""
    return compute_steps(encoder, predictor, batch, num_frames, h_full)[0]
