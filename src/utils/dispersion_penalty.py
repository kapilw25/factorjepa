"""Dispersion penalty for plan row G15 (RAW plus the fix): lambda * (D_batch - D_start)^2.

D is the M2 dispersion of the L2-normalised, mean-pooled encoder features: the mean over clips of
utils.contraction_tests.per_clip_dispersion (the squared distance of each normalised feature to the centroid
of the normalised features). That function is THE definition (G9 part 1 and the M2 contraction tests use it);
this module only imports it, so the training penalty and the evaluation measure cannot drift apart.

  D_batch  D of the student's pooled final-layer features on the current training batch, computed inside the
           motion_aux full-clip forward (utils.motion_aux_loss.run_motion_aux_step(..., pooled_loss_fn=...)),
           so the penalty costs no extra encoder pass and backpropagates in the same backward.
  D_start  D of the FROZEN starting encoder (the --init-from-ckpt weights), measured once before training as the
           mean of the per-batch D over a fixed set of training batches of the SAME batch size. The batch
           estimator of D is biased by (B - 1) / B against the all-clip value; matching the batch size gives the
           target the same bias as D_batch, so lambda = 0 has no pull and D_batch = D_start means no change.

Technique-agnostic (src/CLAUDE.md #49): tensors, modules and plain numbers in, tensors and floats out; no cfg
branching. Trainer: src/m09g_dispersion_encoder.py. Tests: tests/test_g15_dispersion.py (CPU).
Reference regularisers of the same family (feature spread kept from collapsing): VICReg variance term
(https://github.com/facebookresearch/vicreg) and the alignment/uniformity loss
(https://github.com/ssnl/align_uniform).
"""
import math
import random
from contextlib import contextmanager

import numpy as np
import torch

from utils.contraction_tests import per_clip_dispersion
from utils.gpu_batch import cuda_cleanup

_MIN_CLIPS = 2          # D of one clip is 0 by construction: a batch needs two clips to have a spread


def parse_lambda(text: str) -> float:
    """--dispersion-lambda value → float. run_train.sh passes the yaml value (dispersion.lambda) or the
    sweep's DISPERSION_SWEEP_LAMBDA. The yaml holds null until the lambda sweep has picked a value on the
    validation clips, which yaml_extract prints as 'None': refuse it, never fall back to a number."""
    if text.strip() in ("", "None", "null", "~"):
        raise ValueError(
            "dispersion.lambda is not chosen yet (null in the train yaml). Run the lambda sweep "
            "(DISPERSION_SWEEP_LAMBDA=<lambda> ./scripts/run_train.sh surgery_raw_dispersion_encoder --POC for "
            "every dispersion.sweep.lambdas value, then src/utils/dispersion_sweep.py report) and write the "
            "chosen value into dispersion.lambda before the seed runs.")
    lam = float(text)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(f"dispersion lambda must be a finite number >= 0, got {text!r}")
    return lam


def batch_dispersion(pooled: torch.Tensor) -> torch.Tensor:
    """D of a (B, D) batch of pooled features: mean of per_clip_dispersion, with autocast off and at least
    float32 (a bf16 feature from an autocast forward is promoted; float64 stays float64). Keeps the graph."""
    if pooled.dim() != 2 or pooled.shape[0] < _MIN_CLIPS:
        raise ValueError(f"batch_dispersion needs (B >= {_MIN_CLIPS}, D) pooled features, got "
                         f"{tuple(pooled.shape)}")
    with torch.autocast(device_type=pooled.device.type, enabled=False):
        return per_clip_dispersion(pooled.to(torch.promote_types(pooled.dtype, torch.float32))).mean()


def dispersion_penalty(pooled: torch.Tensor, d_start: float, lam: float) -> tuple:
    """(penalty, d_batch): penalty = lam * (D_batch - d_start)^2 with D_batch = batch_dispersion(pooled).
    Both are 0-dim tensors with the graph attached. Raises RuntimeError on a non-finite value (a zero-norm
    feature row or an overflow would otherwise poison the step silently)."""
    d_batch = batch_dispersion(pooled)
    penalty = float(lam) * (d_batch - float(d_start)) ** 2
    if not bool(torch.isfinite(penalty)):
        raise RuntimeError(f"dispersion penalty is not finite: D_batch={float(d_batch.detach())}, "
                           f"D_start={d_start}, lambda={lam}")
    return penalty, d_batch


class DispersionPenaltyTerm:
    """The penalty as a run_motion_aux_step pooled_loss_fn: called once per step, inside the motion_aux
    forward's autocast, with the student's pooled (B, D) final-layer feature (graph attached); returns the
    weighted penalty, which that step adds to the motion_aux loss for ONE backward. values() then returns the
    logged numbers. One object per training step (a second call raises)."""

    def __init__(self, d_start: float, lam: float):
        if not (math.isfinite(d_start) and d_start >= 0.0):
            raise ValueError(f"DispersionPenaltyTerm: D_start must be finite and >= 0, got {d_start}")
        if not (math.isfinite(lam) and lam >= 0.0):
            raise ValueError(f"DispersionPenaltyTerm: lambda must be finite and >= 0, got {lam}")
        self.d_start = float(d_start)
        self.lam = float(lam)
        self._d_batch = None
        self._penalty = None

    def __call__(self, pooled: torch.Tensor) -> torch.Tensor:
        if self._d_batch is not None:
            raise RuntimeError("DispersionPenaltyTerm: called twice for one step")
        penalty, d_batch = dispersion_penalty(pooled, self.d_start, self.lam)
        self._d_batch = d_batch.detach()
        self._penalty = penalty.detach()
        return penalty

    def values(self) -> dict:
        if self._d_batch is None:
            raise RuntimeError("DispersionPenaltyTerm: values() before the motion_aux forward called it, "
                               "so the penalty did not run this step")
        return {"dispersion_batch": float(self._d_batch.item()),
                "dispersion_start": self.d_start,
                "dispersion_lambda": self.lam,
                "loss_dispersion": float(self._penalty.item())}


def pooled_features(encoder, n_clips: int, get_clips, mp_cfg: dict, dtype, sizer) -> torch.Tensor:
    """(n_clips, D) float32 pooled final-layer features, no grad, in sub-batches of sizer.size.

    get_clips(i, j) returns clips i..j-1 as a (j - i, C, T, H, W) tensor on the model's device. The forward is
    the motion_aux forward of utils.motion_aux_loss.run_motion_aux_step (the D_batch side of the penalty):
    return_hierarchical switched off for the call, the last output if the model returns a list, mean over
    tokens. Train/eval mode is left as the caller set it (the V-JEPA ViT has no dropout or drop path).
    OOM: cuda_cleanup, sizer.on_oom, retry the same clips; at the minimum sub-batch raise RuntimeError."""
    base = encoder.get_base_model() if hasattr(encoder, "get_base_model") else encoder
    toggles = hasattr(base, "return_hierarchical")
    had_hier = base.return_hierarchical if toggles else None
    out = []
    i = 0
    try:
        if toggles:
            base.return_hierarchical = False
        while i < n_clips:
            j = min(i + sizer.size, n_clips)
            try:
                clips = get_clips(i, j)
                with torch.no_grad(), torch.amp.autocast(clips.device.type, enabled=mp_cfg["enabled"],
                                                         dtype=dtype):
                    feats = base(clips)
                    if isinstance(feats, (list, tuple)):
                        feats = feats[-1]
                    out.append(feats.mean(dim=1).float())
            except torch.cuda.OutOfMemoryError:
                cuda_cleanup()
                if not sizer.on_oom():
                    raise RuntimeError(f"pooled_features: OOM at the minimum sub-batch {sizer.size} "
                                       f"(clips {i}..{j - 1})") from None
                continue
            sizer.after_batch_success()
            i = j
    finally:
        if toggles:
            base.return_hierarchical = had_hier
    if not out:
        raise RuntimeError("pooled_features: no clips")
    return torch.cat(out, dim=0)


def start_dispersion(encoder, batches, mp_cfg: dict, dtype, sizer) -> dict:
    """D_start of the (frozen) encoder: mean of batch_dispersion over `batches`, an iterable of
    (B, C, T, H, W) tensors on the model's device, consumed one batch at a time (a POC batch is a few GB).
    Every batch must have the same B (the training batch size: the bias of the batch estimator depends on it).
    Also reports D over all clips pooled together (the all-clip value G9 reports), for reference only."""
    per_batch, sizes, pooled_all = [], [], []
    for clips in batches:
        p = pooled_features(encoder, clips.shape[0], lambda i, j, c=clips: c[i:j], mp_cfg, dtype, sizer)
        per_batch.append(float(batch_dispersion(p).item()))
        sizes.append(int(clips.shape[0]))
        pooled_all.append(p.cpu())
    if not per_batch:
        raise RuntimeError("start_dispersion: no batches")
    if len(set(sizes)) != 1:
        raise RuntimeError(f"start_dispersion: batches of different sizes {sorted(set(sizes))}; the batch "
                           f"estimator of D needs one batch size")
    return {"d_start": float(np.mean(per_batch)),
            "d_start_per_batch": per_batch,
            "n_batches": len(per_batch),
            "batch_size": sizes[0],
            "n_clips": int(sum(sizes)),
            "d_all_clips": float(batch_dispersion(torch.cat(pooled_all, dim=0)).item())}


def clip_list_dispersion(encoder, clip_list: list, device, mp_cfg: dict, dtype, sizer) -> dict:
    """{"d", "n", "per_clip"}: D over every clip of a probe list [(clip_key, tags, tensor[T, C, H, W]), ...]
    (the utils.training.build_probe_clips format), all clips pooled together as in G9; per_clip is the float64
    numpy vector of per_clip_dispersion (for the bootstrap CI), d its mean. Clips are stacked, moved to
    `device` in the model's parameter dtype and permuted to (B, C, T, H, W) one sub-batch at a time."""
    if len(clip_list) < _MIN_CLIPS:
        raise ValueError(f"clip_list_dispersion needs >= {_MIN_CLIPS} clips, got {len(clip_list)}")
    param_dtype = next(encoder.parameters()).dtype

    def _get(i, j):
        x = torch.stack([c[2] for c in clip_list[i:j]])
        return x.to(device, dtype=param_dtype, non_blocking=True).permute(0, 2, 1, 3, 4).contiguous()

    pooled = pooled_features(encoder, len(clip_list), _get, mp_cfg, dtype, sizer)
    with torch.autocast(device_type=pooled.device.type, enabled=False):
        per_clip = per_clip_dispersion(pooled.float()).double().cpu().numpy()
    if not np.isfinite(per_clip).all():
        raise RuntimeError("clip_list_dispersion: non-finite per-clip dispersion (a zero-norm pooled feature?)")
    return {"d": float(per_clip.mean()), "n": int(per_clip.shape[0]), "per_clip": per_clip}


@contextmanager
def seeded_rng(seed: int):
    """Seed python, numpy and torch (CPU and every visible CUDA device, as torch.manual_seed does) for the
    block, then restore every prior state. The fixed D_start batches are drawn inside it, so measuring D_start
    consumes none of the training RNG streams: the data order and masks of RAW plus the penalty stay RAW's."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def seed_start_worker(seed: int, worker_id: int) -> None:
    """worker_init_fn of the one-worker spawn DataLoader that draws the fixed D_start batches. Seeds python,
    numpy and torch with the start seed as seeded_rng does, right before the worker iterates, so the batches
    depend on the seed alone (StreamingFactorDataset's own rng uses base_seed and worker 0 of 1, as in-process).
    Why a spawned worker (Wed Dec 9 2026): decoding in the trainer's own process left fork-unsafe state behind,
    and the stage-0 loader's 20 forked workers then waited forever on an inherited lock (each worker one thread
    in futex_do_wait, step 0 of 21 for 2 h 40 min on the POC lambda=0 sweep run). Partial-applied over seed."""
    if worker_id != 0:
        raise RuntimeError(f"seed_start_worker: the D_start loader has one worker, got worker_id={worker_id}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
