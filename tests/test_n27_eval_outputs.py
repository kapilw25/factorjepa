"""Self-contained CPU tests for plan row N27 (eval outputs for the G6 eval-only pass):

  1. m12e per-step errors: every utils/pt_*.compute_steps returns the SAME per-clip values as the pre-N27
     compute body (frozen copies below, byte-identical arrays) and a per-step array whose documented
     reduction (STEP_REDUCTION) gives those values back; step_axes matches the step array's shape; the m12e
     writer saves a loadable npz (allow_pickle=False).
  2. m12d M2 per-clip outputs: utils.predictor_eval.m2_token_stats against a NumPy reference of each
     definition (squared error, population-std spreads, token-median L1 with NumPy's midpoint median, which
     attains the same minimal L1 as torch's lower median), read-only on its inputs.
  3. m12d byte parity: the new _flush_batch_forward with M2 on and with M2 off, and a frozen copy of the
     pre-N27 _flush_batch_forward, give identical per-clip L1 lists and keys on a tiny synthetic batch
     (sub-batched by the sizer, deterministic mask stream), and _save_mse_ckpt keeps its old payload when M2 is
     off.

What only a GPU run can check: the real V-JEPA encoder/predictor (here a toy encoder/predictor with the same
call signatures and token layout), bf16 kernels, the real V-JEPA _MaskGenerator, the DecodeFeeder clip order
and AdaptiveBatchSizer OOM trajectory (m12d's mask draw is per batch, so a rerun pairs new masks with clips;
pair M2 outputs with the L1 of the same run), and wall time / memory of the extra per-clip statistics.

Toy model only: the CUDA-bound helpers (to_pixel, expand_mask, apply_masks) are replaced by CPU versions
with the same index semantics. PyAV is not needed; when it is missing (CPU devbox) an import-only `av` stub
is registered so `import m12d_future_mse` / `import m12e_predictor_temporal` succeed. No video is decoded.

USAGE (repo root, any venv with torch + numpy + yaml):
    set -o pipefail; python -u tests/test_n27_eval_outputs.py 2>&1 | tee logs/test_n27_eval_outputs_$(date +%Y%m%d_%H%M%S).log
"""
import importlib
import json
import sys
import tempfile
import traceback
import types
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
try:
    import av  # noqa: F401
except ImportError:
    sys.modules["av"] = types.ModuleType("av")

import utils.predictor_eval as pe  # noqa: E402
from utils import pt_causal, pt_maskratio, pt_order, pt_rollout, pt_tdist, pt_teacher_free  # noqa: E402
from utils.checkpoint import save_npz_checkpoint  # noqa: E402

NUM_FRAMES = 16          # Tp = 8 temporal slots of S = 576 tokens at crop 384 / patch 16 / tubelet 2
B = 3
PT_MODULES = {"rollout": pt_rollout, "causal": pt_causal, "tdist": pt_tdist,
              "teacher_free": pt_teacher_free, "maskratio": pt_maskratio, "order": pt_order}


# ── CPU stand-ins for the CUDA helpers (same index semantics) ─────────────

def cpu_to_pixel(batch):
    """(B,T,3,H,W) → (B,3,T,H,W) float32 on CPU (to_pixel moves to cuda bf16)."""
    return batch.to(dtype=torch.float32).permute(0, 2, 1, 3, 4).contiguous()


def cpu_expand_mask(idx, b):
    return idx.unsqueeze(0).expand(b, -1).contiguous()


def cpu_apply_masks(x, masks):
    """V-JEPA src/masks/utils.apply_masks: gather the token rows listed in each mask, concat on the batch axis."""
    out = []
    for m in masks:
        keep = m.unsqueeze(-1).repeat(1, 1, x.size(-1))
        out.append(torch.gather(x, dim=1, index=keep))
    return torch.cat(out, dim=0)


for _mod in (pe, *PT_MODULES.values()):
    if hasattr(_mod, "to_pixel"):
        _mod.to_pixel = cpu_to_pixel
    if hasattr(_mod, "expand_mask"):
        _mod.expand_mask = cpu_expand_mask
pe.get_apply_masks = lambda: cpu_apply_masks
pe.cuda_cleanup = lambda: None


class ToyEncoder:
    """pixel (B,3,T,H,W) → [tokens_a, tokens_b] (B, N, 4) each (a 2-entry 'hierarchical' output); with masks,
    only the listed token rows. Token values depend on the pixels and the token position."""

    def __init__(self, seed=0, d=4):
        tp, hp, wp, s = pe.token_grid(NUM_FRAMES)
        g = torch.Generator().manual_seed(seed)
        self.w1, self.w2 = torch.randn(3, d, generator=g), torch.randn(3, d, generator=g)
        self.pos = 0.3 * torch.randn(tp * s, d, generator=g)

    def __call__(self, pixel, masks=None):
        b, c, t, h, w = pixel.shape
        p, tb = pe.PATCH_SIZE, pe.TUBELET_SIZE
        x = pixel.reshape(b, c, t // tb, tb, h // p, p, w // p, p).mean(dim=(3, 5, 7))
        tok = x.permute(0, 2, 3, 4, 1).reshape(b, -1, c)
        h1, h2 = torch.tanh(tok @ self.w1 + self.pos), torch.sin(3.0 * tok @ self.w2)
        if masks is not None:
            h1, h2 = cpu_apply_masks(h1, masks), cpu_apply_masks(h2, masks)
        return [h1, h2]


class ToyPredictor:
    """(z, [m_enc], [m_pred]) → (out (B, n_pred, 8), z): a context summary plus a per-position embedding."""

    def __init__(self, seed=1, dcat=8):
        tp, _, _, s = pe.token_grid(NUM_FRAMES)
        g = torch.Generator().manual_seed(seed)
        self.pos = 0.5 * torch.randn(tp * s, dcat, generator=g)
        self.w = 0.4 * torch.randn(dcat, dcat, generator=g)

    def __call__(self, z, masks_x, masks_y, mask_index=0):
        ctx = z.float().mean(dim=1, keepdim=True)
        return torch.tanh(ctx @ self.w) + self.pos[masks_y[0]], z


def _batch(seed=7, b=B):
    g = torch.Generator().manual_seed(seed)
    crop = pe.CROP
    return torch.rand(b, NUM_FRAMES, 3, crop, crop, generator=g)


ENC, PRED = ToyEncoder(), ToyPredictor()


# ── frozen copies of the pre-N27 compute bodies (git HEAD 76e76fba, utils/pt_*.py) ──

def ref_tdist(encoder, predictor, batch, num_frames, h_full=None):
    Tp, _, _, _ = pe.token_grid(num_frames)
    ctx = 0
    deltas = [d for d in pe.PT_DELTAS if ctx + d < Tp]
    pixel = cpu_to_pixel(batch)
    b = pixel.shape[0]
    m_enc = cpu_expand_mask(pe.temporal_token_idx(num_frames, [ctx]), b)
    if h_full is None:
        h_full = pe.full_target_h(encoder, pixel)
    cols = []
    for d in deltas:
        m_pred = cpu_expand_mask(pe.temporal_token_idx(num_frames, [ctx + d]), b)
        l1, _, _ = pe.masked_predict_l1(encoder, predictor, pixel, m_enc, m_pred, h_full=h_full)
        cols.append(l1)
    return pe.perclip_slope(np.stack(cols, axis=1), deltas)


def ref_causal(encoder, predictor, batch, num_frames, h_full=None):
    Tp, _, _, _ = pe.token_grid(num_frames)
    half = Tp // 2
    pixel = cpu_to_pixel(batch)
    b = pixel.shape[0]
    m_enc = cpu_expand_mask(pe.temporal_token_idx(num_frames, range(0, half)), b)
    m_pred = cpu_expand_mask(pe.temporal_token_idx(num_frames, range(half, Tp)), b)
    l1, _, _ = pe.masked_predict_l1(encoder, predictor, pixel, m_enc, m_pred, h_full=h_full)
    return l1


def ref_maskratio(encoder, predictor, batch, num_frames, h_full=None):
    Tp, _, _, S = pe.token_grid(num_frames)
    n_tok = Tp * S
    pixel = cpu_to_pixel(batch)
    b = pixel.shape[0]
    g = torch.Generator().manual_seed(pe.PT_SEED)
    perm = torch.randperm(n_tok, generator=g)
    if h_full is None:
        h_full = pe.full_target_h(encoder, pixel)
    cols = []
    for r in pe.PT_MASK_RATIOS:
        k = max(1, int(round(n_tok * r)))
        m_pred = cpu_expand_mask(perm[:k].sort().values, b)
        m_enc = cpu_expand_mask(perm[k:].sort().values, b)
        l1, _, _ = pe.masked_predict_l1(encoder, predictor, pixel, m_enc, m_pred, h_full=h_full)
        cols.append(l1)
    return pe.perclip_slope(np.stack(cols, axis=1), pe.PT_MASK_RATIOS)


def ref_rollout(encoder, predictor, batch, num_frames, h_full=None):
    pixel = cpu_to_pixel(batch)
    L = pe.rollout_l1_per_horizon(encoder, predictor, pixel, num_frames, free_running=True, h_full=h_full)
    return pe.perclip_slope(L, list(range(1, L.shape[1] + 1)))


def ref_teacher_free(encoder, predictor, batch, num_frames, h_full=None):
    pixel = cpu_to_pixel(batch)
    if h_full is None:
        h_full = pe.full_target_h(encoder, pixel)
    free = pe.rollout_l1_per_horizon(encoder, predictor, pixel, num_frames, free_running=True, h_full=h_full)
    teach = pe.rollout_l1_per_horizon(encoder, predictor, pixel, num_frames, free_running=False, h_full=h_full)
    return (free - teach).mean(axis=1)


def ref_order(encoder, predictor, batch, num_frames):
    Tp, _, _, _ = pe.token_grid(num_frames)
    pixel = cpu_to_pixel(batch)
    b = pixel.shape[0]
    m_enc = cpu_expand_mask(pe.temporal_token_idx(num_frames, range(0, Tp - 1)), b)
    m_pred = cpu_expand_mask(pe.temporal_token_idx(num_frames, [Tp - 1]), b)
    l1_ord, _, _ = pe.masked_predict_l1(encoder, predictor, pixel, m_enc, m_pred)
    g = torch.Generator().manual_seed(pe.PT_SEED)
    perm_t = torch.randperm(pixel.shape[2], generator=g)
    l1_sh, _, _ = pe.masked_predict_l1(encoder, predictor, pixel[:, :, perm_t].contiguous(), m_enc, m_pred)
    return l1_sh - l1_ord


REFS = {"rollout": ref_rollout, "causal": ref_causal, "tdist": ref_tdist,
        "teacher_free": ref_teacher_free, "maskratio": ref_maskratio, "order": ref_order}


def _call(fn, metric, batch, h_full):
    if metric == "order":                    # order takes no h_full (m12e passes None for it)
        return fn(ENC, PRED, batch, NUM_FRAMES)
    return fn(ENC, PRED, batch, NUM_FRAMES, h_full)


def _shared_h(batch):
    h = ENC(cpu_to_pixel(batch))
    return torch.cat(list(h), dim=-1)


# ── 1. m12e per-step errors ───────────────────────────────────────────────

def test_compute_is_byte_identical_to_pre_n27_body():
    """compute and compute_steps()[0] == the frozen pre-N27 body, bitwise and same dtype, with and without
    the batch-shared h (m12e --metric all path)."""
    batch = _batch()
    for metric, mod in PT_MODULES.items():
        for h in (None, _shared_h(batch)):
            ref = _call(REFS[metric], metric, batch, h)
            new = _call(mod.compute, metric, batch, h)
            vals, _ = _call(mod.compute_steps, metric, batch, h)
            for got, label in ((new, "compute"), (vals, "compute_steps[0]")):
                assert got.dtype == ref.dtype, f"{metric} {label}: dtype {got.dtype} != {ref.dtype}"
                assert np.array_equal(got, ref), f"{metric} {label}: values differ from the pre-N27 body"


def test_steps_reduce_to_saved_value():
    """The documented reduction of each step array gives the saved per-clip value back."""
    batch = _batch(seed=11)
    for metric, mod in PT_MODULES.items():
        vals, steps = _call(mod.compute_steps, metric, batch, None)
        axes = mod.step_axes(NUM_FRAMES)
        assert steps.shape == (B, *[len(a["values"]) for a in axes]), f"{metric}: {steps.shape} vs {axes}"
        assert steps.dtype == np.float32, f"{metric}: steps dtype {steps.dtype}"
        if metric in ("tdist", "maskratio", "rollout"):
            assert np.array_equal(pe.perclip_slope(steps, axes[0]["values"]), vals), metric
        elif metric == "teacher_free":
            assert np.array_equal((steps[:, 0] - steps[:, 1]).mean(axis=1), vals)
        elif metric == "order":
            assert np.array_equal(steps[:, 1] - steps[:, 0], vals)
        else:   # causal: mean of equal-size slot means == overall mean up to float32 summation order
            assert np.allclose(steps.mean(axis=1), vals, rtol=1e-6, atol=1e-7), (steps.mean(axis=1), vals)
        assert isinstance(mod.STEP_REDUCTION, str) and mod.STEP_REDUCTION


def test_tdist_axis_is_the_valid_delta_sweep():
    """At 16 frames (8 slots) Δt=8 does not fit after slot 0, so the curve has the yaml deltas that do."""
    tp = pe.token_grid(NUM_FRAMES)[0]
    want = [d for d in pe.PT_DELTAS if d < tp]
    assert pt_tdist.step_axes(NUM_FRAMES)[0]["values"] == want
    assert pt_rollout.step_axes(NUM_FRAMES)[0]["values"] == list(range(1, tp))
    assert pt_causal.step_axes(NUM_FRAMES)[0]["values"] == list(range(1, tp - tp // 2 + 1))


def test_causal_slots_match_brute_force():
    """steps[:, j] = mean |out - h| over the S tokens of future slot Tp/2 + j, recomputed independently."""
    batch = _batch(seed=5)
    _, steps = pt_causal.compute_steps(ENC, PRED, batch, NUM_FRAMES)
    tp, _, _, s = pe.token_grid(NUM_FRAMES)
    half = tp // 2
    pixel = cpu_to_pixel(batch)
    h = torch.cat(ENC(pixel), dim=-1)
    m_enc = cpu_expand_mask(pe.temporal_token_idx(NUM_FRAMES, range(0, half)), B)
    z = torch.cat(ENC(pixel, masks=[m_enc]), dim=-1)
    for j, t in enumerate(range(half, tp)):
        idx = pe.temporal_token_idx(NUM_FRAMES, [t])
        out = PRED(z, [m_enc], [cpu_expand_mask(idx, B)])[0]
        want = (out - h[:, idx]).abs().mean(dim=(1, 2)).numpy()
        assert np.allclose(steps[:, j], want, rtol=1e-6, atol=1e-7), (j, steps[:, j], want)


def test_safe_metric_halves_tuple_outputs():
    """On OOM, safe_metric halves the clip batch and concatenates both tuple elements in clip order."""
    batch = _batch(seed=3, b=4)
    full_vals, full_steps = pt_tdist.compute_steps(ENC, PRED, batch, NUM_FRAMES)
    calls = []

    def oom_above_one(enc, pred, bt, nf):
        calls.append(bt.shape[0])
        if bt.shape[0] > 1:
            raise torch.cuda.OutOfMemoryError("synthetic")
        return pt_tdist.compute_steps(enc, pred, bt, nf)

    vals, steps = pe.safe_metric(oom_above_one, ENC, PRED, batch, NUM_FRAMES)
    assert calls[0] == 4 and 1 in calls
    assert np.array_equal(vals, full_vals) and np.array_equal(steps, full_steps)
    single = pe.safe_metric(lambda e, p, bt, nf: pt_tdist.compute(e, p, bt, nf), ENC, PRED, batch, NUM_FRAMES)
    assert isinstance(single, np.ndarray) and np.array_equal(single, full_vals)


def test_m12e_steps_npz_roundtrip_and_shape_guard():
    m12e = importlib.import_module("m12e_predictor_temporal")
    assert isinstance(m12e.SAVE_STEPS, bool)
    assert set(m12e.STEP_MODULES) == set(m12e.METRICS)
    batch = _batch(seed=9)
    keys = [f"tier1/city/walking/vid{i}/vid{i}-00{i}.mp4" for i in range(B)]
    with tempfile.TemporaryDirectory() as tmp:
        for metric, mod in PT_MODULES.items():
            _, steps = _call(mod.compute_steps, metric, batch, None)
            path = m12e.save_steps_npz(Path(tmp), metric, list(steps), keys, NUM_FRAMES)
            assert path.name == f"per_clip_steps_{metric}.npz"
            z = np.load(path, allow_pickle=False)
            assert np.array_equal(z["steps"], steps) and list(z["clip_keys"]) == keys
            assert json.loads(str(z["axes"])) == mod.step_axes(NUM_FRAMES)
            assert str(z["reduction"]) == mod.STEP_REDUCTION
        try:
            m12e.save_steps_npz(Path(tmp), "tdist", list(np.zeros((B, 2), np.float32)), keys, NUM_FRAMES)
        except SystemExit as e:
            assert "steps shape" in str(e)
        else:
            raise AssertionError("a step array of the wrong width must FATAL")


def test_save_npz_checkpoint_guards():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.npz"
        save_npz_checkpoint(p, a=np.arange(3))
        assert np.array_equal(np.load(p)["a"], np.arange(3)) and sorted(q.name for q in Path(tmp).iterdir()) == ["x.npz"]
        for bad in ((Path(tmp) / "x.npy", {"a": np.arange(2)}), (p, {})):
            try:
                save_npz_checkpoint(bad[0], **bad[1])
            except ValueError:
                continue
            raise AssertionError(f"save_npz_checkpoint accepted {bad}")


# ── 2. m2_token_stats ─────────────────────────────────────────────────────

def _np_m2(out, h):
    o, t = out.astype(np.float64), h.astype(np.float64)
    med = np.median(t, axis=1, keepdims=True)                     # midpoint median for even N
    return {"sq_err": ((o - t) ** 2).mean(axis=(1, 2)), "pred_spread": o.std(axis=1).mean(axis=1),
            "target_spread": t.std(axis=1).mean(axis=1), "median_l1": np.abs(t - med).mean(axis=(1, 2))}


def test_m2_token_stats_match_definitions():
    g = torch.Generator().manual_seed(4)
    for n_tok in (7, 8):                                          # odd and even token counts
        out = torch.randn(3, n_tok, 5, generator=g)
        h = torch.randn(3, n_tok, 5, generator=g) * 2.0 + 0.5
        before = (out.clone(), h.clone())
        got = pe.m2_token_stats(out, h)
        want = _np_m2(out.numpy(), h.numpy())
        assert set(got) == set(pe.M2_STAT_NAMES) == set(pe.M2_STAT_DEFINITIONS) - {"l1"}
        for k in pe.M2_STAT_NAMES:
            assert got[k].dtype == np.float32 and got[k].shape == (3,)
            assert np.allclose(got[k], want[k], rtol=1e-5, atol=1e-6), (n_tok, k, got[k], want[k])
        assert torch.equal(out, before[0]) and torch.equal(h, before[1]), "m2_token_stats modified its inputs"
        mean_l1 = (h - h.mean(dim=1, keepdim=True)).abs().mean(dim=(1, 2)).numpy()
        assert np.all(got["median_l1"] <= mean_l1 + 1e-6), "the median must not lose to the mean under L1"


def test_m2_token_stats_bf16_and_shape_guard():
    out = torch.randn(2, 6, 4).to(torch.bfloat16)
    h = torch.randn(2, 6, 4).to(torch.bfloat16)
    got = pe.m2_token_stats(out, h)
    want = _np_m2(out.float().numpy(), h.float().numpy())
    assert all(np.allclose(got[k], want[k], rtol=1e-5, atol=1e-6) for k in pe.M2_STAT_NAMES)
    try:
        pe.m2_token_stats(out, h[:, :5])
    except ValueError:
        return
    raise AssertionError("unequal shapes must raise")


# ── 3. m12d byte parity of the per-clip L1 ────────────────────────────────

class ToyMaskGen:
    """Deterministic stand-in for V-JEPA _MaskGenerator: one seeded draw per call (a step counter), per-sample
    disjoint (m_enc, m_pred) index lists of equal length within the call."""

    def __init__(self, n_pred=40, n_enc=60):
        self.step, self.n_pred, self.n_enc = 0, n_pred, n_enc
        tp, _, _, s = pe.token_grid(NUM_FRAMES)
        self.n_tok = tp * s

    def __call__(self, b):
        g = torch.Generator().manual_seed(1000 + self.step)
        self.step += 1
        enc, pred = [], []
        for _ in range(b):
            p = torch.randperm(self.n_tok, generator=g)
            pred.append(p[:self.n_pred].sort().values)
            enc.append(p[self.n_pred:self.n_pred + self.n_enc].sort().values)
        return enc, pred


def cpu_forward_one_batch(encoder, predictor, mask_gen, batch):
    """m12d._forward_one_batch with the cuda moves dropped (same mask draw, same masked_predict_l1 core)."""
    m_enc_raw, m_pred_raw = mask_gen(batch.shape[0])
    return pe.masked_predict_l1(encoder, predictor, cpu_to_pixel(batch),
                                torch.stack(m_enc_raw), torch.stack(m_pred_raw))


class FakePinned:
    """The BatchFeeder batch: `.to("cuda", non_blocking=True)` hands back the CPU tensor."""

    def __init__(self, t):
        self.t = t

    def to(self, *_a, **_k):
        return self.t


class FixedSizer:
    def __init__(self, size):
        self.size = size

    def on_oom(self):
        raise AssertionError("no OOM expected on the toy model")

    def after_batch_success(self):
        return None


class Bar:
    def update(self, n):
        return None


def ref_flush_batch_forward(batch, pending_keys, encoder, predictor, mask_gen, sizer, mse_acc, keys_acc, pbar):
    """Frozen copy of the pre-N27 m12d._flush_batch_forward (git HEAD 76e76fba), motion-aux branch off."""
    batch = batch.to("cuda", non_blocking=True)
    n_total = batch.shape[0]
    i = 0
    while i < n_total:
        sub = batch[i:i + sizer.size]
        per_clip_l1, out, h_target = cpu_forward_one_batch(encoder, predictor, mask_gen, sub)
        for r in range(per_clip_l1.shape[0]):
            mse_acc.append(float(per_clip_l1[r]))
            keys_acc.append(pending_keys[i + r])
            pbar.update(1)
        sizer.after_batch_success()
        i += sub.shape[0]


def test_m12d_l1_identical_with_and_without_m2():
    m12d = importlib.import_module("m12d_future_mse")
    assert isinstance(m12d.SAVE_M2, bool)
    m12d._forward_one_batch = cpu_forward_one_batch
    batch = _batch(seed=21, b=5)
    keys = [f"goa/walking/v{i}/v{i}-00{i}.mp4" for i in range(5)]
    runs = {}
    for label in ("ref", "off", "on"):
        mse, ks, m2 = [], [], ({n: [] for n in pe.M2_STAT_NAMES} if label == "on" else None)
        if label == "ref":
            ref_flush_batch_forward(FakePinned(batch), keys, ENC, PRED, ToyMaskGen(), FixedSizer(2), mse, ks, Bar())
        else:
            m12d._flush_batch_forward(FakePinned(batch), keys, ENC, PRED, ToyMaskGen(), FixedSizer(2), mse, ks,
                                      Bar(), m2_acc=m2)
        runs[label] = (mse, ks, m2)
    assert runs["ref"][0] == runs["off"][0] == runs["on"][0], "per-clip L1 changed"
    assert runs["ref"][1] == runs["off"][1] == runs["on"][1] == keys
    m2 = runs["on"][2]
    assert all(len(v) == 5 for v in m2.values())
    # the M2 values are m2_token_stats of the same forwards (replay the same mask stream)
    mg, want = ToyMaskGen(), {n: [] for n in pe.M2_STAT_NAMES}
    for i in range(0, 5, 2):
        _, out, h = cpu_forward_one_batch(ENC, PRED, mg, batch[i:i + 2])
        st = pe.m2_token_stats(out, h)
        for n in pe.M2_STAT_NAMES:
            want[n] += [float(v) for v in st[n]]
    assert m2 == want


def test_m12d_ckpt_payload_unchanged_when_m2_off():
    m12d = importlib.import_module("m12d_future_mse")
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / ".probe_future_mse_ckpt.npz"
        m12d._save_mse_ckpt(ck, [0.5, 0.25], ["a/b/c.mp4", "a/b/d.mp4"])
        assert sorted(np.load(ck, allow_pickle=True).files) == ["keys", "mse"]
        m2 = {n: [float(i), float(i) + 1] for i, n in enumerate(pe.M2_STAT_NAMES)}
        m12d._save_mse_ckpt(ck, [0.5, 0.25], ["a/b/c.mp4", "a/b/d.mp4"], m2_acc=m2)
        z = np.load(ck, allow_pickle=True)
        assert sorted(z.files) == sorted(["keys", "mse"] + [f"m2_{n}" for n in pe.M2_STAT_NAMES])
        assert all(np.array_equal(z[f"m2_{n}"], np.array(v, np.float32)) for n, v in m2.items())


# ── collector ─────────────────────────────────────────────────────────────

def _collect():
    return [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]


if __name__ == "__main__":
    results = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    for name, fn in _collect():
        try:
            fn()
            results["PASS"] += 1
            print(f"PASS  {name}")
        except AssertionError:
            results["FAIL"] += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
        except Exception:
            results["ERROR"] += 1
            print(f"ERROR {name}")
            traceback.print_exc()
    total = sum(results.values())
    print(f"\n{results['PASS']}/{total} passed · {results['FAIL']} failed · {results['ERROR']} errors")
    sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)
