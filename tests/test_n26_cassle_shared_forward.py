"""CPU tests for plan row N26: the CaSSLe shared-forward switch (contssl.cassle.shared_forward).

N26 adds two explicit hooks to shared training code, both OFF by default (None):
  - utils.training._train_step_grad_accum(..., teacher_pool_sink=None): a list collects the teacher's pooled
    final-layer feature from the JEPA target forward (one (micro_bs, D) entry per micro-batch);
  - utils.motion_aux_loss.run_motion_aux_step(..., pooled_loss_fn=None): a callable adds a loss on the pooled
    student feature of the motion_aux full-clip forward, backpropagated in ONE joint backward;
plus utils.contssl.CassleSharedForwardLoss, the CaSSLe term built on both. Only m09d passes the hooks, and
only when contssl.cassle.shared_forward is true (cassle_encoder.yaml; surgery_base.yaml default false).

What runs (toy models, no GPU, no checkpoint, no training launch):
  1. OFF-path parity: the pre-N26 files (git show BASE_COMMIT: utils/training.py, utils/motion_aux_loss.py,
     utils/contssl.py) and the current files run m09d's step order (JEPA step, motion_aux step, separate
     CaSSLe step, grad clip, AdamW step) on a V-JEPA-2.1-like toy (hierarchical output, micro-batching,
     drift, InfoNCE, saliency, uncertainty weights) and a 2.0-like toy. Losses, every gradient and every
     updated parameter and buffer are bit-identical (torch.equal), both for the new code called the way
     the other trainers call it (no new kwargs) and the way m09d calls it with the switch off (kwargs None).
  2. ON-path equivalence: switch on vs switch off on the same toy batch: the JEPA and motion_aux losses are
     bit-identical; the teacher target, the CaSSLe loss, gradients and the AdamW update agree to float
     rounding (the measured differences are printed; one joint backward sums the two terms' gradients in a
     different order than two backwards).
  3. pass count: full-clip encoder forwards per step drop from (teacher: micro-batches + 1, student: 2) to
     (teacher: micro-batches, student: 1); full-clip student backwards from 2 to 1.
  4. fail loud: hooks without a forward to share, no scaler, no grad path, empty or misaligned targets,
     a teacher output whose width hides the final layer; the sink is cleared on entry (OOM retry).
  5. config: only cassle_encoder turns the switch on (every other arm off or absent), validation rejects
     a non-bool switch and switch-on with motion_aux off (pre- and post-merge forms).
  6. call sites: no trainer other than m09d passes the hooks; m09d wires them as described.

The toy ViT follows the V-JEPA 2.1 forward contract (app/vjepa_2_1/models/vision_transformer.py, checked
Dec 3 2026): with training=True or return_hierarchical=True it returns the concat of norms_block[i](x) over
the hierarchical layers (the last one = depth-1), otherwise norms_block[-1](x) of the last block, so the last
embed_dim columns of the hierarchical output ARE the non-hierarchical output. apply_masks is the V-JEPA
src/masks/utils.apply_masks gather (CPU copy; deps/vjepa2 is not on the devbox).

What only a GPU run can show: bf16 autocast numerics, whether micro-batched teacher features equal the
full-batch ones under the real kernels (batch-size dependent GEMM tiling), memory, and the step time.

USAGE (repo root, any venv with torch + numpy + yaml; git needed for the pre-N26 files):
    set -o pipefail; python -u tests/test_n26_cassle_shared_forward.py 2>&1 | tee logs/test_n26_cassle_shared_forward_$(date +%Y%m%d_%H%M%S).log
"""
import copy
import importlib
import importlib.util
import re
import subprocess
import sys
import tempfile
import traceback
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
if "av" not in sys.modules and importlib.util.find_spec("av") is None:
    sys.modules["av"] = types.ModuleType("av")       # import-only stub: utils.video_io needs PyAV at import

import utils.contssl as cs_new  # noqa: E402
import utils.motion_aux_loss as ma_new  # noqa: E402
import utils.training as tr_new  # noqa: E402
from utils.config import load_merged_config, load_train_config_with_extends  # noqa: E402

BASE_COMMIT = "a7751564"          # last commit before N26 (Dec 3 2026): the "before" side of the parity test
MP_OFF = {"enabled": False}       # autocast off → exact fp32 CPU math
DTYPE = torch.bfloat16            # the trainer's dtype object (unused while autocast is off)
B, C, T, H, W = 5, 3, 2, 3, 4     # 5 clips, 24 tokens each
N_TOK = T * H * W
D = 6                             # toy embed_dim
DEPTH = 4
MASK_SIZES = ((10, 8), (6, 12))   # (context, predicted) tokens per mask generator
SEED = 0
_PRE_DIR = tempfile.TemporaryDirectory(prefix="n26_pre_")


# ── fixtures ──────────────────────────────────────────────────────────────

def _raises(exc, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def cpu_apply_masks(x, masks):
    """V-JEPA src/masks/utils.apply_masks: gather each mask's token rows, concat on the batch axis."""
    out = []
    for m in masks:
        keep = m.unsqueeze(-1).repeat(1, 1, x.size(-1))
        out.append(torch.gather(x, dim=1, index=keep))
    return torch.cat(out, dim=0)


def _load_pre_n26(rel: str, name: str):
    """The file as it was at BASE_COMMIT, imported as its own module (its utils.* imports resolve to src/)."""
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:{rel}"],
                         check=True, capture_output=True, text=True).stdout
    path = Path(_PRE_DIR.name) / f"{name}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tr_pre = _load_pre_n26("src/utils/training.py", "pre_n26_training")
ma_pre = _load_pre_n26("src/utils/motion_aux_loss.py", "pre_n26_motion_aux_loss")
cs_pre = _load_pre_n26("src/utils/contssl.py", "pre_n26_contssl")
for _tr in (tr_pre, tr_new):
    _tr.get_apply_masks = lambda: cpu_apply_masks
PRE = (tr_pre, ma_pre, cs_pre)
NEW = (tr_new, ma_new, cs_new)


class ToyViT(nn.Module):
    """V-JEPA ViT call contract (see module docstring). n_levels > 1: 2.1 (hierarchical, return_hierarchical
    attribute); n_levels == 1: 2.0 (no attribute, single output)."""

    def __init__(self, n_levels: int):
        super().__init__()
        self.patch = nn.Linear(C, D)
        self.blocks = nn.ModuleList(nn.Linear(D, D) for _ in range(DEPTH))
        self.hier_layers = [DEPTH - 1] if n_levels == 1 else [(i + 1) * DEPTH // n_levels - 1 for i in range(n_levels)]
        self.norms_block = nn.ModuleList(nn.LayerNorm(D) for _ in range(n_levels))
        self.n_levels = n_levels
        if n_levels > 1:
            self.return_hierarchical = False

    def forward(self, x, masks=None, training=False):
        z = self.patch(x.flatten(2).transpose(1, 2))                    # (B, N, D)
        if masks is not None:
            z = cpu_apply_masks(z, masks)
        hier = []
        for i, blk in enumerate(self.blocks):
            z = z + torch.tanh(blk(z))
            if i in self.hier_layers:
                hier.append(self.norms_block[self.hier_layers.index(i)](z))
        if self.n_levels > 1 and (training or self.return_hierarchical):
            return torch.cat(hier, dim=2)
        return self.norms_block[-1](z)


class ToyPredictor(nn.Module):
    """(z, [m_enc], [m_pred], mod=, mask_index=) → (pred, context) when predict_all (2.1), else pred."""

    def __init__(self, dcat: int, predict_all: bool):
        super().__init__()
        self.ctx = nn.Linear(dcat, dcat)
        self.pos = nn.Parameter(0.3 * torch.randn(N_TOK, dcat))
        self.predict_all = predict_all

    def forward(self, z, masks_x, masks_y, mod=None, mask_index=None):
        ctx = torch.tanh(self.ctx(z))
        pf = ctx.mean(dim=1, keepdim=True) + self.pos[masks_y[0]]
        return (pf, ctx) if self.predict_all else pf


class Sizer:
    """AdaptiveBatchSizer stand-in: fixed micro-batch size, no OOM on CPU."""

    def __init__(self, size: int):
        self.size, self.min_size = size, 1

    def on_oom(self):
        raise AssertionError("unexpected OOM path on CPU")

    def after_batch_success(self):
        pass


def _scaler():
    return torch.amp.GradScaler("cuda", enabled=False)     # the trainer's object under bf16


def _arm_cfg(arm: str) -> dict:
    pipe = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())
    return load_merged_config(pipe["backbone_model_configs"][pipe["default_backbone"]],
                              pipe["arm_train_configs"][arm])


_CASSLE_CFG = _arm_cfg("cassle_encoder")

# name, n_levels, micro-batch, loss/drift overrides (the cassle arm recipe is: drift off, β=γ=0, saliency off)
CASES = (
    ("2.1 cassle recipe, micro 5 of 5", 4, 5, {}),
    ("2.1 micro 2 of 5, drift + saliency + InfoNCE", 4, 2,
     {"drift": 0.01, "saliency_weighting": True, "beta_infonce": 0.5}),
    ("2.1 micro 2 of 5, uncertainty weights", 4, 2,
     {"uncertainty_weighting": True, "tcc_enabled": False}),
    ("2.0 micro 3 of 5", 1, 3, {}),
)


def _case_cfg(n_levels: int, over: dict) -> dict:
    cfg = copy.deepcopy(_CASSLE_CFG)
    cfg["model"].update({"embed_dim": D, "n_output_distillation": n_levels, "predict_all": n_levels > 1})
    loss = cfg["optimization"]["loss"]
    for k in ("saliency_weighting", "beta_infonce", "uncertainty_weighting", "tcc_enabled"):
        if k in over:
            loss[k] = over[k]
    cfg["drift_control"] = {**cfg["drift_control"], "enabled": "drift" in over,
                            "lambda_reg": over["drift"] if "drift" in over else 0.0}
    return cfg


def _batch():
    g = torch.Generator().manual_seed(7)
    clips = torch.randn(B, C, T, H, W, generator=g)
    enc, pred = [], []
    for k_enc, k_pred in MASK_SIZES:
        perms = [torch.randperm(N_TOK, generator=g) for _ in range(B)]
        enc.append(torch.stack([p[:k_enc] for p in perms]))
        pred.append(torch.stack([p[k_enc:k_enc + k_pred] for p in perms]))
    keys = [f"c{i}" for i in range(B)]
    rng = np.random.default_rng(3)
    lookup = {k: {"class_id": i % 3, "vec_motion": rng.standard_normal(5).astype(np.float32)}
              for i, k in enumerate(keys[:-1])}                         # last clip has no motion record
    return clips, keys, enc, pred, lookup


def _build(mods, n_levels: int, over: dict):
    tr, ma, cs = mods
    torch.manual_seed(SEED)
    student = ToyViT(n_levels)
    teacher = copy.deepcopy(student)                                    # θ* = the frozen previous model
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    init_params = {n: p.clone().detach() for n, p in student.named_parameters()}
    with torch.no_grad():                                               # a mid-run student, θ ≠ θ*
        for p in student.parameters():
            p.add_(0.05 * torch.randn_like(p))
    if n_levels > 1:                                                    # m09d build_model sets both
        student.return_hierarchical = True
        teacher.return_hierarchical = True
    predictor = ToyPredictor(n_levels * D, n_levels > 1)
    g = cs.build_cassle_predictor(D, 16)
    ma_head = ma.MotionAuxHead(D, 3, 5, hidden_dim=8, dropout=0.1,
                               vec_mean=torch.zeros(5), vec_std=torch.ones(5))
    ma_head.train()
    uw = tr.UncertaintyWeights(["jepa", "infonce"]) if over.get("uncertainty_weighting") else None
    return {"student": student, "teacher": teacher, "predictor": predictor, "g": g,
            "ma_head": ma_head, "uw": uw, "init_params": init_params}


def _trainer_step(mods, n_levels: int, micro: int, over: dict, shared, counters=None):
    """m09d's step order (JEPA, motion_aux, CaSSLe, unscale, clip, AdamW). shared: None = the call without
    the N26 kwargs (pre-N26 code, and how every other trainer calls the new code); False = m09d with the
    switch off (kwargs passed as None); True = m09d with the switch on."""
    tr, ma, cs = mods
    cfg = _case_cfg(n_levels, over)
    m = _build(mods, n_levels, over)
    if counters is not None:
        counters.install(m["student"], m["teacher"])
    clips, keys, enc, pred, lookup = _batch()
    scaler = _scaler()
    weight, loss_exp = float(cfg["contssl"]["cassle"]["weight"]), cfg["optimization"]["loss_exp"]
    torch.manual_seed(SEED + 1)                                         # motion_aux head dropout stream
    teacher_pools = [] if shared else None
    kw = {} if shared is None else {"teacher_pool_sink": teacher_pools}
    jepa = tr._train_step_grad_accum(
        m["student"], m["teacher"], m["predictor"], clips, enc, pred, cfg, DTYPE, MP_OFF, scaler,
        Sizer(micro), loss_exp, init_params=m["init_params"], drift_cfg=cfg["drift_control"],
        loss_cfg=cfg["optimization"]["loss"], uw=m["uw"], **kw)
    term = cs.CassleSharedForwardLoss(m["g"], teacher_pools, weight, loss_exp) if shared else None
    ma_kw = {} if shared is None else {"pooled_loss_fn": term}
    ma_val, ma_branch = ma.run_motion_aux_step(
        m["student"], m["ma_head"], cfg["motion_aux"], lookup, clips, keys, scaler, MP_OFF, DTYPE,
        torch.device("cpu"), **ma_kw)
    if shared:
        cassle_val = term.value()
    else:
        cassle_val = cs.run_cassle_step(m["student"], m["teacher"], m["g"], clips, scaler, MP_OFF, DTYPE,
                                        weight, loss_exp)
    roles = ("student", "predictor", "ma_head", "g") + (("uw",) if m["uw"] is not None else ())
    grads = {f"{r}.{n}": p.grad.clone() for r in roles for n, p in m[r].named_parameters()
             if p.grad is not None}
    params = [p for r in roles for p in m[r].parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=cfg["optimization"]["weight_decay"])
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, cfg["optimization"]["grad_clip"])
    scaler.step(opt)
    scaler.update()
    state = {f"{r}.{k}": v.clone() for r in roles for k, v in m[r].state_dict().items()}
    z_teacher = torch.cat(teacher_pools, dim=0) if shared else None
    return {"jepa": jepa, "ma": (ma_val, ma_branch), "cassle": cassle_val, "grads": grads,
            "state": state, "z_teacher": z_teacher, "models": m, "clips": clips}


def _assert_bit_identical(a: dict, b: dict, label: str):
    assert a["jepa"] == b["jepa"], f"{label}: JEPA step outputs differ {a['jepa']} vs {b['jepa']}"
    assert a["ma"] == b["ma"], f"{label}: motion_aux outputs differ {a['ma']} vs {b['ma']}"
    assert a["cassle"] == b["cassle"], f"{label}: CaSSLe loss differs {a['cassle']} vs {b['cassle']}"
    assert a["grads"].keys() == b["grads"].keys(), f"{label}: gradient sets differ"
    for k in a["grads"]:
        assert torch.equal(a["grads"][k], b["grads"][k]), f"{label}: gradient {k} not bit-identical"
    assert a["state"].keys() == b["state"].keys(), f"{label}: state keys differ"
    for k in a["state"]:
        assert torch.equal(a["state"][k], b["state"][k]), f"{label}: updated {k} not bit-identical"


def _max_abs_rel(a: torch.Tensor, b: torch.Tensor) -> tuple:
    diff = (a - b).abs().max().item()
    return diff, diff / max(b.abs().max().item(), 1e-30)


class PassCounter:
    """Counts full-clip (unmasked) encoder forwards per role, and backward passes that reach the student
    (a tensor hook on its first weight fires once per backward call that produces its gradient)."""

    def __init__(self):
        self.full = {"student": 0, "teacher": 0}
        self.student_backwards = 0

    def install(self, student, teacher):
        for role, mod in (("student", student), ("teacher", teacher)):
            mod.register_forward_pre_hook(self._fwd(role), with_kwargs=True)
        student.patch.weight.register_hook(self._bwd)

    def _fwd(self, role):
        def hook(_mod, _args, kwargs):
            if kwargs.get("masks") is None:
                self.full[role] += 1
        return hook

    def _bwd(self, _grad):
        self.student_backwards += 1


# ── 1. OFF-path parity: pre-N26 code == current code with the switch off ──

def test_off_path_bit_identical_to_pre_n26():
    for name, n_levels, micro, over in CASES:
        ref = _trainer_step(PRE, n_levels, micro, over, shared=None)
        as_other_trainers = _trainer_step(NEW, n_levels, micro, over, shared=None)
        as_m09d_off = _trainer_step(NEW, n_levels, micro, over, shared=False)
        _assert_bit_identical(as_other_trainers, ref, f"{name} (no new kwargs)")
        _assert_bit_identical(as_m09d_off, ref, f"{name} (switch off)")
        assert ref["cassle"] > 0.0 and ref["ma"][1]["n_kept"] == B - 1, name
        print(f"      {name}: {len(ref['grads'])} grads, {len(ref['state'])} state tensors bit-identical")


def test_motion_aux_val_call_unchanged():
    """The scaler=None (validation) call of run_motion_aux_step: same value as pre-N26, no grads touched."""
    outs = []
    for mods in (PRE, NEW):
        m = _build(mods, 4, {})
        clips, keys, _, _, lookup = _batch()
        torch.manual_seed(SEED + 1)
        with torch.no_grad():
            outs.append(mods[1].run_motion_aux_step(m["student"], m["ma_head"], _CASSLE_CFG["motion_aux"],
                                                    lookup, clips, keys, None, MP_OFF, DTYPE,
                                                    torch.device("cpu")))
        assert all(p.grad is None for p in m["student"].parameters())
    assert outs[0] == outs[1] and outs[0][0] > 0.0, outs


# ── 2. ON-path equivalence ────────────────────────────────────────────────

def test_on_path_matches_separate_forward_cassle():
    for name, n_levels, micro, over in CASES:
        off = _trainer_step(NEW, n_levels, micro, over, shared=False)
        on = _trainer_step(NEW, n_levels, micro, over, shared=True)
        assert on["jepa"] == off["jepa"], f"{name}: the sink changed the JEPA step"
        assert on["ma"] == off["ma"], f"{name}: the hook changed the motion_aux loss"
        # target: the sink (JEPA target forward, micro-batched) vs the separate full-batch teacher forward
        t = off["models"]["teacher"]
        had = getattr(t, "return_hierarchical", None)
        if had is not None:
            t.return_hierarchical = False
        with torch.no_grad():
            z_ref = t(off["clips"]).mean(dim=1)
        if had is not None:
            t.return_hierarchical = had
        dz, _ = _max_abs_rel(on["z_teacher"], z_ref)
        dl = abs(on["cassle"] - off["cassle"])
        assert dz <= 1e-6, f"{name}: teacher target differs by {dz}"
        assert dl <= 1e-6 * max(1.0, abs(off["cassle"])), f"{name}: CaSSLe loss differs by {dl}"
        assert on["grads"].keys() == off["grads"].keys(), name
        worst_g, worst_p = (0.0, 0.0), (0.0, 0.0)
        for k in off["grads"]:
            a, r = _max_abs_rel(on["grads"][k], off["grads"][k])
            assert torch.allclose(on["grads"][k], off["grads"][k], rtol=1e-5, atol=1e-7), \
                f"{name}: grad {k} differs by abs {a:.2e} rel {r:.2e}"
            worst_g = max(worst_g, (a, r))
        for k in off["state"]:
            a, r = _max_abs_rel(on["state"][k].float(), off["state"][k].float())
            assert torch.allclose(on["state"][k].float(), off["state"][k].float(), rtol=1e-5, atol=1e-6), \
                f"{name}: updated {k} differs by abs {a:.2e} rel {r:.2e}"
            worst_p = max(worst_p, (a, r))
        n_eq = sum(torch.equal(on["grads"][k], off["grads"][k]) for k in off["grads"])
        print(f"      {name}: target max|Δ| {dz:.1e}, CaSSLe loss |Δ| {dl:.1e} "
              f"(on {on['cassle']:.6f}), grads bit-equal {n_eq}/{len(off['grads'])}, "
              f"worst grad |Δ| {worst_g[0]:.1e} (rel {worst_g[1]:.1e}), "
              f"worst param after AdamW |Δ| {worst_p[0]:.1e}")


def test_teacher_sink_is_final_layer_and_row_aligned():
    """The sink holds the last embed_dim columns of the raw hierarchical output, token-mean, in batch order."""
    m = _build(NEW, 4, {})
    clips, _, enc, pred, _ = _batch()
    cfg = _case_cfg(4, {})
    sink = ["stale entry from an OOM'd attempt"]
    tr_new._train_step_grad_accum(m["student"], m["teacher"], m["predictor"], clips, enc, pred, cfg, DTYPE,
                                  MP_OFF, _scaler(), Sizer(2), cfg["optimization"]["loss_exp"],
                                  init_params=None, drift_cfg=None, loss_cfg=cfg["optimization"]["loss"],
                                  uw=None, teacher_pool_sink=sink)
    assert len(sink) == 3 and [s.shape[0] for s in sink] == [2, 2, 1], "cleared on entry, one entry per micro"
    assert all(not s.requires_grad for s in sink), "stop-grad target"
    with torch.no_grad():
        raw = m["teacher"](clips, training=True)
    assert torch.equal(torch.cat(sink), raw[:, :, -D:].mean(dim=1))


# ── 3. pass count ─────────────────────────────────────────────────────────

def test_shared_forward_removes_two_full_clip_forwards_and_one_backward():
    for name, n_levels, micro, over in CASES:
        n_micro = -(-B // micro)
        off_c, on_c = PassCounter(), PassCounter()
        _trainer_step(NEW, n_levels, micro, over, shared=False, counters=off_c)
        _trainer_step(NEW, n_levels, micro, over, shared=True, counters=on_c)
        assert off_c.full == {"student": 2, "teacher": n_micro + 1}, (name, off_c.full)
        assert on_c.full == {"student": 1, "teacher": n_micro}, (name, on_c.full)
        assert off_c.student_backwards - on_c.student_backwards == 1, \
            (name, off_c.student_backwards, on_c.student_backwards)
        print(f"      {name}: full-clip forwards off {off_c.full} -> on {on_c.full}; "
              f"student backwards {off_c.student_backwards} -> {on_c.student_backwards}")


# ── 4. fail loud ──────────────────────────────────────────────────────────

def test_hooks_fail_loud():
    m = _build(NEW, 4, {})
    clips, keys, enc, pred, lookup = _batch()
    cfg = _case_cfg(4, {})
    ma_cfg = cfg["motion_aux"]
    z = torch.randn(B, D)

    def fn(pooled):
        return pooled.sum() * 0.0 + pooled.mean()

    cpu = torch.device("cpu")
    assert _raises(RuntimeError, ma_new.run_motion_aux_step, m["student"], None, ma_cfg, lookup, clips, keys,
                   _scaler(), MP_OFF, DTYPE, cpu, pooled_loss_fn=fn), "head None + hook must raise"
    assert _raises(RuntimeError, ma_new.run_motion_aux_step, m["student"], m["ma_head"], ma_cfg, lookup, clips,
                   [], _scaler(), MP_OFF, DTYPE, cpu, pooled_loss_fn=fn), "no batch keys + hook must raise"
    assert _raises(RuntimeError, ma_new.run_motion_aux_step, m["student"], m["ma_head"], ma_cfg, lookup, clips,
                   keys, None, MP_OFF, DTYPE, cpu, pooled_loss_fn=fn), "scaler None + hook must raise"
    assert _raises(RuntimeError, ma_new.run_motion_aux_step, m["student"], m["ma_head"], ma_cfg, lookup, clips,
                   keys, _scaler(), MP_OFF, DTYPE, cpu, pooled_loss_fn=lambda p: p.detach().mean()), \
        "a hook loss without grad path must raise"
    assert m["student"].return_hierarchical is True, "flag restored after a raising hook"
    # without the hook the old no-op returns stay
    assert ma_new.run_motion_aux_step(m["student"], None, ma_cfg, lookup, clips, keys, _scaler(), MP_OFF,
                                      DTYPE, cpu) == (0.0, {})
    g = cs_new.build_cassle_predictor(D, 16)
    assert _raises(RuntimeError, cs_new.CassleSharedForwardLoss, g, [], 1.0, 1.0), "empty target must raise"
    term = cs_new.CassleSharedForwardLoss(g, [z[:2], z[2:]], 1.0, 1.0)
    assert _raises(RuntimeError, term.value), "value() before the call must raise"
    assert _raises(RuntimeError, term, torch.randn(B - 1, D)), "misaligned batch must raise"
    term(torch.randn(B, D, requires_grad=True))
    assert _raises(RuntimeError, term, torch.randn(B, D, requires_grad=True)), "second call must raise"

    class WideTeacher(nn.Module):
        def forward(self, x, masks=None, training=False):
            return torch.zeros(x.shape[0], N_TOK, 3 * D)

    loss_exp = cfg["optimization"]["loss_exp"]
    args = (m["student"], WideTeacher(), m["predictor"], clips, enc, pred, cfg, DTYPE, MP_OFF, _scaler(),
            Sizer(B), loss_exp)
    kw = {"init_params": None, "drift_cfg": None, "loss_cfg": cfg["optimization"]["loss"], "uw": None}
    assert _raises(RuntimeError, tr_new._train_step_grad_accum, *args, **kw, teacher_pool_sink=[]), \
        "a teacher width that hides the final layer must raise when the sink is on"
    # the sink-off path keeps its old behaviour on that teacher (its own shape error, not the N26 raise)
    try:
        tr_new._train_step_grad_accum(*args, **kw)
    except RuntimeError as e:
        assert "teacher_pool_sink" not in str(e), e


# ── 5. config ─────────────────────────────────────────────────────────────

def test_only_cassle_turns_the_switch_on():
    pipe = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())
    on = []
    for arm, path in sorted(pipe["arm_train_configs"].items()):
        cfg = load_train_config_with_extends(path)
        if "contssl" in cfg:
            flag = cfg["contssl"]["cassle"]["shared_forward"]
            assert isinstance(flag, bool), (arm, flag)
            if flag:
                on.append(arm)
    assert on == ["cassle_encoder"], on
    base = load_train_config_with_extends("configs/train/surgery_base.yaml")
    assert base["contssl"]["cassle"]["shared_forward"] is False, "base default must be off"


def test_validate_shared_forward():
    assert cs_new.validate_contssl_cfg(_arm_cfg("cassle_encoder")) == "cassle"
    assert cs_new.validate_contssl_cfg(_arm_cfg("ewc_encoder")) == "ewc"
    cases = []
    c = _arm_cfg("cassle_encoder")
    c["contssl"]["cassle"]["shared_forward"] = "yes"
    cases.append(("non-bool switch", c, ValueError))
    c = _arm_cfg("cassle_encoder")
    del c["contssl"]["cassle"]["shared_forward"]
    cases.append(("missing switch", c, KeyError))
    c = _arm_cfg("cassle_encoder")
    c["motion_aux"]["enabled"] = False                                 # post-merge form (--no-motion-aux)
    cases.append(("switch on, motion_aux off (bool)", c, ValueError))
    c = _arm_cfg("cassle_encoder")
    c["motion_aux"]["enabled"] = {"sanity": True, "poc": False, "full": True}   # pre-merge form
    cases.append(("switch on, motion_aux off at POC (mode dict)", c, ValueError))
    for name, cfg, exc in cases:
        assert _raises(exc, cs_new.validate_contssl_cfg, cfg), f"{name}: did not raise {exc.__name__}"
    c = _arm_cfg("cassle_encoder")
    c["contssl"]["cassle"]["shared_forward"] = False
    c["motion_aux"]["enabled"] = False
    assert cs_new.validate_contssl_cfg(c) == "cassle", "switch off needs no motion_aux"


# ── 6. call sites ─────────────────────────────────────────────────────────

def test_only_m09d_passes_the_hooks():
    hooks = ("teacher_pool_sink", "pooled_loss_fn")
    allowed = {"src/utils/training.py", "src/utils/motion_aux_loss.py",     # the two hook definitions
               "src/utils/contssl.py",                                      # CassleSharedForwardLoss docstring
               "src/m09d_contssl_encoder.py",                               # CaSSLe caller
               "src/utils/dispersion_penalty.py",                           # G15 (Dec 8 2026): dispersion penalty term
               "src/m09g_dispersion_encoder.py"}                            # G15 caller (pooled_loss_fn only)
    users = set()
    for f in (REPO / "src").rglob("*.py"):
        rel = f.relative_to(REPO).as_posix()
        if "/legacy" in rel:
            continue
        text = f.read_text()
        if any(h in text for h in hooks):
            users.add(rel)
    assert users <= allowed, sorted(users - allowed)
    src = (REPO / "src" / "m09d_contssl_encoder.py").read_text()
    for pat in (r'cassle_shared = contssl_cfg\["cassle"\]\["shared_forward"\]',
                r"teacher_pools = \[\] if cassle_shared else None",
                r"uw=uw_module, teacher_pool_sink=teacher_pools\)",
                r"pooled_loss_fn=cassle_term\)",
                r"if cassle_shared:\s*\n\s*cassle_val = cassle_term\.value\(\)"):
        assert re.search(pat, src), f"m09d wiring missing: {pat}"
    # the EWC Fisher pass keeps the old call (no sink)
    fisher = re.search(r"def _fisher_sample_backwards.*?del loader_", src, re.S).group(0)
    assert "teacher_pool_sink" not in fisher


# ── collector ─────────────────────────────────────────────────────────────

def _collect():
    return [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]


if __name__ == "__main__":
    print(f"torch {torch.__version__}; pre-N26 side = git {BASE_COMMIT}")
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
