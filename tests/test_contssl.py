"""Self-contained CPU tests for the iter18 B3 continual-SSL rivals (plan row G5):
src/utils/contssl.py (CaSSLe distillation + EWC Fisher/penalty + resume state + config validation)
and the m09d_contssl_encoder.py config / CLI wiring from scripts/run_train.sh.

Tiny random tensors and toy models only: no GPU, no checkpoint download, no training launch.
Gold standards checked against: CaSSLe (Fini et al., CVPR 2022, https://github.com/DonkeyShot21/cassle,
cassle/distillers/predictive.py) and EWC (Kirkpatrick et al., PNAS 2017; reference impl
https://github.com/moskomule/ewc.pytorch, EWC._diag_fisher / EWC.penalty).

Runs without pytest (same collector as tests/test_action_labels.py). PyAV is not needed by any code
path these tests touch; when it is missing (CPU devbox), a stub module is registered ONLY so that
`import m09d_contssl_encoder` (whose utils.video_io imports av at module load) succeeds for the
argparse / config-merge checks. No video is decoded.

USAGE (repo root, any venv with torch + numpy + yaml):
    set -o pipefail; python -u tests/test_contssl.py 2>&1 | tee logs/test_contssl_$(date +%Y%m%d_%H%M%S).log
"""
import copy
import functools
import importlib
import importlib.util
import re
import sys
import tempfile
import traceback
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils.contssl import (  # noqa: E402
    CASSLE_STATE_KEY, FISHER_STATE_KEY,
    add_ewc_grads, attach_cassle_to_optimizer, build_cassle_predictor, cassle_distill_loss,
    contssl_resume_state, estimate_empirical_fisher, restore_contssl_state, run_cassle_step,
    validate_contssl_cfg,
)

ARMS = ("cassle_encoder", "ewc_encoder")
MP_OFF = {"enabled": False}            # autocast disabled → exact fp32 math on CPU


# ── fixtures ──────────────────────────────────────────────────────────────

def _raises(exc, fn, *args, **kwargs) -> bool:
    """True iff fn(*args, **kwargs) raises `exc` (any other exception propagates)."""
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


class ToyEncoder(nn.Module):
    """(B, C, T, H, W) → tokens (B, N, D); hierarchical (B, N, 4D) while return_hierarchical is True,
    like the V-JEPA 2.1 ViT at train time."""

    def __init__(self, c: int, d: int):
        super().__init__()
        self.proj = nn.Linear(c, d)
        self.return_hierarchical = True

    def forward(self, x):
        z = self.proj(x.flatten(2).transpose(1, 2))
        return torch.cat([z] * 4, dim=-1) if self.return_hierarchical else z


def _scaler():
    return torch.amp.GradScaler("cuda", enabled=False)     # the trainer's object under bf16


def _toy_cassle(seed: int = 0, b: int = 4, c: int = 3, d: int = 8, hidden: int = 16):
    torch.manual_seed(seed)
    student, teacher = ToyEncoder(c, d), ToyEncoder(c, d)
    for p in teacher.parameters():
        p.requires_grad = False
    g = build_cassle_predictor(d, hidden)
    clips = torch.randn(b, c, 2, 2, 2)
    return student, teacher, g, clips


def _pooled(enc, clips):
    had = enc.return_hierarchical
    enc.return_hierarchical = False
    try:
        return enc(clips).mean(dim=1)
    finally:
        enc.return_hierarchical = had


def _toy_regression(seed: int = 0, n: int = 8):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(5, 3), nn.Tanh(), nn.Linear(3, 1))
    return model, torch.randn(n, 5), torch.randn(n, 1)


def _sample_loss(model, x, y, i, scale=1.0):
    return ((model(x[i:i + 1]) - y[i:i + 1]) ** 2).mean() * scale


def _backwards(model, x, y, scale=1.0):
    return (functools.partial(lambda i: _sample_loss(model, x, y, i, scale).backward(), i)
            for i in range(x.shape[0]))


def _import_with_av_stub(module: str):
    """Import a module whose import chain loads utils.video_io (which sys.exit()s without PyAV).
    Registers an import-only `av` stub when PyAV is absent (see module docstring)."""
    if "av" not in sys.modules and importlib.util.find_spec("av") is None:
        sys.modules["av"] = types.ModuleType("av")
    return importlib.import_module(module)


def _import_m09d():
    return _import_with_av_stub("m09d_contssl_encoder")


def _pipeline():
    return yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())


def _default_model_cfg_path() -> str:
    p = _pipeline()
    return p["backbone_model_configs"][p["default_backbone"]]


def _merged_cfg(arm: str) -> dict:
    from utils.config import load_merged_config
    return load_merged_config(_default_model_cfg_path(), _pipeline()["arm_train_configs"][arm])


# ── CaSSLe ────────────────────────────────────────────────────────────────

def test_cassle_predictor_matches_cassle_repo():
    """g = Linear(D→h) → BatchNorm1d(h) → ReLU → Linear(h→D), the cassle distill_predictor."""
    g = build_cassle_predictor(8, 16)
    kinds = [type(m) for m in g]
    assert kinds == [nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear], kinds
    assert (g[0].in_features, g[0].out_features, g[1].num_features) == (8, 16, 16)
    assert (g[3].in_features, g[3].out_features) == (16, 8)


def test_attach_cassle_param_group():
    lin = nn.Linear(2, 2)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=0.05)
    g = build_cassle_predictor(4, 8)
    attach_cassle_to_optimizer(opt, g, base_lr=1e-3, head_lr_multiplier=10.0)
    grp = opt.param_groups[-1]
    assert grp["name"] == "cassle_predictor" and grp["weight_decay"] == 0.0
    assert abs(grp["lr"] - 1e-2) < 1e-12
    assert {id(p) for p in grp["params"]} == {id(p) for p in g.parameters()}
    n_groups = len(opt.param_groups)
    attach_cassle_to_optimizer(opt, None, base_lr=1e-3, head_lr_multiplier=10.0)
    assert len(opt.param_groups) == n_groups, "None head must be a no-op"


def test_cassle_distill_loss_is_vjepa_criterion():
    """mean(|p − z̄|^e)/e: e=1 is L1, e=2 is MSE/2; the target gets no gradient (stop-grad)."""
    torch.manual_seed(1)
    p = torch.randn(4, 8, requires_grad=True)
    t = torch.randn(4, 8, requires_grad=True)
    assert torch.allclose(cassle_distill_loss(p, t, 1.0), F.l1_loss(p, t))
    assert torch.allclose(cassle_distill_loss(p, t, 2.0), F.mse_loss(p, t) / 2.0)
    cassle_distill_loss(p, t, 1.0).backward()
    assert p.grad is not None and t.grad is None, "target must be detached"


def test_run_cassle_step_loss_and_grads_match_reference():
    student, teacher, g, clips = _toy_cassle()
    s_ref, g_ref = copy.deepcopy(student), copy.deepcopy(g)
    teacher_before = copy.deepcopy(teacher.state_dict())
    weight, loss_exp = 0.5, 1.0
    val = run_cassle_step(student, teacher, g, clips, _scaler(), MP_OFF, torch.bfloat16, weight, loss_exp)
    # reference: same math by hand
    ref_loss = cassle_distill_loss(g_ref(_pooled(s_ref, clips)), _pooled(teacher, clips).detach(), loss_exp)
    (ref_loss * weight).backward()
    assert abs(val - ref_loss.item()) < 1e-6, (val, ref_loss.item())
    for (n, p), (_, q) in zip(student.named_parameters(), s_ref.named_parameters()):
        assert p.grad is not None and torch.allclose(p.grad, q.grad, atol=1e-6), n
    for (n, p), (_, q) in zip(g.named_parameters(), g_ref.named_parameters()):
        assert p.grad is not None and torch.allclose(p.grad, q.grad, atol=1e-6), n
    assert all(p.grad is None for p in teacher.parameters()), "frozen teacher must get no grad"
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, teacher_before[k]), f"teacher changed: {k}"
    assert student.return_hierarchical is True and teacher.return_hierarchical is True, \
        "return_hierarchical must be restored for the next JEPA step"


def test_run_cassle_step_grads_scale_with_weight():
    s1, t1, g1, clips = _toy_cassle(seed=3)
    s2, t2, g2 = copy.deepcopy(s1), copy.deepcopy(t1), copy.deepcopy(g1)
    run_cassle_step(s1, t1, g1, clips, _scaler(), MP_OFF, torch.bfloat16, 1.0, 1.0)
    run_cassle_step(s2, t2, g2, clips, _scaler(), MP_OFF, torch.bfloat16, 3.0, 1.0)
    for p, q in zip(s1.parameters(), s2.parameters()):
        assert torch.allclose(3.0 * p.grad, q.grad, atol=1e-6)


def test_run_cassle_step_fail_loud_and_noop():
    student, teacher, g, clips = _toy_cassle()
    assert run_cassle_step(student, teacher, None, clips, _scaler(), MP_OFF, torch.bfloat16, 1.0, 1.0) == 0.0
    assert all(p.grad is None for p in student.parameters()), "ewc arm (no g) must not touch grads"
    assert _raises(RuntimeError, run_cassle_step, student, teacher, g, clips, None,
                   MP_OFF, torch.bfloat16, 1.0, 1.0), "scaler=None must raise"
    for p in list(student.parameters()) + list(g.parameters()):
        p.requires_grad = False
    assert _raises(RuntimeError, run_cassle_step, student, teacher, g, clips, _scaler(),
                   MP_OFF, torch.bfloat16, 1.0, 1.0), "no grad path must raise"
    assert student.return_hierarchical is True, "flag restored even when the step raises"


# ── EWC ───────────────────────────────────────────────────────────────────

def test_fisher_matches_per_sample_reference():
    """F_i = (1/N) Σ_n (∂L_n/∂θ_i)^2 — the ewc.pytorch _diag_fisher estimator."""
    model, x, y = _toy_regression()
    fisher, n = estimate_empirical_fisher(model, _backwards(model, x, y), 1.0, model.zero_grad)
    assert n == x.shape[0]
    params = dict(model.named_parameters())
    ref = {k: torch.zeros_like(p) for k, p in params.items()}
    for i in range(x.shape[0]):
        grads = torch.autograd.grad(_sample_loss(model, x, y, i), list(params.values()))
        for k, gr in zip(params, grads):
            ref[k] += gr * gr / x.shape[0]
    assert set(fisher) == set(ref)
    for k in ref:
        assert torch.allclose(fisher[k], ref[k], atol=1e-7), k
    assert all(p.grad is None for p in model.parameters()), "Fisher pass must leave no grads behind"
    # the squared batch-MEAN gradient is a different (smaller) quantity — why the pass is per-sample
    batch_grads = torch.autograd.grad(((model(x) - y) ** 2).mean(), list(params.values()))
    assert any(not torch.allclose(fisher[k], gb * gb, atol=1e-7) for k, gb in zip(params, batch_grads))


def test_fisher_unscales_loss_scale():
    model, x, y = _toy_regression(seed=2)
    f1, _ = estimate_empirical_fisher(model, _backwards(model, x, y), 1.0, model.zero_grad)
    f2, _ = estimate_empirical_fisher(model, _backwards(model, x, y, scale=1024.0), 1024.0, model.zero_grad)
    for k in f1:
        assert torch.allclose(f1[k], f2[k], rtol=1e-5, atol=1e-9), k


def test_fisher_fail_loud_and_trainable_only():
    model, x, y = _toy_regression()
    assert _raises(RuntimeError, estimate_empirical_fisher, model, iter([]), 1.0, model.zero_grad), \
        "zero samples must raise"
    assert _raises(RuntimeError, estimate_empirical_fisher, model,
                   _backwards(model, x, y, scale=float("inf")), 1.0, model.zero_grad), \
        "non-finite grads must raise"
    model[0].weight.requires_grad = False
    fisher, _ = estimate_empirical_fisher(model, _backwards(model, x, y), 1.0, model.zero_grad)
    assert "0.weight" not in fisher and "2.weight" in fisher


def test_add_ewc_grads_matches_autograd():
    model, _, _ = _toy_regression(seed=4)
    theta_star = {n: p.detach().clone() for n, p in model.named_parameters()}
    torch.manual_seed(5)
    fisher = {n: torch.rand_like(p) for n, p in model.named_parameters()}
    lam = 7.0
    # at θ = θ*: zero penalty, zero grad
    assert add_ewc_grads(model, fisher, theta_star, lam) == 0.0
    assert all(torch.count_nonzero(p.grad) == 0 for p in model.parameters())
    model.zero_grad()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))
    explicit = sum((lam * fisher[n] * (p - theta_star[n]) ** 2).sum() for n, p in model.named_parameters())
    ref = torch.autograd.grad(explicit, list(model.parameters()))
    for p in model.parameters():
        p.grad = torch.ones_like(p)                         # pre-existing JEPA grads: EWC must ADD
    val = add_ewc_grads(model, fisher, theta_star, lam)
    assert abs(val - explicit.item()) < 1e-5 * max(1.0, abs(explicit.item()))
    for p, r in zip(model.parameters(), ref):
        assert torch.allclose(p.grad, 1.0 + r, atol=1e-6)
    model[0].bias.requires_grad = False
    model[0].bias.grad = None
    add_ewc_grads(model, fisher, theta_star, lam)
    assert model[0].bias.grad is None, "frozen params are skipped"


def test_ewc_reduces_forgetting_on_toy_tasks():
    """Behavioral check of the m09d order (task-B backward → add_ewc_grads → step): with the Fisher
    anchor, task-A loss after learning task B stays lower than with naive fine-tuning."""
    torch.manual_seed(0)
    xa, xb = torch.randn(64, 4), torch.randn(64, 4)
    wa, wb = torch.randn(4, 1), torch.randn(4, 1)
    ya, yb = xa @ wa, xb @ wb
    base = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        base.weight.copy_(wa.T)                              # θ* = the task-A optimum
    theta_star = {n: p.detach().clone() for n, p in base.named_parameters()}
    # at the exact optimum every residual is 0 → zero Fisher; add label noise so F reflects task A
    ya_noisy = ya + 0.3 * torch.randn_like(ya)
    fisher, _ = estimate_empirical_fisher(base, _backwards(base, xa, ya_noisy), 1.0, base.zero_grad)

    def train_b(lam):
        m = copy.deepcopy(base)
        opt = torch.optim.SGD(m.parameters(), lr=0.05)
        for _ in range(200):
            opt.zero_grad()
            F.mse_loss(m(xb), yb).backward()
            if lam > 0:
                add_ewc_grads(m, fisher, theta_star, lam)
            opt.step()
        with torch.no_grad():
            return F.mse_loss(m(xa), ya).item(), (m.weight - theta_star["weight"]).norm().item()

    loss_naive, dist_naive = train_b(0.0)
    loss_ewc, dist_ewc = train_b(5.0)          # λ small enough that lr·2λF stays < 1 (stable SGD)
    assert loss_ewc == loss_ewc and loss_naive == loss_naive, "NaN in toy run"
    assert loss_ewc < 0.5 * loss_naive, (loss_ewc, loss_naive)
    assert dist_ewc < dist_naive, (dist_ewc, dist_naive)


# ── resume state ──────────────────────────────────────────────────────────

def test_resume_state_roundtrip_through_real_anchor():
    """contssl_resume_state rides save_training_checkpoint(extra=...) and restores exactly."""
    save_training_checkpoint = _import_with_av_stub("utils.training").save_training_checkpoint
    torch.manual_seed(0)
    g = build_cassle_predictor(8, 16)
    g(torch.randn(6, 8))                                    # train-mode forward moves BN running stats
    model, _, _ = _toy_regression()
    fisher = {n: torch.rand_like(p) for n, p in model.named_parameters()}
    with tempfile.TemporaryDirectory() as tmp:
        for head, fish in ((g, None), (None, fisher)):
            path = Path(tmp) / "m09c_ckpt_latest.pt"
            save_training_checkpoint(path, model, None, None, None, None, None, 7, 0.0, full=False,
                                     extra={"resume_stage_idx": 0, "resume_local_step": 3,
                                            **contssl_resume_state(head, fish)})
            ck = torch.load(path, map_location="cpu", weights_only=False)
            assert ck["resume_local_step"] == 3 and ck["step"] == 7
            if head is not None:
                g2 = build_cassle_predictor(8, 16)
                assert restore_contssl_state(ck, g2, ewc_enabled=False) is None
                for k, v in g.state_dict().items():
                    assert torch.equal(v, g2.state_dict()[k]), k
            else:
                f2 = restore_contssl_state(ck, None, ewc_enabled=True)
                assert set(f2) == set(fisher)
                assert all(torch.equal(f2[k], fisher[k]) for k in fisher)


def test_restore_fails_loud_on_old_anchor():
    old_anchor = {"student": {}, "step": 5}
    assert _raises(KeyError, restore_contssl_state, old_anchor, build_cassle_predictor(4, 8), False)
    assert _raises(KeyError, restore_contssl_state, old_anchor, None, True)
    assert restore_contssl_state(old_anchor, None, False) is None
    assert contssl_resume_state(None, None) == {}
    assert set(contssl_resume_state(build_cassle_predictor(4, 8), None)) == {CASSLE_STATE_KEY}
    assert set(contssl_resume_state(None, {"w": torch.zeros(1)})) == {FISHER_STATE_KEY}


# ── config loading ────────────────────────────────────────────────────────

def test_config_loads_and_validates_for_both_arms():
    for arm in ARMS:
        cfg = _merged_cfg(arm)
        method = validate_contssl_cfg(cfg)
        assert method == arm.split("_")[0], (arm, method)
        assert cfg["drift_control"]["enabled"] is False
        stages = cfg["surgery"]["stages"]
        assert len(stages) == 1 and stages[0]["unfreeze_below"] == 1.0, "all blocks trainable"
        assert cfg["replay"]["raw_pretrain_pct"] == 1.0, "continual SSL on RAW clips"
        if method == "cassle":
            c = cfg["contssl"]["cassle"]
            assert (c["hidden_dim"], c["weight"]) == (2048, 1.0), "cassle predictive-distiller defaults"
            assert cfg["surgery"]["teacher_mode"] == "FROZEN"
        else:
            assert "n_fisher_batches" not in cfg["contssl"]["ewc"], "retired online-window key"


def test_validate_rejects_bad_configs():
    cases = []
    c = _merged_cfg("cassle_encoder")
    c["surgery"]["teacher_mode"] = "EMA"
    cases.append(("cassle with EMA teacher", c, ValueError))
    c = _merged_cfg("ewc_encoder")
    c["drift_control"]["enabled"] = True
    cases.append(("ewc with drift double-anchor", c, ValueError))
    c = _merged_cfg("ewc_encoder")
    c["contssl"]["ewc"]["n_fisher_samples"] = 0
    cases.append(("ewc with 0 Fisher samples", c, ValueError))
    c = _merged_cfg("ewc_encoder")
    del c["contssl"]["ewc"]["lambda"]
    cases.append(("ewc missing lambda", c, KeyError))
    c = _merged_cfg("cassle_encoder")
    c["contssl"]["method"] = "lwf"
    cases.append(("unknown method", c, ValueError))
    for name, cfg, exc in cases:
        assert _raises(exc, validate_contssl_cfg, cfg), f"{name}: did not raise {exc.__name__}"


# ── CLI wiring: run_train.sh → m09d argparse → merged config ─────────────

def _case_block(sh: str, arm: str) -> str:
    m = re.search(rf"^\s*{re.escape(arm)}\)\s*\n(.*?)^\s*;;", sh, re.S | re.M)
    assert m, f"run_train.sh has no case block for {arm}"
    return m.group(1)


def _shell_flags(block: str) -> list:
    return re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)", block)


def test_run_train_wiring_reaches_m09d_and_validates():
    from utils import arm_registry
    from utils.config import load_merged_config
    sh = (REPO / "scripts" / "run_train.sh").read_text()
    pipe = _pipeline()
    m09d = _import_m09d()
    parser = m09d.build_parser()
    invoke = re.search(r'python -u "\$RUNNER" "\$\{MODE_FLAG\}" \\\n(.*?)2>&1 \| tee', sh, re.S)
    recipe = re.search(r"RECIPE_V2_ARGS=\((.*?)\)\n", sh, re.S)
    assert invoke and recipe, "run_train.sh trainer invocation / RECIPE_V2_ARGS not found"
    # m09d must not receive --mask-remap (m09c1-only flag, guarded by RUNNER in run_train.sh)
    assert 'if [ "$RUNNER" = "src/m09c1_surgery_encoder.py" ]' in sh
    flags = _shell_flags(invoke.group(1)) + _shell_flags(recipe.group(1)) + ["--taxonomy-labels-json"]
    for arm in ARMS:
        block = _case_block(sh, arm)
        assert 'RUNNER="src/m09d_contssl_encoder.py"' in block, arm
        prefix = re.search(r'MODULE_PREFIX="([^"]+)"', block).group(1)
        tag = re.search(r'VARIANT_TAG="([^"]+)"', block).group(1)
        assert f"arm_train_configs.{arm}" in block, arm
        assert arm_registry.arm2dir()[arm] == f"{prefix}_{tag}", (arm, prefix, tag)
        assert arm_registry.arm2enc()[arm] == arm
        train_cfg = pipe["arm_train_configs"][arm]
        assert (REPO / train_cfg).is_file(), train_cfg
        y = load_merged_config(_default_model_cfg_path(), train_cfg)
        s = y["surgery"]
        onoff = {True: "on", False: "off"}
        values = {   # what run_train.sh resolves from the train yaml (its _y / _onoff helpers)
            "--teacher-mode": s["teacher_mode"],
            "--lp-ft-stage0": onoff[s["lp_ft_stage0"]["enabled"]],
            "--warmup-mode": s["warmup_mode"],
            "--subset-mode": "recipe_v3",
            "--saliency": onoff[y["optimization"]["loss"]["saliency_weighting"]],
            "--spd": onoff[y["optimization"]["spd"]["enabled"]],
            "--replay": "on" if y["replay"]["raw_pretrain_pct"] > 0 else "off",
            "--model-config": _default_model_cfg_path(),
            "--train-config": train_cfg,
            "--cache-policy": "1",
            "--init-from-ckpt": "hf://owner/repo/m09a_ckpt_best.pt",
        }
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--SANITY"]
            for f in flags:
                action = parser._option_string_actions.get(f)
                assert action is not None, f"run_train.sh passes {f}, m09d does not accept it"
                argv += [f] if action.nargs == 0 else [f, values.get(f, f"{tmp}/{f.strip('-')}")]
            args = parser.parse_args(argv)
            assert args.SANITY and args.no_wandb
            cfg = m09d.merge_config_with_args(load_merged_config(args.model_config, args.train_config), args)
            assert validate_contssl_cfg(cfg) == arm.split("_")[0]
            assert cfg["checkpoint"]["output_dir"] == args.output_dir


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
