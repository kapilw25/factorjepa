"""CPU tests for plan row G15: RAW plus the dispersion penalty lambda * (D_batch - D_start)^2.

Code under test:
  src/utils/contraction_tests.per_clip_dispersion   THE dispersion D (M2 / G9 part 1), now a function
  src/utils/dispersion_penalty.py                    penalty, pooled_loss_fn term, D_start, validation D, lambda gate
  src/utils/dispersion_sweep.py                      sweep lambdas + validation-only lambda choice
  src/m09g_dispersion_encoder.py                     the trainer (cp m09c1 + the penalty)
  configs/train/surgery_raw_dispersion*_encoder.yaml, configs/arm_registry.yaml, configs/pipeline.yaml, run_train.sh

What runs (tiny random tensors and toy modules only: no GPU, no checkpoint, no training launch):
  unit         the penalty against a hand-computed value, gradients reach the encoder features (gradcheck and a
               toy encoder), zero penalty and zero gradient at D_batch = D_start, the term's fail-loud contract,
               the null-lambda gate, D_start / validation D helpers, RNG isolation of the D_start draw;
  integration  merged configs differ from RAW's only in the dispersion block and the names, the registry
               resolves the arms and kind, m09g's argparse parses the exact CLI run_train.sh builds (seed runs
               and sweep runs), one loss forward + backward through utils.motion_aux_loss.run_motion_aux_step
               (the call m09g makes every step) on a toy encoder, the sweep report's choice on fake runs.
What only a GPU run can show: bf16 numerics of D_batch, memory, the D_start / validation-D wall time.

Runs without pytest (same collector as tests/test_contssl.py). PyAV is absent on the CPU devbox: an import-only
`av` stub is registered so `import m09g_dispersion_encoder` (utils.video_io needs av at import) succeeds.

USAGE (repo root, any venv with torch + numpy + yaml + scipy):
    set -o pipefail; python -u tests/test_g15_dispersion.py 2>&1 | tee logs/test_g15_dispersion_$(date +%Y%m%d_%H%M%S).log
"""
import copy
import importlib
import importlib.util
import json
import random
import re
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

import utils.contraction_tests as ct  # noqa: E402
import utils.dispersion_penalty as dp  # noqa: E402
import utils.dispersion_sweep as ds  # noqa: E402
import utils.motion_aux_loss as ma  # noqa: E402
from utils.config import load_merged_config  # noqa: E402
from utils.data_paths import artifact  # noqa: E402

ARMS = {   # G15 arm → the RAW arm it must equal except for the dispersion block and the names
    "surgery_raw_dispersion_encoder": "surgery_raw_encoder",
    "surgery_raw_dispersion_seed2_encoder": "surgery_raw_seed2_encoder",
    "surgery_raw_dispersion_seed3_encoder": "surgery_raw_seed3_encoder",
}
SEEDS = {"surgery_raw_dispersion_encoder": 42, "surgery_raw_dispersion_seed2_encoder": 43,
         "surgery_raw_dispersion_seed3_encoder": 44}
BACKBONE = "vjepa_2_1_vitg"          # G15 runs on the 1B ViT-g
MP_OFF = {"enabled": False}          # autocast off → exact fp32 CPU math
DTYPE = torch.bfloat16               # the trainer's dtype object (unused while autocast is off)
B, C, T, H, W = 6, 3, 2, 2, 3        # 6 clips, 12 tokens each
D = 5                                # toy embed_dim
CPU = torch.device("cpu")


# ── fixtures ──────────────────────────────────────────────────────────────

def _raises(exc, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


class Sizer:
    """AdaptiveBatchSizer stand-in: fixed sub-batch size, no OOM on CPU."""

    def __init__(self, size: int):
        self.size, self.min_size = size, 1

    def on_oom(self):
        raise AssertionError("unexpected OOM path on CPU")

    def after_batch_success(self):
        """No VRAM to watch on CPU: the size stays fixed."""


class ToyEncoder(nn.Module):
    """(B, C, T, H, W) → tokens (B, N, D); hierarchical (B, N, 4D) while return_hierarchical is True, like the
    V-JEPA 2.1 ViT at train time (the last D columns are the non-hierarchical output)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(C, D)
        self.mix = nn.Linear(D, D)
        self.return_hierarchical = True

    def forward(self, x):
        z = self.mix(torch.tanh(self.proj(x.flatten(2).transpose(1, 2))))
        return torch.cat([z] * 4, dim=-1) if self.return_hierarchical else z


def _clips(seed: int = 0, n: int = B):
    return torch.randn(n, C, T, H, W, generator=torch.Generator().manual_seed(seed))


def _pooled(enc: ToyEncoder, x) -> torch.Tensor:
    """Last-layer mean-pooled feature, as run_motion_aux_step computes it (hierarchical off for the call)."""
    had = enc.return_hierarchical
    enc.return_hierarchical = False
    try:
        return enc(x).mean(dim=1)
    finally:
        enc.return_hierarchical = had


def _pipeline() -> dict:
    return yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())


def _model_cfg_path() -> str:
    return _pipeline()["backbone_model_configs"][BACKBONE]


def _merged(arm: str) -> dict:
    return load_merged_config(_model_cfg_path(), _pipeline()["arm_train_configs"][arm])


def _diff_paths(a, b, prefix: str = "") -> set:
    """Dotted paths where two nested dicts differ (a key present on one side only is reported at its own path)."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return set() if a == b else {prefix}
    out = set()
    for k in set(a) | set(b):
        p = f"{prefix}.{k}" if prefix else str(k)
        if k not in a or k not in b:
            out.add(p)
        else:
            out |= _diff_paths(a[k], b[k], p)
    return out


def _import_m09g():
    return importlib.import_module("m09g_dispersion_encoder")


# ── unit: the one definition of D ─────────────────────────────────────────

def test_per_clip_dispersion_equals_the_previous_inline_formula():
    """contraction_tests used to inline: normalise rows with np.linalg.norm, then sum((u - u.mean(0))^2, 1)."""
    rng = np.random.default_rng(0)
    for n, d in ((7, 3), (50, 16), (2, 1408)):
        x = rng.standard_normal((n, d)) * rng.uniform(0.1, 10.0, size=(n, 1))
        u = x / np.linalg.norm(x, axis=1, keepdims=True)
        old = np.sum((u - u.mean(axis=0)) ** 2, axis=1)
        new = ct.per_clip_dispersion(x)
        assert np.max(np.abs(new - old)) < 1e-12, (n, d, np.max(np.abs(new - old)))
        t = ct.per_clip_dispersion(torch.from_numpy(x))           # same function on torch float64
        assert np.max(np.abs(t.numpy() - old)) < 1e-12
        assert abs(new.mean() - (1.0 - np.sum(u.mean(axis=0) ** 2))) < 1e-12, "mean D = 1 - |mean unit vector|^2"


def test_one_definition_of_dispersion():
    """The penalty imports contraction_tests' function; neither file re-implements the formula."""
    assert dp.per_clip_dispersion is ct.per_clip_dispersion
    ct_src = (REPO / "src/utils/contraction_tests.py").read_text()
    assert "np.sum((u - u.mean(axis=0)) ** 2" not in ct_src, "contraction_tests still inlines D"
    assert ct_src.count("u.mean(axis=0)") == 1, "D written more than once in contraction_tests"
    dp_src = (REPO / "src/utils/dispersion_penalty.py").read_text()
    assert ".mean(axis=0)" not in dp_src and ".mean(dim=0)" not in dp_src, "dispersion_penalty re-derives D"


# ── unit: the penalty ─────────────────────────────────────────────────────

def test_penalty_matches_hand_computed_value():
    """Rows (3,0), (0,0.5), (-2,0) normalise to (1,0), (0,1), (-1,0); centroid (0, 1/3); squared distances
    10/9, 4/9, 10/9; D = 8/9 (= 1 - 1/9). With D_start = 0.5, lambda = 2: 2 * (8/9 - 1/2)^2 = 49/162."""
    f = torch.tensor([[3.0, 0.0], [0.0, 0.5], [-2.0, 0.0]], dtype=torch.float64)
    per = ct.per_clip_dispersion(f)
    assert torch.allclose(per, torch.tensor([10 / 9, 4 / 9, 10 / 9], dtype=torch.float64), atol=1e-12)
    pen, d = dp.dispersion_penalty(f, 0.5, 2.0)
    assert abs(float(d) - 8 / 9) < 1e-6 and abs(float(pen) - 49 / 162) < 1e-6, (float(d), float(pen))
    term = dp.DispersionPenaltyTerm(0.5, 2.0)
    assert abs(float(term(f)) - 49 / 162) < 1e-6
    v = term.values()
    assert abs(v["dispersion_batch"] - 8 / 9) < 1e-6 and abs(v["loss_dispersion"] - 49 / 162) < 1e-6
    assert v["dispersion_start"] == 0.5 and v["dispersion_lambda"] == 2.0


def test_penalty_gradients_flow_to_encoder_features():
    """Autograd gradient of the penalty w.r.t. the pooled features matches finite differences (gradcheck,
    float64) and the chain rule, and a backward through a toy encoder reaches every encoder weight."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(6, 4, dtype=torch.float64, generator=g, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: dp.dispersion_penalty(t, 0.3, 7.0)[0], (x,), eps=1e-6, atol=1e-6)
    enc = ToyEncoder()
    pooled = _pooled(enc, _clips(2))
    pen, _ = dp.dispersion_penalty(pooled, float(dp.batch_dispersion(pooled.detach())) + 0.05, 3.0)
    pen.backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    # chain rule: dP/dfeat = 2 * lambda * (D - D_start) * dD/dfeat
    feats = pooled.detach().clone().requires_grad_(True)
    pen2, d2 = dp.dispersion_penalty(feats, 0.2, 3.0)
    (gp,) = torch.autograd.grad(pen2, feats)
    feats2 = pooled.detach().clone().requires_grad_(True)
    (gd,) = torch.autograd.grad(dp.batch_dispersion(feats2), feats2)
    assert torch.allclose(gp, 2 * 3.0 * (float(d2) - 0.2) * gd, atol=1e-6)


def test_penalty_is_zero_when_d_batch_equals_d_start():
    enc = ToyEncoder()
    pooled = _pooled(enc, _clips(3))
    d0 = float(dp.batch_dispersion(pooled.detach()))
    term = dp.DispersionPenaltyTerm(d0, 1000.0)
    pen = term(pooled)
    assert float(pen) == 0.0, float(pen)
    pen.backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None and float(p.grad.abs().max()) == 0.0, name
    assert term.values()["loss_dispersion"] == 0.0


def test_penalty_term_fails_loud():
    f = torch.randn(4, 3)
    term = dp.DispersionPenaltyTerm(0.1, 1.0)
    assert _raises(RuntimeError, term.values), "values() before the forward called it"
    term(f)
    assert _raises(RuntimeError, term, f), "second call in one step"
    assert _raises(ValueError, dp.DispersionPenaltyTerm, 0.1, -1.0)
    assert _raises(ValueError, dp.DispersionPenaltyTerm, float("nan"), 1.0)
    assert _raises(ValueError, dp.DispersionPenaltyTerm, 0.1, float("inf"))
    assert _raises(ValueError, dp.DispersionPenaltyTerm(0.1, 1.0), torch.randn(1, 3)), "one clip has no spread"
    zero_row = torch.cat([torch.zeros(1, 3), torch.randn(3, 3)])
    assert _raises(RuntimeError, dp.DispersionPenaltyTerm(0.1, 1.0), zero_row), "zero-norm row → non-finite"


def test_null_lambda_gate():
    """yaml_extract prints the yaml's null as 'None': refused with the run-the-sweep message, never a number."""
    for text in ("None", "null", "", "~"):
        try:
            dp.parse_lambda(text)
        except ValueError as e:
            assert "sweep" in str(e), str(e)
        else:
            raise AssertionError(f"parse_lambda accepted {text!r}")
    for bad in ("-1", "nan", "inf", "-0.5"):
        assert _raises(ValueError, dp.parse_lambda, bad), bad
    assert dp.parse_lambda("10.0") == 10.0 and dp.parse_lambda("0") == 0.0
    m09g = _import_m09g()
    ns = types.SimpleNamespace(dispersion_lambda="None")
    assert _raises(SystemExit, m09g.resolve_dispersion_lambda, ns), "m09g must FATAL on a null lambda"
    ns = types.SimpleNamespace(dispersion_lambda="100.0")
    m09g.resolve_dispersion_lambda(ns)
    assert ns.dispersion_lambda == 100.0


# ── unit: D_start / validation D helpers ─────────────────────────────────

def test_pooled_features_mirror_the_motion_aux_forward():
    """Sub-batched, no-grad pooling = run_motion_aux_step's forward (hierarchical off, last output, mean over
    tokens); return_hierarchical is restored."""
    enc = ToyEncoder()
    x = _clips(4, n=5)
    got = dp.pooled_features(enc, 5, lambda i, j: x[i:j], MP_OFF, DTYPE, Sizer(2))
    assert enc.return_hierarchical is True
    assert not got.requires_grad
    assert torch.allclose(got, _pooled(enc, x), atol=1e-6)


def test_start_dispersion_is_the_mean_batch_estimator():
    enc = ToyEncoder()
    batches = [_clips(10 + k, n=4) for k in range(3)]
    out = dp.start_dispersion(enc, iter(batches), MP_OFF, DTYPE, Sizer(3))
    per = [float(dp.batch_dispersion(_pooled(enc, b))) for b in batches]
    allp = torch.cat([_pooled(enc, b) for b in batches])
    assert out["n_batches"] == 3 and out["batch_size"] == 4 and out["n_clips"] == 12
    assert abs(out["d_start"] - float(np.mean(per))) < 1e-6
    assert abs(out["d_all_clips"] - float(dp.batch_dispersion(allp))) < 1e-6
    assert all(abs(a - b) < 1e-6 for a, b in zip(out["d_start_per_batch"], per))
    assert _raises(RuntimeError, dp.start_dispersion, enc, iter([_clips(1, n=4), _clips(2, n=3)]), MP_OFF, DTYPE,
                   Sizer(4)), "batches of different sizes"
    assert _raises(RuntimeError, dp.start_dispersion, enc, iter([]), MP_OFF, DTYPE, Sizer(4)), "no batches"


def test_clip_list_dispersion_on_probe_format():
    enc = ToyEncoder()
    x = _clips(5, n=7)                                            # (N, C, T, H, W)
    probe = [(f"k{i}", {}, x[i].permute(1, 0, 2, 3)) for i in range(7)]   # build_probe_clips: tensor[T, C, H, W]
    out = dp.clip_list_dispersion(enc, probe, CPU, MP_OFF, DTYPE, Sizer(3))
    want = float(dp.batch_dispersion(_pooled(enc, x)))
    assert out["n"] == 7 and abs(out["d"] - want) < 1e-6 and abs(out["per_clip"].mean() - out["d"]) < 1e-12
    assert _raises(ValueError, dp.clip_list_dispersion, enc, probe[:1], CPU, MP_OFF, DTYPE, Sizer(3))


def test_seeded_rng_isolates_the_training_streams():
    """Draws inside seeded_rng are reproducible; the global python / numpy / torch streams continue afterwards
    exactly as if the block had not run (the D_start draw consumes no training randomness)."""
    def draws():
        return (random.random(), float(np.random.rand()), float(torch.rand(1)))

    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    ref = [draws() for _ in range(3)]
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    got = [draws()]
    with dp.seeded_rng(15):
        inside_a = draws()
    got += [draws() for _ in range(2)]
    with dp.seeded_rng(15):
        inside_b = draws()
    assert got == ref, "seeded_rng leaked into the global streams"
    assert inside_a == inside_b, "seeded_rng draws are not reproducible"


class _ToyStartDataset(torch.utils.data.IterableDataset):
    """Draws like StreamingFactorDataset: its own rng from base_seed and the worker id, plus the global python,
    numpy and torch streams (crops, masks). Module-level so a spawned worker can unpickle it."""

    def __init__(self, base_seed, n):
        self.base_seed, self.n = base_seed, n

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = 0 if info is None else info.id
        rng = np.random.default_rng(((self.base_seed * 1_000_003) ^ (wid * 2_718_281)) & 0xFFFFFFFF)
        for _ in range(self.n):
            yield {"tensor": torch.tensor([rng.random(), random.random(), np.random.rand()]) + torch.rand(3)}


def test_start_loader_spawned_worker_draws_by_seed_alone():
    """Wed Dec 9 2026 hang: m09g decoded the D_start clips in its own process (num_workers=0), and the stage-0
    loader's forked workers then deadlocked. The fix draws them in ONE spawned worker seeded by
    seed_start_worker: the batches equal a fresh in-process iteration seeded the same way, repeat exactly, and
    leave the trainer's own streams untouched."""
    import functools
    ds, bs = _ToyStartDataset(15, 8), 4

    def spawned():
        dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=1, multiprocessing_context="spawn",
                                         worker_init_fn=functools.partial(dp.seed_start_worker, 15))
        return [b["tensor"] for b in dl]

    with dp.seeded_rng(0):
        dp.seed_start_worker(15, 0)
        flat = [s["tensor"] for s in ds]
    ref = [torch.stack(flat[i:i + bs]) for i in range(0, len(flat), bs)]
    random.seed(3)
    before = random.random()
    random.seed(3)
    with dp.seeded_rng(15):
        got_a = spawned()
    after = random.random()
    got_b = spawned()
    assert before == after, "the spawned D_start draw consumed the trainer's python stream"
    assert len(got_a) == len(ref) == 2
    assert all(torch.equal(a, r) for a, r in zip(got_a, ref)), "spawned worker draws differ from the seeded reference"
    assert all(torch.equal(a, b) for a, b in zip(got_a, got_b)), "spawned worker draws do not repeat"
    assert _raises(RuntimeError, dp.seed_start_worker, 15, 1)


def test_m09g_start_batches_never_decode_in_the_trainer_process():
    """Source guard for the fix: the streaming D_start loader is the one-worker spawn loader seeded by
    seed_start_worker, never the in-process num_workers=0 loader that left the forked workers deadlocked."""
    src = (REPO / "src" / "m09g_dispersion_encoder.py").read_text()
    block = src[src.index("def _start_batches():"):src.index("with seeded_rng(_start_seed):")]
    assert 'multiprocessing_context="spawn"' in block and "num_workers=1" in block
    assert "functools.partial(seed_start_worker, _start_seed)" in block
    assert "num_workers=0" not in block


# ── integration: configs, registry, CLI ─────────────────────────────────

def test_merged_configs_differ_from_raw_only_in_dispersion_and_names():
    for arm, raw in ARMS.items():
        a, r = _merged(arm), _merged(raw)
        diff = _diff_paths(a, r)
        assert diff == {"dispersion", "data.adapted_encoder", "data.output_dir"}, (arm, sorted(diff))
        assert a["data"]["seed"] == SEEDS[arm], (arm, a["data"]["seed"])
        assert a["data"]["adapted_encoder"] == f"vjepa_2_1_{arm}"
        assert a["data"]["output_dir"].endswith(f"m09g_{arm}")
        disp = a["dispersion"]
        sw = ds.sweep_cfg(_pipeline()["arm_train_configs"][arm])
        # null until the validation sweep writes its pick into the yaml (Wed Dec 9 2026: 100.0), then a swept value
        assert disp["lambda"] is None or float(disp["lambda"]) in [float(x) for x in sw["lambdas"]], \
            f"{arm}: lambda {disp['lambda']} is neither null nor one of the swept values {sw['lambdas']}"
        assert isinstance(disp["start_batches"], int) and disp["start_batches"] >= 1
        assert isinstance(disp["start_seed"], int)
        assert sw["reference_lambda"] in sw["lambdas"] and sw["max_epochs"] >= 1
        # RAW recipe facts m09g relies on (inherited, not restated)
        assert a["surgery"]["teacher_mode"] == "FROZEN"
        assert a["replay"]["raw_pretrain_pct"] == 1.0
        assert a["mask_shuffle"]["enabled"] is False
        assert all(a["motion_aux"]["enabled"][m] for m in ("sanity", "poc", "full"))
        assert not any(isinstance(v, dict) for k, v in disp.items() if k != "sweep"), \
            "no mode-gated dispersion value (POC and FULL must match)"


def test_registry_resolves_the_new_arms():
    from utils import arm_registry
    pipe = _pipeline()
    for arm in ARMS:
        assert arm_registry.kind_for(arm) == "baseline", "bespoke runner (m09g), not the m09c1 surgery default"
        assert arm in arm_registry.train_names()
        assert arm_registry.dir_for_token(arm) == f"m09g_{arm}"
        assert arm_registry.train_name_for_token(arm) == arm
        assert arm_registry.label_for(arm) == arm[:-len("_encoder")]
        assert arm_registry.paper_scorecard_group(arm) == "improvement"
        assert arm not in arm_registry.arm2enc(), "run by name, not by the scheduler DAG"
        assert (REPO / pipe["arm_train_configs"][arm]).is_file()


def _shell_flags(block: str) -> list:
    return re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)", block)


def test_run_train_wiring_parses_the_real_cli():
    """The m09g case block, the trainer invocation, RECIPE_V2_ARGS and both DISPERSION_ARGS forms of
    scripts/run_train.sh, parsed by m09g.build_parser() and merged into the config m09g trains with."""
    sh = (REPO / "scripts" / "run_train.sh").read_text()
    m09g = _import_m09g()
    parser = m09g.build_parser()
    case = re.search(r"^\s*(surgery_raw_dispersion_encoder\|[^)]*)\)\s*\n(.*?)^\s*;;", sh, re.S | re.M)
    assert case, "run_train.sh has no case block for the G15 arms"
    assert set(case.group(1).split("|")) == set(ARMS), case.group(1)
    block = case.group(2)
    assert 'RUNNER="src/m09g_dispersion_encoder.py"' in block
    assert 'MODULE_PREFIX="m09g_${SUBCMD%_encoder}"' in block and 'VARIANT_TAG="encoder"' in block
    invoke = re.search(r'python -u "\$RUNNER" "\$\{MODE_FLAG\}" \\\n(.*?)2>&1 \| tee', sh, re.S)
    recipe = re.search(r"RECIPE_V2_ARGS=\((.*?)\)\n", sh, re.S)
    disp = re.search(r"DISPERSION_ARGS=\(\)\n(.*?)\n        fi\n", sh, re.S)
    assert invoke and recipe and disp, "invocation / RECIPE_V2_ARGS / DISPERSION_ARGS block not found"
    assert '"${DISPERSION_ARGS[@]}"' in invoke.group(1)
    assert 'if [ "$RUNNER" = "src/m09c1_surgery_encoder.py" ]' in sh, "--mask-remap must stay m09c1-only"
    assert "--mask-remap" not in parser._option_string_actions, "m09g takes no --mask-remap"
    common = _shell_flags(invoke.group(1)) + _shell_flags(recipe.group(1)) + ["--taxonomy-labels-json"]
    assert set(_shell_flags(disp.group(1))) == {"--dispersion-lambda", "--max-epochs"}, _shell_flags(disp.group(1))
    assert "dispersion.sweep.max_epochs" in disp.group(1) and "dispersion.lambda)" in disp.group(1)
    pipe = _pipeline()
    for arm in ARMS:
        train_cfg = pipe["arm_train_configs"][arm]
        y = load_merged_config(_model_cfg_path(), train_cfg)
        s = y["surgery"]
        onoff = {True: "on", False: "off"}
        values = {   # what run_train.sh resolves from the train yaml (its _y / _onoff / yaml_extract calls)
            "--teacher-mode": s["teacher_mode"],
            "--lp-ft-stage0": onoff[s["lp_ft_stage0"]["enabled"]],
            "--warmup-mode": s["warmup_mode"],
            "--subset-mode": "recipe_v3",
            "--saliency": onoff[y["optimization"]["loss"]["saliency_weighting"]],
            "--spd": onoff[y["optimization"]["spd"]["enabled"]],
            "--replay": "on" if y["replay"]["raw_pretrain_pct"] > 0 else "off",
            "--model-config": _model_cfg_path(),
            "--train-config": train_cfg,
            "--cache-policy": "1",
            "--init-from-ckpt": "outputs/poc/vjepa_2_1_vitg_1B/train/m09a_pretrain_encoder/m09a_ckpt_best.pt",
        }
        sweep = ds.sweep_cfg(train_cfg)
        picked = y["dispersion"]["lambda"]   # null until the validation sweep writes its pick (Wed Dec 9 2026: 100.0)
        runs = [("null seed run", ["--dispersion-lambda", "None"]),   # what run_train.sh passes for a yaml null
                ("sweep run", ["--dispersion-lambda", ds.lambda_token(sweep["lambdas"][1]),
                               "--max-epochs", str(sweep["max_epochs"])])]
        if picked is not None:
            runs.append(("seed run", ["--dispersion-lambda", str(picked)]))
        for label, disp_argv in runs:
            with tempfile.TemporaryDirectory() as tmp:
                argv = ["--POC"]
                for f in common:
                    action = parser._option_string_actions.get(f)
                    assert action is not None, f"run_train.sh passes {f}, m09g does not accept it"
                    argv += [f] if action.nargs == 0 else [f, values.get(f, f"{tmp}/{f.strip('-')}")]
                args = parser.parse_args(argv + disp_argv)
                assert args.POC and args.no_wandb
                if label == "null seed run":
                    assert _raises(SystemExit, m09g.resolve_dispersion_lambda, args), \
                        f"{arm}: a null dispersion.lambda must stop the seed run"
                    continue
                m09g.resolve_dispersion_lambda(args)
                # factor_streaming.num_workers "auto" reads the box's cgroup RAM, which a CPU devbox may not expose;
                # the worker count is box tuning, not G15 wiring, so it is pinned for this merge only.
                auto_workers = m09g.resolve_stream_workers
                m09g.resolve_stream_workers = lambda v, label: v if isinstance(v, int) else 1
                try:
                    cfg = m09g.merge_config_with_args(
                        load_merged_config(args.model_config, args.train_config), args)
                finally:
                    m09g.resolve_stream_workers = auto_workers
                if label == "sweep run":
                    assert cfg["dispersion"]["lambda"] == sweep["lambdas"][1]
                    assert cfg["optimization"]["max_epochs"] == sweep["max_epochs"]
                else:
                    assert cfg["dispersion"]["lambda"] == float(picked), (arm, cfg["dispersion"]["lambda"], picked)
                assert cfg["checkpoint"]["output_dir"] == args.output_dir
                assert cfg["surgery"]["teacher_mode"] == "FROZEN" and cfg["motion_aux"]["enabled"] is True
                assert cfg["replay"]["raw_pretrain_pct"] == 1.0 and cfg["mask_shuffle"]["enabled"] is False


# ── integration: one loss forward + backward with the penalty ───────────

def test_loss_forward_backward_through_the_motion_aux_step():
    """m09g's per-step call: run_motion_aux_step(..., pooled_loss_fn=DispersionPenaltyTerm(D_start, lambda)).
    One backward gives the motion_aux gradient plus the penalty gradient; the logged D_batch is the D of the
    student's pooled feature; lambda = 0 leaves RAW's gradient unchanged."""
    ma_cfg = _merged("surgery_raw_dispersion_encoder")["motion_aux"]
    torch.manual_seed(0)
    base = ToyEncoder()
    head = ma.MotionAuxHead(D, 3, 4, hidden_dim=6, dropout=0.0, vec_mean=torch.zeros(4), vec_std=torch.ones(4))
    x = _clips(9)
    keys = [f"c{i}" for i in range(B)]
    rng = np.random.default_rng(3)
    lookup = {k: {"class_id": i % 3, "vec_motion": rng.standard_normal(4).astype(np.float32)}
              for i, k in enumerate(keys[:-1])}                       # last clip has no motion record
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    with torch.no_grad():
        pooled0 = _pooled(copy.deepcopy(base), x)
    d_start = float(dp.batch_dispersion(pooled0)) + 0.03             # contracted below the start: the penalty acts
    lam = 50.0

    def run(lam_, with_term=True):
        enc, hd = copy.deepcopy(base), copy.deepcopy(head)
        term = dp.DispersionPenaltyTerm(d_start, lam_) if with_term else None
        kw = {"pooled_loss_fn": term} if with_term else {}
        loss, _ = ma.run_motion_aux_step(enc, hd, ma_cfg, lookup, x, keys, scaler, MP_OFF, DTYPE, CPU, **kw)
        assert enc.return_hierarchical is True
        grads = {n: p.grad.clone() for n, p in enc.named_parameters()}
        return loss, grads, (term.values() if with_term else None)

    loss_pen, g_pen, vals = run(lam)
    loss_raw, g_raw, _ = run(0.0, with_term=False)
    loss_zero, g_zero, vals0 = run(0.0)
    assert loss_pen == loss_raw == loss_zero, "the motion_aux loss itself is unchanged"
    assert abs(vals["dispersion_batch"] - float(dp.batch_dispersion(pooled0))) < 1e-6
    assert abs(vals["loss_dispersion"] - lam * (vals["dispersion_batch"] - d_start) ** 2) < 1e-6
    assert vals0["loss_dispersion"] == 0.0
    # the penalty's gradient on its own, from a fresh copy
    enc = copy.deepcopy(base)
    pen, _ = dp.dispersion_penalty(_pooled(enc, x), d_start, lam)
    pen.backward()
    for n, p in enc.named_parameters():
        assert torch.allclose(g_pen[n], g_raw[n] + p.grad, atol=1e-6), n
        assert torch.allclose(g_zero[n], g_raw[n], atol=1e-7), f"lambda=0 changed RAW's gradient on {n}"
        assert p.grad.abs().sum() > 0, f"penalty gradient does not reach {n}"


def test_m09g_wiring_in_source():
    """m09g carries the penalty on the motion_aux forward, measures D_start on the frozen teacher before the
    stage loop inside seeded_rng, logs the per-step fields, scores val D at each probe; m09c1 and the shared
    training util stay free of G15 code."""
    src = (REPO / "src/m09g_dispersion_encoder.py").read_text()
    assert "pooled_loss_fn=disp_term" in src and "disp_term.values()" in src
    i_start = src.index("disp_start = start_dispersion(teacher, _start_batches()")
    assert src.rfind("with seeded_rng(_start_seed):", 0, i_start) > 0
    assert i_start < src.index("for stage_idx, stage_cfg in enumerate(stages):")
    for k in ("dispersion_batch", "dispersion_start", "dispersion_lambda", "loss_dispersion"):
        assert f'step_record["{k}"]' in src, k
    assert 'total_val += disp_vals["loss_dispersion"]' in src
    i_vd = src.index('pr["val_dispersion"] = round(_vd["d"], 6)')
    assert i_vd < src.index("apply_val_cycle_triggers("), "val D must be in the record before best-ckpt update"
    assert "mask_shuffle import" not in src and "apply_mask_remap" not in src
    assert 'CHECKPOINT_PREFIX = "m09c_ckpt"' in src, "run_train.sh / eval read m09c_ckpt_best.pt"
    for shared in ("src/m09c1_surgery_encoder.py", "src/utils/training.py"):
        assert "dispersion" not in (REPO / shared).read_text(), f"G15 code leaked into {shared}"


# ── integration: the lambda sweep report ─────────────────────────────────

def _fake_run(root: Path, lam: float, l1: float, vd: float, d_val_start: float, max_epochs: int, n_val: int = 451):
    run = root / f"lam_{ds.lambda_token(lam)}"
    run.mkdir(parents=True)
    pr = {"future_l1": l1, "future_l1_ci_half": 0.004, "val_dispersion": vd, "val_dispersion_ci_half": 0.003,
          "val_dispersion_n_clips": n_val, "val_dispersion_start": d_val_start}
    summary = {"steps": 280, "best_ckpt": {"global_step": 250, "probe_record": pr},
               "dispersion": {"lambda": lam, "max_epochs": max_epochs, "d_start": 0.17, "d_val_start": d_val_start,
                              "d_val_start_ci_half": 0.003}}
    (run / artifact("training_summary")).write_text(json.dumps(summary))


def test_sweep_report_picks_lambda_on_validation_only():
    cfg_path = _pipeline()["arm_train_configs"]["surgery_raw_dispersion_encoder"]
    sw = ds.sweep_cfg(cfg_path)
    assert sw["lambdas"] == [0.0, 10.0, 100.0, 1000.0], "update this fixture with the yaml grid"
    tol = sw["max_future_l1_increase"]
    ref_l1, d0 = 0.580, 0.173
    fake = {0.0: (ref_l1, 0.150), 10.0: (ref_l1 + tol / 4, 0.155), 100.0: (ref_l1 + tol / 2, 0.166),
            1000.0: (ref_l1 + 3 * tol, 0.172)}                       # 1000 recovers D best but loses the L1 gain
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "m09g_dispersion_sweep"
        for lam, (l1, vd) in fake.items():
            _fake_run(root, lam, l1, vd, d0, sw["max_epochs"])
        out = ds.report(cfg_path, root, root / "lambda_choice.json")
        assert out["chosen_lambda"] == 100.0, out["chosen_lambda"]
        assert out["eligible_lambdas"] == [0.0, 10.0, 100.0]
        assert out["split"] == "validation" and out["n_val_clips"] == 451
        assert json.loads((root / "lambda_choice.json").read_text())["chosen_lambda"] == 100.0
        assert "dispersion.lambda: 100.0" in out["yaml_line"]
        # incomplete sweep, a run of the wrong epoch budget → FATAL
        bad = Path(tmp) / "bad"
        for lam, (l1, vd) in list(fake.items())[:-1]:
            _fake_run(bad, lam, l1, vd, d0, sw["max_epochs"])
        assert _raises(RuntimeError, ds.report, cfg_path, bad, bad / "x.json"), "missing run"
        _fake_run(bad, 1000.0, ref_l1, 0.17, d0, sw["max_epochs"] + 1)
        assert _raises(RuntimeError, ds.report, cfg_path, bad, bad / "x.json"), "wrong epoch budget"
    # tie on |D change| → the smaller lambda
    rows = [{"lambda": 0.0, "future_l1": 0.5, "val_dispersion_change": -0.01},
            {"lambda": 10.0, "future_l1": 0.5, "val_dispersion_change": 0.01}]
    assert ds.select(rows, 0.0, 0.0)["chosen_lambda"] == 0.0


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
