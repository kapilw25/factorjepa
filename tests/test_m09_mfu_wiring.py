"""CPU tests for the training MFU (Model FLOPs Utilization) logging in m09d / m09e / m09f (plan row N25).

m09c1 and m09b log MFU through src/utils/mfu_calculator.py (the /mfu skill's 6-edit pattern): the
dense-BF16 peak measured once per run inside torch.random.fork_rng, one calculator per stage built after
that stage's trainability is set, `mfu_rep = mfu_calc.report(...)` right after the windowed throughput,
`**mfu_rep` in the jsonl step record, "mfu" / "mfu_6n" / "tokens_per_s" in the wandb row, and
`mfu=...` in the tqdm postfix. N25 wires the same into m09d (CaSSLe, EWC), m09e (Auto-RGN) and m09f
(full fine-tuning, LP-FT).

What runs (no GPU, no model, no training):
  1. the FLOPs count of build_calculator on a toy model (frozen params excluded from N_train) and the
     report fields at a known throughput, against the formulas written out by hand;
  2. the peak benchmark path on CPU with tiny GEMM sizes (same pipeline.yaml keys the trainers read);
  3. wiring: every MFU statement of m09b / m09d / m09e / m09f is AST-identical to m09c1's, placed in the
     same order (peak before the stage loop; calculator after the trainability call, before the optimizer;
     report after the throughput, before the step record);
  4. the trainer's own step-log statements (throughput -> mfu_rep -> step_record), cut out by AST and
     run with a toy calculator: the jsonl row carries mfu, mfu_6n, tokens_per_sec with the right values.

Runs without pytest (same collector as tests/test_contssl.py); the trainers are parsed, never imported.

USAGE (repo root, any venv with torch + numpy + yaml):
    set -o pipefail; python -u tests/test_m09_mfu_wiring.py 2>&1 | tee logs/test_m09_mfu_wiring_$(date +%Y%m%d_%H%M%S).log
"""
import ast
import copy
import sys
import traceback
import types
from pathlib import Path

import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils.mfu_calculator import (  # noqa: E402
    MFUCalculator, build_calculator, measure_peak_flops, measured_peak_flops, tokens_per_clip,
)

REFERENCE = "m09c1_surgery_encoder"
WIRED = ("m09b_peft_encoder", "m09d_contssl_encoder", "m09e_autorgn_encoder", "m09f_naiveft_encoder")
REPORT_KEYS = {"mfu", "mfu_6n", "tokens_per_sec"}
WANDB_KEYS = ("mfu", "mfu_6n", "tokens_per_s")


# ── fixtures ──────────────────────────────────────────────────────────────

def _tree(module: str) -> ast.Module:
    return ast.parse((REPO / "src" / f"{module}.py").read_text())


def _train(tree: ast.Module) -> ast.FunctionDef:
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")


def _stage_try(fn: ast.FunctionDef) -> int:
    hits = [i for i, st in enumerate(fn.body) if isinstance(st, ast.Try) and any(
        isinstance(s, ast.For) and ast.unparse(s.iter) == "enumerate(stages)" for s in st.body)]
    assert len(hits) == 1, len(hits)
    return hits[0]


def _stage_loop(fn: ast.FunctionDef) -> ast.For:
    return next(s for s in fn.body[_stage_try(fn)].body
                if isinstance(s, ast.For) and ast.unparse(s.iter) == "enumerate(stages)")


def _assign_to(body: list, name: str) -> int:
    hits = [i for i, st in enumerate(body) if isinstance(st, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in st.targets)]
    assert len(hits) == 1, f"expected one `{name} = ...` in this block, found {len(hits)}"
    return hits[0]


def _body_holding(root, name: str) -> list:
    """The statement list (anywhere under root) that holds the `name = ...` assignment."""
    for node in ast.walk(root):
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            if isinstance(stmts, list) and any(
                    isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in st.targets)
                    for st in stmts):
                return stmts
    raise AssertionError(f"no `{name} = ...` under the given node")


def _dump(node) -> str:
    return ast.dump(node, include_attributes=False)


def _mfu_import(tree: ast.Module) -> ast.ImportFrom:
    hits = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "utils.mfu_calculator"]
    assert len(hits) == 1, len(hits)
    return hits[0]


def _peak_with(fn: ast.FunctionDef) -> int:
    hits = [i for i, st in enumerate(fn.body) if isinstance(st, ast.With) and "measured_peak_flops" in ast.unparse(st)]
    assert len(hits) == 1, f"expected one pre-loop peak benchmark block, found {len(hits)}"
    return hits[0]


def _mfu_print(stmts: list) -> ast.Expr:
    hits = [st for st in stmts if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
            and ast.unparse(st.value.func) == "print" and "[mfu] peak=" in ast.unparse(st)]
    assert len(hits) == 1, len(hits)
    return hits[0]


def _dict_value(d: ast.Dict, key) -> ast.AST:
    for k, v in zip(d.keys, d.values):
        if (k is None and key is None) or (isinstance(k, ast.Constant) and k.value == key):
            return v
    raise AssertionError(f"dict has no key {key!r}")


def _postfix_call(fn: ast.FunctionDef) -> ast.Call:
    hits = [n for n in ast.walk(_stage_loop(fn)) if isinstance(n, ast.Call)
            and ast.unparse(n.func) == "pbar.set_postfix_str" and "step/s" in ast.unparse(n)]
    assert len(hits) == 1, len(hits)
    return hits[0]


def _toy():
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(10, 10), nn.Linear(10, 5))
    pred = nn.Linear(5, 5)
    for p in enc[0].parameters():
        p.requires_grad = False                       # a frozen block: in N_fwd, not in N_train
    return enc, pred


TOY_ARCH = {"crop_size": 32, "patch_size": 16, "tubelet_size": 2, "depth": 3, "embed_dim": 8}


# ── FLOPs count ───────────────────────────────────────────────────────────

def test_flops_count_toy_config():
    enc, pred = _toy()
    peak = 1.0e5                                      # toy scale: MFU lands near 0.5, not rounded to 0
    calc = build_calculator(forward_modules=[enc, pred], trainable_modules=[enc, pred],
                            model_cfg=TOY_ARCH, num_frames=4, peak_flops=peak)
    n_fwd = (10 * 10 + 10) + (10 * 5 + 5) + (5 * 5 + 5)
    n_train = (10 * 5 + 5) + (5 * 5 + 5)
    T = (4 // 2) * (32 // 16) ** 2
    assert (calc.n_fwd, calc.n_train, calc.seq_len) == (n_fwd, n_train, T) == (195, 85, 8)
    attn = TOY_ARCH["depth"] * TOY_ARCH["embed_dim"] * T
    assert calc.f_train == 2 * n_fwd + 4 * n_train + 12 * attn
    assert calc.f_train_6n == 6 * n_fwd + 12 * attn
    assert calc.f_fwd == 2 * n_fwd + 4 * attn
    steps_per_s, batch = 0.5, 4
    tok = calc.tokens_per_sec_from_steps(steps_per_s, batch)
    assert tok == steps_per_s * batch * T
    rep = calc.report(tok, "train")
    assert set(rep) == REPORT_KEYS
    assert rep["mfu"] == round(tok * calc.f_train / peak, 6)
    assert rep["mfu_6n"] == round(tok * calc.f_train_6n / peak, 6)
    assert rep["tokens_per_sec"] == round(tok, 1)
    assert rep["mfu"] < rep["mfu_6n"], "frozen params: honest count is below the dense 6N count"
    # trainability changes N_train only (why each trainer rebuilds the calculator per stage)
    for p in enc[0].parameters():
        p.requires_grad = True
    calc2 = build_calculator(forward_modules=[enc, pred], trainable_modules=[enc, pred],
                             model_cfg=TOY_ARCH, num_frames=4, peak_flops=peak)
    assert calc2.n_train == calc2.n_fwd == n_fwd and calc2.f_train == calc2.f_train_6n


def test_real_arch_tokens_per_clip_and_fail_loud():
    pipe = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())
    model = yaml.safe_load((REPO / pipe["backbone_model_configs"][pipe["default_backbone"]]).read_text())["model"]
    T = tokens_per_clip(model["crop_size"], model["patch_size"], model["tubelet_size"], 16)
    assert T == (16 // model["tubelet_size"]) * (model["crop_size"] // model["patch_size"]) ** 2
    for bad in ((0, 1, 1, 1, 1, 1.0), (10, 20, 1, 1, 1, 1.0), (10, 5, 1, 1, 1, 0.0)):
        try:
            MFUCalculator(*bad)
        except ValueError:
            continue
        raise AssertionError(f"MFUCalculator{bad} must raise")


def test_peak_benchmark_path_on_cpu():
    pipe = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())
    assert set(pipe["mfu"]) >= {"gemm_bench_size", "gemm_bench_iters", "gemm_bench_warmup"}
    tiny = copy.deepcopy(pipe)
    tiny["mfu"].update(gemm_bench_size=64, gemm_bench_iters=2, gemm_bench_warmup=1)
    cpu = torch.device("cpu")
    assert measured_peak_flops(tiny, cpu) > 0
    assert measure_peak_flops(cpu, torch.float32, size=32, iters=2, warmup=1) > 0
    del tiny["mfu"]["gemm_bench_iters"]
    try:
        measured_peak_flops(tiny, cpu)
    except KeyError:
        return
    raise AssertionError("a missing pipeline.yaml mfu key must raise KeyError")


# ── wiring vs m09c1 ───────────────────────────────────────────────────────

def _wiring(module: str) -> dict:
    tree = _tree(module)
    fn = _train(tree)
    t = _stage_try(fn)
    p = _peak_with(fn)
    assert p < t, f"{module}: peak benchmark must run before the stage loop"
    loop = _stage_loop(fn)
    c = _assign_to(loop.body, "mfu_calc")
    o = _assign_to(loop.body, "optimizer")
    # the stage's trainability step: set_trainable_prefix (m09c1/d/f), the Auto-RGN if/else that falls
    # back to it (m09e), or m09b's logged skip (the peft wrap owns trainability)
    trainability = [i for i, st in enumerate(loop.body) if "set_trainable_prefix" in ast.unparse(st)]
    assert trainability and max(trainability) < c < o, \
        f"{module}: calculator must follow the trainability call and precede build_optimizer"
    step_body = _body_holding(loop, "mfu_rep")
    r = _assign_to(step_body, "mfu_rep")
    thr = _assign_to(step_body, "throughput")
    rec = _assign_to(step_body, "step_record")
    assert thr < r < rec, f"{module}: report must follow the throughput and precede the step record"
    step_record = step_body[rec].value
    wb = step_body[_assign_to(step_body, "wb_metrics")].value
    return {
        "import": _dump(_mfu_import(tree)),
        "peak": _dump(fn.body[p]),
        "calculator": _dump(loop.body[c]),
        "print": _dump(_mfu_print(loop.body)),
        "report": _dump(step_body[r]),
        "throughput_block": [_dump(st) for st in step_body[r - 5:r + 1]],
        "step_record_mfu": _dump(_dict_value(step_record, None)),
        "wandb": {k: _dump(_dict_value(wb, k)) for k in WANDB_KEYS},
        "postfix": _dump(_postfix_call(fn)),
    }


def test_trainers_match_m09c1_wiring():
    ref = _wiring(REFERENCE)
    assert ref["step_record_mfu"] == _dump(ast.Name(id="mfu_rep", ctx=ast.Load()))
    for module in WIRED:
        got = _wiring(module)
        for part, want in ref.items():
            assert got[part] == want, f"{module}: MFU {part} differs from {REFERENCE}"


def test_every_m09_encoder_trainer_logs_mfu():
    """No m09 encoder trainer is left without the import (guards a future copy-first arm)."""
    for path in sorted((REPO / "src").glob("m09*_encoder.py")):
        tree = ast.parse(path.read_text())
        names = {a.name for n in tree.body if isinstance(n, ast.ImportFrom)
                 and n.module == "utils.mfu_calculator" for a in n.names}
        assert {"build_calculator", "measured_peak_flops"} <= names, f"{path.name} lacks MFU logging"


# ── the trainers' own step-log statements, executed ───────────────────────

def _step_log_program(module: str) -> ast.Module:
    """From the trainer's step loop: `running_loss += jepa_val` … `step_record = {...}` (inclusive)."""
    fn = _train(_tree(module))
    body = _body_holding(_stage_loop(fn), "mfu_rep")
    start = next(i for i, st in enumerate(body) if isinstance(st, ast.AugAssign)
                 and ast.unparse(st) == "running_loss += jepa_val")
    end = _assign_to(body, "step_record")
    return ast.fix_missing_locations(ast.Module(body=body[start:end + 1], type_ignores=[]))


def test_step_log_rows_carry_mfu():
    enc, pred = _toy()
    calc = build_calculator(forward_modules=[enc, pred], trainable_modules=[enc, pred],
                            model_cfg=TOY_ARCH, num_frames=4, peak_flops=1.0e9)
    batch, window_start, now = 4, 100.0, 110.0
    for module in (REFERENCE, *WIRED):
        prog = _step_log_program(module)
        free = {n.id for n in ast.walk(prog) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        ns = {name: 0.0 for name in free}             # loss / lr / grad values: any number
        ns.update({"__builtins__": __builtins__, "round": round, "mfu_calc": calc, "batch_size": batch,
                   "running_loss": 0.0, "window_steps": 4, "window_start": window_start,
                   "time": types.SimpleNamespace(time=lambda: now), "global_step": 7, "stage_name": "s0"})
        exec(compile(prog, f"<{module} step log>", "exec"), ns)
        steps_per_s = 5 / (now - window_start)        # window_steps 4 -> 5 after this step
        tok = steps_per_s * batch * calc.seq_len
        want = calc.report(tok, "train")
        assert ns["mfu_rep"] == want, (module, ns["mfu_rep"], want)
        row = ns["step_record"]
        assert {k: row[k] for k in REPORT_KEYS} == want, module
        assert row["step"] == 7 and row["stage"] == "s0", module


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
