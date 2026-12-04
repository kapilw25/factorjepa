"""CPU tests for the finalize-only resume guard of the m09 encoder trainers (plan row N24).

A run that FINISHED training but died before finalization (e.g. the random-view POC that crashed in
finalize_training) restarts from its newest stage-complete anchor; every stage is then skipped and the
trainer goes straight to the post-loop finalize path. optimizer / scheduler / jepa_val are only bound
INSIDE the stage loop, so a trainer without the pre-loop guard `optimizer = scheduler = jepa_val = None`
dies with UnboundLocalError at the ckpt_best save. m09c1 / m09b / m09d carried the guard; N24 adds it to
m09e (Auto-RGN) and m09f (full fine-tuning, LP-FT).

What runs (no GPU, no checkpoint download, no training):
  1. static: in each trainer's train(), every name the post-loop code reads (directly, or through a
     nested helper it calls) that the stage loop binds must also be bound before the loop;
  2. mutation: deleting the guard from the source makes check 1 fail (the check can see the bug);
  3. decision: the trainer's OWN resume block (cut out of train() by AST) plus its stage-skip test run
     on a fake output dir with tiny CPU anchors: no anchor -> every stage trains; a stage-complete anchor
     of the last stage -> every stage is skipped and the guard binds what finalize reads; a newer
     mid-stage _latest anchor -> the last stage resumes; cache policy 2 -> no resume.

Runs without pytest (same collector as tests/test_contssl.py). The trainers are never imported (their
import chain needs PyAV and peft): the source is parsed, and the few globals the resume block reads are
taken from the same modules the trainer imports them from (CHECKPOINT_PREFIX from its own AST).

USAGE (repo root, any venv with torch + numpy + yaml):
    set -o pipefail; python -u tests/test_m09_finalize_resume.py 2>&1 | tee logs/test_m09_finalize_resume_$(date +%Y%m%d_%H%M%S).log
"""
import ast
import copy
import os
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

# trainer module -> arms it runs (scripts/run_train.sh RUNNER), for the real stage lists
TRAINERS = {
    "m09c1_surgery_encoder": ("surgery_3stage_DI_encoder",),
    "m09b_peft_encoder": ("peft_lora_encoder",),
    "m09d_contssl_encoder": ("cassle_encoder", "ewc_encoder"),
    "m09e_autorgn_encoder": ("surgical_autorgn_encoder",),
    "m09f_naiveft_encoder": ("full_ft_encoder", "lpft_encoder"),
}
GUARDED = ("optimizer", "scheduler", "jepa_val")


# ── fixtures ──────────────────────────────────────────────────────────────

def _train_def(source: str) -> ast.FunctionDef:
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "train":
            return node
    raise AssertionError("no top-level def train(...)")


def _source(module: str) -> str:
    return (REPO / "src" / f"{module}.py").read_text()


def _is_stage_loop(node) -> bool:
    return (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
            and ast.unparse(node.iter) == "enumerate(stages)"
            and ast.unparse(node.target) == "(stage_idx, stage_cfg)")


def _stage_try_index(fn: ast.FunctionDef) -> int:
    """Index (in train()'s top-level body) of the try statement that holds the stage loop."""
    hits = [i for i, st in enumerate(fn.body)
            if isinstance(st, ast.Try) and any(_is_stage_loop(s) for s in st.body)]
    assert len(hits) == 1, f"expected one top-level try holding the stage loop, found {len(hits)}"
    return hits[0]


def _stage_loop(fn: ast.FunctionDef) -> ast.For:
    return next(s for s in fn.body[_stage_try_index(fn)].body if _is_stage_loop(s))


_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _walk_scope(node, into_comps: bool):
    """ast.walk over ONE function scope: never descends into nested function / class / lambda bodies
    (their names are local to them); comprehension bodies (own scope in Python 3) only if into_comps."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        for child in ast.iter_child_nodes(n):
            if isinstance(child, _DEFS):
                if not isinstance(child, ast.Lambda):
                    yield child                       # the def binds its own name
                continue
            if isinstance(child, _COMPS) and not into_comps:
                continue
            stack.append(child)


def _bound(nodes) -> set:
    """Names bound in the enclosing function scope (comprehension targets are not)."""
    out = set()
    for top in nodes:
        for n in _walk_scope(top, into_comps=False):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                out.update((a.asname or a.name).split(".")[0] for a in n.names)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                out.add(n.name)
    return out


def _loads(nodes) -> set:
    """Names read from the enclosing function scope (a comprehension's own targets excluded)."""
    out = set()
    for top in nodes:
        for n in _walk_scope(top, into_comps=False):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                out.add(n.id)
            elif isinstance(n, _COMPS):
                own = {t.id for g in n.generators for t in ast.walk(g.target) if isinstance(t, ast.Name)}
                out |= {m.id for m in ast.walk(n) if isinstance(m, ast.Name)
                        and isinstance(m.ctx, ast.Load)} - own
    return out


def _reads_in_order(stmts) -> set:
    """Reads of names not yet bound by an EARLIER post-loop statement (or by the statement's own
    `with ... as x` / `for x in` header, which binds before its body runs)."""
    reads, bound_so_far = set(), set()
    for st in stmts:
        header = set()
        for n in _walk_scope(st, into_comps=False):
            if isinstance(n, (ast.With, ast.AsyncWith)):
                header |= _bound([i.optional_vars for i in n.items if i.optional_vars is not None])
            elif isinstance(n, (ast.For, ast.AsyncFor)):
                header |= _bound([n.target])
        reads |= _loads([st]) - bound_so_far - header
        bound_so_far |= _bound([st])
    return reads


def _free_names(fdef: ast.FunctionDef) -> set:
    """Names a nested helper reads from the enclosing train() scope (loads minus its own locals)."""
    a = fdef.args
    params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
    params |= {x.arg for x in (a.vararg, a.kwarg) if x is not None}
    inner = [n for n in ast.walk(fdef) if n is not fdef]
    local = params | {n.id for n in inner if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return {n.id for n in inner if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - local


def unbound_after_skip_all(fn: ast.FunctionDef) -> set:
    """Names the post-loop finalize path reads that only the stage loop binds (UnboundLocal or
    NameError on a resume that skips every stage)."""
    t = _stage_try_index(fn)
    before, loop_try, after = fn.body[:t], fn.body[t], fn.body[t + 1:]
    nested = {n.name: n for n in fn.body if isinstance(n, ast.FunctionDef)}
    loop = _stage_loop(fn)
    read_after = _reads_in_order(list(loop_try.finalbody) + list(after))
    called = {n.func.id for top in after for n in ast.walk(top)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    for name in called & set(nested):
        read_after |= _free_names(nested[name])
    a = fn.args
    params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
    bound_before = _bound(before) | params
    return (read_after & _bound([loop])) - bound_before


def _without_guard(source: str) -> str:
    """The trainer source with every pre-loop `optimizer = ... = None` statement removed."""
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    t = _stage_try_index(fn)
    keep = []
    for i, st in enumerate(fn.body):
        is_guard = (i < t and isinstance(st, ast.Assign) and isinstance(st.value, ast.Constant)
                    and st.value.value is None
                    and any(isinstance(g, ast.Name) and g.id == "optimizer" for g in st.targets))
        if not is_guard:
            keep.append(st)
    assert len(keep) == len(fn.body) - 1, "expected exactly one guard statement to remove"
    fn.body = keep
    return ast.unparse(tree)


# ── resume decision harness (runs the trainer's own resume code on CPU) ────

def _resume_block(fn: ast.FunctionDef) -> list:
    """train()'s top-level statements from `resume_after_stage = -1` through the resume `if`."""
    body = fn.body
    start = next(i for i, st in enumerate(body) if isinstance(st, ast.Assign)
                 and ast.unparse(st) == "resume_after_stage = -1")
    end = next(i for i, st in enumerate(body) if i > start and isinstance(st, ast.If)
               and "is_recompute(args.cache_policy)" in ast.unparse(st.test))
    return body[start:end + 1], end


def _decision_program(fn: ast.FunctionDef) -> ast.Module:
    """resume block + the pre-loop `X = ... = None` statements (the guard) + the stage loop reduced
    to its own skip test followed by a `_trained.append(stage_idx)` marker."""
    block, end = _resume_block(fn)
    t = _stage_try_index(fn)
    nones = [st for st in fn.body[end + 1:t] if isinstance(st, ast.Assign)
             and isinstance(st.value, ast.Constant) and st.value.value is None
             and all(isinstance(g, ast.Name) for g in st.targets)]
    loop = copy.deepcopy(_stage_loop(fn))
    skip = loop.body[0]
    assert isinstance(skip, ast.If) and ast.unparse(skip.test) == "stage_idx <= resume_after_stage", \
        "the stage loop must open with the resume skip test"
    assert isinstance(skip.body[-1], ast.Continue)
    loop.body = [skip, ast.parse("_trained.append(stage_idx)").body[0]]
    mod = ast.Module(body=[*block, *nones, loop], type_ignores=[])
    return ast.fix_missing_locations(mod)


class _TorchCPU(types.SimpleNamespace):
    """Stand-in for the `torch` global of the extracted resume block: CPU map_location, no CUDA."""

    @staticmethod
    def load(path, map_location, weights_only):
        assert map_location == "cuda", "trainer resume block loads onto cuda (shimmed to cpu here)"
        return torch.load(path, map_location="cpu", weights_only=weights_only)

    cuda = types.SimpleNamespace(empty_cache=lambda: None)


def _toy_modules():
    torch.manual_seed(0)
    return nn.Linear(3, 3), nn.Linear(3, 3), nn.Linear(3, 2)


def _save_anchor(path: Path, step: int, extra: dict, mtime: float) -> dict:
    student, teacher, predictor = _toy_modules()
    with torch.no_grad():
        student.weight.fill_(float(step))             # distinguishes which anchor got loaded
    ck = {"student": student.state_dict(), "teacher": teacher.state_dict(),
          "predictor": predictor.state_dict(), "step": step, **extra}
    torch.save(ck, path)
    os.utime(path, (mtime, mtime))
    return ck


def _module_constant(source: str, name: str):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"no module-level {name}")


def _imported_from(source: str, name: str) -> str:
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and any((a.asname or a.name) == name for a in node.names):
            return node.module
    raise AssertionError(f"{name} is not imported at module level")


def run_decision(module: str, out_dir: Path, stages: list, cache_policy: str) -> dict:
    """Execute the trainer's resume decision on `out_dir`; returns the resulting namespace.
    The globals the block reads are the trainer's own (same import source, constant read from its
    AST); train() locals are CPU stand-ins. Any other free name raises NameError (fail loud)."""
    from utils import cache_policy as cp
    from utils import contssl
    src = _source(module)
    fn = _train_def(src)
    assert _imported_from(src, "is_recompute") == "utils.cache_policy", module
    student, teacher, predictor = _toy_modules()
    ns = {
        "__builtins__": __builtins__,
        "torch": _TorchCPU(), "is_recompute": cp.is_recompute,
        "CHECKPOINT_PREFIX": _module_constant(src, "CHECKPOINT_PREFIX"),
        "output_dir": out_dir, "stages": stages, "args": types.SimpleNamespace(cache_policy=cache_policy),
        "student": student, "teacher": teacher, "predictor": predictor, "uw_module": None,
        "global_step": 0, "_trained": [],
    }
    if "restore_contssl_state" in ast.unparse(fn):    # m09d: CaSSLe / EWC state rides the anchor
        assert _imported_from(src, "restore_contssl_state") == "utils.contssl", module
        ns.update({"restore_contssl_state": contssl.restore_contssl_state,
                   "cassle_head": None, "ewc_enabled": False})
    exec(compile(_decision_program(fn), f"<{module}.train resume decision>", "exec"), ns)
    ns["_student_w"] = float(student.weight.detach()[0, 0])
    return ns


def _stages_of(arm: str) -> list:
    from utils.config import load_merged_config
    pipe = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())
    model_cfg = pipe["backbone_model_configs"][pipe["default_backbone"]]
    return load_merged_config(model_cfg, pipe["arm_train_configs"][arm])["surgery"]["stages"]


# ── tests ─────────────────────────────────────────────────────────────────

def test_post_loop_reads_are_bound_before_the_stage_loop():
    for module in TRAINERS:
        missing = unbound_after_skip_all(_train_def(_source(module)))
        assert not missing, f"{module}: finalize reads names only the stage loop binds: {sorted(missing)}"


def test_guard_statement_present_before_loop():
    for module in TRAINERS:
        fn = _train_def(_source(module))
        t = _stage_try_index(fn)
        guards = [st for st in fn.body[:t] if isinstance(st, ast.Assign)
                  and isinstance(st.value, ast.Constant) and st.value.value is None
                  and {g.id for g in st.targets if isinstance(g, ast.Name)} >= set(GUARDED)]
        assert len(guards) == 1, f"{module}: expected one `optimizer = scheduler = jepa_val = None` guard"


def test_check_catches_a_missing_guard():
    for module in ("m09e_autorgn_encoder", "m09f_naiveft_encoder", "m09c1_surgery_encoder"):
        missing = unbound_after_skip_all(_train_def(_without_guard(_source(module))))
        assert set(GUARDED) <= missing, f"{module}: mutation not detected, got {sorted(missing)}"


def test_no_anchor_trains_every_stage():
    for module, arms in TRAINERS.items():
        for arm in arms:
            stages = _stages_of(arm)
            with tempfile.TemporaryDirectory() as tmp:
                ns = run_decision(module, Path(tmp), stages, cache_policy="1")
            assert ns["resume_after_stage"] == -1 and ns["global_step"] == 0, (module, arm)
            assert ns["_trained"] == list(range(len(stages))), (module, arm, ns["_trained"])


def test_finished_run_skips_every_stage_and_guard_binds_finalize_inputs():
    """Training done, finalize crashed: newest anchor = stage-complete anchor of the LAST stage."""
    for module, arms in TRAINERS.items():
        for arm in arms:
            stages = _stages_of(arm)
            last = len(stages) - 1
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                now = time.time()
                if last > 0:                          # an older stage anchor must lose to the newer one
                    _save_anchor(out / f"m09c_ckpt_stage{last - 1}.pt", 10, {}, now - 100)
                _save_anchor(out / f"m09c_ckpt_stage{last}.pt", 42, {}, now)
                ns = run_decision(module, out, stages, cache_policy="1")
            assert ns["resume_after_stage"] == last and ns["global_step"] == 42, (module, arm)
            assert ns["_trained"] == [], f"{module}/{arm}: a finished run re-trained {ns['_trained']}"
            assert ns["_student_w"] == 42.0, "weights must come from the newest anchor"
            for name in GUARDED:
                assert name in ns and ns[name] is None, f"{module}/{arm}: {name} unbound after skip-all"


def test_mid_stage_latest_anchor_resumes_the_last_stage():
    for module, arms in TRAINERS.items():
        for arm in arms:
            stages = _stages_of(arm)
            last = len(stages) - 1
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                now = time.time()
                if last > 0:
                    _save_anchor(out / f"m09c_ckpt_stage{last - 1}.pt", 30, {}, now - 100)
                _save_anchor(out / "m09c_ckpt_latest.pt", 37,
                             {"resume_stage_idx": last, "resume_local_step": 7}, now)
                ns = run_decision(module, out, stages, cache_policy="1")
            assert ns["resume_into_stage"] == last and ns["resume_local_step"] == 7, (module, arm)
            assert ns["resume_after_stage"] == last - 1 and ns["global_step"] == 37, (module, arm)
            assert ns["_trained"] == [last], (module, arm, ns["_trained"])


def test_recompute_policy_ignores_anchors():
    for module, arms in TRAINERS.items():
        stages = _stages_of(arms[0])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            _save_anchor(out / f"m09c_ckpt_stage{len(stages) - 1}.pt", 42, {}, time.time())
            ns = run_decision(module, out, stages, cache_policy="2")
        assert ns["resume_after_stage"] == -1 and ns["global_step"] == 0, module
        assert ns["_trained"] == list(range(len(stages))), module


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
