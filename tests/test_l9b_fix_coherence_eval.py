"""CPU tests for plan task L9b: scripts/run_eval.sh can score the dispersion fix's 3 arms (G15, m09g) on the coherence
rows of the 1B 10k test clips, and the runbook block runs exactly the stages that write those rows.

Code under test:
  scripts/run_eval.sh                 the resolvers every stage uses (_split_enc, _arm_dir, _train_root_for,
                                      encoder_ckpt_for, encoder_predictor_ckpt_for, motion_aux_head_for, _model_cfg_for,
                                      _enc_kind), run as bash on the script's own text with the real configs; the
                                      Dec 27 2026 fix adds m09g to encoder_predictor_ckpt_for (before it, Stages 8 and
                                      8b skipped these arms with only a warning)
  src/m09g_dispersion_encoder.py      writes the checkpoint names the resolvers point at
  src/m12a/m12e/m12f                  accept the 3 eval names (their --encoder / --variant choices) and own the metrics
  overleaf/runbook_gpu.md (L9b)       skips every stage except 2, 3, 8b and 8c, names the 3 arms, logs every command

What runs: bash and python on the repo's own files (no GPU, no checkpoint, no network). PyAV is absent on the CPU
devbox: an import-only `av` stub is registered so the m12 modules import (utils.video_io needs av at import).
What only a GPU run can show: the stages' wall time and memory, and the per-clip values themselves.

Runs without pytest (same collector as tests/test_g15_dispersion.py).
USAGE (repo root, any venv with torch + numpy + yaml):
    set -o pipefail; python -u tests/test_l9b_fix_coherence_eval.py 2>&1 | tee logs/test_l9b_fix_coherence_eval_$(date +%Y%m%d_%H%M%S).log
"""
import importlib.util
import os
import re
import subprocess
import sys
import traceback
import types
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
if "av" not in sys.modules and importlib.util.find_spec("av") is None:
    sys.modules["av"] = types.ModuleType("av")       # import-only stub: utils.video_io needs PyAV at import

RUN_EVAL = REPO / "scripts" / "run_eval.sh"
RUNBOOK = REPO / "overleaf" / "runbook_gpu.md"
BB = "vjepa_2_1_vitg"
FIX_ARMS = ["surgery_raw_dispersion_encoder", "surgery_raw_dispersion_seed2_encoder",
            "surgery_raw_dispersion_seed3_encoder"]
FUNCS = ["_train_root_for", "_model_cfg_for", "_arm_dir", "_split_enc", "frozen_ckpt_for", "encoder_ckpt_for",
         "motion_aux_head_for", "encoder_predictor_ckpt_for", "_enc_kind"]
SETUP_PREFIXES = ['PIPELINE_YAML="configs/pipeline.yaml"', 'EX="scripts/lib/yaml_extract.py"',
                  '_AREG="src/utils/arm_registry.py"', '_EVAL_TOKENS="$(python "$_AREG" eval-tokens)"',
                  "declare -A _ARM_DIR _ARM_TRAIN", "while IFS=$'\\t' read -r _t _d _n;",
                  "mode_key=$(echo \"$MODE\"", "EVAL_BACKBONE=\"${ITER18_BACKBONE:-", "declare -A _TRAIN_ROOT_CACHE",
                  'ENCODER_CKPT="${ENCODER_CKPT:-', "PROBE_REG=$(python"]
ROWS = {"m12a": ["action top-1"], "m12e": ["teacher_free", "rollout", "tdist"],
        "m12f": ["aot", "tov", "pace", "tcc"]}   # m12f's tcc writes TCC tau and TCC cycle error


def _function_text(src: str, name: str) -> str:
    m = re.search(rf"^{re.escape(name)}\(\) \{{.*?^\}}", src, flags=re.S | re.M)
    assert m, f"run_eval.sh defines no function {name}()"
    return m.group(0)


def _setup_text(src: str) -> str:
    lines = src.splitlines()
    out = []
    for p in SETUP_PREFIXES:
        hits = [ln for ln in lines if ln.strip().startswith(p)]
        assert hits, f"run_eval.sh has no line starting with {p!r}"
        out.append(hits[0])
    return "\n".join(out)


def resolve(names: list, src: str = None) -> dict:
    """Run run_eval.sh's own setup lines and resolver functions in bash on `names` (full eval names).
    Returns {name: {bb, arm, enc_ckpt, pred_ckpt, head, model_cfg, kind}}; kind is resolved only for names in
    configs/eval/probe_encoders.yaml (an unregistered name stops _enc_kind, as it stops run_eval.sh)."""
    src = RUN_EVAL.read_text() if src is None else src
    reg = yaml.safe_load((REPO / "configs" / "eval" / "probe_encoders.yaml").read_text())["encoders"]
    script = "\n".join(["set -euo pipefail", "MODE=POC", _setup_text(src)] + [_function_text(src, f) for f in FUNCS] + [
        'for E in "$@"; do',
        '  read -r bb arm <<<"$(_split_enc "$E")"',
        '  k=-; if [ "${REG_NAMES/ $E /}" != "$REG_NAMES" ]; then k="$(_enc_kind "$E")"; fi',
        '  printf "%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n" "$E" "$bb" "$arm" "$(encoder_ckpt_for "$E")" '
        '"$(encoder_predictor_ckpt_for "$E")" "$(motion_aux_head_for "$E")" "$(_model_cfg_for "$E")" "$k"',
        "done"])
    env = dict(os.environ, ITER18_BACKBONE=BB, REG_NAMES=" " + " ".join(reg) + " ",
               PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    res = subprocess.run(["bash", "-c", script, "harness", *names], capture_output=True, text=True, cwd=REPO, env=env)
    assert res.returncode == 0, res.stderr[-3000:]
    out = {}
    for line in res.stdout.strip().splitlines():
        e, bb, arm, enc, pred, head, mcfg, kind = line.split("\t")
        out[e] = {"bb": bb, "arm": arm, "enc_ckpt": enc, "pred_ckpt": pred, "head": head, "model_cfg": mcfg,
                  "kind": kind}
    assert sorted(out) == sorted(names), (sorted(out), sorted(names))
    return out


def _train_root() -> str:
    res = subprocess.run([sys.executable, "src/utils/output_paths.py", "train-dir", "poc", BB],
                         capture_output=True, text=True, cwd=REPO)
    assert res.returncode == 0, res.stderr
    return res.stdout.strip()


def test_fix_arms_resolve_like_raw():
    names = [f"{BB}_{a}" for a in FIX_ARMS] + [f"{BB}_surgery_raw_encoder"]
    r = resolve(names)
    root = _train_root()
    assert root == "outputs/poc/vjepa_2_1_vitg_1B/train", root
    for a in FIX_ARMS:
        x = r[f"{BB}_{a}"]
        d = f"{root}/m09g_{a}"
        assert (x["bb"], x["arm"]) == (BB, a), x
        assert x["enc_ckpt"] == f"{d}/student_encoder.pt", x
        assert x["pred_ckpt"] == f"{d}/m09c_ckpt_best.pt", x
        assert x["head"] == f"{d}/motion_aux_head.pt", x
    raw = r[f"{BB}_surgery_raw_encoder"]
    for a in FIX_ARMS:
        x = r[f"{BB}_{a}"]
        assert (x["kind"], x["model_cfg"]) == (raw["kind"], raw["model_cfg"]) == ("vjepa", "configs/model/vjepa2_1_vitg.yaml")
        assert Path(x["pred_ckpt"]).name == Path(raw["pred_ckpt"]).name == "m09c_ckpt_best.pt"


def test_every_encoder_arm_has_a_predictor_checkpoint():
    tok = subprocess.run([sys.executable, "src/utils/arm_registry.py", "eval-tokens"], capture_output=True, text=True,
                         cwd=REPO)
    assert tok.returncode == 0, tok.stderr
    names = [f"{BB}_{t}" for t in tok.stdout.split() if t.endswith("_encoder")]
    r = resolve(names)
    empty = [n for n, x in r.items() if not x["pred_ckpt"]]
    assert not empty, f"Stages 8 and 8b would skip: {empty}"
    for n, x in r.items():
        want = "m09a_ckpt_best.pt" if "/m09a_" in x["pred_ckpt"] else "m09c_ckpt_best.pt"
        assert x["pred_ckpt"].endswith("/" + want), (n, x["pred_ckpt"])


def test_the_test_catches_the_pre_fix_resolver():
    src = RUN_EVAL.read_text()
    assert src.count("|m09g_*)") == 1, "the m09g case of encoder_predictor_ckpt_for is missing"
    r = resolve([f"{BB}_{a}" for a in FIX_ARMS], src=src.replace("|m09g_*)", ")"))
    assert all(x["pred_ckpt"] == "" for x in r.values()), r


def test_m09g_writes_the_files_the_resolvers_name():
    src = (REPO / "src" / "m09g_dispersion_encoder.py").read_text()
    assert 'CHECKPOINT_PREFIX = "m09c_ckpt"' in src, "eval reads m09c_ckpt_best.pt"
    assert 'artifact("student_encoder")' in src and "export_student_for_eval(" in src
    from utils.data_paths import artifact
    assert str(artifact("student_encoder")).endswith("student_encoder.pt"), artifact("student_encoder")
    reg = yaml.safe_load((REPO / "configs" / "arm_registry.yaml").read_text())["arms"]
    for a in FIX_ARMS:
        assert reg[a]["dir"] == f"m09g_{a}" and reg[a]["encoder"] == a, reg[a]


def test_m12_modules_accept_the_fix_arms_and_own_the_rows():
    import m12a_action_top1 as m12a
    import m12e_predictor_temporal as m12e
    import m12f_encoder_temporal as m12f
    for a in FIX_ARMS:
        n = f"{BB}_{a}"
        assert n in m12a.ENCODERS, f"m12a --encoder rejects {n}"
        assert n in m12e.KNOWN_VARIANTS, f"m12e --variant rejects {n}"
        assert n in m12f.KNOWN_VARIANTS, f"m12f --variant rejects {n}"
    assert set(ROWS["m12e"]) <= set(m12e.METRICS), list(m12e.METRICS)
    assert set(ROWS["m12f"]) <= set(m12f.METRICS), list(m12f.METRICS)


def _l9b_section() -> str:
    text = RUNBOOK.read_text()
    m = re.search(r"^## [^\n]*L9b:.*?(?=^## |\Z)", text, flags=re.S | re.M)
    assert m, "overleaf/runbook_gpu.md has no L9b section"
    return m.group(0)


def test_runbook_block_runs_the_stages_of_the_eight_rows():
    sec = _l9b_section()
    stages = set(re.findall(r"should_skip (\d+[a-z]?)\b", RUN_EVAL.read_text()))   # every stage run_eval.sh gates
    skips = re.findall(r"SKIP_STAGES=([\w,]+)", sec)
    assert len(skips) == 1, skips
    skipped = set(skips[0].split(","))
    assert skipped <= stages, skipped - stages
    assert stages - skipped == {"2", "3", "8b", "8c"}, sorted(stages - skipped)
    assert "PT_METRIC=all" in sec and "ET_METRIC=all" in sec
    assert "ITER18_BACKBONE=vjepa_2_1_vitg" in sec and "EVAL_CORPUS=eval_10k" in sec and "--POC" in sec
    loops = re.findall(r"for A in ([^;]+); do", sec)
    assert loops and all(lp.split() == FIX_ARMS for lp in loops), loops


def test_runbook_block_follows_the_owner_format():
    sec = _l9b_section()
    blocks = re.findall(r"```bash\n(.*?)```", sec, flags=re.S)
    assert len(blocks) >= 3, len(blocks)
    tee = re.compile(r"2>&1 \| tee \"?logs/[\w${}]+_\$\(date \+%Y%m%d_%H%M%S\)\.log\"?$")
    runs = ("python ", "run_eval.sh", "nvidia-smi")
    for b in blocks:
        assert "set -o pipefail" in b
        assert "WHERE: GPU box" in b, b[:200]
        logical = [ln for ln in re.sub(r"\\\n\s*", " ", b).splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        body = []                                     # lines of the current top-level loop
        for ln in logical:
            s = ln.strip()
            if any(r in s for r in runs) and "git " not in s:
                assert tee.search(s), f"command without a timestamped tee log: {s}"
            if ln.startswith("for "):
                body = [ln]
            elif ln.startswith("done"):              # a top-level loop: its own log, or every command in it logged
                assert tee.search(s) or any(any(r in x for r in runs) for x in body), f"loop without a log: {body}"
                body = []
            elif body:
                body.append(ln)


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
