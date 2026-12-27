"""CPU tests for L7 (overleaf/official_review/other_papers/TODOs.md row L7, owner approved Sun Dec 27 2026): three
one-part-off ablations of one-stage RAW (surgery_raw_onestage_encoder, seeds 1 to 3), three seeds each = 9 arms:

  emateacher  surgery.teacher_mode FROZEN -> EMA            (the frozen teacher off)
  allblocks   surgery.stages[0].unfreeze_below 0.167 -> 1.0 (partial freezing off: every encoder block trains)
  nospd       optimization.spd.enabled true -> false        (selective projection decay off)

Checked:
  1. the registry lists all 9 arms (kind surgery, the dir run_train.sh derives, unique dir, same group, scheduler and
     init_arm as the one-stage RAW twin), pipeline.yaml maps each to its yaml, probe_encoders has the 1B eval name;
  2. each merged config (extends chain resolved, 1B model config) differs from the matching one-stage RAW seed
     config in exactly the one intended key path, plus data.adapted_encoder and data.output_dir;
  3. the recipe values run_train.sh reads with scripts/lib/yaml_extract.py and passes to m09c1 differ only in the
     intended flag (--teacher-mode EMA, --spd off); the head-only stage 0 stays off in all 9;
  4. allblocks trains every block of the 1B (as full_ft_encoder) with the same step count and LR schedule;
  5. seeds pair with one-stage RAW seeds 1 to 3 (data.seed 42, 43, 44);
  6. m09c1 and run_train.sh still wire the three keys (static source checks), and the real utils.training functions
     (exec'd from their source, since utils.training needs the GPU video stack to import) honour them: the EMA
     update moves the teacher, set_trainable_prefix trains 40 of 40 blocks vs 6 of 40, build_optimizer returns
     plain AdamW with SPD off and SPDAdamW with it on.

Runs without pytest (same collector as tests/test_g10_g4_configs.py).
USAGE (repo root, a venv with yaml + torch):
    set -o pipefail; python -u tests/test_l7_onestage_ablations.py 2>&1 | tee logs/test_l7_onestage_ablations_$(date +%Y%m%d_%H%M%S).log
"""
import ast
import copy
import subprocess
import sys
import traceback
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils import arm_registry  # noqa: E402
from utils.config import load_merged_config  # noqa: E402
from utils.surgery_stages import stage_list, stage_steps, warmup_lr_factor, warmup_steps  # noqa: E402

BACKBONE = "vjepa_2_1_vitg"                       # L7 is a 1B arm set, like one-stage RAW
TWINS = {"surgery_raw_onestage_encoder": 42,      # one-stage RAW seed arms -> data.seed
         "surgery_raw_onestage_seed2_encoder": 43,
         "surgery_raw_onestage_seed3_encoder": 44}
VARIANTS = {"emateacher": "surgery.teacher_mode",
            "allblocks": "surgery.stages[0].unfreeze_below",
            "nospd": "optimization.spd.enabled"}
NAMES = {"data.adapted_encoder", "data.output_dir"}
T_RANGE = range(1, 3001)


def _arm(variant: str, twin: str) -> str:
    """surgery_raw_onestage[_seedN]_encoder -> surgery_raw_onestage_<variant>[_seedN]_encoder."""
    return twin.replace("surgery_raw_onestage", f"surgery_raw_onestage_{variant}", 1)


L7 = {_arm(v, t): (v, t) for v in VARIANTS for t in TWINS}     # arm -> (variant, one-stage RAW twin)


# ── fixtures ──────────────────────────────────────────────────────────────

def _pipe() -> dict:
    return yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())


def _cfg_path(arm: str) -> str:
    return _pipe()["arm_train_configs"][arm]


def _merged(arm: str) -> dict:
    p = _pipe()
    return load_merged_config(p["backbone_model_configs"][BACKBONE], p["arm_train_configs"][arm])


def _diff(a, b, prefix="") -> set:
    """Dotted paths whose values differ; dicts and equal-length lists are recursed (list items as [i])."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = set()
        for k in set(a) | set(b):
            p = f"{prefix}.{k}" if prefix else str(k)
            out |= {p} if (k not in a or k not in b) else _diff(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = set()
        for i, (x, y) in enumerate(zip(a, b)):
            out |= _diff(x, y, f"{prefix}[{i}]")
        return out
    return set() if a == b else {prefix}


def _get(cfg: dict, path: str):
    """Value at a dotted path with [i] list indices (the paths _diff returns)."""
    cur = cfg
    for part in path.split("."):
        if "[" in part:
            key, idx = part[:-1].split("[")
            cur = cur[key][int(idx)]
        else:
            cur = cur[part]
    return cur


def _yx(cfg_path: str, key: str) -> str:
    """The value run_train.sh reads (scripts/lib/yaml_extract.py walks the extends chain)."""
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "lib" / "yaml_extract.py"), cfg_path, key],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, f"yaml_extract {cfg_path} {key}: {r.stderr.strip()}"
    return r.stdout.strip()


def _registry_cli(*args) -> str:
    r = subprocess.run([sys.executable, str(REPO / "src" / "utils" / "arm_registry.py"), *args],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, f"arm_registry {args}: {r.stderr.strip()}"
    return r.stdout.strip()


def _plan(cfg: dict, total: int) -> list:
    """[(name, unfreeze_below, steps, warmup)] m09c1 runs for `total` steps (utils.surgery_stages, as m09c1)."""
    sc = cfg["surgery"]
    return [(s["name"], s["unfreeze_below"], stage_steps(total, s["max_epochs_pct"]),
             warmup_steps(sc, i, stage_steps(total, s["max_epochs_pct"]), total))
            for i, s in enumerate(stage_list(sc))]


def _training_fns(*names) -> dict:
    """The named functions of src/utils/training.py, exec'd from their own source (utils.training cannot be
    imported on a CPU box: its module imports need PyAV). Same code the GPU trainer runs."""
    path = REPO / "src" / "utils" / "training.py"
    src = path.read_text()
    ns = {"torch": torch, "sys": sys}
    found = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
            found[node.name] = ns[node.name]
    assert set(found) == set(names), f"missing in utils/training.py: {set(names) - set(found)}"
    return found


class _TinyViT(torch.nn.Module):
    """Stand-in with the attribute layout set_trainable_prefix and build_optimizer read: .blocks, norm, patch_embed."""

    def __init__(self, depth: int):
        super().__init__()
        self.patch_embed = torch.nn.Linear(3, 4)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(depth)])
        self.norm = torch.nn.LayerNorm(4)


def _flat_opt(cfg: dict, mode: str) -> dict:
    """cfg["optimization"] as m09c1 hands it to build_optimizer: utils.m09_common.merge_m09_common_config flattens
    the mode-gated memory-saver flags to the mode's scalar."""
    opt = copy.deepcopy(cfg["optimization"])
    for k in ("use_8bit_optim", "gradient_checkpointing", "paged_optim"):
        if isinstance(opt[k], dict):
            opt[k] = opt[k][mode]
    return opt


def _onoff(s: str) -> str:
    """run_train.sh _onoff(): True|true|1 -> on, anything else -> off."""
    return "on" if s in ("True", "true", "1") else "off"


# ── 1. registry ───────────────────────────────────────────────────────────

def test_l7_registry_lists_all_nine():
    pipe = _pipe()
    names = set(_registry_cli("train-names").split())
    reg = yaml.safe_load((REPO / "configs" / "arm_registry.yaml").read_text())["arms"]
    probe = yaml.safe_load((REPO / "configs" / "eval" / "probe_encoders.yaml").read_text())["encoders"]
    assert len(L7) == 9
    listed = sorted(a for a in reg if any(a.startswith(f"surgery_raw_onestage_{v}") for v in VARIANTS))
    assert listed == sorted(L7), f"registry L7 arms {listed} != {sorted(L7)}"
    for arm, (variant, twin) in L7.items():
        assert arm in names and arm in arm_registry.train_names(), arm     # bash CLI and python import agree
        assert _registry_cli("kind-for", arm) == _registry_cli("kind-for", twin) == "surgery", arm
        d = _registry_cli("dir-for", arm)
        assert arm_registry.dir_for(arm) == d, arm
        # run_train.sh, kind surgery: OUT_DIR = <train root>/m09c_surgery_<arm minus 'surgery_'>
        assert d == f"m09c_surgery_{arm[len('surgery_'):]}", (arm, d)
        assert [a for a, r in reg.items() if r["dir"] == d] == [arm], f"{arm}: dir {d} is not unique"
        assert reg[arm]["encoder"] == arm, arm
        for field in ("kind", "scheduler", "group"):
            assert reg[arm][field] == reg[twin][field], (arm, field)
        assert _registry_cli("init-arm-for", arm) == _registry_cli("init-arm-for", twin) == "", \
            f"{arm}: must start from the same checkpoint as {twin}"
        assert pipe["arm_train_configs"][arm] == f"configs/train/{arm}.yaml", arm
        assert (REPO / pipe["arm_train_configs"][arm]).is_file(), arm
        ev, ev_twin = f"{BACKBONE}_{reg[arm]['encoder']}", f"{BACKBONE}_{reg[twin]['encoder']}"
        assert probe[ev] == probe[ev_twin], f"{ev}: probe_encoders entry must match {ev_twin}"
    adapted = {}
    for arm, path in pipe["arm_train_configs"].items():
        enc = load_merged_config(pipe["backbone_model_configs"][BACKBONE], path)["data"].get("adapted_encoder")
        if enc is not None and arm != "pretrain_2X_encoder":
            adapted.setdefault(enc, []).append(arm)
    for arm in L7:
        enc = _merged(arm)["data"]["adapted_encoder"]
        assert enc == f"vjepa_2_1_{arm}", (arm, enc)
        assert adapted[enc] == [arm], f"{arm}: adapted_encoder {enc} shared with {adapted[enc]}"
    print(f"    {len(L7)} arms registered: {', '.join(sorted(L7))}")


# ── 2. one key path per arm ───────────────────────────────────────────────

def test_l7_each_arm_differs_from_its_onestage_twin_in_one_key():
    want = {"emateacher": ("FROZEN", "EMA"), "allblocks": (None, 1.0), "nospd": (True, False)}
    full_ft = _merged("full_ft_encoder")
    for arm, (variant, twin) in sorted(L7.items()):
        a, b = _merged(twin), _merged(arm)
        key = VARIANTS[variant]
        d = _diff(a, b)
        assert d == {key} | NAMES, f"{arm} vs {twin}: {sorted(d)} (want {key} + output names)"
        old, new = _get(a, key), _get(b, key)
        w_old, w_new = want[variant]
        if variant == "allblocks":
            # the same switch full_ft_encoder.yaml uses to train the whole encoder, read from its config
            w_new = full_ft["surgery"]["stages"][0]["unfreeze_below"]
            assert 0.0 < old < w_new, (arm, old, w_new)
        else:
            assert old == w_old, (arm, key, old)
        assert new == w_new, (arm, key, new)
        assert b["data"]["output_dir"].endswith(_registry_cli("dir-for", arm)), arm
        print(f"    {arm}: {key} {old!r} -> {new!r}")


# ── 3. the flags run_train.sh passes to m09c1 ─────────────────────────────

def test_l7_run_train_flags_differ_only_in_the_intended_one():
    # run_train.sh resolves these with yaml_extract (scripts/run_train.sh, the RECIPE_V2_ARGS block) plus the pool
    # exclusion and the mask-shuffle switch
    keys = ("surgery.teacher_mode", "surgery.lp_ft_stage0.enabled", "surgery.warmup_mode",
            "optimization.loss.saliency_weighting", "optimization.spd.enabled", "replay.raw_pretrain_pct",
            "mask_shuffle.enabled", "training_pool.exclude_split", "data.seed")
    flag = {"emateacher": "surgery.teacher_mode", "nospd": "optimization.spd.enabled", "allblocks": None}
    for arm, (variant, twin) in sorted(L7.items()):
        got = {k: _yx(_cfg_path(arm), k) for k in keys}
        ref = {k: _yx(_cfg_path(twin), k) for k in keys}
        changed = {k for k in keys if got[k] != ref[k]}
        assert changed == ({flag[variant]} if flag[variant] else set()), (arm, changed)
        assert got["surgery.lp_ft_stage0.enabled"] == ref["surgery.lp_ft_stage0.enabled"] == "False", arm
        if variant == "emateacher":
            assert (ref["surgery.teacher_mode"], got["surgery.teacher_mode"]) == ("FROZEN", "EMA"), arm
        if variant == "nospd":
            assert (_onoff(ref["optimization.spd.enabled"]), _onoff(got["optimization.spd.enabled"])) == \
                ("on", "off"), arm


# ── 4. every block trains, same budget ────────────────────────────────────

def test_l7_allblocks_trains_every_block_with_the_same_budget():
    depth = _merged("surgery_raw_onestage_encoder")["model"]["depth"]
    for arm, (variant, twin) in sorted(L7.items()):
        if variant != "allblocks":
            continue
        a, b = _merged(twin), _merged(arm)
        sa, sb = stage_list(a["surgery"]), stage_list(b["surgery"])
        assert len(sa) == len(sb) == 1, (arm, len(sa), len(sb))
        # m09c1: n_trainable = int(depth * stage_cfg["unfreeze_below"]) -> set_trainable_prefix(student, n_trainable)
        n_a, n_b = int(depth * sa[0]["unfreeze_below"]), int(depth * sb[0]["unfreeze_below"])
        assert n_b == depth and n_a < depth, (arm, n_a, n_b, depth)
        for total in T_RANGE:
            pa, pb = _plan(a, total), _plan(b, total)
            assert [p[2:] for p in pa] == [p[2:] for p in pb], f"steps or warmup differ at total_steps={total}"
            assert [warmup_lr_factor(k, w) for *_, n, w in pa for k in range(n)] == \
                   [warmup_lr_factor(k, w) for *_, n, w in pb for k in range(n)], total
        print(f"    {arm}: {n_b}/{depth} blocks trainable (one-stage RAW {n_a}/{depth}), same steps and LR schedule")


# ── 5. seeds ──────────────────────────────────────────────────────────────

def test_l7_seeds_pair_with_onestage_seeds():
    for variant in VARIANTS:
        seed1 = _merged(_arm(variant, "surgery_raw_onestage_encoder"))
        for twin, seed in TWINS.items():
            arm = _arm(variant, twin)
            cfg = _merged(arm)
            assert cfg["data"]["seed"] == _merged(twin)["data"]["seed"] == seed, (arm, cfg["data"]["seed"])
            if arm != _arm(variant, "surgery_raw_onestage_encoder"):
                assert _diff(seed1, cfg) == NAMES | {"data.seed"}, (arm, sorted(_diff(seed1, cfg)))


# ── 6. the trainer honours the three keys ─────────────────────────────────

def test_l7_m09c1_and_run_train_wire_the_three_keys():
    src = (REPO / "src" / "m09c1_surgery_encoder.py").read_text()
    for needle in ('cfg["surgery"]["teacher_mode"] = args.teacher_mode',
                   'if cfg["surgery"]["teacher_mode"] == "EMA":\n                    update_teacher_ema(student, teacher, ema_momentum)',
                   'ema_momentum = cfg["optimization"]["ema_momentum"]',
                   'cfg["optimization"]["spd"]["enabled"] = (args.spd == "on")',
                   'optimizer = build_optimizer(student, predictor, cfg["optimization"],',
                   'n_trainable = int(depth * stage_cfg["unfreeze_below"])',
                   "set_trainable_prefix(student, n_trainable)",
                   "stages = stage_list(surgery_cfg)"):
        assert needle in src, f"m09c1 no longer has: {needle}"
    opts = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args \
                and isinstance(node.args[0], ast.Constant) and node.args[0].value in ("--teacher-mode", "--spd"):
            kw = {k.arg: k.value for k in node.keywords}
            opts[node.args[0].value] = (ast.literal_eval(kw["choices"]), ast.literal_eval(kw["required"]))
    assert opts == {"--teacher-mode": (["EMA", "FROZEN"], True), "--spd": (["off", "on"], True)}, opts
    sh = (REPO / "scripts" / "run_train.sh").read_text()
    for needle in ('TEACHER="${TEACHER_MODE_OVERRIDE:-$(_y surgery.teacher_mode)}"',
                   'LPFT="${LP_FT_OVERRIDE:-$(_onoff "$(_y surgery.lp_ft_stage0.enabled)")}"',
                   'SPD="${SPD_OVERRIDE:-$(_onoff "$(_y optimization.spd.enabled)")}"',
                   'RECIPE_V2_ARGS=(--teacher-mode "$TEACHER" --lp-ft-stage0 "$LPFT"',
                   '--saliency "$SALIENCY" --spd "$SPD" --replay "$REPLAY")',
                   'TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "arm_train_configs.$SUBCMD")',
                   'VARIANT_TAG="${SUBCMD#surgery_}"'):
        assert needle in sh, f"run_train.sh no longer has: {needle}"


def test_l7_ema_update_moves_the_teacher():
    fn = _training_fns("update_teacher_ema")["update_teacher_ema"]
    tau = _merged("surgery_raw_onestage_emateacher_encoder")["optimization"]["ema_momentum"]
    assert 0.0 < tau < 1.0, tau
    torch.manual_seed(0)
    student = _TinyViT(4)
    teacher = copy.deepcopy(student)
    with torch.no_grad():
        for p in student.parameters():
            p.add_(torch.randn_like(p))
    before = {n: p.clone() for n, p in teacher.named_parameters()}
    with torch.no_grad():
        fn(student, teacher, tau)
    s = dict(student.named_parameters())
    for n, p in teacher.named_parameters():
        torch.testing.assert_close(p, tau * before[n] + (1.0 - tau) * s[n])
        assert not torch.equal(p, before[n]), f"EMA left {n} unchanged"


def test_l7_set_trainable_prefix_trains_every_block():
    fn = _training_fns("set_trainable_prefix")["set_trainable_prefix"]
    depth = _merged("surgery_raw_onestage_encoder")["model"]["depth"]
    for arm in ("surgery_raw_onestage_encoder", "surgery_raw_onestage_allblocks_encoder"):
        ub = stage_list(_merged(arm)["surgery"])[0]["unfreeze_below"]
        m = _TinyViT(depth)
        fn(m, int(depth * ub))
        trained = [i for i, b in enumerate(m.blocks) if all(p.requires_grad for p in b.parameters())]
        frozen = [i for i, b in enumerate(m.blocks) if not any(p.requires_grad for p in b.parameters())]
        assert len(trained) + len(frozen) == depth
        assert all(p.requires_grad for p in m.norm.parameters())
        assert not any(p.requires_grad for p in m.patch_embed.parameters())
        if arm == "surgery_raw_onestage_allblocks_encoder":
            assert trained == list(range(depth)), trained
        else:
            assert trained == list(range(int(depth * ub))) and len(trained) < depth, trained
        print(f"    {arm}: blocks {trained[0]}..{trained[-1]} trainable ({len(trained)}/{depth})")


def test_l7_build_optimizer_spd_on_off():
    fn = _training_fns("build_optimizer")["build_optimizer"]
    for arm, want in (("surgery_raw_onestage_encoder", "SPDAdamW"), ("surgery_raw_onestage_nospd_encoder", "AdamW")):
        for mode in ("sanity", "poc", "full"):
            opt_cfg = _flat_opt(_merged(arm), mode)
            # m09c1 overwrites spd.enabled from --spd, which run_train.sh derives from the same yaml key
            opt_cfg["spd"]["enabled"] = _onoff(_yx(_cfg_path(arm), "optimization.spd.enabled")) == "on"
            student, predictor = _TinyViT(3), torch.nn.Linear(4, 4)
            init_params = {n: p.clone().detach() for n, p in student.named_parameters()}
            opt = fn(student, predictor, opt_cfg, init_params=init_params)
            assert type(opt).__name__ == want, (arm, mode, type(opt).__name__)
            if want == "AdamW":
                assert type(opt) is torch.optim.AdamW, (arm, mode)
            else:
                assert opt._n_anchored == len(init_params) and opt.alpha_spd > 0.0, (arm, mode)
            assert opt.param_groups[0]["lr"] == opt_cfg["lr"], (arm, mode)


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
