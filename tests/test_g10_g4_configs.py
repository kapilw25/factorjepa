"""CPU tests for G10 (unstaged RAW control) and G4 (city held-out retrain) configs, registry and train pool.

G10 (overleaf/TODOs.md row G10): surgery_raw_onestage_encoder (+ _seed2, _seed3) = staged RAW
(surgery_raw_encoder) in ONE stage. Checked against the merged configs and utils.surgery_stages, the exact stage
plan m09c1 runs:
  1. the merged configs differ only in the stage structure (surgery.stages, lp_ft_stage0.enabled) and output names;
  2. same starting checkpoint (no init_arm), FROZEN teacher, optimizer, SPD projection decay, drift anchor, replay
     and data seed, also through scripts/lib/yaml_extract.py (the values run_train.sh passes to m09c1);
  3. for every total_steps 1..3000: equal optimizer steps (so equal samples at the shared batch size) and an
     identical per-step LR multiplier sequence; at the box's 1B 10k POC, staged RAW printed stage0_head_only 43 and
     stage1_layout 175 steps, the rest is derived here;
  4. seeds 1 to 3 = data.seed 42, 43, 44, paired with staged RAW seeds 1 to 3.
G4 (rows G4 and N16): pretrain / RAW / FactorJEPA / LoRA *_cityout_encoder on the 10k pool minus every clip of the
5 held-out cities:
  5. each cityout config differs from its parent only in training_pool.exclude_split and output names;
  6. the registry resolves every new arm (kind, distinct dir matching run_train.sh's derivation, init_arm), every
     run_train arm resolves training_pool.exclude_split, probe_encoders lists the 1B eval names;
  7. the pool built by the real src/utils/clip_splits.py CLI holds zero clips of the 5 cities (checked against the
     cities clips.csv assigns, independently of the split file) and zero val or test clips, and equals the
     ordinary pool minus the held-out-city clips;
  8. the cityout validation set (best-checkpoint selection, written by the same CLI from the same config key)
     holds zero held-out-city and zero city-test clips, and the ordinary validation split stays byte-identical.

Data for check 7: the real 10k manifest and 1B action labels when they are on disk under G4_TEST_DATA_ROOT
(default: the repo root; paths from pipeline.yaml and utils.output_paths, so on the GPU box the real files are
used). Otherwise a small synthetic manifest (real clip keys from src/hf_denseworld_115k/clips.csv: 300 held-out-city
and 700 other clips, seeded val/test split); the run prints which one it used.

Runs without pytest (same collector as tests/test_contssl.py).
USAGE (repo root, any venv with yaml + numpy):
    set -o pipefail; python -u tests/test_g10_g4_configs.py 2>&1 | tee logs/test_g10_g4_configs_$(date +%Y%m%d_%H%M%S).log
"""
import ast
import json
import os
import random
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils import arm_registry  # noqa: E402
from utils.city_heldout_split import load_clips  # noqa: E402
from utils.config import load_merged_config  # noqa: E402
from utils.output_paths import eval_dir  # noqa: E402
from utils.probe_train_subset import split_subset  # noqa: E402
from utils.surgery_stages import stage_list, stage_steps, warmup_lr_factor, warmup_steps  # noqa: E402

BACKBONE = "vjepa_2_1_vitg"                       # G10 and G4 are 1B arms
STAGED, ONESTAGE = "surgery_raw_encoder", "surgery_raw_onestage_encoder"
ONESTAGE_SEEDS = {"surgery_raw_onestage_encoder": "surgery_raw_encoder",
                  "surgery_raw_onestage_seed2_encoder": "surgery_raw_seed2_encoder",
                  "surgery_raw_onestage_seed3_encoder": "surgery_raw_seed3_encoder"}
CITYOUT = {"pretrain_cityout_encoder": "pretrain_encoder",
           "surgery_raw_cityout_encoder": "surgery_raw_encoder",
           "surgery_3stage_DI_diheavy_cityout_encoder": "surgery_3stage_DI_diheavy_encoder",
           "peft_lora_cityout_encoder": "peft_lora_encoder"}
HELDOUT_CITIES = ["hyderabad", "indore", "lucknow", "mysuru", "pune"]   # TODOs G4 / N16
NAMES = {"data.adapted_encoder", "data.output_dir"}
BOX_STAGE0, BOX_STAGE1 = 43, 175                  # staged RAW, 1B 10k POC log on the GPU box
T_RANGE = range(1, 3001)


# ── fixtures ──────────────────────────────────────────────────────────────

def _pipe() -> dict:
    return yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())


def _cfg_path(arm: str) -> str:
    return _pipe()["arm_train_configs"][arm]


def _merged(arm: str) -> dict:
    p = _pipe()
    return load_merged_config(p["backbone_model_configs"][BACKBONE], p["arm_train_configs"][arm])


def _diff(a, b, prefix="") -> set:
    """Dotted paths whose values differ (dicts recursed, everything else compared whole)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = set()
        for k in set(a) | set(b):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a or k not in b:
                out.add(p)
            else:
                out |= _diff(a[k], b[k], p)
        return out
    return set() if a == b else {prefix}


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
    out = []
    for i, s in enumerate(stage_list(sc)):
        n = stage_steps(total, s["max_epochs_pct"])
        out.append((s["name"], s["unfreeze_below"], n, warmup_steps(sc, i, n, total)))
    return out


def _lr_sequence(plan: list) -> list:
    """Per-step LambdaLR multipliers across all stages (each stage builds a fresh scheduler in m09c1)."""
    return [warmup_lr_factor(k, w) for _, _, n, w in plan for k in range(n)]


def _per_mode(v, mode):
    return v[mode] if isinstance(v, dict) else v


def _extends_chain(cfg_path: str) -> list:
    """Train yaml file names from `cfg_path` up its `extends:` chain (as utils.config walks it)."""
    out, p = [], REPO / cfg_path
    while True:
        out.append(p.name)
        parent = yaml.safe_load(p.read_text()).get("extends")
        if parent is None:
            return out
        p = p.parent / parent


# ── G10: unstaged RAW control ─────────────────────────────────────────────

def test_g10_m09c1_runs_the_shared_stage_plan():
    src = (REPO / "src" / "m09c1_surgery_encoder.py").read_text()
    imported = {a.name for n in ast.parse(src).body if isinstance(n, ast.ImportFrom)
                and n.module == "utils.surgery_stages" for a in n.names}
    assert imported == {"stage_list", "stage_steps", "warmup_steps", "warmup_lr_factor"}, imported
    assert "int(total_steps *" not in src, "m09c1 must take stage steps from utils.surgery_stages only"
    for call in ("stages = stage_list(surgery_cfg)",
                 'stage_steps_for(total_steps, stage_cfg["max_epochs_pct"])',
                 "stage_warmup_steps(surgery_cfg, stage_idx, stage_steps, total_steps)",
                 "return warmup_lr_factor(step, ws)"):
        assert call in src, f"m09c1 no longer calls: {call}"


def test_g10_existing_arms_keep_their_step_formula():
    """Every m09c1 arm (registry kind surgery) except the one-stage control and the arms extending it (the L7
    one-part-off ablations) has scalar stage fractions, and the shared helper gives exactly the old
    max(int(total * pct), 1) for them: no staged arm changes."""
    surgery = [a for a in arm_registry.train_names() if arm_registry.kind_for(a) == "surgery"]
    assert STAGED in surgery and ONESTAGE in surgery
    onestage_yaml = Path(_cfg_path(ONESTAGE)).name
    for arm in surgery:
        stages = stage_list(_merged(arm)["surgery"])
        listed = [s["name"] for s in stages if isinstance(s["max_epochs_pct"], list)]
        if arm in ONESTAGE_SEEDS or onestage_yaml in _extends_chain(_cfg_path(arm)):
            assert listed == ["stage1_onestage"], (arm, listed)
            continue
        assert not listed, f"{arm}: only the G10 one-stage arms (and arms extending them) may use a list of stage fractions"
        for total in range(1, 1200):
            for s in stages:
                assert stage_steps(total, s["max_epochs_pct"]) == max(int(total * s["max_epochs_pct"]), 1), arm


def test_g10_onestage_differs_from_staged_raw_only_in_stage_structure():
    d = _diff(_merged(STAGED), _merged(ONESTAGE))
    allowed = {"surgery.stages", "surgery.lp_ft_stage0.enabled"} | NAMES
    assert d <= allowed, f"unexpected differences: {sorted(d - allowed)}"
    assert {"surgery.stages", "surgery.lp_ft_stage0.enabled"} <= d, d


def test_g10_same_init_teacher_optimizer_projection_decay():
    a, b = _merged(STAGED), _merged(ONESTAGE)
    assert a["surgery"]["teacher_mode"] == b["surgery"]["teacher_mode"] == "FROZEN"
    assert a["optimization"] == b["optimization"], "optimizer, LR, batch size, epochs, SPD and loss must match"
    assert a["optimization"]["spd"]["enabled"] is True, "SPD (selective projection decay) must stay on"
    for block in ("drift_control", "replay", "factor_streaming", "motion_aux", "mask_shuffle"):
        assert a[block] == b[block], block
    assert a["replay"]["raw_pretrain_pct"] == 1.0, "RAW streams raw clips only"
    assert a["data"]["seed"] == b["data"]["seed"] == 42
    for k in ("warmup_mode", "total_warmup_pct", "warmup_pct"):
        assert a["surgery"][k] == b["surgery"][k], k
    # starting checkpoint: neither names an init_arm -> run_train.sh's shared pretrain_namespace for both
    assert arm_registry.init_arm_for(STAGED) == arm_registry.init_arm_for(ONESTAGE) == ""
    # the recipe flags run_train.sh resolves with yaml_extract and passes to m09c1
    for key in ("surgery.teacher_mode", "surgery.warmup_mode", "optimization.loss.saliency_weighting",
                "optimization.spd.enabled", "optimization.spd.alpha", "replay.raw_pretrain_pct",
                "mask_shuffle.enabled", "training_pool.exclude_split"):
        assert _yx(_cfg_path(STAGED), key) == _yx(_cfg_path(ONESTAGE), key), key
    assert (_yx(_cfg_path(STAGED), "surgery.lp_ft_stage0.enabled"),
            _yx(_cfg_path(ONESTAGE), "surgery.lp_ft_stage0.enabled")) == ("True", "False")


def test_g10_one_stage_at_the_deepest_staged_depth():
    staged = stage_list(_merged(STAGED)["surgery"])
    one = stage_list(_merged(ONESTAGE)["surgery"])
    assert len(staged) == 4 and len(one) == 1, (len(staged), len(one))
    assert one[0]["unfreeze_below"] == max(s["unfreeze_below"] for s in staged)
    assert one[0]["max_epochs_pct"] == [s["max_epochs_pct"] for s in staged], \
        "the one stage must carry exactly the staged fractions (LP-FT stage 0 + the three stages)"


def test_g10_equal_steps_samples_and_lr_schedule():
    a, b = _merged(STAGED), _merged(ONESTAGE)
    for mode in ("sanity", "poc", "full"):
        assert _per_mode(a["optimization"]["batch_size"], mode) == _per_mode(b["optimization"]["batch_size"], mode)
        assert _per_mode(a["optimization"]["max_epochs"], mode) == _per_mode(b["optimization"]["max_epochs"], mode)
    for total in T_RANGE:
        pa, pb = _plan(a, total), _plan(b, total)
        assert sum(p[2] for p in pa) == sum(p[2] for p in pb), (total, pa, pb)
        assert _lr_sequence(pa) == _lr_sequence(pb), f"LR schedule differs at total_steps={total}"
    box = [t for t in T_RANGE if [p[2] for p in _plan(a, t)][:2] == [BOX_STAGE0, BOX_STAGE1]]
    assert box, "no total_steps reproduces the box log (stage0_head_only 43, stage1_layout 175)"
    for t in box:
        pa, pb = _plan(a, t), _plan(b, t)
        assert [p[0] for p in pa] == ["stage0_head_only", "stage1_layout", "stage2_agent", "stage3_interaction"]
        assert len(pb) == 1 and pb[0][2] == sum(p[2] for p in pa) and pb[0][3] == pa[0][3]
        bs = _per_mode(a["optimization"]["batch_size"], "poc")
        print(f"    box POC total_steps={t}: staged {[(p[0], p[2]) for p in pa]} = {sum(p[2] for p in pa)} steps; "
              f"one stage {pb[0][2]} steps (warmup {pb[0][3]}); samples {pb[0][2] * bs} each at batch {bs}")


def test_g10_seeds_1_to_3():
    base = _merged(ONESTAGE)
    for arm, staged_twin in ONESTAGE_SEEDS.items():
        cfg = _merged(arm)
        assert cfg["data"]["seed"] == _merged(staged_twin)["data"]["seed"], (arm, staged_twin)
        if arm != ONESTAGE:
            assert _diff(base, cfg) <= NAMES | {"data.seed"}, (arm, sorted(_diff(base, cfg)))
    assert [_merged(a)["data"]["seed"] for a in ONESTAGE_SEEDS] == [42, 43, 44]


# ── G4: city held-out retrain ─────────────────────────────────────────────

def test_g4_cityout_configs_differ_only_in_pool_exclusion_and_names():
    split_paths = set()
    for arm, parent in CITYOUT.items():
        d = _diff(_merged(parent), _merged(arm))
        assert "training_pool.exclude_split" in d, arm
        assert d <= NAMES | {"training_pool.exclude_split"}, (arm, sorted(d))
        assert _merged(parent)["training_pool"]["exclude_split"] == "none", parent
        split_paths.add(_yx(_cfg_path(arm), "training_pool.exclude_split"))
    assert len(split_paths) == 1, f"the four arms must drop the same clips: {split_paths}"
    split = json.loads((REPO / split_paths.pop()).read_text())
    assert sorted(split["heldout_cities"]) == HELDOUT_CITIES, split["heldout_cities"]


def test_g4_g10_registry_resolves_new_arms():
    pipe = _pipe()
    names = set(_registry_cli("train-names").split())
    arms = yaml.safe_load((REPO / "configs" / "arm_registry.yaml").read_text())["arms"]
    new = list(ONESTAGE_SEEDS) + list(CITYOUT)
    probe = yaml.safe_load((REPO / "configs" / "eval" / "probe_encoders.yaml").read_text())["encoders"]
    for arm in new:
        assert arm in names, arm
        assert arm in pipe["arm_train_configs"], arm
        kind, d = _registry_cli("kind-for", arm), _registry_cli("dir-for", arm)
        # run_train.sh's OUT_DIR rule per kind: surgery = m09c_surgery_<name minus surgery_>, LoRA = m09b_<name>,
        # pretrain variant = the registry dir (read back by init_arm)
        want = {"surgery": f"m09c_surgery_{arm[len('surgery_'):]}", "baseline": f"m09b_{arm}",
                "pretrain": f"m09a_{arm}"}[kind]
        assert d == want, (arm, d, want)
        assert [a for a, r in arms.items() if r["dir"] == d] == [arm], f"{arm}: dir {d} is not unique"
        assert f"{BACKBONE}_{arms[arm]['encoder']}" in probe, f"{arm}: no 1B probe_encoders entry"
        assert arm.endswith("_encoder")
        init = _registry_cli("init-arm-for", arm)
        assert init == ("pretrain_cityout_encoder" if arm in CITYOUT and kind != "pretrain" else ""), (arm, init)
    adapted = {}
    for arm, path in pipe["arm_train_configs"].items():
        enc = load_merged_config(pipe["backbone_model_configs"][BACKBONE], path)["data"].get("adapted_encoder")
        if enc is not None and arm != "pretrain_2X_encoder":
            adapted.setdefault(enc, []).append(arm)
    for arm in new:
        enc = _merged(arm)["data"].get("adapted_encoder")
        assert enc is None or adapted[enc] == [arm], f"{arm}: adapted_encoder {enc} shared with {adapted[enc]}"


def test_every_run_train_arm_resolves_its_pool_exclusion():
    """run_train.sh now reads arm_train_configs.<arm> and training_pool.exclude_split before the pool build."""
    pipe = _pipe()
    for arm in _registry_cli("train-names").split():
        assert arm in pipe["arm_train_configs"], f"{arm}: no pipeline.yaml arm_train_configs entry"
        want = "data/city_heldout/city_heldout_split.json" if arm in CITYOUT else "none"
        assert _yx(pipe["arm_train_configs"][arm], "training_pool.exclude_split") == want, arm


def _data_root() -> Path:
    """Where data/ and outputs/ are looked up: G4_TEST_DATA_ROOT, else the repo root (the box layout)."""
    return Path(os.environ.get("G4_TEST_DATA_ROOT", REPO))


def _pool_inputs(tmp: Path) -> tuple:
    """(manifest, train, val, test, label) — the real 10k inputs when on disk, else a synthetic manifest."""
    pipe = _pipe()
    root = _data_root()
    manifest = root / pipe["data"]["local_data_dir"] / pipe["data"]["master_manifest_name"]
    corpus = pipe["data"]["master_manifest_name"].removesuffix(".json").removesuffix("_local")
    labels = root / eval_dir("poc", BACKBONE, corpus, "probe_action") / "action_labels.json"
    out = {}
    if manifest.is_file() and labels.is_file():
        lab = json.loads(labels.read_text())
        for split in ("train", "val", "test"):
            out[split] = tmp / f"{split}_split.json"
            out[split].write_text(json.dumps(split_subset(lab, split)))
        return manifest, out["train"], out["val"], out["test"], f"REAL 10k manifest {manifest} + {labels}"
    cfg = yaml.safe_load((REPO / "configs" / "denseworld_release.yaml").read_text())["sections"]
    rows, _ = load_clips(REPO / "src" / "hf_denseworld_115k" / "clips.csv", cfg["site_city"], cfg["monument_mode"])
    held = sorted(r["clip_key"] for r in rows if r["city"] in HELDOUT_CITIES)
    rest = sorted(r["clip_key"] for r in rows if r["city"] not in HELDOUT_CITIES)
    keys = held[:: len(held) // 300][:300] + rest[:: len(rest) // 700][:700]
    random.Random(0).shuffle(keys)
    manifest = tmp / "synthetic_manifest.json"
    manifest.write_text(json.dumps({"clip_keys": keys}))
    parts = {"val": keys[:50], "test": keys[50:250], "train": keys[250:]}
    for split, ks in parts.items():
        out[split] = tmp / f"{split}_split.json"
        out[split].write_text(json.dumps({"clip_keys": ks}))
    return manifest, out["train"], out["val"], out["test"], \
        f"SYNTHETIC manifest ({len(keys)} real clip keys, {len(held[:: len(held) // 300][:300])} held-out-city)"


def _run_clip_splits(manifest, train, val, test, exclude: str, val_out: str, out: Path):
    """The real CLI run_train.sh calls (universe, ratio and seed read as run_train.sh reads them)."""
    pipe = _pipe()
    base = REPO / "configs" / "train" / "base_optimization.yaml"
    return subprocess.run([sys.executable, str(REPO / "src" / "utils" / "clip_splits.py"),
                           "--manifest", str(manifest), "--train-split", str(train), "--val-split", str(val),
                           "--test-split", str(test), "--universe", _yx(str(base), "training_pool.universe"),
                           "--pool-ratio", str(pipe["clip_pool_ratio"]["poc"]),
                           "--seed", _yx(str(base), "data.seed"),
                           "--exclude-split", exclude, "--val-out", val_out, "--out", str(out)],
                          cwd=REPO, capture_output=True, text=True)


def _build_pool(tmp: Path, manifest, train, val, test, exclude: str, name: str) -> list:
    val_out = "none" if exclude == "none" else str(tmp / f"val_{name}")
    r = _run_clip_splits(manifest, train, val, test, exclude, val_out, tmp / name)
    assert r.returncode == 0, r.stdout + r.stderr
    print("    " + [ln for ln in r.stdout.splitlines() if "universe=" in ln][0].strip())
    return json.loads((tmp / name).read_text())["clip_keys"]


def test_g4_pool_has_no_heldout_city_val_or_test_clip():
    exclude = _yx(_cfg_path("pretrain_cityout_encoder"), "training_pool.exclude_split")
    city_keys = set(json.loads((REPO / exclude).read_text())["clip_keys"])
    city_test = set(json.loads((REPO / "data" / "city_heldout" / "city_heldout_test.json").read_text())["clip_keys"])
    cfg = yaml.safe_load((REPO / "configs" / "denseworld_release.yaml").read_text())["sections"]
    rows, _ = load_clips(REPO / "src" / "hf_denseworld_115k" / "clips.csv", cfg["site_city"], cfg["monument_mode"])
    city_of = {r["clip_key"]: r["city"] for r in rows}
    assert city_keys == {k for k, c in city_of.items() if c in HELDOUT_CITIES}, \
        "the split file must hold exactly the clips clips.csv puts in the 5 held-out cities"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        manifest, train, val, test, label = _pool_inputs(tmp)
        print(f"    data: {label}")
        val_k = set(json.loads(val.read_text())["clip_keys"])
        test_k = set(json.loads(test.read_text())["clip_keys"])
        ordinary = _build_pool(tmp, manifest, train, val, test, "none", "train_pool.json")
        cityout = _build_pool(tmp, manifest, train, val, test, str(REPO / exclude), "train_pool_cityout.json")
    assert not {city_of[k] for k in cityout} & set(HELDOUT_CITIES), "a held-out-city clip is in the pool"
    assert not set(cityout) & city_keys and not set(cityout) & city_test
    assert not set(cityout) & val_k and not set(cityout) & test_k, "val or test clip in the pool"
    assert set(ordinary) & city_keys, "the ordinary pool should hold held-out-city clips (else nothing is tested)"
    assert cityout == [k for k in ordinary if k not in city_keys], "cityout pool = ordinary pool - city clips"
    heldout_video = _data_root() / "outputs" / "heldout_video" / "probe_action" / "action_labels.json"
    if heldout_video.is_file():
        unseen = set(json.loads(heldout_video.read_text()))
        assert not set(cityout) & unseen, "unseen-video test clip in the pool"
        print(f"    unseen-video test: {len(unseen)} clips, 0 in the pool")
    print(f"    pool: ordinary {len(ordinary)} clips, city held-out {len(cityout)} clips "
          f"({len(ordinary) - len(cityout)} held-out-city clips dropped)")


def test_g4_validation_set_drops_heldout_cities_ordinary_untouched():
    """Best-checkpoint selection of a cityout arm sees no held-out-city clip; the ordinary val split stays as is."""
    exclude = REPO / _yx(_cfg_path("pretrain_cityout_encoder"), "training_pool.exclude_split")
    city_keys = set(json.loads(exclude.read_text())["clip_keys"])
    city_test = set(json.loads((REPO / "data" / "city_heldout" / "city_heldout_test.json").read_text())["clip_keys"])
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        manifest, train, val, test, label = _pool_inputs(tmp)
        val_bytes = val.read_bytes()
        val_doc = json.loads(val_bytes)
        # ordinary arm: --val-out none -> the val split file is not rewritten and no second val file appears
        before = sorted(p.name for p in tmp.iterdir())
        r = _run_clip_splits(manifest, train, val, test, "none", "none", tmp / "train_pool.json")
        assert r.returncode == 0, r.stdout + r.stderr
        assert val.read_bytes() == val_bytes, "the ordinary validation split must stay byte-identical"
        assert sorted(p.name for p in tmp.iterdir()) == sorted(before + ["train_pool.json"])
        # cityout arm: val minus every held-out-city clip, same order, other fields kept
        arm_val = tmp / "val_split_minus_city_heldout_split.json"
        r = _run_clip_splits(manifest, train, val, test, str(exclude), str(arm_val), tmp / "pool_cityout.json")
        assert r.returncode == 0, r.stdout + r.stderr
        assert val.read_bytes() == val_bytes, "building the cityout val must not touch the shared val split"
        got = json.loads(arm_val.read_text())
        # 'none' on exactly one side is refused (no silent shared val for a reduced pool)
        for exc, vo in (("none", str(tmp / "x.json")), (str(exclude), "none")):
            bad = _run_clip_splits(manifest, train, val, test, exc, vo, tmp / "bad.json")
            assert bad.returncode != 0, f"clip_splits accepted --exclude-split {exc} with --val-out {vo}"
    keys = got["clip_keys"]
    assert keys == [k for k in val_doc["clip_keys"] if k not in city_keys]
    assert not set(keys) & city_keys and not set(keys) & city_test, "held-out-city clip in the cityout val set"
    assert set(val_doc["clip_keys"]) & city_keys, "the ordinary val set should hold held-out-city clips"
    assert {k: v for k, v in got.items() if k not in ("clip_keys", "n_clips", "excluded_by", "n_excluded")} == \
        {k: v for k, v in val_doc.items() if k not in ("clip_keys", "n_clips")}
    assert got["n_excluded"] == len(val_doc["clip_keys"]) - len(keys)
    if "n_clips" in val_doc:
        assert got["n_clips"] == len(keys)
    print(f"    data: {label}")
    print(f"    validation: ordinary {len(val_doc['clip_keys'])} clips "
          f"({len(set(val_doc['clip_keys']) & city_keys)} held-out-city, "
          f"{len(set(val_doc['clip_keys']) & city_test)} in the city test); city held-out {len(keys)} clips")


def test_g4_run_train_wires_exclusion_and_init_guard():
    sh = (REPO / "scripts" / "run_train.sh").read_text()
    for needle in ('POOL_EXCLUDE=$(scripts/lib/yaml_extract.py "$ARM_TRAIN_CFG" training_pool.exclude_split)',
                   '--exclude-split "$POOL_EXCLUDE" --val-out "$VAL_OUT" --out "$TRAIN_POOL"',
                   'ARM_VAL_SPLIT="$VAL_SPLIT"; VAL_OUT="none"',
                   'VAL_SPLIT="$ARM_VAL_SPLIT"',
                   'INIT_ARM="$(python src/utils/arm_registry.py init-arm-for "$SUBCMD")"',
                   'if [ "$_INIT_EXCLUDE" != "$POOL_EXCLUDE" ]; then',
                   'TRAIN_CFG="$ARM_TRAIN_CFG"',
                   "peft_lora_seed2_encoder|peft_lora_seed3_encoder|peft_lora_cityout_encoder)"):
        assert needle in sh, f"run_train.sh lost: {needle}"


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
