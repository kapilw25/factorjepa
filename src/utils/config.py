"""
Common configuration for WalkIndia-200k pipeline.
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

# iter18 W7 (PLR2004): semantic named constants.
_KV_PARTS = 2          # `key=value` split arity
_LIST_PREVIEW_N = 5    # entries shown before truncation
_GET_YAML_ARGC = 4     # config.py get-yaml <path> <key>
_MIN_CLI_ARGC = 2      # config.py <cmd>

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
UTILS_DIR = SRC_DIR / "utils"
DATA_DIR = SRC_DIR / "data"
VIDEOS_DIR = DATA_DIR / "videos"
CLIPS_DIR = DATA_DIR / "clips"
SHARDS_DIR = DATA_DIR / "shards"
LOGS_DIR = PROJECT_ROOT / "logs"

# Consolidated output directories (all under outputs/)
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
OUTPUTS_DIR = OUTPUTS_ROOT / "full"
OUTPUTS_DATA_PREP_DIR = OUTPUTS_ROOT / "data_prep"
OUTPUTS_PROFILE_DIR = OUTPUTS_ROOT / "profile"

# Input data (moved from src/utils/ to configs/). iter18 H1: filenames now come
# from pipeline.yaml config_paths.* — bound in the "Module-level constants from
# YAML" section below (get_pipeline_config isn't defined yet at this line).
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Ensure directories exist
for d in [VIDEOS_DIR, CLIPS_DIR, SHARDS_DIR, OUTPUTS_DIR, OUTPUTS_DATA_PREP_DIR,
          OUTPUTS_PROFILE_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# iter16 (2026-05-20): HF dataset/outputs repo IDs moved to configs/pipeline.yaml
# > hf_repos: per CLAUDE.md "No hardcoded values in Python". The earlier private
# part1/part2 split repos are RETIRED — single public repo `denseworld-115k` only.
# Yaml-resolved values bound AFTER get_pipeline_config() is defined (~line 130
# below) — search "data_prep yaml-resolved binding" anchor.


def ensure_clips_exist() -> bool:
    """
    Check if clips exist locally. If not, download from the public HF dataset
    repo (`hf_repos.dataset` in pipeline.yaml). Returns True if available.

    iter16 (2026-05-20): private part1/part2 split repos retired — single public
    `denseworld-115k` repo is the only source.
    """
    # Check if clips already exist (recursive search for hierarchical structure)
    clip_count = len(list(CLIPS_DIR.rglob("*.mp4"))) if CLIPS_DIR.exists() else 0

    if clip_count > 0:
        print(f"Found {clip_count} clips locally in {CLIPS_DIR}")
        return True

    try:
        from huggingface_hub import snapshot_download

        print(f"Downloading from HuggingFace: {HF_DATASET_REPO}")
        local_dir = snapshot_download(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            local_dir=DATA_DIR / "hf_download",
            allow_patterns=[get_pipeline_config()["data"]["raw_clips_allow_glob"]],   # iter18 H1
        )

        # Mirror entire clips tree (hierarchical structure)
        hf_clips_dir = Path(local_dir) / "clips"
        if hf_clips_dir.exists():
            shutil.copytree(hf_clips_dir, CLIPS_DIR, dirs_exist_ok=True)

        # Cleanup temp download
        shutil.rmtree(DATA_DIR / "hf_download", ignore_errors=True)
        print(f"  Downloaded clips from {HF_DATASET_REPO}")

        # Verify
        clip_count = len(list(CLIPS_DIR.rglob("*.mp4")))
        print(f"Total clips available: {clip_count}")
        return clip_count > 0

    except ImportError:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
        return False

# All model/encoder configs loaded from YAML after function definitions below.
# See "Module-level constants from YAML" section.

# ── Pipeline config (clip limits from YAML, not hardcoded) ───────────
PIPELINE_CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.yaml"   # audit-ok: config-bootstrap — the one literal that makes yaml reachable (chicken-and-egg)
_pipeline_cfg = None

def get_pipeline_config() -> dict:
    """Load configs/pipeline.yaml (cached). Single source of truth for clip limits."""
    global _pipeline_cfg
    if _pipeline_cfg is None:
        import yaml
        with open(PIPELINE_CONFIG_PATH) as f:
            _pipeline_cfg = yaml.safe_load(f)
    return _pipeline_cfg


def get_probe_split(mode: str) -> dict:
    """Return {train_pct, val_pct} for the given mode.

    iter16 (2026-05-21): mode-keyed. POC + FULL are parity-locked (paper recipe);
    SANITY uses a laxer ratio (exact ratios in pipeline.yaml `probe_split`) because M5 video-disjoint
    SGKF's n_splits is incompatible with SANITY's tiny per-class video
    coverage. test_pct is derived as 1 − train_pct − val_pct (kept out of
    yaml to avoid 3-way drift). FAIL LOUD on unknown mode via KeyError.
    """
    return get_pipeline_config()["probe_split"][mode.lower()]


def get_clip_pool_size(mode: str, n_full: int) -> int:
    """Mode-keyed clip count: round(n_full × clip_pool_ratio[mode]).

    iter16 M1: derives POC/SANITY clip counts from the FULL corpus size at
    runtime. mode ∈ {sanity, poc, full} (case-insensitive). FAIL LOUD on
    unknown mode via dict KeyError per CLAUDE.md.
    """
    ratio = get_pipeline_config()["clip_pool_ratio"][mode.lower()]
    return int(round(n_full * ratio))


def get_local_data_dir() -> Path:
    """Return the ACTIVE local data dir (iter16 M9, 2026-05-21).

    Single source of truth — flip cfg.data.local_data_dir in pipeline.yaml to
    migrate the whole pipeline between eval_10k_local (iter15/iter16 SANITY+POC)
    and full_local (iter16 FULL). FAIL LOUD on missing key per CLAUDE.md.
    """
    return PROJECT_ROOT / get_pipeline_config()["data"]["local_data_dir"]


def get_master_manifest_path() -> Path:
    """Return the ACTIVE master manifest path = local_data_dir / master_manifest_name.

    iter16 M9: composed from two yaml keys (data.local_data_dir +
    data.master_manifest_name). Flips together for eval_10k_local →
    full_local migration. FAIL LOUD on missing keys per CLAUDE.md.
    """
    data_cfg = get_pipeline_config()["data"]
    return get_local_data_dir() / data_cfg["master_manifest_name"]


def get_cgroup_memory_gb() -> float:
    """Return the cgroup CPU-RAM cap in GB. FAIL LOUD if neither cgroup v1 nor v2
    file is readable on this host.

    iter16 M10 (2026-05-21): mirror of AdaptiveBatchSizer's VRAM probe but for
    CPU-RAM. Reads /sys/fs/cgroup/memory.max (cgroup v2) or .../memory/
    memory.limit_in_bytes (cgroup v1). Returns float('inf') when the file
    contains "max" (cgroup v2 unbounded) or a sentinel > 100 TB (cgroup v1
    no-limit marker).
    """
    for path in ("/sys/fs/cgroup/memory.max",                         # cgroup v2
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"):       # cgroup v1
        try:
            raw = Path(path).read_text().strip()
        except FileNotFoundError:
            continue
        if raw == "max":
            return float("inf")
        try:
            n = int(raw)
        except ValueError:
            continue
        # cgroup v1 sentinel for "no limit" is a huge number (~2^63 - 1 page-aligned)
        if n > (1 << 50):                                              # >1 PB → no real limit
            return float("inf")
        return n / (1024 ** 3)
    raise RuntimeError(
        "iter16 M10 get_cgroup_memory_gb: no cgroup memory file readable "
        "(/sys/fs/cgroup/memory.max + /sys/fs/cgroup/memory/memory.limit_in_bytes "
        "both missing). FAIL LOUD per CLAUDE.md — set decode_workers_motion + "
        "producer_queue_motion as MANUAL OVERRIDES in configs/pipeline.yaml "
        "streaming block to bypass auto-tuning."
    )


def get_motion_decode_config() -> dict:
    """Auto-resolve m04d's decode_workers + producer_queue from CPU-RAM cgroup.

    iter16 M10 (2026-05-21): probes cgroup CPU-RAM cap at runtime and picks
    the appropriate row from configs/pipeline.yaml > motion_decode_scaling.
    Honors manual overrides in streaming.decode_workers_motion +
    streaming.producer_queue_motion if either is set (escape hatch — but
    BOTH must be set together to avoid asymmetric override).

    Returns:
        dict with keys `decode_workers` (int) and `producer_queue` (int).

    Raises:
        RuntimeError: cgroup unreadable AND no manual override.
        KeyError:     yaml missing motion_decode_scaling or required row keys.
    """
    cfg = get_pipeline_config()
    streaming = cfg.get("streaming", {})
    manual_w = streaming.get("decode_workers_motion")
    manual_q = streaming.get("producer_queue_motion")
    if manual_w is not None and manual_q is not None:
        print(f"[M10 motion_decode_scaling] manual override active: "
              f"decode_workers={manual_w}, producer_queue={manual_q}")
        return {"decode_workers": manual_w, "producer_queue": manual_q}
    if manual_w is not None or manual_q is not None:
        raise RuntimeError(
            "iter16 M10 get_motion_decode_config: asymmetric manual override — "
            "BOTH decode_workers_motion + producer_queue_motion must be set "
            "together in streaming block, or BOTH commented out (auto-pick)."
        )
    cap_gb = get_cgroup_memory_gb()
    table = cfg["motion_decode_scaling"]                              # FAIL LOUD
    # Rows ordered ascending by cpu_ram_gb_max; first row where cap ≤ threshold wins.
    for row in table:
        threshold = row["cpu_ram_gb_max"]                              # FAIL LOUD on missing key
        if cap_gb <= float(threshold):
            print(f"[M10 motion_decode_scaling] cgroup CPU-RAM={cap_gb:.1f} GB → "
                  f"row[cpu_ram_gb_max={threshold}]: decode_workers="
                  f"{row['decode_workers']}, producer_queue={row['producer_queue']}")
            return {"decode_workers": row["decode_workers"],
                    "producer_queue": row["producer_queue"]}
    raise RuntimeError(
        f"iter16 M10 get_motion_decode_config: cgroup CPU-RAM={cap_gb:.1f} GB "
        f"exceeded the largest motion_decode_scaling row — yaml table malformed? "
        f"Ensure the LAST row has cpu_ram_gb_max: .inf as a catch-all."
    )


# ── data_prep + hf_repos yaml-resolved binding ──────────────────────────
# iter16 (2026-05-20): values moved out of module-level literals per CLAUDE.md
# "No hardcoded values in Python". Must bind AFTER get_pipeline_config() is
# defined because Python evaluates top-to-bottom.
_dp_cfg = get_pipeline_config()["data_prep"]
HF_REPO_SIZE_LIMIT_GB = _dp_cfg["hf_repo_size_limit_gb"]   # was 300 literal
REENCODE_CRF          = _dp_cfg["reencode_crf"]              # was 28 literal

# HuggingFace repo IDs — single public repo (private part1/part2 split retired).
_hf_cfg = get_pipeline_config()["hf_repos"]
HF_DATASET_REPO = _hf_cfg["dataset"]                          # was "anonymousML123/denseworld-115k" literal
# (HF_DATASET_REPO_PART1/PART2/HF_DATASET_REPOS removed in iter16 — single public repo only.)


# ── Paired-Δ definitions (paper hypothesis tests, loaded from YAML) ──
# iter15 Phase 8 (2026-05-17): the 7 iter14/iter15 paper Δ tests
# (Δ1..Δ7) used to live as a hardcoded list inside
# probe_action.run_paired_delta_stage. Moved to YAML per src/CLAUDE.md
# "No hardcoded values in Python — YAML or runtime discovery only".
# Single source of truth: configs/eval/paired_deltas.yaml.
PAIRED_DELTAS_PATH = PROJECT_ROOT / get_pipeline_config()["config_paths"]["paired_deltas"]   # iter18 H1: yaml pointer
_paired_deltas_cfg = None

def get_paired_deltas() -> list:
    """Load configs/eval/paired_deltas.yaml (cached) — paper paired-Δ tests.

    Returns a list of dicts; each dict has 'key' / 'a' / 'b' /
    'interpretation' (schema documented in the YAML header). FAIL LOUD if
    the file is missing or malformed (silent skip would corrupt paper
    metrics). Adding a Δ_N means editing the YAML, not this file.
    """
    global _paired_deltas_cfg
    if _paired_deltas_cfg is None:
        import yaml
        if not PAIRED_DELTAS_PATH.exists():
            sys.exit(f"FATAL: paired-deltas config missing: {PAIRED_DELTAS_PATH}")
        with open(PAIRED_DELTAS_PATH) as f:
            data = yaml.safe_load(f)
        if "paired_deltas" not in data:
            sys.exit(f"FATAL: {PAIRED_DELTAS_PATH} missing top-level 'paired_deltas' key")
        entries = data["paired_deltas"]
        for i, entry in enumerate(entries):
            for required in ("key", "a", "b", "interpretation"):
                if required not in entry:
                    sys.exit(f"FATAL: {PAIRED_DELTAS_PATH} paired_deltas[{i}] missing '{required}' key")
        _paired_deltas_cfg = entries
    return _paired_deltas_cfg


def _deep_merge(base: dict, overlay: dict) -> dict:
    """Recursively merge overlay into base. Overlay values win on conflict."""
    merged = base.copy()
    for k, v in overlay.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_train_config_with_extends(train_config: str) -> dict:
    """Load a single train yaml + resolve its `extends:` chain (no model/pipeline merge).

    iter13 v13 (2026-05-07): factored out of load_merged_config so callers like
    m10_sam_segment + m11_factor_datasets — which need ONLY the resolved train
    config (factor_datasets / interaction_mining blocks) and don't have a
    --model-config arg — can still see the full inheritance chain.

    Walks `extends: surgery_base.yaml → base_optimization.yaml` so a variant
    yaml's child fields override base, but base fields the variant doesn't
    mention stay inherited.

    Args:
        train_config: Path to train YAML (e.g., 'configs/train/surgery_3stage_DI_encoder.yaml').

    Returns:
        Resolved dict with full inheritance chain merged (variant wins on conflict).
    """
    train_path = Path(train_config)
    if not train_path.is_absolute():
        train_path = PROJECT_ROOT / train_path

    if not train_path.exists():
        print(f"FATAL: Train config not found: {train_path}")
        sys.exit(1)

    with open(train_path) as f:
        train_cfg = yaml.safe_load(f)

    # Extends-chain resolution mirrors load_merged_config's loop. See full
    # comment there for the design rationale.
    seen = {train_path.resolve()}
    while True:
        extends = train_cfg.pop("extends", None)
        if not extends:
            break
        base_path = (train_path.parent / extends).resolve()
        if base_path in seen:
            print(f"FATAL: extends cycle detected at {base_path}")
            sys.exit(1)
        seen.add(base_path)
        if not base_path.exists():
            print(f"FATAL: extends target not found: {base_path}")
            sys.exit(1)
        with open(base_path) as f:
            base_cfg = yaml.safe_load(f)
        train_cfg = _deep_merge(base_cfg, train_cfg)
        train_path = base_path

    return train_cfg


def load_merged_config(model_config: str, train_config: str) -> dict:
    """Load and merge: pipeline.yaml (base) + model/*.yaml + train/*.yaml.

    Train configs that specify 'extends: base_optimization.yaml' are merged
    with that base first, then model config is overlaid.

    Args:
        model_config: Path to model YAML (e.g., 'configs/model/vjepa2_1.yaml')
        train_config: Path to train YAML (e.g., 'configs/legacy2/explora.yaml')

    Returns:
        Single merged dict with all config values.
    """
    model_path = Path(model_config)
    train_path = Path(train_config)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not train_path.is_absolute():
        train_path = PROJECT_ROOT / train_path

    if not model_path.exists():
        print(f"FATAL: Model config not found: {model_path}")
        sys.exit(1)
    if not train_path.exists():
        print(f"FATAL: Train config not found: {train_path}")
        sys.exit(1)

    pipeline_cfg = get_pipeline_config()
    with open(model_path) as f:
        model_cfg = yaml.safe_load(f)
    with open(train_path) as f:
        train_cfg = yaml.safe_load(f)

    # Handle 'extends' in train config (recursive — supports chains like
    # surgery_2stage_noDI_encoder.yaml → surgery_base.yaml → base_optimization.yaml).
    # iter11 v3 (2026-04-26): walk the chain until the parent has no `extends`
    # key. Each level overlays its child via _deep_merge (child wins on conflict).
    seen = {train_path.resolve()}
    while True:
        extends = train_cfg.pop("extends", None)
        if not extends:
            break
        base_path = (train_path.parent / extends).resolve()
        if base_path in seen:
            print(f"FATAL: extends cycle detected at {base_path}")
            sys.exit(1)
        seen.add(base_path)
        if not base_path.exists():
            print(f"FATAL: extends target not found: {base_path}")
            sys.exit(1)
        with open(base_path) as f:
            base_cfg = yaml.safe_load(f)
        train_cfg = _deep_merge(base_cfg, train_cfg)
        train_path = base_path  # next iteration resolves further `extends:` relative to the parent's dir

    # Merge order: pipeline (base) → model → train (train wins on conflict)
    merged = _deep_merge(pipeline_cfg, model_cfg)
    merged = _deep_merge(merged, train_cfg)

    # iter11 #51-followup: mirror model.{crop_size,patch_size,tubelet_size} into
    # data.* because legacy m09a/b/c + utils.training.producer_thread still read
    # cfg["data"][<key>] in several augment/producer code paths (errors_N_fixes #51
    # partial-renamed these but missed 6 occurrences). DRY reconciliation at merge
    # time — keeps a single canonical source (model config) while supporting both
    # access patterns without hunting every call-site.
    if "model" in merged:
        _model_section = merged["model"]
        _data_section = merged.setdefault("data", {})
        for _k in ("crop_size", "patch_size", "tubelet_size"):
            if _k in _model_section and _k not in _data_section:
                _data_section[_k] = _model_section[_k]

    # iter16 M9 (2026-05-21): inject derived probe paths from
    # cfg.data.local_data_dir. Single source of truth — flipping that one
    # yaml key (configs/pipeline.yaml) migrates the pipeline from
    # eval_10k_local (iter15 / iter16 SANITY+POC) to full_local (iter16 FULL)
    # without touching code. Consumers (m09a1/a2, m09c1/c2) read
    # cfg["probe"]["subset"] etc. as before — values are now derived, not
    # hardcoded. FAIL LOUD if local_data_dir missing (per CLAUDE.md "no
    # .get(default) on yaml"). The 3 keys we inject (subset / local_data /
    # tags_path) DELETED from pretrain_encoder.yaml + surgery_base.yaml in
    # the same pass.
    _data_cfg = merged["data"]                              # FAIL LOUD
    _local_data_dir = _data_cfg["local_data_dir"]           # FAIL LOUD
    # Handle the case where probe: yaml block exists but has only comments
    # (yaml.safe_load returns None). setdefault would return None there, not
    # an empty dict — guard explicitly.
    if merged.get("probe") is None:
        merged["probe"] = {}
    _arts = get_pipeline_config()["artifacts"]   # iter18 H1: canonical names
    merged["probe"]["subset"]     = f"{_local_data_dir}/{_arts['val_split']}"
    merged["probe"]["local_data"] = _local_data_dir
    merged["probe"]["tags_path"]  = f"{_local_data_dir}/{_arts['tags']}"

    return merged


def get_model_config(model_config: str = None) -> dict:
    """Load a model config YAML (standalone, no merge). Useful for m05 frozen eval."""
    if model_config is None:
        # iter18 H1: default-model pointer from pipeline.yaml config_paths.
        model_config = str(PROJECT_ROOT / get_pipeline_config()["config_paths"]["default_model"])
    path = Path(model_config)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        print(f"FATAL: Model config not found: {path}")
        sys.exit(1)
    with open(path) as f:
        return yaml.safe_load(f)


def add_model_config_arg(parser):
    """Add --model-config flag. Required (no default — FAIL LOUD per src/CLAUDE.md)."""
    parser.add_argument(
        "--model-config", required=True,
        help="Model config YAML (e.g., configs/model/vjepa2_1.yaml)")


def add_train_config_arg(parser):
    """Add --train-config flag. Required (no default — FAIL LOUD per src/CLAUDE.md)."""
    parser.add_argument(
        "--train-config", required=True,
        help="Training config YAML (e.g., configs/legacy2/explora.yaml)")


def get_sanity_clip_limit(module: str) -> int:
    """Get SANITY clip limit for a module from configs/pipeline.yaml.

    iter16 (2026-05-20): replaced `.get(module, default)` form per CLAUDE.md
    "No .get(key, default) on YAML — use cfg[key] so missing keys crash".
    Explicit `in`-check then bracket-access ensures: module-specific value is
    used when listed, else the explicit `default` key (which itself FAIL LOUDs
    if removed from yaml).
    """
    sanity = get_pipeline_config()["sanity"]
    if module in sanity:
        return sanity[module]
    return sanity["default"]   # KeyError if `default:` removed from yaml — by design


def get_poc_clip_limit(module: str) -> int:
    """Get POC clip limit for a module from configs/pipeline.yaml.

    iter13 v13 FIX-19 (2026-05-07): mirrors get_sanity_clip_limit pattern. POC
    sits between SANITY (n=20 — code correctness) and FULL (n=10K+ — paper),
    giving statistically meaningful per-clip quality distributions for ~10×
    less wall time than FULL. Per-module overrides in pipeline.yaml `poc:` block.

    iter16 (2026-05-20): same .get() → explicit-branch refactor as
    get_sanity_clip_limit above (per CLAUDE.md).
    """
    poc = get_pipeline_config()["poc"]
    if module in poc:
        return poc[module]
    return poc["default"]   # KeyError if `default:` removed from yaml — by design


def get_total_clips(local_data: str = None, subset_file: str = None) -> int:
    """Discover total clip count from data source. Never hardcode."""
    if subset_file:
        keys = load_subset(subset_file)
        return len(keys)
    if local_data:
        manifest = Path(local_data) / get_pipeline_config()["artifacts"]["manifest"]
        if manifest.exists():
            data = json.load(open(manifest))
            # iter15 audit (2026-05-15): FAIL LOUD on malformed manifest (CLAUDE.md
            # "No .get(key, default)"). Manifest MUST have one of {n, n_clips,
            # total_clips}; if all 3 missing, raise instead of silently returning 0.
            for key in ("n", "n_clips", "total_clips"):
                if key in data:
                    return data[key]
            raise RuntimeError(
                f"FATAL get_total_clips: manifest {manifest} missing all of "
                f"{{n, n_clips, total_clips}}. Keys present: {list(data.keys())}")
    # iter15 audit (2026-05-15): caller passed neither subset_file nor local_data.
    # Previously returned 0 (silent) — now FAIL LOUD per CLAUDE.md.
    raise RuntimeError(
        "FATAL get_total_clips: called with neither subset_file nor local_data. "
        "Pass exactly one. Silent zero return removed (iter15 audit).")


# ═══════════════════════════════════════════════════════════════════════
# MODULE-LEVEL CONSTANTS FROM YAML — all loaded AFTER function defs above.
# No hardcoded model IDs, dims, or magic numbers. Rule 15 in CLAUDE.md.
# ═══════════════════════════════════════════════════════════════════════

_pcfg = get_pipeline_config()

# V-JEPA config — from configs/model/ YAML (default: 2.1 ViT-G 2B)
_default_model_cfg = get_model_config()["model"]
VJEPA_MODEL_ID = _default_model_cfg["hf_model_id"]
VJEPA_EMBEDDING_DIM = _default_model_cfg["embed_dim"]
VJEPA_CHECKPOINT_PATH = _default_model_cfg["checkpoint_path"]
VJEPA_FRAMES_PER_CLIP = _pcfg["gpu"]["eval_frames_per_clip"]

# FAISS config
FAISS_K_NEIGHBORS = _pcfg["eval"]["faiss_k_neighbors"]

# Scene detection config
CLIP_MIN_DURATION = _pcfg["scene_detection"]["clip_min_duration"]
CLIP_MAX_DURATION = _pcfg["scene_detection"]["clip_max_duration"]

# VLM config
VLM_MODELS = _pcfg["vlm"]
QWEN_MODEL_ID = _pcfg["vlm"]["qwen"]

# Bake-off config
BAKEOFF_CLIP_COUNT = _pcfg["bakeoff"]["clips"]

# POC / output dirs
OUTPUTS_SANITY_DIR = OUTPUTS_ROOT / "sanity"
OUTPUTS_POC_DIR = OUTPUTS_ROOT / "poc"
BAKEOFF_DIR = DATA_DIR / "bakeoff"

# iter18 H1: deleted dead legacy shortcuts (SUBSET_FILE / EMBEDDINGS_FILE /
# TAGS_FILE / UMAP_PLOT_* / METRICS_FILE) — zero consumers outside legacy/;
# get_encoder_files() is the encoder-specific path API.

# iter18 H1: config-file pointers bound from pipeline.yaml config_paths.*
_cfg_paths = get_pipeline_config()["config_paths"]
YT_VIDEOS_JSON = PROJECT_ROOT / _cfg_paths["yt_videos_raw"]
TAG_TAXONOMY_JSON = PROJECT_ROOT / _cfg_paths["tag_taxonomy"]


# ── Encoder registry — loaded from configs/pipeline.yaml → encoders section ──
# V-JEPA-derived encoders inherit dim from the default model config.
def _build_encoder_registry() -> dict:
    enc_cfg = _pcfg["encoders"]
    registry = {}
    for name, entry in enc_cfg.items():
        dim = entry["dim"] if entry["dim"] is not None else VJEPA_EMBEDDING_DIM
        model_id = entry["model_id"]
        registry[name] = {
            "model_id": model_id,
            "dim": dim,
            "type": entry["type"],
            "suffix": entry["suffix"],
        }
    return registry

ENCODER_REGISTRY = _build_encoder_registry()


def get_encoder_info(encoder: str) -> dict:
    """Get encoder info from registry, with dynamic fallback for unregistered encoders."""
    if encoder in ENCODER_REGISTRY:
        return ENCODER_REGISTRY[encoder]
    return {"model_id": None, "dim": VJEPA_EMBEDDING_DIM, "type": "video_adapted", "suffix": f"_{encoder}"}


def get_encoder_files(encoder: str, output_dir: Path) -> dict:
    """Return {embeddings, paths, metrics, knn_indices, umap_2d} paths for an encoder."""
    sfx = get_encoder_info(encoder)["suffix"]
    return {
        "embeddings":  output_dir / f"embeddings{sfx}.npy",
        "paths":       output_dir / f"embeddings{sfx}.paths.npy",
        "metrics":     output_dir / f"m06_metrics{sfx}.json",
        "knn_indices": output_dir / f"knn_indices{sfx}.npy",
        "umap_2d":     output_dir / f"umap_2d{sfx}.npy",
    }


def add_encoder_arg(parser):
    """Add --encoder argument to m05b/m06/m07/m08 parsers.

    Accepts registered encoders + any custom name (for Ch10 adapted variants).
    """
    # iter18 H2: was default="vjepa" — a silent encoder selection (the exact
    # class feedback_no_hardcoded_python_defaults bans). Callers must declare.
    parser.add_argument("--encoder", required=True,
                        help=f"Encoder name (registered: {', '.join(ENCODER_REGISTRY.keys())}; "
                             "or any custom name for adapted variants)")


# Ensure POC/sanity/bakeoff directories exist
for d in [OUTPUTS_SANITY_DIR, OUTPUTS_POC_DIR, BAKEOFF_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# SUBSET / POC UTILITIES
# =============================================================================

def load_subset(subset_path: str = None) -> set:
    """
    Load subset clip keys from JSON file.

    Args:
        subset_path: Path to subset JSON (e.g., data/subset_10k_local/subset_10k.json).
                     If None, returns empty set (= no filtering, full mode).

    Returns:
        Set of clip keys (e.g., {"goa/walking/04YKvC8kAgI/04YKvC8kAgI-000.mp4", ...})
        Empty set means no filtering (full mode).
    """
    if subset_path is None:
        return set()

    p = Path(subset_path)
    if not p.exists():
        print(f"ERROR: Subset file not found: {p}")
        sys.exit(1)

    with open(p) as f:
        data = json.load(f)

    keys = set(data["clip_keys"])
    print(f"[POC] Loaded subset: {len(keys):,} clip keys from {p.name}")
    return keys


def verify_npy_matches_subset(arr_or_path, subset_path: str, label: str = "embeddings"):
    """Fail-loud guard: row-count of `.npy` (or already-loaded ndarray) must match
    `len(load_subset(subset_path))`. Catches stale-cache + partial-write bugs that
    silently feed downstream m06/m08b the wrong data (incident 2026-04-26 — the
    9297-row eval_10k cache survived an ultra_hard_3066_eval (308) re-run because
    no module verified the subset axis).

    Args:
        arr_or_path: numpy ndarray OR path to .npy file. Path form mmaps the file
            so a 60-MB .npy doesn't trigger a full read just to inspect shape[0].
        subset_path: subset JSON path passed via --subset (None → no-op).
        label: short tag for the FATAL message (e.g. "frozen embeddings",
            "augA overlap").

    On mismatch: prints FATAL with both numbers + remediation, then `sys.exit(1)`.
    On match: silent. Subset=None → silent (caller is in --FULL no-subset mode).
    """
    if subset_path is None:
        return
    import numpy as _np
    if isinstance(arr_or_path, (str, Path)):
        arr = _np.load(arr_or_path, mmap_mode="r")
    else:
        arr = arr_or_path
    actual_n = arr.shape[0]
    expected_n = len(load_subset(subset_path))
    if actual_n != expected_n:
        print(f"FATAL: {label} row-count {actual_n} != --subset clip count "
              f"{expected_n} ({subset_path}).")
        if isinstance(arr_or_path, (str, Path)):
            print(f"  Cache file: {arr_or_path}")
            print("  This .npy was produced by a prior run on a DIFFERENT subset.")
        else:
            print("  Likely cause: partial worker run or stale checkpoint.")
        print("  Fix: re-run upstream with --cache-policy 2 (or set "
              "CACHE_POLICY_ALL=2 for the eval chain).")
        sys.exit(1)


def get_output_dir(subset_path: str = None, sanity: bool = False,
                   poc: bool = False) -> Path:
    """
    Return output directory based on mode — FLAG-driven, not subset-driven.

    SANITY mode (--SANITY)         → outputs/sanity/
    POC mode    (--POC)            → outputs/poc/
    FULL mode   (--FULL [+subset]) → outputs/full/

    Note: subset_path no longer forces POC routing (2026-04-20 fix). Flag name
    now matches output directory verbatim. An iter9 `--FULL --subset subset_10k.json`
    call writes to outputs/full/ as expected. Scripts that need the old
    "subset-implies-POC" behavior must now pass `--POC` explicitly (or pass
    --output-dir on the python script to override).
    """
    if sanity:
        return OUTPUTS_SANITY_DIR
    if poc:
        return OUTPUTS_POC_DIR
    return OUTPUTS_DIR


def get_module_output_dir(module_name: str, subset_path: str = None,
                          sanity: bool = False, poc: bool = False) -> Path:
    """Return per-module output directory: outputs/{mode}/{module_name}/

    Each src/m*.py gets its own subdirectory for clean separation.
    Example: get_module_output_dir("m10_sam_segment", sanity=True)
             → outputs/sanity/m10_sam_segment/
    """
    base = get_output_dir(subset_path, sanity, poc)
    out = base / module_name
    out.mkdir(parents=True, exist_ok=True)
    return out


def add_subset_arg(parser):
    """Add --subset argument to any argparse parser (shared across m04-m08)."""
    parser.add_argument("--subset", type=str, default=None,
                        help="Path to subset JSON (e.g., data/subset_10k_local/subset_10k.json) for POC mode")


def add_local_data_arg(parser):
    """Add --local-data argument for pre-downloaded local WebDataset shards."""
    parser.add_argument("--local-data", type=str, default=None,
                        help="Local WebDataset dir (from m00d_download_subset.py). "
                             "Bypasses HF streaming for 100%% hit rate.")


# =============================================================================
# UTILITY FUNCTIONS (avoid redundancy across modules)
# =============================================================================

def check_gpu():
    """Check if CUDA GPU is available. Exit if not."""
    try:
        import torch
    except ImportError:
        print("ERROR: torch not installed")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU not available.")
        print("This script requires Nvidia GPU. No CPU fallback.")
        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        sys.exit(1)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")


def get_all_clips() -> list:
    """
    Get all video clips from CLIPS_DIR (recursive).
    Returns list of Path objects.
    """
    if not CLIPS_DIR.exists():
        return []
    return sorted(CLIPS_DIR.rglob("*.mp4"))


def get_all_videos(videos_dir: Path) -> list:
    """
    Get all videos from videos_dir (m02 --videos-dir).
    Returns list of Path objects.
    """
    return list(Path(videos_dir).glob("*.mp4"))


def get_video_duration(video_path) -> float:
    """Get video duration in seconds using ffprobe."""
    import subprocess
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        return float(result.stdout.strip())
    except (ValueError, subprocess.SubprocessError) as e:
        # iter15 audit (2026-05-15): preserve 0.0-sentinel contract (m02 callers
        # check `dur <= 0` to skip corrupt videos) BUT print the error class +
        # path so the failure is observable, not silent (CLAUDE.md FAIL LOUD).
        print(f"  [WARN] get_video_duration({video_path}): "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        return 0.0


def sanitize_name(name: str) -> str:
    """Sanitize name for use as directory name (lowercase, underscores)."""
    name = name.lower().strip()
    name = re.sub(r'[,\s]+', '_', name)
    name = re.sub(r'[^a-z0-9_]', '', name)
    name = re.sub(r'_+', '_', name)
    return name.strip('_')


def build_video_section_map(videos_json: Path) -> dict:
    """Build video_id → section path mapping from a source-video json (YT_videos_raw.json schema).

    Returns dict like: {"qABnYGIilHE": "tier1/bangalore/drive", ...}
    The window-schema blocks named in pipeline.yaml data.window_source_blocks ({city: {mode: [videos]}}: "western"
    from src/utils/western_ref.py, "kinetics" from src/utils/retention_ref.py) map to "<block>/<city>/<mode>".
    """
    videos_json = Path(videos_json)
    if not videos_json.exists():
        print(f"WARNING: {videos_json} not found, cannot build section map")
        return {}

    with open(videos_json, 'r') as f:
        data = json.load(f)

    mapping = {}

    # Window-schema reference sets (western_ref.py discover, retention_ref.py build)
    for block in get_pipeline_config()["data"]["window_source_blocks"]:
        for city, modes in data.get(block, {}).items():
            for mode, vids in modes.items():
                for v in vids:
                    mapping[v["id"]] = f"{block}/{city}/{mode}"

    # Drive tours (tier1)
    for city, vids in data.get("drive_tours", {}).items():
        for v in vids:
            if v.get("id"):
                mapping[v["id"]] = f"tier1/{city}/drive"

    # Drone views (tier1)
    for city, vids in data.get("drone_views", {}).items():
        for v in vids:
            if v.get("id"):
                mapping[v["id"]] = f"tier1/{city}/drone"

    # Walking tours (tier1 + goa)
    for city, vids in data.get("walking_tours", {}).items():
        for v in vids:
            if v.get("id"):
                if city == "goa":
                    mapping[v["id"]] = "goa/walking"
                else:
                    mapping[v["id"]] = f"tier1/{city}/walking"

    # Tier 2
    for city, city_data in data.get("tier2_cities", {}).items():
        for tour_type in ["drive", "walking", "drone", "rain"]:
            for v in city_data.get(tour_type, []):
                if v.get("id"):
                    mapping[v["id"]] = f"tier2/{city}/{tour_type}"

    # Monuments
    for m in data.get("monuments", []):
        monument_name = sanitize_name(m.get("name", "unknown"))
        city = m.get("city", "")
        if city:
            dir_name = f"{monument_name}_{sanitize_name(city)}"
        else:
            dir_name = monument_name
        for tour_type in ["walking_tours", "drive_tours", "drone_views"]:
            for v in m.get(tour_type, []):
                if v.get("id"):
                    mapping[v["id"]] = f"monuments/{dir_name}"

    return mapping


# Processed-video tracking (for m02 with clip-count verification): <clips_dir>/.processed.json, plus one
# .processed_shard<I>.json per m02 --shard I/N process (separate files: no read-modify-write race between shards).
def get_processed_video_ids(clips_dir: Path) -> dict:
    """Get dict of {video_id: clip_count} already processed by m02 into clips_dir (all shards merged)."""
    processed_file = Path(clips_dir) / ".processed.json"
    merged = {}
    for shard_file in sorted(Path(clips_dir).glob(".processed_shard*.json")):
        merged.update(json.loads(shard_file.read_text()))
    if not processed_file.exists():
        # Migrate from old .processed.txt if it exists
        old_file = Path(clips_dir) / ".processed.txt"
        if old_file.exists():
            ids = set(old_file.read_text().strip().split('\n')) - {''}
            migrated = {vid_id: -1 for vid_id in ids}  # -1 = unknown count
            with open(processed_file, 'w') as f:
                json.dump(migrated, f)
            old_file.unlink()
            print(f"Migrated {len(migrated)} entries from .processed.txt → .processed.json")
            return {**merged, **migrated}
        return merged
    with open(processed_file) as f:
        return {**merged, **json.load(f)}


def mark_video_processed(clips_dir: Path, video_id: str, clip_count: int, shard):
    """Record that a video has been processed into clips_dir with its clip count.

    shard: None for the single-process file .processed.json, else the m02 --shard index (own file)."""
    name = ".processed.json" if shard is None else f".processed_shard{shard}.json"
    processed_file = Path(clips_dir) / name
    processed_file.parent.mkdir(parents=True, exist_ok=True)
    processed = json.loads(processed_file.read_text()) if processed_file.exists() else {}
    processed[video_id] = clip_count
    tmp = processed_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(processed))
    os.replace(tmp, processed_file)


# iter18 H1: load_embeddings_and_tags DELETED — zero callers (m06-era legacy);
# consumed the also-deleted EMBEDDINGS_FILE/TAGS_FILE module constants.
# Restore from git history if ever needed.


# =============================================================================
# BATCH PROCESSING CONFIG (optimized for A100-40GB)
# =============================================================================
DEFAULT_BATCH_SIZE = get_pipeline_config()["gpu"]["default_batch_size"]
DEFAULT_NUM_WORKERS = get_pipeline_config()["gpu"]["default_num_workers"]
# iter18 H5: yaml-sourced (was Path("/dev/shm/video_clips_cache") literal).
RAM_CACHE_DIR = Path(get_pipeline_config()["data"]["ram_cache_dir"])


def setup_ram_cache(clip_paths: list, use_cache: bool = True, cache_subdir: str = "clips") -> tuple:
    """
    Copy clips to RAM (/dev/shm) for faster I/O.

    Args:
        clip_paths: List of clip paths
        use_cache: Whether to use RAM cache
        cache_subdir: Subdirectory name in /dev/shm

    Returns:
        Tuple of (cached_paths, cache_enabled)
    """
    from tqdm import tqdm

    cache_dir = Path(f"/dev/shm/{cache_subdir}_cache")

    if not use_cache:
        return clip_paths, False

    # Check available RAM in /dev/shm
    try:
        shm_stat = os.statvfs("/dev/shm")
        available_gb = (shm_stat.f_bavail * shm_stat.f_frsize) / (1024**3)

        # Estimate clip size (assume ~2MB per clip average)
        estimated_size_gb = len(clip_paths) * 2 / 1024

        if available_gb < estimated_size_gb + 2:  # Keep 2GB buffer
            print(f"RAM cache: Skipping (need {estimated_size_gb:.1f}GB, have {available_gb:.1f}GB)")
            return clip_paths, False

    except Exception as e:
        print(f"RAM cache: Skipping ({e})")
        return clip_paths, False

    print("\n=== Setting up RAM cache ===")
    print(f"Copying {len(clip_paths)} clips to /dev/shm (~{estimated_size_gb:.1f}GB)")

    # Clean up old cache
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cached_paths = []
    # iter16 (2026-05-21): smoothing=0 → tqdm uses total/elapsed → honest
    # aggregate ETA on bursty workloads (m04d incident: 4.70clip/s headline
    # hid 1.10 clip/s reality). shutil.copy2 is filesystem-bursty (cold reads
    # stall, warm reads sprint) over 10K+ clips → exactly the EWMA-misleading
    # pattern.
    for src_path in tqdm(clip_paths, desc="Caching to RAM", unit="clip", smoothing=0):
        src_path = Path(src_path)
        # Use relative path from CLIPS_DIR with __ separator for hierarchical dirs
        try:
            rel = src_path.relative_to(CLIPS_DIR)
            cache_name = str(rel).replace(os.sep, "__")
        except ValueError:
            cache_name = f"{src_path.parent.name}__{src_path.name}"
        dst_path = cache_dir / cache_name
        shutil.copy2(src_path, dst_path)
        cached_paths.append(dst_path)

    print(f"RAM cache ready: {cache_dir}")
    return cached_paths, True


def cleanup_ram_cache(cache_subdir: str = "clips"):
    """Remove RAM cache after processing."""
    cache_dir = Path(f"/dev/shm/{cache_subdir}_cache")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        print("RAM cache cleaned up")


# iter18 H1: get_deduplicated_clips DELETED — zero callers (m04/m05-era legacy
# with a silent fall-back-to-all-clips branch, the exact masked-failure class
# CLAUDE.md bans). Restore from git history if ever needed.


def restore_original_path(cache_path: Path, clips_dir: Path = None) -> str:
    """Convert RAM cache path back to original path (supports hierarchical dirs)."""
    if clips_dir is None:
        clips_dir = CLIPS_DIR
    cache_name = cache_path.name
    # Replace __ back to path separators (hierarchical structure)
    rel_path = cache_name.replace("__", os.sep)
    restored = clips_dir / rel_path
    if restored.exists():
        return str(restored)
    # Fallback: old-style single __ split
    parts = cache_name.split("__", 1)
    if len(parts) == _KV_PARTS:
        return str(clips_dir / parts[0] / parts[1])
    return str(cache_path)


def check_output_exists(output_paths: list, description: str = "output") -> bool:
    """
    Check if output files exist and prompt user for action.

    Args:
        output_paths: List of Path objects to check
        description: Description of the output for display

    Returns:
        True if should process (delete and re-run)
        False if should skip (use cached files)
    """
    # Convert to Path objects and check existence
    existing = []
    for p in output_paths:
        p = Path(p)
        if p.exists():
            existing.append(p)
        elif p.is_dir() or (p.parent.exists() and any(p.parent.iterdir())):
            # Check if it's a directory pattern
            if p.is_dir():
                existing.append(p)

    if not existing:
        return True  # No existing files, proceed with processing

    # Display existing files
    print(f"\n{'='*50}")
    print(f"Found existing {description}:")
    for p in existing[:5]:  # Show max 5
        if p.is_dir():
            count = sum(1 for _ in p.rglob("*") if _.is_file())
            print(f"  {p}/ ({count} files)")
        else:
            print(f"  {p}")
    if len(existing) > _LIST_PREVIEW_N:
        print(f"  ... and {len(existing) - 5} more")
    print(f"{'='*50}")

    # Auto-use cached (no interactive prompt — use `rm` to force re-run)
    # See shell script docstring for cache control commands
    print("Using cached files, skipping processing.")
    return False


# ═════════════════════════════════════════════════════════════════════════
# CLI — shell scripts call these instead of inline python -c "..."
# ═════════════════════════════════════════════════════════════════════════

def _get_nested(d: dict, key_path: str):
    """Traverse nested dict by dot-separated key path. e.g. 'optimization.max_epochs.full'."""
    for key in key_path.split("."):
        d = d[key]
    return d


if __name__ == "__main__":
    usage = """Usage:
  python -u src/utils/config.py get-yaml <yaml_path> <key_path>
  python -u src/utils/config.py get-json <json_path> <key>

Examples:
  python -u src/utils/config.py get-yaml configs/pretrain/vitg16_indian.yaml optimization.max_epochs.full
  python -u src/utils/config.py get-yaml configs/pipeline.yaml verify.sanity_min_clips
  python -u src/utils/config.py get-json outputs/full/ablation_winner.json winner_lambda
  python -u src/utils/config.py get-json outputs/full/m09_lambda0_001/training_summary.json epochs
"""

    if len(sys.argv) < _MIN_CLI_ARGC:
        print(usage)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "get-yaml":
        if len(sys.argv) != _GET_YAML_ARGC:
            print("Usage: get-yaml <yaml_path> <key_path>")
            sys.exit(1)
        import yaml
        with open(sys.argv[2]) as f:
            cfg = yaml.safe_load(f)
        print(_get_nested(cfg, sys.argv[3]))

    elif cmd == "get-json":
        if len(sys.argv) != _GET_YAML_ARGC:
            print("Usage: get-json <json_path> <key>")
            sys.exit(1)
        with open(sys.argv[2]) as f:
            data = json.load(f)
        print(data[sys.argv[3]])

    else:
        print(f"Unknown command: {cmd}")
        print(usage)
        sys.exit(1)
