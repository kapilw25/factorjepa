#!/usr/bin/env bash
# iter13 probe encoder trainer — produces vjepa_2_1_pretrain_encoder (P2) + vjepa_2_1_surgical (P3)
# checkpoints that scripts/run_eval.sh consumes for the 4-encoder paired-Δ
# action-probe gate. Mirrors the run_train.sh / run_eval.sh split (iter11 v2).
#
# Subcommands:
#   pretrain_encoder          — m09a continual SSL pretrain_encoder (LR 1e-5, 5 epochs, drift L2 anchor)
#   surgery_3stage_DI_encoder — m09c factor surgery WITH interaction tubes (D_L → D_A → D_I, 40/30/30 split)
#   surgery_noDI_encoder      — m09c factor surgery WITHOUT D_I  (D_L → D_A,    50/50 split)
#
# Why two surgery variants? iter9 v15c showed Stage 3 (D_I unfreeze 75%) caused
# downstream-metric BWT=-0.33 (legacy retrieval score dropped 20.50→19.83).
# Whether D_I helps under the iter13 motion-flow probe-accuracy metric is
# genuinely open — train both and let probe_eval's paired-Δ decide.
#
# Per CLAUDE.md "shell scripts are THIN wrappers — all logic in Python" — this
# wrapper only:
#   1. Pre-flights that probe Stage 1 ran (action_labels.json must exist)
#   2. Generates eval_10k_{train,val}_split.json via src/utils/probe_train_subset.py
#   3. Dispatches m09a or m09c with the right yaml + output dir
#
# USAGE:
#   tmux new -s probe_train
#   ./scripts/run_train.sh pretrain_encoder          --SANITY   # ~3 min
#   ./scripts/run_train.sh surgery_3stage_DI_encoder --SANITY   # ~10 min
#   ./scripts/run_train.sh surgery_noDI_encoder      --SANITY   # ~7 min  (no Stage 3)
#   ./scripts/run_train.sh pretrain_encoder          --FULL     # ~3 GPU-h
#   ./scripts/run_train.sh surgery_3stage_DI_encoder --FULL     # ~6-8 GPU-h
#   ./scripts/run_train.sh surgery_noDI_encoder      --FULL     # ~4-6 GPU-h
#
# Bypass the cache-policy prompt for overnight runs:
#   CACHE_POLICY_ALL=1 ./scripts/run_train.sh pretrain_encoder --FULL  # keep stale outputs
#   CACHE_POLICY_ALL=2 ./scripts/run_train.sh pretrain_encoder --FULL  # wipe + recompute

set -euo pipefail
trap 'rc=$?; echo "" >&2; echo "❌ FATAL: run_train.sh aborted at line $LINENO (exit=$rc)" >&2; exit $rc' ERR

# Owner rule (Sat Nov 28 2026, after the random-view POC trained 5 h and lost its heads in a finalize crash): every
# POC/FULL training arm's output folder goes to the HF outputs repo when this script ends, on success AND on a crash,
# through the additive no-delete uploader (auth from the repo-root .env). SANITY outputs are smoke scratch and stay
# local. An upload failure is reported loudly and never masks the trainer's own exit code.
upload_arm_outputs_on_exit() {
    local rc=$?
    if [ -n "${OUT_DIR:-}" ] && [ -d "${OUT_DIR}" ] && [ "${MODE_FLAG:-}" != "--SANITY" ]; then
        echo "═══ $(date '+%H:%M:%S') · HF upload of ${OUT_DIR} (trainer exit=${rc}) ═══"
        if python -u src/utils/hf_outputs.py upload-additive "${OUT_DIR}"; then
            echo "  ✓ ${OUT_DIR} uploaded (additive)"
        else
            echo "❌ FATAL: HF upload of ${OUT_DIR} failed; the weights exist only on this box" >&2
        fi
    fi
    exit "$rc"
}
trap upload_arm_outputs_on_exit EXIT

cd "$(dirname "$0")/.."
source venv_walkindia/bin/activate
mkdir -p logs
# iter18 (2026-06-12): mandated fragmentation guard (src/CLAUDE.md GPU rules) — dropped in the
# refactor from scripts/legacy/train_*.sh, which exported exactly this value; restored alongside
# the same fix in run_eval.sh.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"

if [ $# -lt 2 ]; then
    echo "USAGE: $0 {pretrain_encoder|pretrain_2X_encoder|pretrain_head|surgery_3stage_DI_encoder|surgery_noDI_encoder|surgery_3stage_DI_head|surgery_noDI_head} {--SANITY|--POC|--FULL}" >&2
    exit 2
fi

SUBCMD="$1"; shift
MODE_FLAG="$1"; shift

# iter15 Phase 4 (2026-05-14): added 3 new head-only SUBCMDs (pretrain_head,
# surgery_3stage_DI_head, surgery_noDI_head) wrapping m09a2_pretrain_head.py
# + m09c2_surgery_head.py. The *_head variants run on 24 GB Pro 4000 (no
# encoder backward → no activation storage); _encoder variants need 96 GB.
# iter18 (2026-06-14): valid SUBCMDs from the SINGLE source (configs/arm_registry.yaml, kind!=merge).
# Adding a surgery arm = ONE yaml entry; run_train needs no edit here (membership) NOR below (kind-dispatch).
_VALID_ARMS="$(python src/utils/arm_registry.py train-names)"
case " $_VALID_ARMS " in
    *" $SUBCMD "*) ;;
    *) echo "FATAL: subcommand '$SUBCMD' not a valid arm (configs/arm_registry.yaml). Valid: $_VALID_ARMS" >&2; exit 2 ;;
esac

case "$MODE_FLAG" in
    --SANITY|--sanity) MODE="SANITY"; mode_dir="sanity" ;;
    --POC|--poc)       MODE="POC";    mode_dir="poc" ;;
    --FULL|--full)     MODE="FULL";   mode_dir="full" ;;
    *) echo "FATAL: mode flag must be --SANITY|--POC|--FULL (got: $MODE_FLAG)" >&2; exit 2 ;;
esac

# iter16 M9 (2026-05-21): active local data dir + master manifest from yaml.
# Single source of truth — flip configs/pipeline.yaml > data.local_data_dir +
# data.master_manifest_name to migrate the whole pipeline from eval_10k_local
# (iter15 / iter16 SANITY+POC) to full_local (iter16 FULL).
LOCAL_DATA=$(scripts/lib/yaml_extract.py configs/pipeline.yaml data.local_data_dir)
MASTER_MANIFEST_NAME=$(scripts/lib/yaml_extract.py configs/pipeline.yaml data.master_manifest_name)
MASTER_MANIFEST="${LOCAL_DATA}/${MASTER_MANIFEST_NAME}"
[ -d "$LOCAL_DATA" ] || { echo "❌ FATAL: \$LOCAL_DATA=$LOCAL_DATA missing"; exit 3; }
[ -f "$MASTER_MANIFEST" ] || { echo "❌ FATAL: \$MASTER_MANIFEST=$MASTER_MANIFEST missing"; exit 3; }
echo "[M9] LOCAL_DATA=$LOCAL_DATA · MASTER_MANIFEST=$MASTER_MANIFEST"

# iter17 (2026-05-26): canonical factor dir from the SAME yaml key src/utils/data_paths.py
# reads (data.factor_subdir) — so the --factor-dir passed to m09c1 matches data_paths.
# factor_dir(local_data) and m09c1's consistency assert passes. Single source, no divergence.
FACTOR_SUBDIR=$(scripts/lib/yaml_extract.py configs/pipeline.yaml data.factor_subdir)
FACTOR_DIR_CANONICAL="${LOCAL_DATA}/${FACTOR_SUBDIR}"

# iter18 (2026-06-20) backbone-first tree (plan_output_restructure.md): encoders → <bb>_<size>/train/<arm>;
# eval-corpus labels → <bb>_<size>/eval/<corpus>/probe_{action,taxonomy}. BACKBONE is set HERE (same default
# as L192, idempotent) so the pre-train label bootstrap below can resolve these. TRAIN_CORPUS = the master
# manifest's corpus (config-derived; == the corpus run_eval scores on by default). All paths via output_paths.
BACKBONE="${BACKBONE:-$(scripts/lib/yaml_extract.py configs/pipeline.yaml default_backbone)}"
TRAIN_CORPUS="${MASTER_MANIFEST_NAME%.json}"
TRAIN_CORPUS="${TRAIN_CORPUS%_local}"   # iter19 2026-07-04: full_local.json → 'full' — align with output_paths.eval_corpora + ngpu_run._corpus_from_data_dir (strips '_local'). eval_10k.json / subset_10k.json unaffected (no '_local' suffix).
TRAIN_ROOT="$(python src/utils/output_paths.py train-dir "$mode_dir" "$BACKBONE")"
LABEL_ACTION_ROOT="$(python src/utils/output_paths.py eval-dir "$mode_dir" "$BACKBONE" "$TRAIN_CORPUS" probe_action)"
LABEL_TAX_ROOT="$(python src/utils/output_paths.py eval-dir "$mode_dir" "$BACKBONE" "$TRAIN_CORPUS" probe_taxonomy)"

# ── Probe Stage 1 (action_labels.json) — auto-bootstrap before split ─────
# iter14 recipe-v3 (2026-05-09): TECH-DEBT — this shell-level bootstrap is
# REDUNDANT with src/utils/probe_labels.ensure_probe_labels_for_mode(cfg=cfg),
# which m09a/m09c already call at startup (in-process, reads cfg, no shell
# orchestration). It's kept here ONLY because probe_train_subset.py at lines
# ~93-97 below runs BEFORE m09a/m09c and depends on ACTION_LABELS existing.
# Full refactor — option 🅱 in iter/iter14_surgery_on_pretrain/plan_no_discrepancy.md
# § "Phase E (NEW)" — moves probe_train_subset.py invocation into m09a/m09c
# (via in-process split_subset() calls) so this shell block can be deleted.
# Until then: this shell calls probe_labels-equivalent logic via the same
# CLI surface (subprocess to probe_action.py + eval_subset.py) for parity.
ACTION_LABELS="${LABEL_ACTION_ROOT}/action_labels.json"
if [ ! -f "$ACTION_LABELS" ]; then
    echo "  [run_probe_train] $ACTION_LABELS missing — auto-bootstrapping via m04e_action_labels.py (CPU, ~1 min)"
    MOTION_FEATURES_BOOTSTRAP="${LOCAL_DATA}/m04d_motion_features/motion_features.npy"
    if [ ! -f "$MOTION_FEATURES_BOOTSTRAP" ]; then
        echo "❌ FATAL: $MOTION_FEATURES_BOOTSTRAP not found — run m04d_motion_features.py first" >&2
        exit 3
    fi
    # iter16 M1 Option X (2026-05-21 PM): all 3 modes feed off the master
    # manifest. The Python helper subsample_manifest_for_mode — called from
    # probe_action.run_labels_stage — applies per-mode subsample (sorted[:N]
    # for SANITY, stratified_by_motion_class for POC, identity for FULL).
    # Shell stays thin (CLAUDE.md "no logic in shell"). The legacy mode-
    # specific subset selection + POC eval_subset.py call were retired in
    # this same pass; eval_10k_{sanity,poc}.json moved to legacy/ per M1.
    EVAL_SUBSET_BOOTSTRAP="$MASTER_MANIFEST"
    if [ "$MODE" = "SANITY" ]; then
        # SANITY: stratified_split floors (val=1/test=1/train=1) for tiny pool.
        MIN_CLIPS_BOOTSTRAP=3
        MIN_SPLIT_BOOTSTRAP=1
    else
        # POC + FULL: thresholds from pipeline.yaml (single source; calibrated to the
        # the probe split (probe_split[mode] ratio) — see probe_action_labels.min_clips_per_class comment).
        MIN_CLIPS_BOOTSTRAP=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "probe_action_labels.min_clips_per_class.${mode_dir}")
        MIN_SPLIT_BOOTSTRAP=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "probe_action_labels.min_per_split.${mode_dir}")
    fi
    python -u src/m04e_action_labels.py "${MODE_FLAG}" \
        --eval-subset "$EVAL_SUBSET_BOOTSTRAP" \
        --motion-features "$MOTION_FEATURES_BOOTSTRAP" \
        --min-clips-per-class "$MIN_CLIPS_BOOTSTRAP" \
        --min-per-split "$MIN_SPLIT_BOOTSTRAP" \
        --output-root "${LABEL_ACTION_ROOT}" \
        --cache-policy "${CACHE_POLICY_ALL:-1}" \
        --no-wandb \
        2>&1 | tee "logs/m04e_action_labels_${mode_dir}.log"
fi

# ── Pre-flight: bitsandbytes for SANITY 8-bit optim path ────────────────
if [ "$MODE" = "SANITY" ]; then
    if ! python -c "import bitsandbytes" 2>/dev/null; then
        echo "❌ FATAL: bitsandbytes not installed (required for SANITY 24 GB 8-bit AdamW)." >&2
        echo "  Run: pip install bitsandbytes" >&2
        exit 3
    fi
fi

# ── Generate train/val/test split JSONs from action_labels.json ──────────
# action_labels.json carries the stratified split at the probe_split[mode] ratio (configs/pipeline.yaml)
# — paper-final m06d trio uses TEST clips that m09a never sees during pretrain_encoder.
# iter13 Task #23 (2026-05-04): test split externalised here so eval stages
# downstream can reference ${LOCAL_DATA}/test_split.json directly.
# iter16 M9 (2026-05-21): paths derived from $LOCAL_DATA (yaml-keyed) AND
# filenames are corpus-agnostic ({train,val,test}_split.json — no "eval_10k_"
# prefix) so flipping LOCAL_DATA → data/full_local works without re-renaming.
TRAIN_SPLIT="${LOCAL_DATA}/train_split.json"
VAL_SPLIT="${LOCAL_DATA}/val_split.json"
TEST_SPLIT="${LOCAL_DATA}/test_split.json"
echo "═══ $(date '+%H:%M:%S') · Generating train/val/test split JSONs ═══"
python -u src/utils/probe_train_subset.py \
    --action-labels "$ACTION_LABELS" --split train --output "$TRAIN_SPLIT"
python -u src/utils/probe_train_subset.py \
    --action-labels "$ACTION_LABELS" --split val --output "$VAL_SPLIT"
python -u src/utils/probe_train_subset.py \
    --action-labels "$ACTION_LABELS" --split test --output "$TEST_SPLIT"

# ── iter19 (2026-07-05): re-partition val → STRATIFIED validation.max_val_clips (motion-class balanced)
#    + move the freed val clips into TEST. SINGLE SOURCE for every trainer's val_split.json (m09a1/c1/b
#    all read $VAL_SPLIT), replacing the old per-module sorted(val)[:N] slice that biased best-ckpt
#    selection. TRAIN-POOL-PRESERVING: val∪test is unchanged, so the clip_splits pool below is identical
#    (a running seed stays valid). Idempotent — a no-op when val ≤ target (SANITY/POC).
TARGET_VAL=$(scripts/lib/yaml_extract.py configs/train/base_optimization.yaml validation.max_val_clips)
python -u src/utils/val_repartition.py \
    --val-split "$VAL_SPLIT" --test-split "$TEST_SPLIT" \
    --motion-features "${LOCAL_DATA}/m04d_motion_features/motion_features.npy" \
    --target-val "$TARGET_VAL"

# ── iter17 (2026-05-26): leakage-safe TRAIN POOL — built ONCE, consumed by ALL ──
# Every trainer's --subset = this pool = universe − (val ∪ test). Fixes the iter15
# bugs where each trainer derived its own pool internally (m09c1 excluded val but
# NOT test → eval-test leaked into surgery; pretrain used the ~1k train_split while
# surgery used the ~9k broad manifest = 8× confound). universe from
# base_optimization.yaml training_pool.universe (single source). All logic in
# src/utils/clip_splits.py (CLAUDE.md "SHARED DERIVATION VIA CLI" — shell stays thin).
# G4 (2026-12-08): per-arm pool exclusion = a CONFIG key, passed to clip_splits.py by CLI (never re-derived in a
# trainer). The arm's train yaml (pipeline.yaml arm_train_configs, the map the dispatch below reads too) names one
# more clip set to drop in training_pool.exclude_split (base_optimization.yaml: none); the city held-out arms
# (*_cityout_encoder) drop every clip of the 5 held-out cities. A reduced pool gets its OWN file beside
# train_pool.json, so an ordinary arm running in parallel never reads it (and vice versa).
# The same exclusion also leaves the arm's VALIDATION set (best-checkpoint selection): clip_splits.py writes
# val_split minus the excluded clips to ARM_VAL_SPLIT. An ordinary arm passes --val-out none and keeps val_split.json.
ARM_TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "arm_train_configs.${SUBCMD}")
POOL_EXCLUDE=$(scripts/lib/yaml_extract.py "$ARM_TRAIN_CFG" training_pool.exclude_split)
if [ "$POOL_EXCLUDE" = "none" ]; then
    TRAIN_POOL="${LOCAL_DATA}/train_pool.json"
    ARM_VAL_SPLIT="$VAL_SPLIT"; VAL_OUT="none"
else
    [ -f "$POOL_EXCLUDE" ] || { echo "❌ FATAL: training_pool.exclude_split=$POOL_EXCLUDE (from $ARM_TRAIN_CFG) missing — build it with src/utils/city_heldout_split.py" >&2; exit 3; }
    TRAIN_POOL="${LOCAL_DATA}/train_pool_minus_$(basename "$POOL_EXCLUDE" .json).json"
    ARM_VAL_SPLIT="${LOCAL_DATA}/val_split_minus_$(basename "$POOL_EXCLUDE" .json).json"; VAL_OUT="$ARM_VAL_SPLIT"
fi
UNIVERSE=$(scripts/lib/yaml_extract.py configs/train/base_optimization.yaml training_pool.universe)
# iter17 (2026-05-26): scale the pool by clip_pool_ratio[mode] of the corpus — works on
# eval_10k_local (10k) AND full_local (115k). The per-mode fractions live ONLY in
# configs/pipeline.yaml clip_pool_ratio (single source; NOT hardcoded here) — we yaml_extract
# the mode's value. Replaces the fixed in-trainer sanity_train_clips cap (removed). Deterministic
# via data.seed so all 7 matrix cells draw the SAME ratio-scaled pool. mode_dir = sanity|poc|full.
POOL_RATIO=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "clip_pool_ratio.${mode_dir}")
POOL_SEED=$(scripts/lib/yaml_extract.py configs/train/base_optimization.yaml data.seed)
echo "═══ $(date '+%H:%M:%S') · Building leakage-safe train pool (universe=${UNIVERSE} · ratio=${POOL_RATIO} [${MODE}] · exclude=${POOL_EXCLUDE}) ═══"
python -u src/utils/clip_splits.py \
    --manifest "$MASTER_MANIFEST" \
    --train-split "$TRAIN_SPLIT" --val-split "$VAL_SPLIT" --test-split "$TEST_SPLIT" \
    --universe "$UNIVERSE" --pool-ratio "$POOL_RATIO" --seed "$POOL_SEED" \
    --exclude-split "$POOL_EXCLUDE" --val-out "$VAL_OUT" --out "$TRAIN_POOL"
# From here on VAL_SPLIT is THIS arm's validation set (every trainer's --val-subset / --probe-subset and the
# mask_shuffle derangement below read it); unchanged for every arm without a pool exclusion.
VAL_SPLIT="$ARM_VAL_SPLIT"
echo "  val (best-checkpoint selection): $VAL_SPLIT"

# (LOCAL_DATA defined earlier via M9 yaml_extract — no re-declaration needed)
# iter17: backbone selector. ViT-G keeps its canonical config (also the
# get_model_config(None) default); other backbones use configs/model/<backbone>.yaml.
# Per-backbone output namespace below: outputs/<mode>/<backbone>/<arm>/.
BACKBONE="${BACKBONE:-$(scripts/lib/yaml_extract.py configs/pipeline.yaml default_backbone)}"
# iter18 H7: backbone→model-yaml map lives in pipeline.yaml backbone_model_configs
# (was an inline case of literals); unregistered backbones derive the conventional path.
_MCFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "backbone_model_configs.${BACKBONE}" 2>/dev/null) || _MCFG=""
[ -n "$_MCFG" ] || _MCFG="configs/model/${BACKBONE}.yaml"
MODEL_CFG="${MODEL_CFG:-$_MCFG}"
[ -f "$MODEL_CFG" ] || { echo "FATAL: model config $MODEL_CFG missing for BACKBONE=$BACKBONE"; exit 3; }
# L6b (2026-12-27): the arm's train yaml names the model family it trains on (backbone_family; base_optimization.yaml:
# vjepa, the *_videomae_* arms: videomae_v2) and the model yaml declares its own (model.family). A mismatch stops here,
# before any data work: a V-JEPA arm never trains VideoMAE v2 weights under its name, nor the reverse.
ARM_FAMILY=$(scripts/lib/yaml_extract.py "$ARM_TRAIN_CFG" backbone_family)
MODEL_FAMILY=$(scripts/lib/yaml_extract.py "$MODEL_CFG" model.family)
if [ "$ARM_FAMILY" != "$MODEL_FAMILY" ]; then
    echo "❌ FATAL: ${SUBCMD} trains backbone_family=${ARM_FAMILY} (${ARM_TRAIN_CFG}) but BACKBONE=${BACKBONE} is model.family=${MODEL_FAMILY} (${MODEL_CFG})" >&2
    exit 3
fi
echo "  backbone: ${BACKBONE} (${MODEL_CFG}, family ${MODEL_FAMILY})"
P_M09="${CACHE_POLICY_ALL:-1}"

# iter17 (2026-05-26): surgery init source — LOCAL per-mode m09a pretrain_encoder
# output. SINGLE SOURCE: pretrain_namespace + ckpt_filename from pipeline.yaml drive
# BOTH the m09a write-dir (OUT_DIR below) AND this surgery read-path, so they can
# never drift (SHARED DERIVATION, src/CLAUDE.md). Removed the prior hf:// default:
# a remote base of unknown provenance was a paired-Δ confound — surgery must build
# on the exact LOCAL pretrain it is compared against, per run-mode.
#
# DEPENDENCY: pretrain_encoder MUST have run+succeeded for this mode first (it writes
# outputs/<mode>/<ns>/<ckpt>). If absent, m09c FATALs loud on the missing init ckpt.
#
# Why m09a_ckpt_best.pt NOT student_encoder.pt: m09c needs BOTH student weights
# (key="student") AND predictor weights (key="predictor"). student_encoder.pt has
# only the encoder (schema="student_state_dict"); m09a_ckpt_best.pt bundles student
# + predictor + teacher (schema="student") — single artifact covers full init.
#
# Override (advanced; m09c1 dispatcher still accepts local paths AND hf:// URIs):
#   SURGERY_INIT=outputs/poc/m09a_pretrain_encoder/m09a_ckpt_best.pt \
#     bash scripts/run_train.sh surgery_3stage_DI_encoder --POC
PRETRAIN_NS=$(scripts/lib/yaml_extract.py configs/pipeline.yaml surgery_init.pretrain_namespace)
PRETRAIN_CKPT=$(scripts/lib/yaml_extract.py configs/pipeline.yaml surgery_init.ckpt_filename)
# G4 (2026-12-08): an arm on a reduced pool starts from the plain continued pretraining trained on that SAME pool,
# else the excluded clips (the held-out cities) reach it through the starting checkpoint. The registry names that
# pretrain arm (optional init_arm); both train yamls must name the same exclusion, and an env SURGERY_INIT override
# must point inside the init arm's dir. Arms without init_arm keep the shared pretrain_namespace (unchanged).
INIT_ARM="$(python src/utils/arm_registry.py init-arm-for "$SUBCMD")"
if [ -n "$INIT_ARM" ]; then
    _INIT_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "arm_train_configs.${INIT_ARM}")
    _INIT_EXCLUDE=$(scripts/lib/yaml_extract.py "$_INIT_CFG" training_pool.exclude_split)
    if [ "$_INIT_EXCLUDE" != "$POOL_EXCLUDE" ]; then
        echo "❌ FATAL: ${SUBCMD} drops '${POOL_EXCLUDE}' but its init arm ${INIT_ARM} drops '${_INIT_EXCLUDE}'" >&2
        exit 3
    fi
    INIT_NS="$(python src/utils/arm_registry.py dir-for "$INIT_ARM")"
    SURGERY_INIT="${SURGERY_INIT:-${TRAIN_ROOT}/${INIT_NS}/${PRETRAIN_CKPT}}"
    case "$SURGERY_INIT" in
        */"${INIT_NS}"/*) ;;
        *) echo "❌ FATAL: ${SUBCMD} must start from ${INIT_ARM} (${INIT_NS}); SURGERY_INIT=${SURGERY_INIT}" >&2; exit 3 ;;
    esac
else
    if [ "$POOL_EXCLUDE" != "none" ]; then
        case "$(python src/utils/arm_registry.py kind-for "$SUBCMD")" in
            pretrain|pretrain_head) ;;   # m09a1/m09a2 start from the frozen V-JEPA checkpoint, never SURGERY_INIT
            *) echo "❌ FATAL: ${SUBCMD} drops '${POOL_EXCLUDE}' from its pool but has no init_arm in configs/arm_registry.yaml" >&2; exit 3 ;;
        esac
    fi
    SURGERY_INIT="${SURGERY_INIT:-${TRAIN_ROOT}/${PRETRAIN_NS}/${PRETRAIN_CKPT}}"
fi

# ── Multi-task probe-loss labels (iter13) ────────────────────────────────
# When base_optimization.yaml `multi_task_probe.enabled` is true for this
# mode, m09a/m09c add CrossEntropy/BCE losses on 16 taxonomy dims to JEPA L1
# — needs taxonomy_labels.json from probe_taxonomy --stage labels.
#
# Auto-generate if missing so the wrapper is self-sufficient (matches the
# pattern of probe-train-subset auto-gen above). probe_taxonomy --stage
# labels is CPU-only (~30 s on FULL); the inputs (eval_subset, tags.json,
# tag_taxonomy.json) are already on disk for any working repo. If sources
# are missing, we fall back to silent-disable + a fix-it hint.
TAXONOMY_LABELS="${LABEL_TAX_ROOT}/taxonomy_labels.json"
TAG_TAXONOMY=$(scripts/lib/yaml_extract.py configs/pipeline.yaml config_paths.tag_taxonomy)   # iter18 H7: yaml pointer
# iter16 M9 (2026-05-21): master manifest for all modes; M1 Option X
# subsamples in-process. No more per-mode pre-made JSONs.
EVAL_SUBSET_TX="$MASTER_MANIFEST"
TAGS_JSON_TX="${LOCAL_DATA}/tags.json"
TAXONOMY_ARGS=()
if [ ! -f "$TAXONOMY_LABELS" ]; then
    if [ -f "$TAG_TAXONOMY" ] && [ -f "$EVAL_SUBSET_TX" ] && [ -f "$TAGS_JSON_TX" ]; then
        echo "  [multi-task] $TAXONOMY_LABELS missing — auto-generating via m04f_taxonomy_labels.py"
        python -u src/m04f_taxonomy_labels.py "${MODE_FLAG}" \
            --eval-subset "$EVAL_SUBSET_TX" \
            --tags-json "$TAGS_JSON_TX" \
            --tag-taxonomy "$TAG_TAXONOMY" \
            --output-root "${LABEL_TAX_ROOT}" \
            --cache-policy "$P_M09" \
            --no-wandb \
            2>&1 | tee "logs/m04f_taxonomy_labels_${mode_dir}.log"
    else
        echo "  [multi-task] cannot auto-generate $TAXONOMY_LABELS — sources missing:"
        [ -f "$TAG_TAXONOMY" ]   || echo "      ✗ $TAG_TAXONOMY"
        [ -f "$EVAL_SUBSET_TX" ] || echo "      ✗ $EVAL_SUBSET_TX"
        [ -f "$TAGS_JSON_TX" ]   || echo "      ✗ $TAGS_JSON_TX"
        echo "    → multi_task_probe will auto-disable for this run"
    fi
fi
if [ -f "$TAXONOMY_LABELS" ]; then
    TAXONOMY_ARGS=(--taxonomy-labels-json "$TAXONOMY_LABELS")
    echo "  [multi-task] Using taxonomy labels: $TAXONOMY_LABELS"
fi

# ── Dispatch (iter18 2026-06-14: by KIND from configs/arm_registry.yaml, not a per-arm SUBCMD list) ──
_KIND="$(python src/utils/arm_registry.py kind-for "$SUBCMD")"
case "$_KIND" in
    pretrain)
        # iter13 v12+ (2026-05-06): renamed probe_pretrain → m09a_pretrain_encoder to
        # match the source module's name (CLAUDE.md "m*.py = each module is
        # independent"). Mirror rename in run_eval.sh + yaml output_dir.
        # iter14 (2026-05-08): pretrain_2X_encoder shares pretrain_encoder.yaml (no new
        # yamls) but writes to m09a_pretrain_2X_encoder/ + passes --max-epochs 10 for
        # FULL only (G1=🅰️ "5+5 vs 10").
        # iter15 (2026-05-17): extend 2X to POC mode so Δ3 (factor-patching causal,
        # surg vs compute-matched pretrain) is POC-testable. POC was previously dropped
        # by run_eval.sh preflight ("pretrain_2X_encoder ... not found"). Both POC + FULL
        # now compute 2X from yaml's max_epochs (single source of truth — no hardcoded
        # 4/10). SANITY left at single-epoch since it's a code-path validator.
        TRAIN_CFG="$ARM_TRAIN_CFG"   # 2026-12-08: arm_train_configs.<arm> (pretrain_2X_encoder maps to pretrain_encoder.yaml)
        if [ "$SUBCMD" = "pretrain_2X_encoder" ]; then
            OUT_DIR="${TRAIN_ROOT}/m09a_pretrain_2X_encoder"
            EPOCHS_OVERRIDE_FLAG=""
            if [ "$MODE" = "POC" ] || [ "$MODE" = "FULL" ]; then
                _BASE_EP=$(scripts/lib/yaml_extract.py "$TRAIN_CFG" "optimization.max_epochs.${mode_dir}")
                EPOCHS_OVERRIDE_FLAG="--max-epochs $((_BASE_EP * 2))"
            fi
        elif [ "$SUBCMD" = "pretrain_encoder" ]; then
            # iter17: single source with surgery read-path (pipeline.yaml surgery_init.pretrain_namespace)
            OUT_DIR="${TRAIN_ROOT}/${PRETRAIN_NS}"
            EPOCHS_OVERRIDE_FLAG=""
        else
            # 2026-12-08 G4: a pretrain variant on its own pool (pretrain_cityout_encoder) writes to its registry dir,
            # the same dir the init_arm read-path above resolves; never the shared pretrain_namespace.
            OUT_DIR="${TRAIN_ROOT}/$(python src/utils/arm_registry.py dir-for "$SUBCMD")"
            EPOCHS_OVERRIDE_FLAG=""
        fi
        # Read lambda_reg from YAML so it stays the single source of truth.
        # Passing it explicitly to m09a bypasses the legacy auto-ablation gate
        # (m09a1_pretrain_encoder.py:1187 enters EWC sweep when --lambda-reg is unset;
        # pretrain_encoder.yaml intentionally has ablation_lambdas=[] which would
        # then trip select_ablation_winner's non-empty assertion).
        LAMBDA_REG=$(scripts/lib/yaml_extract.py "$TRAIN_CFG" drift_control.lambda_reg)
        echo "═══ $(date '+%H:%M:%S') · m09a continual SSL ${SUBCMD} (${MODE}) ═══"
        echo "  config:    $TRAIN_CFG"
        echo "  subset:    $TRAIN_POOL  (leakage-safe: universe − val − test)"
        echo "  val:       $VAL_SPLIT"
        echo "  local:     $LOCAL_DATA"
        echo "  output:    $OUT_DIR"
        echo "  lambda:    $LAMBDA_REG (read from yaml; bypasses auto-ablation gate)"
        if [ -n "$EPOCHS_OVERRIDE_FLAG" ]; then
            echo "  epochs:    $EPOCHS_OVERRIDE_FLAG (iter14 arm C — overrides yaml's full=5)"
        fi
        mkdir -p "$OUT_DIR"
        python -u src/m09a1_pretrain_encoder.py "${MODE_FLAG}" \
            --model-config "$MODEL_CFG" \
            --train-config "$TRAIN_CFG" \
            --subset "$TRAIN_POOL" --local-data "$LOCAL_DATA" \
            --val-subset "$VAL_SPLIT" --val-local-data "$LOCAL_DATA" \
            --output-dir "$OUT_DIR" \
            --cache-policy "$P_M09" \
            --lambda-reg "$LAMBDA_REG" \
            $EPOCHS_OVERRIDE_FLAG \
            --probe-subset "$VAL_SPLIT" \
            --probe-local-data "$LOCAL_DATA" \
            --probe-tags "${LOCAL_DATA}/tags.json" \
            --probe-action-labels "${LABEL_ACTION_ROOT}/action_labels.json" \
            --motion-features-path "${LOCAL_DATA}/m04d_motion_features/motion_features.npy" \
            "${TAXONOMY_ARGS[@]}" \
            --no-wandb \
            2>&1 | tee "logs/m09a_${SUBCMD}_${mode_dir}.log"
        ;;
    surgery|baseline)
        # Map subcommand → yaml + variant tag (used in output dir + log name).
        # RUNNER + MODULE_PREFIX default to the surgery novelty; surgical_autorgn (iter18 B2 baseline)
        # overrides both → its OWN script m09e_autorgn_encoder.py, keeping the m09c1 novelty un-polluted.
        RUNNER="src/m09c1_surgery_encoder.py"; MODULE_PREFIX="m09c_surgery"
        case "$SUBCMD" in
            surgical_autorgn_encoder)
                # iter18 B2 baseline: Auto-RGN — OWN script (separated from the m09c1 surgery novelty).
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.surgical_autorgn_encoder)
                VARIANT_TAG="encoder"
                RUNNER="src/m09e_autorgn_encoder.py"; MODULE_PREFIX="m09e_autorgn"
                ;;
            full_ft_encoder)
                # iter18 B4(a) baseline: Full-FT (Full Fine-Tuning) — OWN script m09f (cp m09c1).
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.full_ft_encoder)
                VARIANT_TAG="encoder"
                RUNNER="src/m09f_naiveft_encoder.py"; MODULE_PREFIX="m09f_full_ft"
                ;;
            lpft_encoder)
                # iter18 B4(b) baseline: LP-FT (Linear-Probing then Fine-Tuning) — OWN script m09f (cp m09c1).
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.lpft_encoder)
                VARIANT_TAG="encoder"
                RUNNER="src/m09f_naiveft_encoder.py"; MODULE_PREFIX="m09f_lpft"
                ;;
            peft_lora_encoder)
                # iter18 B1 baseline: PEFT LoRA — OWN script m09b (cp m09c1 + HuggingFace peft).
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.peft_lora_encoder)
                VARIANT_TAG="encoder"
                RUNNER="src/m09b_peft_encoder.py"; MODULE_PREFIX="m09b_peft_lora"
                ;;
            peft_lora_seed2_encoder|peft_lora_seed3_encoder|peft_lora_cityout_encoder)
                # 2026-11-28 run-variance seeds of the LoRA rival: same runner as peft_lora_encoder; the arm
                # name gives each seed its own output dir (m09b_peft_lora_seedN_encoder), never seed 1's.
                # 2026-12-08 G4: the city held-out LoRA likewise -> m09b_peft_lora_cityout_encoder.
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "arm_train_configs.$SUBCMD")
                VARIANT_TAG="encoder"
                RUNNER="src/m09b_peft_encoder.py"; MODULE_PREFIX="m09b_${SUBCMD%_encoder}"
                ;;
            peft_lora_videomae_encoder|peft_lora_videomae_seed2_encoder|peft_lora_videomae_seed3_encoder)
                # 2026-12-27 L6b: LoRA on VideoMAE v2 ViT-g, seeds 1 to 3: the body of the LoRA seeds case above
                # (tests/test_l6b_videomae.py checks the two bodies are equal) -> m09b_peft_lora_videomae[_seedN]_encoder.
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "arm_train_configs.$SUBCMD")
                VARIANT_TAG="encoder"
                RUNNER="src/m09b_peft_encoder.py"; MODULE_PREFIX="m09b_${SUBCMD%_encoder}"
                ;;
            peft_dora_encoder)
                # iter18 B1 baseline: PEFT DoRA — OWN script m09b (cp m09c1 + HuggingFace peft).
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.peft_dora_encoder)
                VARIANT_TAG="encoder"
                RUNNER="src/m09b_peft_encoder.py"; MODULE_PREFIX="m09b_peft_dora"
                ;;
            cassle_encoder)
                # iter18 B3 baseline: CaSSLe distillation — OWN script m09d (cp m09c1 + utils.contssl).
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.cassle_encoder)
                VARIANT_TAG="encoder"
                RUNNER="src/m09d_contssl_encoder.py"; MODULE_PREFIX="m09d_cassle"
                ;;
            ewc_encoder)
                # iter18 B3 baseline: EWC Fisher anchor — OWN script m09d (cp m09c1 + utils.contssl).
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.ewc_encoder)
                VARIANT_TAG="encoder"
                RUNNER="src/m09d_contssl_encoder.py"; MODULE_PREFIX="m09d_ewc"
                ;;
            surgery_raw_dispersion_encoder|surgery_raw_dispersion_seed2_encoder|surgery_raw_dispersion_seed3_encoder)
                # 2026-12-08 G15: RAW plus the dispersion penalty — OWN script m09g (cp m09c1 + utils.dispersion_penalty);
                # each seed gets its own dir m09g_surgery_raw_dispersion[_seedN]_encoder.
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "arm_train_configs.$SUBCMD")
                VARIANT_TAG="encoder"
                RUNNER="src/m09g_dispersion_encoder.py"; MODULE_PREFIX="m09g_${SUBCMD%_encoder}"
                ;;
            surgery_raw_dispersion_videomae_encoder|surgery_raw_dispersion_videomae_seed2_encoder|surgery_raw_dispersion_videomae_seed3_encoder)
                # 2026-12-27 L6b: RAW plus the dispersion penalty on VideoMAE v2 ViT-g, seeds 1 to 3: the body of the G15
                # case above (tests/test_l6b_videomae.py checks the two bodies are equal); never a lambda-sweep run
                # (DISPERSION_SWEEP_LAMBDA is seed 1 of the V-JEPA arm only) -> m09g_surgery_raw_dispersion_videomae[_seedN]_encoder.
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "arm_train_configs.$SUBCMD")
                VARIANT_TAG="encoder"
                RUNNER="src/m09g_dispersion_encoder.py"; MODULE_PREFIX="m09g_${SUBCMD%_encoder}"
                ;;
            *)
                # iter18 (2026-06-14): m09c1 surgery FAMILY (kind=surgery: 3stage_DI*, noDI, raw + future
                # improvement arms). Default RUNNER/MODULE_PREFIX (set above); VARIANT_TAG derived from the
                # name (surgery_3stage_DI_encoder→3stage_DI_encoder · surgery_noDI_encoder→noDI_encoder ·
                # surgery_raw_encoder→raw_encoder). A new surgery arm needs NO case here — just the yaml entry.
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml "arm_train_configs.$SUBCMD")
                VARIANT_TAG="${SUBCMD#surgery_}"
                ;;
        esac
        # iter13 v12+ (2026-05-06): renamed probe_surgery_* → m09c_surgery_* to
        # match m09c1_surgery_encoder.py module name. Mirror in run_eval.sh.
        OUT_DIR="${TRAIN_ROOT}/${MODULE_PREFIX}_${VARIANT_TAG}"
        # 2026-12-08 G15: m09g takes --dispersion-lambda (required). A seed run passes the train yaml's
        # dispersion.lambda (null until the validation sweep picks it -> m09g FATALs). DISPERSION_SWEEP_LAMBDA=<lambda>
        # marks a lambda-sweep run of seed 1: that lambda, dispersion.sweep.max_epochs, and its own folder
        # <train root>/m09g_dispersion_sweep/lam_<lambda> (scored by src/utils/dispersion_sweep.py report).
        DISPERSION_ARGS=()
        if [ "$RUNNER" = "src/m09g_dispersion_encoder.py" ]; then
            if [ -n "${DISPERSION_SWEEP_LAMBDA:-}" ]; then
                [ "$SUBCMD" = "surgery_raw_dispersion_encoder" ] || { echo "❌ FATAL: DISPERSION_SWEEP_LAMBDA is for surgery_raw_dispersion_encoder (seed 1) only, got $SUBCMD" >&2; exit 2; }
                OUT_DIR="${TRAIN_ROOT}/m09g_dispersion_sweep/lam_${DISPERSION_SWEEP_LAMBDA}"
                DISPERSION_ARGS=(--dispersion-lambda "$DISPERSION_SWEEP_LAMBDA" \
                                 --max-epochs "$(scripts/lib/yaml_extract.py "$TRAIN_CFG" dispersion.sweep.max_epochs)")
            else
                DISPERSION_ARGS=(--dispersion-lambda "$(scripts/lib/yaml_extract.py "$TRAIN_CFG" dispersion.lambda)")
            fi
            echo "  [G15] dispersion: ${DISPERSION_ARGS[*]} → $OUT_DIR"
        fi
        # iter13 v12+ Task 3 (2026-05-06): m11 outputs co-located with input
        # under <--local-data>/m11_factor_datasets/. m11 derives this default
        # itself; this consumer just mirrors the same convention.
        FACTOR_DIR="$FACTOR_DIR_CANONICAL"   # iter17: yaml-derived (data.factor_subdir), single source
        VAL_TAGS="${LOCAL_DATA}/tags.json"
        # Surgery prereq: m10/m11 factor datasets (D_L/D_A/D_I) generated by run_factor_prep.sh.
        # noDI variant only needs D_L + D_A but the factor dir holds all three; same prereq.
        # iter19 2026-07-08: a FINALIZE-only resume (student_encoder.pt already exported ⇒ training complete;
        # the arm only re-writes its _best ckpt after a crash) runs ZERO training steps → never touches the
        # factor datasets, so skip the m11/tags prereq that a crash-recovery would otherwise trip on once the
        # factor dir was reclaimed post-upload. A fresh/mid train (no student_encoder.pt) still requires them.
        if [ -f "$OUT_DIR/student_encoder.pt" ]; then
            echo "  [finalize-resume] $OUT_DIR/student_encoder.pt present — skipping factor/tags prereq (no training steps)"
        elif [ ! -d "$FACTOR_DIR" ]; then
            echo "❌ FATAL: $FACTOR_DIR missing — run scripts/run_factor_prep.sh first" >&2
            exit 3
        elif [ ! -f "$VAL_TAGS" ]; then
            echo "❌ FATAL: $VAL_TAGS missing — surgery's mid-training probe requires VLM tags" >&2
            exit 3
        fi
        # iter17 (2026-05-26): the recipe knobs are now MANDATORY CLI args on m09c1
        # (required=True — no silent None→yaml fallback inside the trainer, the hidden-
        # default bug class). Resolve each from the train yaml (single source) with an
        # optional env-var override winning (ad-hoc manual ablation), then ALWAYS pass the
        # resolved value → active recipe is visible in the command + log. argparse
        # choices=[...] validates each value (single validation point). NOTE: the iter14
        # run_recipe_v3_sweep.sh drop-one orchestrator was retired to scripts/legacy/ on
        # 2026-05-26 (recipe settled; the --subset-mode legacy arm was removed).
        _y() { scripts/lib/yaml_extract.py "$TRAIN_CFG" "$1"; }
        _onoff() { case "$1" in True|true|1) echo on ;; *) echo off ;; esac; }
        TEACHER="${TEACHER_MODE_OVERRIDE:-$(_y surgery.teacher_mode)}"
        LPFT="${LP_FT_OVERRIDE:-$(_onoff "$(_y surgery.lp_ft_stage0.enabled)")}"
        WARMUP="${WARMUP_OVERRIDE:-$(_y surgery.warmup_mode)}"
        SALIENCY="${SALIENCY_OVERRIDE:-$(_onoff "$(_y optimization.loss.saliency_weighting)")}"
        SPD="${SPD_OVERRIDE:-$(_onoff "$(_y optimization.spd.enabled)")}"
        _RP="$(_y replay.raw_pretrain_pct)"
        case "$_RP" in 0|0.0|0.00|"") _REPLAY=off ;; *) _REPLAY=on ;; esac
        REPLAY="${REPLAY_OVERRIDE:-$_REPLAY}"
        # subset-mode: the legacy 12/24/24 arm was retired 2026-05-26 → recipe_v3 (4/8/8,
        # Lee ICLR'23, the yaml-declared unfreeze_below) is the only valid value. No env
        # override (SUBSET_OVERRIDE removed with the legacy arm); m09c1 argparse rejects
        # anything but recipe_v3.
        SUBSETM=recipe_v3
        RECIPE_V2_ARGS=(--teacher-mode "$TEACHER" --lp-ft-stage0 "$LPFT" --warmup-mode "$WARMUP" \
                        --subset-mode "$SUBSETM" --saliency "$SALIENCY" --spd "$SPD" --replay "$REPLAY")

        # 2026-11-28 random-view control: m09c1 takes --mask-remap (required). When the train yaml's
        # mask_shuffle.enabled is true, the donor-mask derangement is built ONCE here (shared derivation
        # via CLI, src/utils/mask_shuffle.py) from the same pool/val/masks m09c1 indexes; else 'off'.
        # The bespoke baseline runners (m09b/d/e/f) have no such flag, so nothing is added for them.
        MASK_REMAP_ARGS=()
        if [ "$RUNNER" = "src/m09c1_surgery_encoder.py" ]; then
            MASK_REMAP="off"
            case "$(_y mask_shuffle.enabled)" in
                True|true)
                    MASK_REMAP="${OUT_DIR}/mask_remap.json"
                    MASKS_DIR="${LOCAL_DATA}/$(scripts/lib/yaml_extract.py configs/pipeline.yaml data.masks_subdir)/$(scripts/lib/yaml_extract.py configs/pipeline.yaml data.masks_inner_dirname)"
                    mkdir -p "$OUT_DIR"
                    python -u src/utils/mask_shuffle.py \
                        --factor-manifest "${FACTOR_DIR}/$(scripts/lib/yaml_extract.py configs/pipeline.yaml data.factor_manifest_name)" \
                        --masks-dir "$MASKS_DIR" \
                        --subset "$TRAIN_POOL" --val-subset "$VAL_SPLIT" \
                        --seed "$(_y mask_shuffle.seed)" --out "$MASK_REMAP"
                    ;;
            esac
            MASK_REMAP_ARGS=(--mask-remap "$MASK_REMAP")
        fi

        echo "═══ $(date '+%H:%M:%S') · ${MODULE_PREFIX} train [variant=${VARIANT_TAG}] (${MODE}) ═══"
        echo "  config:    $TRAIN_CFG"
        echo "  subset:    $TRAIN_POOL  (leakage-safe: universe − val − test)"
        echo "  factor:    $FACTOR_DIR"
        echo "  output:    $OUT_DIR"
        echo "  init:      $SURGERY_INIT (iter15 — accepts hf:// URI or local path; the trainer dispatches by prefix)"
        echo "  recipe (MANDATORY, resolved from $TRAIN_CFG + optional env overrides): ${RECIPE_V2_ARGS[*]}"
        mkdir -p "$OUT_DIR"
        # iter14 (2026-05-08): --init-from-ckpt is REQUIRED in m09c (argparse
        # required=True). Always pass the HF URI — single source per CLAUDE.md
        # FAIL LOUD. m09c downloads via hf_hub_download (cached in HF_HOME after
        # first call; subsequent surgery runs hit cache instantly).
        python -u "$RUNNER" "${MODE_FLAG}" \
            --model-config "$MODEL_CFG" \
            --train-config "$TRAIN_CFG" \
            --subset "$TRAIN_POOL" --local-data "$LOCAL_DATA" \
            --factor-dir "$FACTOR_DIR" \
            --probe-subset "$VAL_SPLIT" \
            --probe-local-data "$LOCAL_DATA" \
            --probe-tags "$VAL_TAGS" \
            --output-dir "$OUT_DIR" \
            --cache-policy "$P_M09" \
            --init-from-ckpt "$SURGERY_INIT" \
            --probe-action-labels "${LABEL_ACTION_ROOT}/action_labels.json" \
            --motion-features-path "${LOCAL_DATA}/m04d_motion_features/motion_features.npy" \
            "${TAXONOMY_ARGS[@]}" \
            "${RECIPE_V2_ARGS[@]}" \
            "${MASK_REMAP_ARGS[@]}" \
            "${DISPERSION_ARGS[@]}" \
            --no-wandb \
            2>&1 | tee "logs/${MODULE_PREFIX}_${VARIANT_TAG}_${mode_dir}.log"
        ;;
    pretrain_head)
        # iter15 Phase 4 (2026-05-14): head-only m09a2. Frozen encoder + frozen
        # predictor; only the ~432K motion_aux head trains. 24 GB sufficient.
        OUT_DIR="${TRAIN_ROOT}/m09a_pretrain_head"
        TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.pretrain_head)
        echo "═══ $(date '+%H:%M:%S') · m09a2 HEAD-ONLY continual SSL (${MODE}) ═══"
        echo "  config:    $TRAIN_CFG"
        echo "  subset:    $TRAIN_POOL  (leakage-safe: universe − val − test)"
        echo "  val:       $VAL_SPLIT"
        echo "  local:     $LOCAL_DATA"
        echo "  output:    $OUT_DIR"
        echo "  contract:  all 48 ViT-G blocks + predictor FROZEN; trainable = motion_aux head"
        mkdir -p "$OUT_DIR"
        python -u src/m09a2_pretrain_head.py "${MODE_FLAG}" \
            --model-config "$MODEL_CFG" \
            --train-config "$TRAIN_CFG" \
            --subset "$TRAIN_POOL" --local-data "$LOCAL_DATA" \
            --val-subset "$VAL_SPLIT" --val-local-data "$LOCAL_DATA" \
            --output-dir "$OUT_DIR" \
            --cache-policy "$P_M09" \
            --probe-subset "$VAL_SPLIT" \
            --probe-local-data "$LOCAL_DATA" \
            --probe-tags "${LOCAL_DATA}/tags.json" \
            --probe-action-labels "${LABEL_ACTION_ROOT}/action_labels.json" \
            --motion-features-path "${LOCAL_DATA}/m04d_motion_features/motion_features.npy" \
            "${TAXONOMY_ARGS[@]}" \
            --no-wandb \
            2>&1 | tee "logs/m09a2_pretrain_head_${mode_dir}.log"
        ;;
    surgery_head)
        # iter15 Phase 4 (2026-05-14): head-only m09c2. Same freeze contract as
        # pretrain_head + StreamingFactorDataset for factor-aug clips. Single
        # head-only stage (no progressive unfreeze).
        case "$SUBCMD" in
            surgery_3stage_DI_head)
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.surgery_3stage_DI_head)
                VARIANT_TAG="3stage_DI_head"
                ;;
            surgery_noDI_head)
                TRAIN_CFG=$(scripts/lib/yaml_extract.py configs/pipeline.yaml arm_train_configs.surgery_noDI_head)
                VARIANT_TAG="noDI_head"
                ;;
        esac
        OUT_DIR="${TRAIN_ROOT}/m09c_surgery_${VARIANT_TAG}"
        FACTOR_DIR="$FACTOR_DIR_CANONICAL"   # iter17: yaml-derived (data.factor_subdir), single source
        VAL_TAGS="${LOCAL_DATA}/tags.json"
        if [ -f "$OUT_DIR/student_encoder.pt" ]; then   # iter19: finalize-only resume — no training, no factor prereq
            echo "  [finalize-resume] $OUT_DIR/student_encoder.pt present — skipping factor prereq (no training steps)"
        elif [ ! -d "$FACTOR_DIR" ]; then
            echo "❌ FATAL: $FACTOR_DIR missing — run scripts/run_factor_prep.sh first" >&2
            exit 3
        fi
        echo "═══ $(date '+%H:%M:%S') · m09c2 HEAD-ONLY surgery [variant=${VARIANT_TAG}] (${MODE}) ═══"
        echo "  config:    $TRAIN_CFG"
        echo "  subset:    $TRAIN_POOL  (leakage-safe: universe − val − test)"
        echo "  factor:    $FACTOR_DIR"
        echo "  output:    $OUT_DIR"
        echo "  init:      $SURGERY_INIT (iter15 — paired-Δ parity with m09c1; accepts hf:// or local path)"
        echo "  contract:  all 48 ViT-G blocks + predictor FROZEN; trainable = motion_aux head"
        mkdir -p "$OUT_DIR"
        # m09c2 derives factor_manifest from --local-data internally (see m09c2.py:284
        # `manifest_path = Path(local_data) / "m11_factor_datasets" / "factor_manifest.json"`).
        # Unlike m09c1 it doesn't accept --factor-dir CLI — StreamingFactorDataset-only path.
        python -u src/m09c2_surgery_head.py "${MODE_FLAG}" \
            --model-config "$MODEL_CFG" \
            --train-config "$TRAIN_CFG" \
            --subset "$TRAIN_POOL" --local-data "$LOCAL_DATA" \
            --val-subset "$VAL_SPLIT" --val-local-data "$LOCAL_DATA" \
            --output-dir "$OUT_DIR" \
            --cache-policy "$P_M09" \
            --init-from-ckpt "$SURGERY_INIT" \
            --probe-subset "$VAL_SPLIT" \
            --probe-local-data "$LOCAL_DATA" \
            --probe-tags "$VAL_TAGS" \
            --probe-action-labels "${LABEL_ACTION_ROOT}/action_labels.json" \
            --motion-features-path "${LOCAL_DATA}/m04d_motion_features/motion_features.npy" \
            "${TAXONOMY_ARGS[@]}" \
            --no-wandb \
            2>&1 | tee "logs/m09c2_surgery_${VARIANT_TAG}_${mode_dir}.log"
        ;;
esac

# ── Verify expected outputs ──────────────────────────────────────────────
echo ""
echo "═══ $(date '+%H:%M:%S') · DONE ═══"
echo "Expected outputs (consumed by scripts/run_eval.sh):"
if [ -f "${OUT_DIR}/student_encoder.pt" ]; then
    ls -lh "${OUT_DIR}/student_encoder.pt"
else
    echo "  ⚠️  ${OUT_DIR}/student_encoder.pt NOT produced (check logs/probe_${SUBCMD}_${mode_dir}.log)"
fi
# iter18 (2026-06-14): predictor-bearing ckpt name DERIVED from OUT_DIR (no per-arm list) — the m09a
# pretrain family writes m09a_ckpt_best.pt; every surgery/baseline (m09b/c/d/e/f) inherits m09c1's m09c_ prefix.
case "$OUT_DIR" in
    */m09a_*) FULL_CKPT="${OUT_DIR}/m09a_ckpt_best.pt" ;;
    *)        FULL_CKPT="${OUT_DIR}/m09c_ckpt_best.pt" ;;
esac
if [ -f "$FULL_CKPT" ]; then
    ls -lh "$FULL_CKPT"
    echo "  → Stage 8 future_mse will use this (carries 'predictor' key)."
else
    echo "  ⚠️  $FULL_CKPT NOT produced — Stage 8 future_mse will FATAL for ${SUBCMD}"
fi
