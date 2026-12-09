#!/bin/bash
# G9 part 2 (overleaf/TODOs.md): leaderboard of existing frozen video encoders on the 1,702 unseen-video test clips.
# Thin runner over src/m12j_frozen_leaderboard.py; rows, ids and licences in configs/eval/frozen_leaderboard.yaml.
# Per row (the yaml's enabled rows, reference first, unless rows are named on the command line):
#   --stage features (GPU: test clips + the 10k probe train/val clips), --stage score (GPU attentive probe + CPU
#   ridge probes); then --stage leaderboard (CPU) over the same rows (enabled rows left out are listed under not_run).
#   Every stage resumes and keeps finished files.
# The reference row (vjepa_2_1_vitg_frozen, kind vjepa_native) gets <ref_ckpt> and must reproduce <parity_aggregate>
# (our existing m12h road-user results for it) at score time.
# Shared-box rules as scripts/heldout_video_eval.sh: every GPU process runs with FJ_GPU_MEM_GB=<gpu_cap_gb>; the
# decoded-frame cache is the same switch and dir (pipeline.yaml probe.eval_frame_cache, under <heldout_local>).
# USAGE (on the box, repo root, in tmux or the GPU queue; HF_TOKEN in the env for the gated DINOv3 row):
#   bash scripts/frozen_leaderboard_eval.sh <mode> <gpu_cap_gb> <config> <road_user_config> <labels> \
#       <heldout_action_labels> <train_action_labels> <heldout_local> <train_local> <ref_ckpt> <parity_aggregate> \
#       <out_root> [row ...] 2>&1 | tee logs/frozen_leaderboard_eval_$(date +%Y%m%d_%H%M%S).log
# <mode> SANITY | POC | FULL (POC and FULL differ only in the probe epochs of pipeline.yaml probe_head_train).
set -o pipefail
if [ $# -lt 12 ]; then
    echo "FATAL: usage: $0 <mode> <gpu_cap_gb> <config> <road_user_config> <labels> <heldout_action_labels> <train_action_labels> <heldout_local> <train_local> <ref_ckpt> <parity_aggregate> <out_root> [row ...]"
    exit 2
fi
MODE=$1; CAP=$2; CFG=$3; RCFG=$4; LABELS=$5; HELD=$6; TRAIN=$7; HLOCAL=$8; TLOCAL=$9; REFCKPT=${10}; PARITY=${11}
OUT=${12}
shift 12
case "$MODE" in
    SANITY|POC|FULL) ;;
    *) echo "FATAL: mode must be SANITY, POC or FULL, got $MODE"; exit 2 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ALL_ROWS=$(python -u src/utils/frozen_leaderboard.py enabled --config "$CFG") || exit 2
REF=$(echo "$ALL_ROWS" | head -n 1)
if [ $# -gt 0 ]; then ROWS=("$@"); else mapfile -t ROWS <<< "$ALL_ROWS"; fi
FRAME_CACHE_ENABLED="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.enabled)" || exit 2
case "$FRAME_CACHE_ENABLED" in
    false|False|0|"")
        echo "  eval frame cache: disabled (probe.eval_frame_cache.enabled=$FRAME_CACHE_ENABLED)" ;;
    *)
        FRAME_CACHE_SUBDIR="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.subdir)" || exit 2
        export EVAL_FRAME_CACHE_DIR="${EVAL_FRAME_CACHE_DIR:-${HLOCAL}/${FRAME_CACHE_SUBDIR}}"
        EVAL_FRAME_CACHE_MIN_FREE_GB="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.min_free_gb)" || exit 2
        EVAL_FRAME_CACHE_MAX_GB="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.max_cache_gb)" || exit 2
        export EVAL_FRAME_CACHE_MIN_FREE_GB EVAL_FRAME_CACHE_MAX_GB
        mkdir -p "$EVAL_FRAME_CACHE_DIR"
        echo "  eval frame cache: $EVAL_FRAME_CACHE_DIR (max ${EVAL_FRAME_CACHE_MAX_GB} GB, LRU-evict)" ;;
esac
TS=$(date +%Y%m%d_%H%M%S)
mkdir -p logs "$OUT"
COMMON=(--config "$CFG" --road-user-config "$RCFG" --labels "$LABELS" --output-root "$OUT" --cache-policy 1 --no-wandb)
PROBE_LABELS=(--heldout-action-labels "$HELD" --train-action-labels "$TRAIN")
echo "== $(date '+%F %T') rows: ${ROWS[*]} (reference $REF)"
for ROW in "${ROWS[@]}"; do
    REF_FEAT=(); REF_SCORE=()
    if [ "$ROW" = "$REF" ]; then
        [ -f "$REFCKPT" ] || { echo "FATAL: reference checkpoint $REFCKPT not found"; exit 3; }
        [ -f "$PARITY" ] || { echo "FATAL: existing road-user aggregate $PARITY not found"; exit 3; }
        REF_FEAT=(--encoder-ckpt "$REFCKPT"); REF_SCORE=(--parity-aggregate "$PARITY")
    fi
    echo "== $(date '+%F %T') row $ROW: features"
    FJ_GPU_MEM_GB=$CAP python -u src/m12j_frozen_leaderboard.py "--$MODE" --stage features --encoder "$ROW" \
        "${COMMON[@]}" "${PROBE_LABELS[@]}" --local-data "$HLOCAL" --train-local-data "$TLOCAL" --device cuda \
        "${REF_FEAT[@]}" 2>&1 | tee "logs/m12j_features_${ROW}_${TS}.log" || exit 4
    echo "== $(date '+%F %T') row $ROW: score"
    FJ_GPU_MEM_GB=$CAP python -u src/m12j_frozen_leaderboard.py "--$MODE" --stage score --encoder "$ROW" \
        "${COMMON[@]}" "${PROBE_LABELS[@]}" --device cuda "${REF_SCORE[@]}" \
        2>&1 | tee "logs/m12j_score_${ROW}_${TS}.log" || exit 4
done
echo "== $(date '+%F %T') leaderboard"
python -u src/m12j_frozen_leaderboard.py "--$MODE" --stage leaderboard "${COMMON[@]}" --rows "${ROWS[@]}" \
    2>&1 | tee "logs/m12j_leaderboard_${TS}.log" || exit 4
echo "== $(date '+%F %T') done: $OUT/leaderboard.json"
