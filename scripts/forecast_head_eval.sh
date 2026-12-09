#!/bin/bash
# G16 forecasting head (overleaf/TODOs.md row G16, Tue Dec 8 2026): a small nonlinear head on cached first-half encoder
# features forecasts road-user occupancy 1 s and 2 s ahead (and over the second half) and road-user entry into the
# camera's path; heads train on the 10k training pool, are selected on its validation clips and are tested on the
# 1,702 unseen-video test clips against persistence and Table 14's grid-alone probe (src/m12i_forecast_head.py).
# Arms = the families of <head_cfg> (src/m12i_forecast_head.py arms). 10k data only (owner rule, Tue Dec 8 2026).
# Parts (each resumable: finished features and heads are kept, --cache-policy 1):
#   FEATURES  GPU. 1. three labels files (src/utils/road_user_forecast.py labels, CPU): train = <train_keys>,
#             val = <val_keys> (masks <local_10k>/m10_sam_segment/masks), test = the test split of
#             <test_action_labels> (masks <local_test>/m10_sam_segment/masks). A clip without a mask stops the run
#             before any GPU work; make the missing masks with road_user_forecast.py m10-todo (same clip set) and
#             src/m10_sam_segment.py, as scripts/road_user_forecast_eval.sh step 1 does.
#             2. per arm: checkpoint lease (frozen: <frozen_ckpt> on disk), src/m12h_road_user_forecast.py
#             --stage features on train, val and test (first 8 of 16 frames, pooled cells, exactly as Table 14),
#             release. An arm whose three feature files exist is skipped without a lease.
#   HEADS     <device> (cuda or cpu). 3. per arm src/m12i_forecast_head.py train; 4. m12i summary (always rebuilt
#             from the per-arm outputs) -> <out_root>/summary.json
# Shared-box rule as scripts/road_user_forecast_eval.sh: every GPU process runs with FJ_GPU_MEM_GB=<gpu_cap_gb>.
# <mode> SANITY = smoke (labels --sanity: config sanity.n_clips masked clips per split; give it its own <out_root>,
#        kept features are not re-keyed) | POC = every clip of the three splits.
# USAGE (on the box, repo root, in tmux):
#   bash scripts/forecast_head_eval.sh <mode> <part> <gpu_cap_gb> <device> <hf_repo> <hf_train_root> <lease_dir> \
#       <frozen_ckpt> <local_10k> <train_keys> <val_keys> <local_test> <test_action_labels> <out_root> \
#       <model_cfg> <forecast_cfg> <head_cfg> 2>&1 | tee logs/forecast_head_eval_$(date +%Y%m%d_%H%M%S).log
set -o pipefail
if [ $# -ne 17 ]; then
    echo "FATAL: usage: $0 <mode> <part> <gpu_cap_gb> <device> <hf_repo> <hf_train_root> <lease_dir> <frozen_ckpt> <local_10k> <train_keys> <val_keys> <local_test> <test_action_labels> <out_root> <model_cfg> <forecast_cfg> <head_cfg>"
    exit 2
fi
MODE=$1; PART=$2; CAP=$3; DEV=$4; REPO=$5; TRAIN_ROOT=$6; LEASE=$7; FROZEN=$8; L10K=$9; TRAIN_KEYS=${10}
VAL_KEYS=${11}; LTEST=${12}; TEST_AL=${13}; OUT=${14}; MCFG=${15}; FCFG=${16}; HCFG=${17}
case "$MODE" in
    SANITY) SFLAG=(--sanity); MFLAG=--SANITY ;;
    POC)    SFLAG=();         MFLAG=--POC ;;
    *)      echo "FATAL: mode must be SANITY or POC, got $MODE"; exit 2 ;;
esac
case "$PART" in
    FEATURES|HEADS) ;;
    *) echo "FATAL: part must be FEATURES or HEADS, got $PART"; exit 2 ;;
esac
case "$DEV" in
    cuda|cpu) ;;
    *) echo "FATAL: device must be cuda or cpu, got $DEV"; exit 2 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TS=$(date +%Y%m%d_%H%M%S)
mkdir -p logs "$OUT"
SPECS_TXT="$(python -u src/m12i_forecast_head.py arms --config "$HCFG")" || exit 2
mapfile -t SPECS <<< "$SPECS_TXT"
for SPEC in "${SPECS[@]}"; do
    case "$SPEC" in
        *"|"*) ;;
        *) echo "FATAL: unexpected line '$SPEC' from m12i_forecast_head.py arms"; exit 2 ;;
    esac
done
CKPT="$(python scripts/lib/yaml_extract.py "$HCFG" ckpt_name)" || exit 2
echo "== $(date '+%F %T') G16 $MODE $PART: ${#SPECS[@]} arms from $HCFG, out $OUT"

split_src() {   # $1 = split -> SRC (labels clip-set args) and LOC (its local data dir)
    case "$1" in
        train) SRC=(--clip-keys "$TRAIN_KEYS"); LOC="$L10K" ;;
        val)   SRC=(--clip-keys "$VAL_KEYS");   LOC="$L10K" ;;
        test)  SRC=(--action-labels "$TEST_AL"); LOC="$LTEST" ;;
    esac
}

if [ "$PART" = "FEATURES" ]; then
    # Shared decoded-frame cache, same switch and keys as scripts/heldout_video_eval.sh: each clip is decoded once and
    # every later arm reads the cached frames (decode is deterministic, so features are unchanged). Clip keys are
    # unique across the two corpora, so one cache dir serves both. EVAL_FRAME_CACHE_DIR may be pre-set.
    FRAME_CACHE_ENABLED="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.enabled)" || exit 2
    case "$FRAME_CACHE_ENABLED" in
        false|False|0|"")
            echo "  eval frame cache: disabled (probe.eval_frame_cache.enabled=$FRAME_CACHE_ENABLED)" ;;
        *)
            FRAME_CACHE_SUBDIR="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.subdir)" || exit 2
            export EVAL_FRAME_CACHE_DIR="${EVAL_FRAME_CACHE_DIR:-${L10K}/${FRAME_CACHE_SUBDIR}}"
            EVAL_FRAME_CACHE_MIN_FREE_GB="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.min_free_gb)" || exit 2
            EVAL_FRAME_CACHE_MAX_GB="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.max_cache_gb)" || exit 2
            export EVAL_FRAME_CACHE_MIN_FREE_GB EVAL_FRAME_CACHE_MAX_GB
            mkdir -p "$EVAL_FRAME_CACHE_DIR"
            echo "  eval frame cache: $EVAL_FRAME_CACHE_DIR (max ${EVAL_FRAME_CACHE_MAX_GB} GB, LRU-evict)" ;;
    esac
    echo "== $(date '+%F %T') step 1: labels (train, val, test)"
    for S in train val test; do
        split_src "$S"
        python -u src/utils/road_user_forecast.py labels --config "$FCFG" --model-config "$MCFG" "${SRC[@]}" \
            --masks-dir "$LOC/m10_sam_segment/masks" --local-data "$LOC" --out "$OUT/labels_${S}.npz" "${SFLAG[@]}" \
            2>&1 | tee "logs/forecast_head_labels_${S}_${TS}.log" || exit 4
    done
    for SPEC in "${SPECS[@]}"; do
        IFS='|' read -r V DIR <<< "$SPEC"
        if [ -f "$OUT/features_train/$V/features.npy" ] && [ -f "$OUT/features_val/$V/features.npy" ] \
            && [ -f "$OUT/features_test/$V/features.npy" ]; then
            echo "== $(date '+%F %T') arm $V: features of all three splits kept"
            continue
        fi
        if [ -n "$DIR" ]; then
            echo "== $(date '+%F %T') step 2: arm $V ($DIR/$CKPT, leased)"
            python -u src/utils/hf_ckpt_lease.py fetch --repo "$REPO" --path-in-repo "$TRAIN_ROOT/$DIR/$CKPT" --dest-dir "$LEASE" || exit 3
            ENC="$LEASE/$TRAIN_ROOT/$DIR/$CKPT"
        else
            echo "== $(date '+%F %T') step 2: arm $V ($FROZEN, local)"
            [ -f "$FROZEN" ] || { echo "FATAL: local checkpoint $FROZEN not found for arm $V"; exit 3; }
            ENC="$FROZEN"
        fi
        for S in train val test; do
            split_src "$S"
            FJ_GPU_MEM_GB=$CAP python -u src/m12h_road_user_forecast.py "$MFLAG" --stage features --variant "$V" \
                --encoder-ckpt "$ENC" --config "$FCFG" --labels "$OUT/labels_${S}.npz" --local-data "$LOC" \
                --output-root "$OUT/features_${S}" --cache-policy 1 --no-wandb \
                2>&1 | tee "logs/forecast_head_features_${S}_${V}_${TS}.log" || exit 4
        done
        if [ -n "$DIR" ]; then
            python -u src/utils/hf_ckpt_lease.py release --dest-dir "$LEASE" --path-in-repo "$TRAIN_ROOT/$DIR/$CKPT" --cache-policy 2 || exit 5
        fi
        echo "== $(date '+%F %T') arm $V features done"
    done
    echo "== $(date '+%F %T') FEATURES done"
    exit 0
fi

LABELS=(--labels-train "$OUT/labels_train.npz" --labels-val "$OUT/labels_val.npz" --labels-test "$OUT/labels_test.npz")
for SPEC in "${SPECS[@]}"; do
    IFS='|' read -r V DIR <<< "$SPEC"
    echo "== $(date '+%F %T') step 3: heads of $V on $DEV"
    FJ_GPU_MEM_GB=$CAP python -u src/m12i_forecast_head.py train "$MFLAG" --variant "$V" --device "$DEV" --config "$HCFG" \
        --forecast-config "$FCFG" "${LABELS[@]}" --features-train "$OUT/features_train" \
        --features-val "$OUT/features_val" --features-test "$OUT/features_test" --output-root "$OUT/heads" \
        --cache-policy 1 --no-wandb 2>&1 | tee "logs/forecast_head_train_${V}_${TS}.log" || exit 4
done
echo "== $(date '+%F %T') step 4: summary"
FJ_GPU_MEM_GB=$CAP python -u src/m12i_forecast_head.py summary "$MFLAG" --device "$DEV" --config "$HCFG" \
    --forecast-config "$FCFG" "${LABELS[@]}" --heads-root "$OUT/heads" --out "$OUT/summary.json" --cache-policy 2 \
    2>&1 | tee "logs/forecast_head_summary_${TS}.log" || exit 4
echo "== $(date '+%F %T') HEADS done: $OUT/summary.json"
