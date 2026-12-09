#!/bin/bash
# G16 forecasting head (overleaf/TODOs.md row G16, Tue Dec 8 2026): a small nonlinear head on cached first-half encoder
# features forecasts road-user occupancy 1 s and 2 s ahead (and over the second half) and road-user entry into the
# camera's path; heads train on the 10k training pool, are selected on its validation clips and are tested on the
# 1,702 unseen-video test clips against persistence and Table 14's grid-alone probe (src/m12i_forecast_head.py).
# Arms = the families of <head_cfg> (src/m12i_forecast_head.py arms). 10k data only (owner rule, Tue Dec 8 2026).
# Parts (each resumable: finished masks, features and heads are kept, --cache-policy 1):
#   FEATURES  GPU. 0. m10 road-user masks for every clip of the three splits that lacks one, in
#             <split local dir>/m10_sam_segment (train, val: <local_10k>; test: <local_test>), through the same
#             m10-todo -> parallel m10 workers -> merge step as scripts/road_user_forecast_eval.sh
#             (scripts/lib/m10_fill.sh; <m10_train_cfg>, each worker FJ_GPU_MEM_GB=<m10_cap_gb_per_shard>). A split
#             file clip with no video in its local dir is left out (the 703 eval_10k.json clips missing from the
#             9,297-clip download sit in train_pool.json). VLM tags for every split = the 10k folder's own tags file,
#             <local_10k>/<pipeline.yaml artifacts.tags> (it covers the 10k and the 1,702 test clips; never the 115k
#             data/full_local copy, owner rule). The test masks folder then goes to HF additively
#             (src/utils/hf_outputs.py upload-additive; HF_TOKEN in .env), so a later box downloads them with
#             hf_outputs.py download-data <local_test>. Give <local_test> relative to the repo root: it is the HF path.
#             1. three labels files (src/utils/road_user_forecast.py labels, CPU): train = <train_keys>,
#             val = <val_keys>, test = the test split of <test_action_labels>.
#             2. per arm: checkpoint lease (frozen: <frozen_ckpt> on disk), src/m12h_road_user_forecast.py
#             --stage features on train, val and test (first 8 of 16 frames, pooled cells, exactly as Table 14),
#             release. An arm whose three feature files exist is skipped without a lease.
#   HEADS     <device> (cuda or cpu). 3. per arm src/m12i_forecast_head.py train; 4. m12i summary (always rebuilt
#             from the per-arm outputs) -> <out_root>/summary.json
# Shared-box rule as scripts/road_user_forecast_eval.sh: every GPU process runs with FJ_GPU_MEM_GB=<gpu_cap_gb>.
# <mode> SANITY = smoke: step 0 masks only the config sanity.n_clips clips per split that labels --sanity reads
#        (m10-todo --sanity-labels), labels --sanity keeps sanity.n_clips masked clips per split; give it its own
#        <out_root> (kept features are not re-keyed) | POC = every clip of the three splits.
# USAGE (on the box, repo root, in tmux):
#   bash scripts/forecast_head_eval.sh <mode> <part> <gpu_cap_gb> <m10_cap_gb_per_shard> <device> <hf_repo> \
#       <hf_train_root> <lease_dir> <frozen_ckpt> <local_10k> <train_keys> <val_keys> <local_test> \
#       <test_action_labels> <out_root> <model_cfg> <forecast_cfg> <head_cfg> <m10_train_cfg> \
#       2>&1 | tee logs/forecast_head_eval_$(date +%Y%m%d_%H%M%S).log
set -o pipefail
if [ $# -ne 19 ]; then
    echo "FATAL: usage: $0 <mode> <part> <gpu_cap_gb> <m10_cap_gb_per_shard> <device> <hf_repo> <hf_train_root> <lease_dir> <frozen_ckpt> <local_10k> <train_keys> <val_keys> <local_test> <test_action_labels> <out_root> <model_cfg> <forecast_cfg> <head_cfg> <m10_train_cfg> (19 args; the VLM tags come from <local_10k>, no tags arg since Wed Dec 9 2026)"
    exit 2
fi
MODE=$1; PART=$2; CAP=$3; M10CAP=$4; DEV=$5; REPO=$6; TRAIN_ROOT=$7; LEASE=$8; FROZEN=$9; L10K=${10}
TRAIN_KEYS=${11}; VAL_KEYS=${12}; LTEST=${13}; TEST_AL=${14}; OUT=${15}; MCFG=${16}; FCFG=${17}; HCFG=${18}
TCFG=${19}
case "$MODE" in
    SANITY) SFLAG=(--sanity); M10FLAG=(--sanity-labels); MFLAG=--SANITY ;;
    POC)    SFLAG=();         M10FLAG=();                MFLAG=--POC ;;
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
    # shellcheck source=scripts/lib/m10_fill.sh
    source "$(dirname "$0")/lib/m10_fill.sh"
    TAGS_NAME="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml artifacts.tags)" || exit 2
    TAGS="$L10K/$TAGS_NAME"     # the 10k folder's VLM tags, for all three splits (m10 diagnostic only)
    for S in train val test; do
        split_src "$S"
        echo "== $(date '+%F %T') step 0: m10 masks for $S clips without one ($LOC/m10_sam_segment, tags $TAGS)"
        m10_fill_masks "forecast_head_${S}" "$FCFG" "$LOC" "$OUT/m10_todo_${S}_${TS}" "$M10CAP" "$TAGS" "$TCFG" \
            "$TS" "${SRC[@]}" "${M10FLAG[@]}"
        RC=$?
        [ $RC -eq 0 ] || exit $RC
    done
    # additive, no-delete; re-sent on every run so an upload that failed once is retried (unchanged files skip)
    python -u src/utils/hf_outputs.py upload-additive "$LTEST/m10_sam_segment" \
        2>&1 | tee "logs/forecast_head_upload_test_masks_${TS}.log" || exit 6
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
