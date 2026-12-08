#!/bin/bash
# Video held-out test (FactorJEPA workshop drafts, owner TODO, Fri Nov 27 2026): Future-frame L1 (m12d), Forward L1
# and Mask-ratio slope (m12e), Motion cosine (m12b) for saved 1B arms on a video-disjoint clip set
# (src/utils/video_heldout_split.py, cut by src/utils/hf_shard_subset.py, labels by m04e --probe-split test-all).
# Same per-script settings as scripts/run_eval.sh (--POC, 16 frames, motion_aux_head passed when present,
# probe.predictor_temporal.batch_size). Paired intervals are computed afterwards (src/utils/paired_ladder.py).
# Shared-box rules: each arm's checkpoints are leased from HF one at a time (src/utils/hf_ckpt_lease.py, deletes via
# guarded_delete), and every eval process runs with FJ_GPU_MEM_GB=<cap>, which the box venv's sitecustomize turns into
# torch.cuda.set_per_process_memory_fraction in the main process only.
# USAGE (on the box, in tmux):
#   bash scripts/heldout_video_eval.sh <gpu_cap_gb> <hf_repo> <hf_train_root> <local_data> <probe_root> <out_root> \
#       <lease_dir> <model_cfg> "<variant>|<hf_arm_dir>|<ckpt_best_name>[|<motion_ckpt_name>]" [...] \
#       2>&1 | tee logs/heldout_video_eval_$(date +%Y%m%d_%H%M%S).log
# <motion_ckpt_name> (optional, default student_encoder.pt) is the file Motion cosine (m12b) loads. Stage snapshots of
# one run share <hf_arm_dir>, so their spec must name the snapshot here too; without it every snapshot was scored
# with the run's final student_encoder.pt (eval_stages2, Dec 1 2026: Motion 0.0488 for all three snapshots).
# "<variant>||<local_ckpt_path>" (empty <hf_arm_dir>, same convention as scripts/road_user_forecast_eval.sh) scores a
# checkpoint already on disk, e.g. the frozen V-JEPA 2.1 1B "vjepa_2_1_vitg_frozen||checkpoints/vjepa2_1_vitg_384.pt"
# (Meta's file carries encoder + predictor): no HF lease, no release, no motion_aux head, and Motion cosine loads the
# same file unless <motion_ckpt_name> names another local path.
# Per-arm plan (N27, Dec 3 2026): env HELDOUT_EVAL_PLAN names a block of configs/pipeline.yaml
# probe.heldout_eval_plans (which m12e metrics run, whether Motion cosine runs); unset = "heldout", the original
# sequence (m12d, m12e causal + maskratio, m12b). The G6 pass sets HELDOUT_EVAL_PLAN=g6 (overleaf/runbook_gpu.md);
# heldout_video_parallel.sh passes the variable on to every arm.
set -o pipefail
if [ $# -lt 9 ]; then
    echo "FATAL: usage: $0 <gpu_cap_gb> <hf_repo> <hf_train_root> <local_data> <probe_root> <out_root> <lease_dir> <model_cfg> <arm spec>..."
    exit 2
fi
CAP=$1; REPO=$2; TRAIN_ROOT=$3; LOCAL=$4; PROBE=$5; OUT=$6; LEASE=$7; MCFG=$8; shift 8
PT_BATCH="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.predictor_temporal.batch_size)" || exit 2
PLAN="${HELDOUT_EVAL_PLAN:-heldout}"
PT_METRICS="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml "probe.heldout_eval_plans.${PLAN}.m12e_metrics")" || exit 2
MOTION_COS="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml "probe.heldout_eval_plans.${PLAN}.motion_cos")" || exit 2
case "$MOTION_COS" in
    True|False) ;;
    *) echo "FATAL: probe.heldout_eval_plans.${PLAN}.motion_cos must be true/false, got '$MOTION_COS'"; exit 2 ;;
esac
echo "  eval plan: $PLAN (m12e: $PT_METRICS; Motion cosine: $MOTION_COS)"
# Shared decoded-frame cache, same switch and keys as scripts/run_eval.sh: each clip is decoded once
# and every later stage and arm reads the cached frames (decode is deterministic, so outputs are
# unchanged). EVAL_FRAME_CACHE_DIR may be pre-set (e.g. a RAM disk when the box disk is tight).
FRAME_CACHE_ENABLED="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.enabled)" || exit 2
case "$FRAME_CACHE_ENABLED" in
    false|False|0|"")
        echo "  eval frame cache: disabled (probe.eval_frame_cache.enabled=$FRAME_CACHE_ENABLED)" ;;
    *)
        FRAME_CACHE_SUBDIR="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.subdir)" || exit 2
        export EVAL_FRAME_CACHE_DIR="${EVAL_FRAME_CACHE_DIR:-${LOCAL}/${FRAME_CACHE_SUBDIR}}"
        EVAL_FRAME_CACHE_MIN_FREE_GB="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.min_free_gb)" || exit 2
        EVAL_FRAME_CACHE_MAX_GB="$(python scripts/lib/yaml_extract.py configs/pipeline.yaml probe.eval_frame_cache.max_cache_gb)" || exit 2
        export EVAL_FRAME_CACHE_MIN_FREE_GB EVAL_FRAME_CACHE_MAX_GB
        mkdir -p "$EVAL_FRAME_CACHE_DIR"
        echo "  eval frame cache: $EVAL_FRAME_CACHE_DIR (max ${EVAL_FRAME_CACHE_MAX_GB} GB, LRU-evict)" ;;
esac
TS=$(date +%Y%m%d_%H%M%S)
mkdir -p logs "$OUT"
for SPEC in "$@"; do
    IFS='|' read -r V DIR CKPT MCKPT <<< "$SPEC"
    if [ -n "$DIR" ]; then
        MCKPT="${MCKPT:-student_encoder.pt}"
        echo "== $(date '+%F %T') arm $V ($DIR/$CKPT, motion: $MCKPT)"
        for F in "$CKPT" motion_aux_head.pt; do
            python -u src/utils/hf_ckpt_lease.py fetch --repo "$REPO" --path-in-repo "$TRAIN_ROOT/$DIR/$F" --dest-dir "$LEASE" || exit 3
        done
        BEST="$LEASE/$TRAIN_ROOT/$DIR/$CKPT"
        HEAD_ARGS=(--motion-aux-head "$LEASE/$TRAIN_ROOT/$DIR/motion_aux_head.pt")
    else
        MCKPT="${MCKPT:-$CKPT}"
        echo "== $(date '+%F %T') arm $V (local $CKPT, motion: $MCKPT, no motion_aux head)"
        for F in "$CKPT" "$MCKPT"; do
            [ -f "$F" ] || { echo "FATAL: local checkpoint $F not found for arm $V"; exit 3; }
        done
        BEST="$CKPT"
        HEAD_ARGS=()
    fi
    FJ_GPU_MEM_GB=$CAP python -u src/m12d_future_mse.py --POC --stage forward --variant "$V" --encoder-ckpt "$BEST" \
        --model-config "$MCFG" "${HEAD_ARGS[@]}" --action-probe-root "$PROBE" --local-data "$LOCAL" \
        --output-root "$OUT/probe_future_mse" --num-frames 16 --cache-policy 1 --no-wandb \
        2>&1 | tee "logs/heldout_m12d_${V}_${TS}.log" || exit 4
    for M in $PT_METRICS; do
        FJ_GPU_MEM_GB=$CAP python -u src/m12e_predictor_temporal.py --POC --stage forward --metric "$M" --variant "$V" \
            --encoder-ckpt "$BEST" --model-config "$MCFG" "${HEAD_ARGS[@]}" --action-probe-root "$PROBE" \
            --local-data "$LOCAL" --output-root "$OUT/predictor_temporal" --num-frames 16 --batch-size "$PT_BATCH" \
            --cache-policy 1 --no-wandb 2>&1 | tee "logs/heldout_m12e_${M}_${V}_${TS}.log" || exit 4
    done
    if [ -n "$DIR" ]; then
        python -u src/utils/hf_ckpt_lease.py release --dest-dir "$LEASE" --path-in-repo "$TRAIN_ROOT/$DIR/$CKPT" --cache-policy 2 || exit 5
    fi
    if [ "$MOTION_COS" = "False" ]; then
        echo "== $(date '+%F %T') arm $V done (plan $PLAN: no Motion cosine)"
        continue
    fi
    if [ -n "$DIR" ]; then
        python -u src/utils/hf_ckpt_lease.py fetch --repo "$REPO" --path-in-repo "$TRAIN_ROOT/$DIR/$MCKPT" --dest-dir "$LEASE" || exit 3
        MOTION_ENC="$LEASE/$TRAIN_ROOT/$DIR/$MCKPT"
    else
        MOTION_ENC="$MCKPT"
    fi
    FJ_GPU_MEM_GB=$CAP python -u src/m12b_motion_cos.py --POC --stage features --encoder "$V" \
        --encoder-ckpt "$MOTION_ENC" "${HEAD_ARGS[@]}" --action-probe-root "$PROBE" \
        --local-data "$LOCAL" --output-root "$OUT/probe_motion_cos" --num-frames 16 --no-share-features \
        --cache-policy 1 --no-wandb 2>&1 | tee "logs/heldout_m12b_features_${V}_${TS}.log" || exit 4
    python -u src/m12b_motion_cos.py --POC --stage cosine --encoder "$V" --action-probe-root "$PROBE" \
        --output-root "$OUT/probe_motion_cos" --cache-policy 1 --no-wandb \
        2>&1 | tee "logs/heldout_m12b_cosine_${V}_${TS}.log" || exit 4
    if [ -n "$DIR" ]; then
        python -u src/utils/hf_ckpt_lease.py release --dest-dir "$LEASE" --path-in-repo "$TRAIN_ROOT/$DIR/$MCKPT" --cache-policy 2 || exit 5
    fi
    echo "== $(date '+%F %T') arm $V done"
done
echo "== $(date '+%F %T') all arms done"
