#!/bin/bash
# Road-user forecasting probe (Human-Centric AgMS draft, judge item "Road-user forecasting probe", Mon Nov 30 2026):
# from the first half of each video-disjoint test clip, frozen embeddings predict the second-half road-user occupancy
# grid and whether a road user enters the camera's path within 1 s and 2 s (configs/eval/road_user_forecast.yaml).
# Steps, each resumable:
#   1. road-user masks: m10 (Grounding DINO + SAM 3, same settings as the background swap test) on the test clips
#      still without a mask, in parallel shards, merged into <local_data>/m10_sam_segment (src/utils/m10_merge.py)
#   2. one shared labels file: targets + video-grouped folds (src/utils/road_user_forecast.py labels)
#   3. per arm: checkpoint (leased from HF, or a local file), src/m12h_road_user_forecast.py --stage features (GPU),
#      release, --stage probe (CPU)
#   4. summary: per-arm means and intervals, every arm against the FIRST arm spec
# Shared-box rules as scripts/heldout_video_eval.sh: every GPU process runs with FJ_GPU_MEM_GB=<cap>.
# Arm spec: "<variant>|<hf_arm_dir>|<ckpt_name>" leases <hf_train_root>/<hf_arm_dir>/<ckpt_name> from <hf_repo>;
#           "<variant>||<local_ckpt_path>" (empty dir) uses a checkpoint already on disk (the frozen V-JEPA 2.1).
# <mode> SANITY = smoke (labels --sanity: config sanity.n_clips masked clips; m10 on sanity.n_m10_clips clips);
#        POC    = every test clip of <probe_root>/action_labels.json;
#        MASKS  = step 1 only for every test clip (the m10 prerequisite as its own job; no arm specs).
# USAGE (on the box, in tmux or the GPU queue):
#   bash scripts/road_user_forecast_eval.sh <mode> <gpu_cap_gb> <m10_cap_gb_per_shard> <hf_repo> <hf_train_root> \
#       <local_data> <probe_root> <out_root> <lease_dir> <model_cfg> <train_cfg> <forecast_cfg> <hf_tags_path> \
#       "<variant>|<hf_arm_dir>|<ckpt_name>" [...] 2>&1 | tee logs/road_user_forecast_eval_$(date +%Y%m%d_%H%M%S).log
set -o pipefail
NEED=14
if [ "$1" = "MASKS" ]; then NEED=13; fi
if [ $# -lt $NEED ]; then
    echo "FATAL: usage: $0 <mode> <gpu_cap_gb> <m10_cap_gb_per_shard> <hf_repo> <hf_train_root> <local_data> <probe_root> <out_root> <lease_dir> <model_cfg> <train_cfg> <forecast_cfg> <hf_tags_path> <arm spec>..."
    exit 2
fi
MODE=$1; CAP=$2; M10CAP=$3; REPO=$4; TRAIN_ROOT=$5; LOCAL=$6; PROBE=$7; OUT=$8; LEASE=$9; MCFG=${10}; TCFG=${11}
FCFG=${12}; TAGS=${13}
shift 13
case "$MODE" in
    SANITY)    SFLAG=(--sanity); MFLAG=--SANITY ;;
    POC|MASKS) SFLAG=();         MFLAG=--POC ;;
    *)         echo "FATAL: mode must be SANITY, POC or MASKS, got $MODE"; exit 2 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TS=$(date +%Y%m%d_%H%M%S)
SEG="$LOCAL/m10_sam_segment"
mkdir -p logs "$OUT"
echo "== $(date '+%F %T') step 1: road-user masks ($SEG) for test clips without one, parallel m10 shards"
TODO="$OUT/m10_todo_${TS}"
python -u src/utils/road_user_forecast.py m10-todo --config "$FCFG" --action-labels "$PROBE/action_labels.json" \
    --masks-dir "$SEG/masks" --todo-dir "$TODO" "${SFLAG[@]}" || exit 4
shopt -s nullglob
SHARDS=("$TODO"/forecast_w*.json)
if [ ${#SHARDS[@]} -gt 0 ]; then
    python -u src/utils/hf_ckpt_lease.py fetch --repo "$REPO" --path-in-repo "$TAGS" --dest-dir "$LEASE" || exit 3
    PIDS=(); WDIRS=()
    for S in "${SHARDS[@]}"; do
        W=$(basename "$S" .json); WD="${SEG}_${W}_${TS}"; WDIRS+=("$WD")
        FJ_GPU_MEM_GB=$M10CAP python -u src/m10_sam_segment.py --FULL --train-config "$TCFG" --local-data "$LOCAL" \
            --subset "$S" --output-dir "$WD" --tags-json "$LEASE/$TAGS" --cache-policy 1 --no-wandb \
            > "logs/road_user_forecast_m10_${W}_${TS}.log" 2>&1 &
        PIDS+=($!)
    done
    FAIL=0
    for P in "${PIDS[@]}"; do wait "$P" || FAIL=1; done
    python -u src/utils/m10_merge.py --canonical-dir "$SEG" --worker-dirs "${WDIRS[@]}" || exit 4
    if [ $FAIL -ne 0 ]; then echo "FATAL: an m10 shard failed (logs/road_user_forecast_m10_*_${TS}.log); re-run resumes"; exit 4; fi
else
    echo "  every test clip already has a mask in $SEG/masks"
fi
if [ "$MODE" = "MASKS" ]; then echo "== $(date '+%F %T') masks done (MASKS mode stops here)"; exit 0; fi
echo "== $(date '+%F %T') step 2: labels (targets + video-grouped folds)"
python -u src/utils/road_user_forecast.py labels --config "$FCFG" --model-config "$MCFG" \
    --action-labels "$PROBE/action_labels.json" --masks-dir "$SEG/masks" --local-data "$LOCAL" \
    --out "$OUT/labels.npz" "${SFLAG[@]}" 2>&1 | tee "logs/road_user_forecast_labels_${TS}.log" || exit 4
ARMS=()
for SPEC in "$@"; do
    IFS='|' read -r V DIR CKPT <<< "$SPEC"
    ARMS+=("$V")
    if [ -n "$DIR" ]; then
        echo "== $(date '+%F %T') step 3: arm $V ($DIR/$CKPT, leased)"
        python -u src/utils/hf_ckpt_lease.py fetch --repo "$REPO" --path-in-repo "$TRAIN_ROOT/$DIR/$CKPT" --dest-dir "$LEASE" || exit 3
        ENC="$LEASE/$TRAIN_ROOT/$DIR/$CKPT"
    else
        echo "== $(date '+%F %T') step 3: arm $V ($CKPT, local)"
        ENC="$CKPT"
    fi
    FJ_GPU_MEM_GB=$CAP python -u src/m12h_road_user_forecast.py "$MFLAG" --stage features --variant "$V" \
        --encoder-ckpt "$ENC" --config "$FCFG" --labels "$OUT/labels.npz" --local-data "$LOCAL" --output-root "$OUT" \
        --cache-policy 1 --no-wandb 2>&1 | tee "logs/road_user_forecast_features_${V}_${TS}.log" || exit 4
    if [ -n "$DIR" ]; then
        python -u src/utils/hf_ckpt_lease.py release --dest-dir "$LEASE" --path-in-repo "$TRAIN_ROOT/$DIR/$CKPT" --cache-policy 2 || exit 5
    fi
    python -u src/m12h_road_user_forecast.py "$MFLAG" --stage probe --variant "$V" --config "$FCFG" \
        --labels "$OUT/labels.npz" --output-root "$OUT" --cache-policy 1 --no-wandb \
        2>&1 | tee "logs/road_user_forecast_probe_${V}_${TS}.log" || exit 4
    echo "== $(date '+%F %T') arm $V done"
done
BETWEEN=()
for V in "${ARMS[@]:1}"; do BETWEEN+=("${ARMS[0]}:$V"); done
echo "== $(date '+%F %T') step 4: summary"
python -u src/utils/road_user_forecast.py summary --config "$FCFG" --labels "$OUT/labels.npz" --root "$OUT" --arms "${ARMS[@]}" \
    --pairs-of-arms "${BETWEEN[@]}" --out "$OUT/summary.json" 2>&1 | tee "logs/road_user_forecast_summary_${TS}.log" || exit 4
echo "== $(date '+%F %T') all arms done"
