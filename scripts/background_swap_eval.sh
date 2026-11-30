#!/bin/bash
# Background swap test (Continual Causality draft, judge item C2, Sun Nov 29 2026): Future-frame L1 on held-out clip A
# and on A's road users pasted over another clip's background, per saved 1B arm (design:
# overleaf/v4_AAAI_workshop/swap_test_design.md). Steps, each resumable:
#   1. road-user masks: a video-stratified subset of the held-out clips (src/utils/background_swap.py subset), m10
#      (Grounding DINO + SAM 3) on the clips still without a mask in n_shards parallel workers, merged into
#      <local_data>/m10_sam_segment (src/utils/m10_merge.py); full_local VLM tags (concept-recall only) leased from HF
#   2. one shared pairs file (src/utils/background_swap.py pairs) + an original-vs-swapped frame grid
#   3. per arm: lease <ckpt_best> from HF, src/m12g_background_swap.py, release
#   4. summary: per-arm change with clip BCa and video-clustered intervals, every arm against the FIRST arm spec
# Shared-box rules as scripts/heldout_video_eval.sh: every GPU process runs with FJ_GPU_MEM_GB=<cap>.
# USAGE (on the box, in tmux or the GPU queue):
#   bash scripts/background_swap_eval.sh <gpu_cap_gb> <m10_cap_gb_per_shard> <hf_repo> <hf_train_root> <local_data> <probe_root> <out_root> \
#       <lease_dir> <model_cfg> <train_cfg> <swap_cfg> <hf_tags_path> "<variant>|<hf_arm_dir>|<ckpt_best_name>" [...] \
#       2>&1 | tee logs/background_swap_eval_$(date +%Y%m%d_%H%M%S).log
set -o pipefail
if [ $# -lt 13 ]; then
    echo "FATAL: usage: $0 <gpu_cap_gb> <m10_cap_gb_per_shard> <hf_repo> <hf_train_root> <local_data> <probe_root> <out_root> <lease_dir> <model_cfg> <train_cfg> <swap_cfg> <hf_tags_path> <arm spec>..."
    exit 2
fi
CAP=$1; M10CAP=$2; REPO=$3; TRAIN_ROOT=$4; LOCAL=$5; PROBE=$6; OUT=$7; LEASE=$8; MCFG=$9; TCFG=${10}; SCFG=${11}; TAGS=${12}
shift 12
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TS=$(date +%Y%m%d_%H%M%S)
SEG="$LOCAL/m10_sam_segment"
mkdir -p logs "$OUT"
echo "== $(date '+%F %T') step 1: road-user masks ($SEG), video-stratified subset, parallel m10 shards"
TODO="$OUT/m10_todo_${TS}"
python -u src/utils/background_swap.py subset --config "$SCFG" --action-labels "$PROBE/action_labels.json" \
    --out-dir "$OUT" --masks-dir "$SEG/masks" --todo-dir "$TODO" || exit 4
shopt -s nullglob
SHARDS=("$TODO"/subset_w*.json)
if [ ${#SHARDS[@]} -gt 0 ]; then
    python -u src/utils/hf_ckpt_lease.py fetch --repo "$REPO" --path-in-repo "$TAGS" --dest-dir "$LEASE" || exit 3
    PIDS=(); WDIRS=()
    for S in "${SHARDS[@]}"; do
        W=$(basename "$S" .json); WD="${SEG}_${W}_${TS}"; WDIRS+=("$WD")
        FJ_GPU_MEM_GB=$M10CAP python -u src/m10_sam_segment.py --FULL --train-config "$TCFG" --local-data "$LOCAL" \
            --subset "$S" --output-dir "$WD" --tags-json "$LEASE/$TAGS" --cache-policy 1 --no-wandb \
            > "logs/background_swap_m10_${W}_${TS}.log" 2>&1 &
        PIDS+=($!)
    done
    FAIL=0
    for P in "${PIDS[@]}"; do wait "$P" || FAIL=1; done
    python -u src/utils/m10_merge.py --canonical-dir "$SEG" --worker-dirs "${WDIRS[@]}" || exit 4
    if [ $FAIL -ne 0 ]; then echo "FATAL: an m10 shard failed (logs/background_swap_m10_*_${TS}.log); re-run resumes"; exit 4; fi
else
    echo "  every subset clip already has a mask in $SEG/masks"
fi
echo "== $(date '+%F %T') step 2: pairs + frame grid"
python -u src/utils/background_swap.py pairs --config "$SCFG" --segments "$SEG/segments.json" \
    --action-labels "$PROBE/action_labels.json" --subset "$OUT/subset_all.json" --out "$OUT/pairs.json" \
    2>&1 | tee "logs/background_swap_pairs_${TS}.log" || exit 4
python -u src/utils/background_swap.py grid --config "$SCFG" --train-config "$TCFG" --pairs "$OUT/pairs.json" \
    --masks-dir "$SEG/masks" --local-data "$LOCAL" --n-pairs 3 --out "$OUT/swap_grid" || exit 4
ARMS=()
for SPEC in "$@"; do
    IFS='|' read -r V DIR CKPT <<< "$SPEC"
    ARMS+=("$V")
    echo "== $(date '+%F %T') step 3: arm $V ($DIR/$CKPT)"
    python -u src/utils/hf_ckpt_lease.py fetch --repo "$REPO" --path-in-repo "$TRAIN_ROOT/$DIR/$CKPT" --dest-dir "$LEASE" || exit 3
    FJ_GPU_MEM_GB=$CAP python -u src/m12g_background_swap.py --POC --variant "$V" \
        --encoder-ckpt "$LEASE/$TRAIN_ROOT/$DIR/$CKPT" --model-config "$MCFG" --config "$SCFG" --train-config "$TCFG" \
        --pairs "$OUT/pairs.json" --masks-dir "$SEG/masks" --local-data "$LOCAL" --output-root "$OUT" \
        --cache-policy 1 --no-wandb 2>&1 | tee "logs/background_swap_m12g_${V}_${TS}.log" || exit 4
    python -u src/utils/hf_ckpt_lease.py release --dest-dir "$LEASE" --path-in-repo "$TRAIN_ROOT/$DIR/$CKPT" --cache-policy 2 || exit 5
    echo "== $(date '+%F %T') arm $V done"
done
BETWEEN=()
for V in "${ARMS[@]:1}"; do BETWEEN+=("${ARMS[0]}:$V"); done
echo "== $(date '+%F %T') step 4: summary"
python -u src/utils/background_swap.py summary --root "$OUT" --arms "${ARMS[@]}" --pairs-of-arms "${BETWEEN[@]}" \
    --out "$OUT/summary.json" 2>&1 | tee "logs/background_swap_summary_${TS}.log" || exit 4
echo "== $(date '+%F %T') all arms done"
