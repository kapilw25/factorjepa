#!/bin/bash
# Shared m10 step of the road-user runners (scripts/road_user_forecast_eval.sh step 1, scripts/forecast_head_eval.sh
# FEATURES step 0): give every clip of one clip set an m10 road-user mask (Grounding DINO + SAM 3) in
# <local_data>/m10_sam_segment/masks. Clips that already have a mask are skipped; the rest are split into
# forecast-config m10.n_shards to-do files (src/utils/road_user_forecast.py m10-todo), run as parallel
# src/m10_sam_segment.py workers (FJ_GPU_MEM_GB=<cap> each) and merged into the canonical dir
# (src/utils/m10_merge.py). The VLM tags m10 reads are leased from HF only when there is work to do.
# Source it from a runner (repo root as cwd, logs/ present), then call:
#   m10_fill_masks <tag> <forecast_cfg> <local_data> <todo_dir> <m10_cap_gb_per_shard> <hf_repo> <hf_tags_path> \
#       <lease_dir> <m10_train_cfg> <ts> <m10-todo clip-set args...>
# <m10-todo clip-set args> = --action-labels <json> | --clip-keys <json>, then optionally --sanity | --sanity-labels.
# Worker dirs: <local_data>/m10_sam_segment_<tag>_<shard>_<ts> (kept after the merge, as before); worker logs:
# logs/<tag>_m10_<shard>_<ts>.log. Sets M10_SHARDS = number of workers run (0 when every clip had a mask).
# Returns 0; 3 when the tags lease fails; 4 when m10-todo, a worker or the merge fails (masks finished by the other
# workers are merged before a worker failure is reported, so a re-run resumes).

m10_fill_masks() {
    local TAG=$1 FCFG=$2 LOCAL=$3 TODO=$4 CAP=$5 REPO=$6 TAGS=$7 LEASE=$8 TCFG=$9 TS=${10}
    shift 10
    local SEG="$LOCAL/m10_sam_segment"
    local -a SHARDS=() PIDS=() WDIRS=()
    local S W WD P FAIL=0
    M10_SHARDS=0
    python -u src/utils/road_user_forecast.py m10-todo --config "$FCFG" "$@" --masks-dir "$SEG/masks" \
        --todo-dir "$TODO" || return 4
    mapfile -t SHARDS < <(find "$TODO" -maxdepth 1 -name 'forecast_w*.json' | sort)
    if [ ${#SHARDS[@]} -eq 0 ]; then
        echo "  every clip of this set already has a mask in $SEG/masks"
        return 0
    fi
    python -u src/utils/hf_ckpt_lease.py fetch --repo "$REPO" --path-in-repo "$TAGS" --dest-dir "$LEASE" || return 3
    for S in "${SHARDS[@]}"; do
        W=$(basename "$S" .json)
        WD="${SEG}_${TAG}_${W}_${TS}"
        WDIRS+=("$WD")
        FJ_GPU_MEM_GB=$CAP python -u src/m10_sam_segment.py --FULL --train-config "$TCFG" --local-data "$LOCAL" \
            --subset "$S" --output-dir "$WD" --tags-json "$LEASE/$TAGS" --cache-policy 1 --no-wandb \
            > "logs/${TAG}_m10_${W}_${TS}.log" 2>&1 &
        PIDS+=($!)
    done
    for P in "${PIDS[@]}"; do
        wait "$P" || FAIL=1
    done
    python -u src/utils/m10_merge.py --canonical-dir "$SEG" --worker-dirs "${WDIRS[@]}" || return 4
    if [ $FAIL -ne 0 ]; then
        echo "FATAL: an m10 worker failed (logs/${TAG}_m10_*_${TS}.log); a re-run resumes"
        return 4
    fi
    M10_SHARDS=${#SHARDS[@]}
    echo "  m10: ${M10_SHARDS} worker(s) merged into $SEG"
    return 0
}
