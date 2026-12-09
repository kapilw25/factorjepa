#!/usr/bin/env bash
# Eval-lane insert (Wed Dec 9 2026, 2:45 PM PST): G16 forecasting head on G15's three arms (RAW plus the fix), the
# RAW+fix family of configs/eval/forecast_head.yaml. Copied to /root/eval_insert.sh; eval_icml.sh runs it between items.
# Until all three G15 checkpoints are on HF it puts itself back into the insert slot and returns at once (no output),
# so the lane keeps evaluating; another insert installed meanwhile must carry this script's body too (one slot).
# When ready: POC FEATURES (the 11 earlier arms' features are kept, cache policy 1, so only the 3 new arms run),
# POC HEADS (summary rebuilt over all 6 families), then the heads folder goes to HF (additive).
cd /root/factorjepa
source venv_walkindia/bin/activate
set -a; source .env; set +a
set -o pipefail
export CACHE_POLICY_ALL=1
T=outputs/poc/vjepa_2_1_vitg_1B/train
for D in m09g_surgery_raw_dispersion_encoder m09g_surgery_raw_dispersion_seed2_encoder m09g_surgery_raw_dispersion_seed3_encoder; do
    python - "$T/$D/student_encoder.pt" <<'PY' && continue
import sys
from huggingface_hub import file_exists
sys.exit(0 if file_exists("anonymousML123/factorjepa-outputs", sys.argv[1], repo_type="dataset") else 1)
PY
    if [ ! -e /root/eval_insert.sh ]; then
        cp "$0" /root/eval_insert.tmp && mv /root/eval_insert.tmp /root/eval_insert.sh && rm -f "$0"
    else
        echo "== $(date '+%F %T') G16 on G15 NOT re-armed: another insert holds the slot; merge this script into it"
    fi
    exit 0
done
echo "== $(date '+%F %T') G16 on G15 start"
G16() {   # G16 <mode> <part> <out_root>
    bash scripts/forecast_head_eval.sh "$1" "$2" 22 11 cuda anonymousML123/factorjepa-outputs $T ckpt_lease_g16 checkpoints/vjepa2_1_vitg_384.pt \
        data/eval_10k_local data/eval_10k_local/train_pool.json data/eval_10k_local/val_split.json data/heldout_video_local \
        outputs/heldout_video/probe_action/action_labels.json "$3" configs/model/vjepa2_1_vitg.yaml configs/eval/road_user_forecast.yaml \
        configs/eval/forecast_head.yaml configs/train/surgery_3stage_DI_diheavy_encoder.yaml \
        2>&1 | tee "logs/g16_${1}_${2}_$(date +%Y%m%d_%H%M%S).log"
    local rc=${PIPESTATUS[0]}; echo "== $(date '+%F %T') G16 $1 $2 exit $rc"; return $rc
}
G16 POC FEATURES outputs/heldout_video/forecast_head && G16 POC HEADS outputs/heldout_video/forecast_head \
    && python -u src/utils/hf_outputs.py upload-additive outputs/heldout_video/forecast_head/heads \
        2>&1 | tee "logs/hf_upload_forecast_head_heads_$(date +%Y%m%d_%H%M%S).log"
echo "== $(date '+%F %T') G16 on G15 done, exit ${PIPESTATUS[0]}"
