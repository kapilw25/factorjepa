#!/usr/bin/env bash
# G16 SANITY (owner Tue Dec 8 2026: test new code now): forecasting-head features then heads, smoke mode, in the
# worktree /root/fj_test with its own output root; starts once the training SANITY lane is done.
cd /root/fj_test
source venv_walkindia/bin/activate
set -a; source .env; set +a
set -o pipefail
export CACHE_POLICY_ALL=1
until grep -q "SANITY lane done" $(ls -t logs/sanity_lane_*.log | head -1); do sleep 60; done
D=data/eval_10k_sanity
for PART in FEATURES HEADS; do
    echo "== $(date '+%F %T') G16 SANITY $PART start"
    bash scripts/forecast_head_eval.sh SANITY $PART 22 cuda anonymousML123/factorjepa-outputs outputs/poc/vjepa_2_1_vitg_1B/train \
        ckpt_lease_g16_sanity checkpoints/vjepa2_1_vitg_384.pt $D $D/train_pool.json $D/val_split.json data/heldout_video_local \
        outputs/heldout_video/probe_action/action_labels.json outputs/sanity_g16/forecast_head configs/model/vjepa2_1_vitg.yaml \
        configs/eval/road_user_forecast.yaml configs/eval/forecast_head.yaml 2>&1 | tee logs/g16_sanity_${PART}_$(date +%Y%m%d_%H%M%S).log
    echo "== $(date '+%F %T') G16 SANITY $PART exit ${PIPESTATUS[0]}"
done
