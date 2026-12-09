#!/usr/bin/env bash
# Eval-lane insert (Wed Dec 9 2026): G9 part 2, the leaderboard of frozen video encoders (eval only), SANITY then POC,
# on the six rows whose loaders run on this box today. Not run here: VideoMAE v2 (its remote code needs easydict,
# not in the env) and DINOv3 (gated: the licence is not accepted on the token's Hugging Face account). Copied to
# /root/eval_insert.sh; eval_icml.sh runs it once between items.
cd /root/factorjepa
source venv_walkindia/bin/activate
set -a; source .env; set +a
set -o pipefail
export CACHE_POLICY_ALL=1
ROWS=(vjepa_2_1_vitg_frozen vjepa_2_vitL_256_frozen vjepa_2_vitH_256_frozen vjepa_2_vitg_384_frozen dinov2_vitg_frozen siglip_2_so400m_384_frozen)
G9() {   # G9 <mode> <out_root>
    bash scripts/frozen_leaderboard_eval.sh "$1" 30 configs/eval/frozen_leaderboard.yaml configs/eval/road_user_forecast.yaml \
        outputs/heldout_video/road_user_forecast/labels.npz outputs/heldout_video/probe_action/action_labels.json \
        outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action/action_labels.json data/heldout_video_local data/eval_10k_local \
        checkpoints/vjepa2_1_vitg_384.pt outputs/heldout_video/road_user_forecast/vjepa_2_1_vitg_frozen/aggregate.json "$2" "${ROWS[@]}" \
        2>&1 | tee "logs/frozen_leaderboard_eval_${1}_$(date +%Y%m%d_%H%M%S).log"
    local rc=${PIPESTATUS[0]}; echo "== $(date '+%F %T') G9 part 2 $1 exit $rc"; return $rc
}
G9 SANITY outputs/heldout_video/frozen_leaderboard_sanity && G9 POC outputs/heldout_video/frozen_leaderboard \
    && python -u src/utils/hf_outputs.py upload-additive outputs/heldout_video/frozen_leaderboard \
        2>&1 | tee "logs/hf_upload_frozen_leaderboard_$(date +%Y%m%d_%H%M%S).log"
echo "== $(date '+%F %T') G9 part 2 insert done, exit ${PIPESTATUS[0]}"
