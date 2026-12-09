#!/usr/bin/env bash
# ICML eval lane (owner Tue Dec 8 2026): one evaluation at a time beside the training lane. Between items and while
# waiting for a checkpoint it runs /root/eval_insert.sh once if present, so new eval work (G9 part 2, G4 city set,
# G16 on G15's arms) joins without restarting the lane.
cd /root/factorjepa
source venv_walkindia/bin/activate
set -a; source .env; set +a
set -o pipefail
export CACHE_POLICY_ALL=1
T=outputs/poc/vjepa_2_1_vitg_1B/train
EV() { bash scripts/heldout_video_eval.sh 20 anonymousML123/factorjepa-outputs $T data/heldout_video_local "$@"; }
G6() { HELDOUT_EVAL_PLAN=g6 EV outputs/heldout_video_g6/probe_action_sub outputs/heldout_video_g6 ckpt_lease_ev configs/model/vjepa2_1_vitg.yaml "$@"; }
FULL() { EV outputs/heldout_video/probe_action outputs/heldout_video ckpt_lease_ev configs/model/vjepa2_1_vitg.yaml "$@"; }
HFX() { python - "$1" <<'PY'
import sys
from huggingface_hub import file_exists
sys.exit(0 if file_exists("anonymousML123/factorjepa-outputs", sys.argv[1], repo_type="dataset") else 1)
PY
}
INSERT() {
    [ -s /root/eval_insert.sh ] || return 0
    local R=/root/eval_insert_running_$(date +%Y%m%d_%H%M%S).sh
    mv /root/eval_insert.sh "$R"
    echo "== $(date '+%F %T') insert $R"
    bash "$R" 2>&1 | tee "logs/eval_insert_$(date +%Y%m%d_%H%M%S).log"
    echo "== $(date '+%F %T') insert $R exit ${PIPESTATUS[0]}"
}
WAITCK() { until HFX "$T/$1/$2"; do INSERT; sleep 300; done; }
ARM() {   # ARM <variant> <HF arm dir> <ckpt> <plans: full g6>
    local V=$1 D=$2 C=$3; shift 3
    WAITCK "$D" "$C"; INSERT
    for P in "$@"; do
        echo "== $(date '+%F %T') eval $P $V"
        case $P in
            full) FULL "$V|$D|$C" 2>&1 | tee "logs/icml_eval_full_${V}_$(date +%Y%m%d_%H%M%S).log" ;;
            g6)   G6 "$V|$D|$C" 2>&1 | tee "logs/icml_eval_g6_${V}_$(date +%Y%m%d_%H%M%S).log" ;;
        esac
        echo "== $(date '+%F %T') eval $P $V exit ${PIPESTATUS[0]}"
    done
}
ARM vjepa_2_1_vitg_surgery_raw_seed4_encoder m09c_surgery_raw_seed4_encoder m09c_ckpt_best.pt full g6
# G16 forecasting head on the 11 existing arms, after its SANITY in /root/fj_test
until grep -qh "G16 SANITY HEADS exit" /root/fj_test/logs/g16_sanity_lane_*.log 2>/dev/null; do INSERT; sleep 120; done
if grep -qh "G16 SANITY HEADS exit 0" /root/fj_test/logs/g16_sanity_lane_*.log && grep -qh "G16 SANITY FEATURES exit 0" /root/fj_test/logs/g16_sanity_lane_*.log; then
    for PART in FEATURES HEADS; do
        echo "== $(date '+%F %T') G16 $PART"
        bash scripts/forecast_head_eval.sh POC $PART 22 cuda anonymousML123/factorjepa-outputs $T ckpt_lease_g16 \
            checkpoints/vjepa2_1_vitg_384.pt data/eval_10k_local data/eval_10k_local/train_pool.json data/eval_10k_local/val_split.json \
            data/heldout_video_local outputs/heldout_video/probe_action/action_labels.json outputs/heldout_video/forecast_head \
            configs/model/vjepa2_1_vitg.yaml configs/eval/road_user_forecast.yaml configs/eval/forecast_head.yaml \
            2>&1 | tee logs/g16_${PART}_$(date +%Y%m%d_%H%M%S).log
        echo "== $(date '+%F %T') G16 $PART exit ${PIPESTATUS[0]}"
    done
else
    echo "== $(date '+%F %T') G16 skipped: its SANITY failed (fix, then insert it)"
fi
for S in "" _seed2 _seed3; do
    ARM vjepa_2_1_vitg_surgery_raw_dispersion${S}_encoder m09g_surgery_raw_dispersion${S}_encoder m09c_ckpt_best.pt full g6
done
ARM vjepa_2_1_vitg_surgical_3stage_DI_diheavy_seed5_encoder m09c_surgery_3stage_DI_diheavy_seed5_encoder m09c_ckpt_best.pt full g6
ARM vjepa_2_1_vitg_surgery_raw_seed5_encoder m09c_surgery_raw_seed5_encoder m09c_ckpt_best.pt full g6
for S in "" _seed2 _seed3; do
    ARM vjepa_2_1_vitg_surgery_raw_onestage${S}_encoder m09c_surgery_raw_onestage${S}_encoder m09c_ckpt_best.pt full
done
ARM vjepa_2_1_vitg_pretrain_cityout_encoder m09a_pretrain_cityout_encoder m09a_ckpt_best.pt full
ARM vjepa_2_1_vitg_surgery_raw_cityout_encoder m09c_surgery_raw_cityout_encoder m09c_ckpt_best.pt full
ARM vjepa_2_1_vitg_surgical_3stage_DI_diheavy_cityout_encoder m09c_surgery_3stage_DI_diheavy_cityout_encoder m09c_ckpt_best.pt full
ARM vjepa_2_1_vitg_peft_lora_cityout_encoder m09b_peft_lora_cityout_encoder m09c_ckpt_best.pt full
while true; do INSERT; sleep 300; done   # stays open for inserted work
