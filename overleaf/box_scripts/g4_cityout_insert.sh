#!/usr/bin/env bash
# Eval-lane insert (Thu Dec 10 2026, 10:40 AM PST): the G4 city test set (data/city_heldout_10k_local) scored on the four
# cities-out arms, the same call that scored the five references on Wed Dec 9 (g16_city_insert.sh). Copied to
# /root/eval_insert.sh; eval_icml.sh runs it between items and every 5 min while it waits for a checkpoint.
# Each run scores every cities-out arm whose checkpoint is on HF and whose "eval city <variant> exit 0" line is not yet
# in the eval lane log (one arm per call, so each gets the exit line eta_status reads), uploads outputs/city_heldout_10k
# to HF (additive), and puts itself back into the slot until all four are scored. An arm that failed twice is not
# retried (its exit lines flag it in the hourly check); another insert installed meanwhile must carry this body (one slot).
# Test hooks: FJ_ROOT (repo), EVAL_SLOT (slot file).
ROOT=${FJ_ROOT:-/root/factorjepa}
SLOT=${EVAL_SLOT:-/root/eval_insert.sh}
cd "$ROOT" || exit 3
source venv_walkindia/bin/activate
set -a; source .env; set +a
set -o pipefail
export CACHE_POLICY_ALL=1
T=outputs/poc/vjepa_2_1_vitg_1B/train
ARMS=(
    "vjepa_2_1_vitg_pretrain_cityout_encoder|m09a_pretrain_cityout_encoder|m09a_ckpt_best.pt"
    "vjepa_2_1_vitg_surgery_raw_cityout_encoder|m09c_surgery_raw_cityout_encoder|m09c_ckpt_best.pt"
    "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_cityout_encoder|m09c_surgery_3stage_DI_diheavy_cityout_encoder|m09c_ckpt_best.pt"
    "vjepa_2_1_vitg_peft_lora_cityout_encoder|m09b_peft_lora_cityout_encoder|m09c_ckpt_best.pt"
)
HFX() { python - "$1" <<'PY'
import sys
from huggingface_hub import file_exists
sys.exit(0 if file_exists("anonymousML123/factorjepa-outputs", sys.argv[1], repo_type="dataset") else 1)
PY
}
BUILD=$(ls -t logs/city10k_build_*.log 2>/dev/null | head -1)
if [ -z "$BUILD" ] || ! grep -q "city10k build done" "$BUILD"; then
    echo "== $(date '+%F %T') FATAL G4 cityout: city10k set not built"; exit 1
fi
open=0; ran=0; gave_up=0
for S in "${ARMS[@]}"; do
    IFS='|' read -r V D C <<< "$S"
    # the insert's lines reach the lane log through the lane's tee; read only that log so nothing is counted twice
    grep -qh " eval city $V exit 0$" logs/eval_icml_*.log 2>/dev/null && continue
    nfail=$(cat logs/eval_icml_*.log 2>/dev/null | grep -c " eval city $V exit [1-9]")
    if [ "$nfail" -ge 2 ]; then gave_up=$((gave_up + 1)); continue; fi
    open=$((open + 1))
    HFX "$T/$D/$C" || continue
    echo "== $(date '+%F %T') eval city $V"
    bash scripts/heldout_video_eval.sh 20 anonymousML123/factorjepa-outputs $T data/city_heldout_10k_local \
        outputs/city_heldout_10k/probe_action outputs/city_heldout_10k ckpt_lease_city configs/model/vjepa2_1_vitg.yaml \
        "$V|$D|$C" 2>&1 | tee "logs/city10k_eval_cityout_${V}_$(date +%Y%m%d_%H%M%S).log"
    rc=${PIPESTATUS[0]}
    echo "== $(date '+%F %T') eval city $V exit $rc"
    ran=1
    [ "$rc" -eq 0 ] && open=$((open - 1))
done
if [ "$ran" -eq 1 ]; then
    python -u src/utils/hf_outputs.py upload-additive outputs/city_heldout_10k \
        2>&1 | tee "logs/hf_upload_city_heldout_10k_$(date +%Y%m%d_%H%M%S).log"
    echo "== $(date '+%F %T') upload city_heldout_10k exit ${PIPESTATUS[0]}"
fi
if [ "$open" -gt 0 ]; then
    if [ ! -e "$SLOT" ]; then
        cp "$0" "$SLOT.tmp" && mv "$SLOT.tmp" "$SLOT" && rm -f "$0"
    else
        echo "== $(date '+%F %T') G4 cityout NOT re-armed: another insert holds the slot; merge this script into it"
    fi
else
    echo "== $(date '+%F %T') G4 cityout city done, $gave_up arms given up after 2 failures"
fi
exit 0
