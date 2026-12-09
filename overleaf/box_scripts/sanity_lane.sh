#!/usr/bin/env bash
# SANITY lane (owner Tue Dec 8 2026 ~7:30 PM PST: build and test new code in parallel, never wait for the queue).
# Runs in the worktree /root/fj_test with its own data dir (data/eval_10k_sanity: real copies of the split files,
# links to the big read-only folders), so the training queue in /root/factorjepa never sees a SANITY split file.
# Each SANITY waits until the GPU has 28 GB and the host 40 GB free, so it cannot starve the running training.
cd /root/fj_test
source venv_walkindia/bin/activate
set -a; source .env; set +a
export CACHE_POLICY_ALL=1 BACKBONE=vjepa_2_1_vitg
INIT=outputs/poc/vjepa_2_1_vitg_1B/train/m09a_pretrain_encoder/m09a_ckpt_best.pt
room() {
    while true; do
        G=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " '{print int(($1-$2)/1024)}')
        R=$(free -g | awk '/^Mem:/{print $7}')
        [ "$G" -ge 28 ] && [ "$R" -ge 40 ] && return 0
        echo "== $(date '+%F %T') waiting for room (GPU free ${G} GB, RAM available ${R} GB)"; sleep 120
    done
}
run() {
    local name=$1; shift
    room
    echo "== $(date '+%F %T') SANITY $name start"
    env "$@" 2>&1 | tee logs/sanity_${name}_$(date +%Y%m%d_%H%M%S).log
    echo "== $(date '+%F %T') SANITY $name exit ${PIPESTATUS[0]}"
}
run m09c1_raw_regression SURGERY_INIT=$INIT ./scripts/run_train.sh surgery_raw_encoder --SANITY
run g10_onestage SURGERY_INIT=$INIT ./scripts/run_train.sh surgery_raw_onestage_encoder --SANITY
run g15_dispersion DISPERSION_SWEEP_LAMBDA=100.0 SURGERY_INIT=$INIT ./scripts/run_train.sh surgery_raw_dispersion_encoder --SANITY
run g4_pretrain_cityout ./scripts/run_train.sh pretrain_cityout_encoder --SANITY
run g4_raw_cityout ./scripts/run_train.sh surgery_raw_cityout_encoder --SANITY
run g4_factorjepa_cityout ./scripts/run_train.sh surgery_3stage_DI_diheavy_cityout_encoder --SANITY
run g4_lora_cityout ./scripts/run_train.sh peft_lora_cityout_encoder --SANITY
echo "== $(date '+%F %T') SANITY lane done"
