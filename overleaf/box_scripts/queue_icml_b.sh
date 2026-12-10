#!/usr/bin/env bash
# ICML training lane, part b (Wed Dec 9 2026 ~9:45 PM PST). The box disk (600 GB) filled at 8:49 PM PST and failed three
# runs in a row at their first checkpoint save: G15 seed 2 (after 2 h 7 min), G15 seed 3 and G2 FactorJEPA seed 5.
# queue_icml.sh was paused (SIGSTOP) while G2 RAW seed 5 trained; this lane waits for that run, writes its exit line,
# ends the paused queue_icml.sh, then runs the three failed runs first (capacity rule: G15 before G2, then G10 and G4)
# and the rest of queue_icml.sh's list in its order. G15 seed 2 resumes from its mid-stage anchor m09c_ckpt_latest.pt
# (cache policy 1). Before every run the lane waits until the disk has MIN_FREE_GB free, so a full disk pauses the lane
# (the hourly status shows DISK and STALL) instead of failing every queued run.
# Start (GPU box): nohup bash /root/queue_icml_b.sh <paused queue_icml.sh pid> > logs/queue_icml_b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
cd /root/factorjepa || exit 3
source venv_walkindia/bin/activate
set -a; source .env; set +a
set -o pipefail
export CACHE_POLICY_ALL=1 BACKBONE=vjepa_2_1_vitg
T=outputs/poc/vjepa_2_1_vitg_1B/train
OLD_PID=$1
MIN_FREE_GB=${MIN_FREE_GB:-40}
RUNNING=surgery_raw_seed5_encoder   # the run queue_icml.sh started before it was paused
[ -n "$OLD_PID" ] || { echo "usage: queue_icml_b.sh <paused queue_icml.sh pid>"; exit 2; }
grep -q "queue_icml.sh" /proc/"$OLD_PID"/cmdline 2>/dev/null || { echo "FATAL: pid $OLD_PID is not queue_icml.sh"; exit 2; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
TR() {   # TR <arm> <log tag> [ENV=VALUE ...], as in queue_icml.sh, plus the disk wait
    local A=$1 TAG=$2; shift 2
    while [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do
        echo "== $(date '+%F %T') DISK LOW $(free_gb) GB free, need $MIN_FREE_GB before $A"; sleep 600
    done
    echo "== $(date '+%F %T') train $A $*"
    env "$@" ./scripts/run_train.sh "$A" --POC 2>&1 | tee "logs/train_${A}${TAG}_$(date +%Y%m%d_%H%M%S).log"
    echo "== $(date '+%F %T') train $A$TAG exit ${PIPESTATUS[0]}"
}

# 1. wait for the run queue_icml.sh started, then write the exit line it cannot write while paused
while pgrep -f "run_train.sh $RUNNING" >/dev/null; do sleep 30; done
LOG=$(ls -t logs/train_${RUNNING}_*.log | head -1)
if grep -aq "FATAL" "$LOG" || [ ! -f "$T/m09c_${RUNNING}/student_encoder.pt" ]; then RC=1; else RC=0; fi
echo "== $(date '+%F %T') train $RUNNING exit $RC"
REDO=""
[ "$RC" = 0 ] || REDO=$RUNNING

# 2. end the paused lane (SIGKILL runs no further line of it; its run has ended)
grep -q "queue_icml.sh" /proc/"$OLD_PID"/cmdline 2>/dev/null && kill -KILL "$OLD_PID"

# 3. the three failed runs, then the rest of queue_icml.sh's list
for A in surgery_raw_dispersion_seed2_encoder surgery_raw_dispersion_seed3_encoder \
         surgery_3stage_DI_diheavy_seed5_encoder $REDO \
         surgery_raw_onestage_encoder surgery_raw_onestage_seed2_encoder surgery_raw_onestage_seed3_encoder \
         pretrain_cityout_encoder; do
    TR $A ""
done
[ -f $T/m09a_pretrain_cityout_encoder/m09a_ckpt_best.pt ] || { echo "FATAL: G4 pretrain_cityout best checkpoint missing, city arms not started"; exit 1; }
for A in surgery_raw_cityout_encoder surgery_3stage_DI_diheavy_cityout_encoder peft_lora_cityout_encoder; do
    TR $A ""
done
echo "== $(date '+%F %T') ICML training lane done"
