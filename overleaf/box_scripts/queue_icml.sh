#!/usr/bin/env bash
# ICML training lane (owner Tue Dec 8 2026 ~7:30 PM PST: queue every GPU job, build and test new code at once).
# Capacity rule (overleaf/TODOs.md): G15 before G2, then G10 and G4. One training at a time (two OOM the host).
# Takes over from queue_seq.sh, which is stopped (SIGSTOP) after RAW seed 4, its last run. Every new arm passed
# its GPU SANITY in the /root/fj_test worktree on Wed Dec 9 2026 (UTC) before this lane started.
cd /root/factorjepa
source venv_walkindia/bin/activate
set -a; source .env; set +a
set -o pipefail
export CACHE_POLICY_ALL=1 BACKBONE=vjepa_2_1_vitg
T=outputs/poc/vjepa_2_1_vitg_1B/train
CFG=configs/train/surgery_raw_dispersion_encoder.yaml
TR() {   # TR <arm> <log tag> [ENV=VALUE ...]
    local A=$1 TAG=$2; shift 2
    echo "== $(date '+%F %T') train $A $*"
    env "$@" ./scripts/run_train.sh "$A" --POC 2>&1 | tee "logs/train_${A}${TAG}_$(date +%Y%m%d_%H%M%S).log"
    echo "== $(date '+%F %T') train $A$TAG exit ${PIPESTATUS[0]}"
}
while pgrep -f "run_train.sh surgery_raw_seed4_encoder" >/dev/null || pgrep -f "hf_outputs.py upload-additive" >/dev/null; do sleep 60; done
# G15 step 1: one-epoch runs per lambda on the validation clips only (the preregistered sweep, ICML M2 appendix)
for LAM in $(python src/utils/dispersion_sweep.py lambdas --train-config $CFG); do
    TR surgery_raw_dispersion_encoder "_sweep_lam${LAM}" DISPERSION_SWEEP_LAMBDA=$LAM
done
# G15 step 2: the preregistered pick, written into the yaml the three seed runs read
python -u src/utils/dispersion_sweep.py report --train-config $CFG --sweep-root $T/m09g_dispersion_sweep \
    --out $T/m09g_dispersion_sweep/lambda_choice.json 2>&1 | tee logs/g15_lambda_choice_$(date +%Y%m%d_%H%M%S).log
[ "${PIPESTATUS[0]}" = 0 ] || { echo "FATAL: G15 lambda report failed, seeds not started"; exit 1; }
python - "$T/m09g_dispersion_sweep/lambda_choice.json" "$CFG" <<'PY' || exit 1
import json, sys, time
choice, cfg = json.load(open(sys.argv[1])), sys.argv[2]
lam = float(choice["chosen_lambda"])
s = open(cfg).read()
assert s.count("  lambda: null") == 1, "dispersion.lambda is not null in " + cfg
s = s.replace("  lambda: null", f"  lambda: {lam}   # picked {time.strftime('%Y-%m-%d %H:%M')} UTC by dispersion_sweep.py report (validation clips)")
open(cfg, "w").write(s)
print(f"G15: dispersion.lambda = {lam} written into {cfg}")
PY
for A in surgery_raw_dispersion_encoder surgery_raw_dispersion_seed2_encoder surgery_raw_dispersion_seed3_encoder \
         surgery_3stage_DI_diheavy_seed5_encoder surgery_raw_seed5_encoder \
         surgery_raw_onestage_encoder surgery_raw_onestage_seed2_encoder surgery_raw_onestage_seed3_encoder \
         pretrain_cityout_encoder; do
    TR $A ""
done
[ -f $T/m09a_pretrain_cityout_encoder/m09a_ckpt_best.pt ] || { echo "FATAL: G4 pretrain_cityout best checkpoint missing, city arms not started"; exit 1; }
for A in surgery_raw_cityout_encoder surgery_3stage_DI_diheavy_cityout_encoder peft_lora_cityout_encoder; do
    TR $A ""
done
echo "== $(date '+%F %T') ICML training lane done"
