#!/usr/bin/env bash
# N31 (owner Tue Dec 8 2026 ~7:30 PM PST: build and test now, do not wait for the queue): stage snapshots 1 and 2 of the
# seed-1 staged FactorJEPA run, Motion cosine with each snapshot's own student encoder (plan n31), fresh output root.
cd /root/factorjepa
source venv_walkindia/bin/activate
set -a; source .env; set +a
set -o pipefail
export CACHE_POLICY_ALL=1
T=outputs/poc/vjepa_2_1_vitg_1B/train
D=m09c_surgery_3stage_DI_diheavy_stages_encoder
HELDOUT_EVAL_PLAN=n31 bash scripts/heldout_video_eval.sh 20 anonymousML123/factorjepa-outputs $T data/heldout_video_local \
    outputs/heldout_video/probe_action outputs/heldout_video_n31 ckpt_lease_n31 configs/model/vjepa2_1_vitg.yaml \
    "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_stage1only_encoder|$D|m09c_ckpt_after_stage1_eval.pt|m09c_ckpt_after_stage1_eval.pt" \
    "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_stage2only_encoder|$D|m09c_ckpt_after_stage2_eval.pt|m09c_ckpt_after_stage2_eval.pt" \
    2>&1 | tee logs/n31_stage_motion_$(date +%Y%m%d_%H%M%S).log
