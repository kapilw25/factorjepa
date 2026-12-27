# 🖥️ FactorJEPA GPU runbook (plan rows G1 to G5 in [TODOs.md](TODOs.md))

The owner launches every block on the GPU box; the session prepares the commands and reads the results back from HF.

## 📚 G1: the 4 remaining 1B rivals on the Western reference clips (owner go Thu Dec 3 2026, ~6:10 PM PST)

```bash
# WHERE: GPU box, in tmux, repo root (/home/fj/factorjepa), eval venv active. ~3 GPU-h, one arm at a time.
# Already on HF for this clip set: plain continued pretraining, RAW, FactorJEPA, LoRA (outputs/western_ref).
# This block adds full fine-tuning, LP-FT, DoRA and Auto-RGN, so every 1B arm of the main comparison has a
# Western row next to plain continued pretraining (the retention stand-in of the Continual table).
set -o pipefail
cd /home/fj/factorjepa && git pull -q && git log --oneline -1

# Step 0: the clips live on the RAM disk and do not survive a reboot. PRESENT -> skip to step 2.
test -f /dev/shm/fj_western/western_ref_local/manifest.json && echo PRESENT || echo MISSING
```

```bash
# Step 1, only when step 0 printed MISSING. WHERE: GPU box, CPU only, in tmux. Discover is skipped because the
# sources json comes back from HF, so the same 60 source windows are downloaded and cut again (50 clips per shard).
# <dataprep_venv> = the venv built by setup_env_uv.sh --data-prep-min; <cpu_list> = cores the run may use, e.g. 0-15.
set -o pipefail
python -u src/utils/hf_outputs.py download-data data/western_ref 2>&1 | tee logs/download_data_western_ref_$(date +%Y%m%d_%H%M%S).log
bash scripts/western_ref_prep.sh <dataprep_venv> configs/western_ref.yaml data/western_ref /dev/shm/fj_western 50 <cpu_list> \
    2>&1 | tee logs/western_ref_prep_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/hf_outputs.py download-data outputs/western_ref 2>&1 | tee logs/download_outputs_western_ref_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 2: the eval. WHERE: GPU box, in tmux. Same wrapper, cap and paths as the Sun Nov 29 Western run of the 4 arms.
set -o pipefail
bash scripts/heldout_video_eval.sh 22 anonymousML123/factorjepa-outputs outputs/poc/vjepa_2_1_vitg_1B/train \
    /dev/shm/fj_western/western_ref_local outputs/western_ref/probe_action outputs/western_ref \
    /dev/shm/fj_western/ckpt_lease configs/model/vjepa2_1_vitg.yaml \
    "vjepa_2_1_vitg_full_ft_encoder|m09f_full_ft_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_lpft_encoder|m09f_lpft_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_peft_dora_encoder|m09b_peft_dora_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_surgical_autorgn_encoder|m09e_autorgn_encoder|m09c_ckpt_best.pt" \
    2>&1 | tee logs/g1_western_rivals_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 3: results to HF (no-delete upload). WHERE: GPU box, after step 2 prints "all arms done".
# The session then builds the paired comparison on the devbox CPU (src/utils/paired_ladder.py, 8 arms), after it
# rescores Motion cosine on encoder features (src/utils/motion_cos_encoder_only.py, eval set western): m12b still saves
# encoder plus motion-head columns, and the papers report the encoder columns only (N32).
set -o pipefail
python -u src/utils/hf_outputs.py upload-additive outputs/western_ref 2>&1 | tee logs/upload_western_ref_g1_$(date +%Y%m%d_%H%M%S).log
```

## 🧯 G5: CaSSLe and EWC SANITY, only on the owner's go (code finished on CPU Thu Dec 3, N19)

```bash
# WHERE: GPU box, in tmux, repo root (/home/fj/factorjepa), train venv active. Two short SANITY runs on the 1B backbone.
# Why and what passes: overleaf/v6_ICML_2027/notes/g5_contssl_status.md. If an old June SANITY resume anchor of an arm
# is still on disk, that arm stops with "anchor has no contssl state": rerun only that arm with CACHE_POLICY_ALL=2.
set -o pipefail
cd /home/fj/factorjepa && git pull -q && git log --oneline -1
for ARM in cassle_encoder ewc_encoder; do
  BACKBONE=vjepa_2_1_vitg CACHE_POLICY_ALL=1 \
  SURGERY_INIT=outputs/poc/vjepa_2_1_vitg_1B/train/m09a_pretrain_encoder/m09a_ckpt_best.pt \
    ./scripts/run_train.sh "$ARM" --SANITY 2>&1 | tee logs/g5_sanity_${ARM}_$(date +%Y%m%d_%H%M%S).log
done
# Pass = each of these prints: [contssl] method=, [CaSSLe] distill predictor, [EWC] Fisher at, SURGERY COMPLETE
grep -h -E "\[contssl\] method=|\[CaSSLe\] distill predictor|\[EWC\] Fisher at|SURGERY COMPLETE" logs/g5_sanity_*_encoder_*.log
```

## 📈 G6: horizon curve and M2 outputs, eval only (code N27 finished on CPU Thu Dec 3)

```bash
# WHERE: GPU box, in tmux, repo root (/home/fj/factorjepa), eval venv active. No training; 10 saved 1B 10k arms on the
# 1,702 unseen-video clips: plain continued pretraining, RAW x3 seeds, FactorJEPA x3 seeds, LoRA x3 seeds.
# Per arm (pipeline.yaml probe.heldout_eval_plans.g6): m12d Future-frame L1 + per_clip_m2_stats.npz (squared error,
# prediction spread, target spread, token-median L1 on the same masks), m12e Forward L1, Mask-ratio slope and the
# L1-vs-Δt slope, each with per_clip_steps_<metric>.npz (per-step errors + clip keys). Motion cosine is not rerun.
# Writes a NEW root outputs/heldout_video_g6; the shipped outputs/heldout_video is never touched.
set -o pipefail
mkdir -p logs
cd /home/fj/factorjepa && git pull -q 2>&1 | tee logs/g6_git_pull_$(date +%Y%m%d_%H%M%S).log
git log --oneline -1 2>&1 | tee logs/g6_git_head_$(date +%Y%m%d_%H%M%S).log
# Step 0: inputs. Both paths must list. "No such file" for either -> run the next block, else go to step 1.
ls data/heldout_video_local/manifest.json outputs/heldout_video/probe_action/action_labels.json 2>&1 | tee logs/g6_inputs_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 0b, only when step 0 printed "No such file". WHERE: GPU box, CPU only, in tmux. eval-heldout profile (~4 GB):
# outputs/heldout_video from HF and the 1,702 held-out clips cut from the corpus shards.
set -o pipefail
bash scripts/setup_new_box.sh --profile eval-heldout --skip-env 2>&1 | tee logs/setup_new_box_g6_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 1: the eval. WHERE: GPU box, in tmux. Three waves of at most 4 arms under CUDA MPS, 20 GB cap per arm (the
# README's 4-arm setting). HELDOUT_EVAL_PLAN=g6 reaches every arm through heldout_video_parallel.sh. HF_TOKEN must be
# in the environment for the checkpoint lease (README: set -a; source .env; set +a). A wave that fails does not stop
# the next; rerun it alone afterwards, finished outputs are kept (--cache-policy 1).
set -o pipefail
HELDOUT_EVAL_PLAN=g6 bash scripts/heldout_video_parallel.sh 20 anonymousML123/factorjepa-outputs \
    outputs/poc/vjepa_2_1_vitg_1B/train data/heldout_video_local outputs/heldout_video/probe_action \
    outputs/heldout_video_g6 ckpt_lease configs/model/vjepa2_1_vitg.yaml \
    "vjepa_2_1_vitg_pretrain_encoder|m09a_pretrain_encoder|m09a_ckpt_best.pt" \
    "vjepa_2_1_vitg_surgery_raw_encoder|m09c_surgery_raw_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_surgery_raw_seed2_encoder|m09c_surgery_raw_seed2_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_surgery_raw_seed3_encoder|m09c_surgery_raw_seed3_encoder|m09c_ckpt_best.pt" \
    2>&1 | tee logs/g6_wave1_$(date +%Y%m%d_%H%M%S).log
HELDOUT_EVAL_PLAN=g6 bash scripts/heldout_video_parallel.sh 20 anonymousML123/factorjepa-outputs \
    outputs/poc/vjepa_2_1_vitg_1B/train data/heldout_video_local outputs/heldout_video/probe_action \
    outputs/heldout_video_g6 ckpt_lease configs/model/vjepa2_1_vitg.yaml \
    "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder|m09c_surgery_3stage_DI_diheavy_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_seed2_encoder|m09c_surgery_3stage_DI_diheavy_seed2_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_seed3_encoder|m09c_surgery_3stage_DI_diheavy_seed3_encoder|m09c_ckpt_best.pt" \
    2>&1 | tee logs/g6_wave2_$(date +%Y%m%d_%H%M%S).log
HELDOUT_EVAL_PLAN=g6 bash scripts/heldout_video_parallel.sh 20 anonymousML123/factorjepa-outputs \
    outputs/poc/vjepa_2_1_vitg_1B/train data/heldout_video_local outputs/heldout_video/probe_action \
    outputs/heldout_video_g6 ckpt_lease configs/model/vjepa2_1_vitg.yaml \
    "vjepa_2_1_vitg_peft_lora_encoder|m09b_peft_lora_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_peft_lora_seed2_encoder|m09b_peft_lora_seed2_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_peft_lora_seed3_encoder|m09b_peft_lora_seed3_encoder|m09c_ckpt_best.pt" \
    2>&1 | tee logs/g6_wave3_$(date +%Y%m%d_%H%M%S).log
# Pass = 10 M2 files and 30 per-step files (10 arms x causal, maskratio, tdist).
ls outputs/heldout_video_g6/probe_future_mse/*/per_clip_m2_stats.npz outputs/heldout_video_g6/predictor_temporal/*/per_clip_steps_*.npz 2>&1 | tee logs/g6_outputs_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 2: results to HF (no-delete upload). WHERE: GPU box, after step 1 lists 40 files. The session then downloads
# outputs/heldout_video_g6 on the devbox CPU for the horizon curve (N9) and M2 predictions P6 and P7.
set -o pipefail
python -u src/utils/hf_outputs.py upload-additive outputs/heldout_video_g6 2>&1 | tee logs/upload_heldout_video_g6_$(date +%Y%m%d_%H%M%S).log
```

## 🧾 Eval lane beside the training queue (Tue Dec 8 2026 ~5:25 AM PST, owner: "QUEUE all GPU jobs")

```bash
# GPU box. Training lane: tmux qseq runs /root/queue_seq.sh (G11 seeds 2 and 3 with full-test evals, then G2 seeds 4 and 5).
# Eval lane: tmux ev runs /root/eval_lane.sh, one eval at a time beside one training:
#   G9 part 1 rivals on the G6 plan, then G6 plan on random views seeds 2 and 3, then for each G2 arm the full
#   unseen-video test and the G6 plan, each waiting until the arm's best checkpoint is on HF.
set -o pipefail; tmux new-session -d -s ev "bash /root/eval_lane.sh 2>&1 | tee /root/factorjepa/logs/eval_lane_$(date +%Y%m%d_%H%M%S).log; exec bash"
tail -c 400 /root/factorjepa/logs/eval_lane_*.log | tr '\r' '\n' | tail -3     # progress
```

## 🧪 ICML lanes (Tue Dec 8 2026 ~8:45 PM PST, owner: "build and test code in parallel, not wait for queued jobs")

```bash
# GPU box. Copies of every lane script are in overleaf/box_scripts/ (scp them to /root/ on a new box).
# SANITY of new code runs in the worktree /root/fj_test with its own data dir data/eval_10k_sanity (real split files,
# links to the read-only folders), so a SANITY never rewrites the split files of the training queue.
set -o pipefail; tmux new-session -d -s sanity "bash /root/sanity_lane.sh 2>&1 | tee /root/fj_test/logs/sanity_lane_$(date +%Y%m%d_%H%M%S).log; exec bash"
grep -h "SANITY .* exit" /root/fj_test/logs/sanity_lane_*.log                    # one exit line per new arm
# Training lane (replaces queue_seq.sh after RAW seed 4): G15 lambda sweep on validation clips, the pick, G15 seeds 1 to 3,
# G2 seed 5, G10 seeds 1 to 3, G4 city plain run then RAW, FactorJEPA and LoRA city arms.
set -o pipefail; tmux new-session -d -s ticml "bash /root/queue_icml.sh 2>&1 | tee /root/factorjepa/logs/queue_icml_$(date +%Y%m%d_%H%M%S).log; exec bash"
# Eval lane (replaces eval_lane.sh): RAW seed 4 full and G6, G16 features and heads, then each new arm as its checkpoint lands.
set -o pipefail; tmux new-session -d -s eicml "bash /root/eval_icml.sh 2>&1 | tee /root/factorjepa/logs/eval_icml_$(date +%Y%m%d_%H%M%S).log; exec bash"
grep -h "^== " /root/factorjepa/logs/queue_icml_*.log /root/factorjepa/logs/eval_icml_*.log | tail -8   # progress
# New eval work joins the eval lane without a restart: write it to /root/eval_insert.sh, it runs once between items.
cp /root/my_new_eval.sh /root/eval_insert.sh
```

## 📟 Hourly status for the phone (Wed Dec 9 2026 ~1:30 AM PST)

```bash
# devbox (this repo), any time: GPU use, PST ETA per remaining job, when the box can stop, when the draft goes to the judges.
# One ssh read of the box; STALL when the running training log is 20 min old, LANE DOWN when a lane script is gone.
set -o pipefail; D=logs/eta_status_$(date +%Y%m%d_%H%M%S); mkdir -p $D
/usr/bin/python3 -I overleaf/box_scripts/eta_status.py --plan overleaf/box_scripts/eta_plan.json --out-md $D/etas_pst.md --out-png $D/etas_pst.png 2>&1 | tee $D/eta_status.log
# GPU box: the G15 runs restarted after the hang fix live in tmux ticml2 (ticml holds the old pane).
tmux attach -t ticml2
```

## 🧩 L7: which part of the recipe makes the gain, one part off at a time (owner approved Sun Dec 27 2026 ~1:50 AM PST)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, venv_walkindia, HF_TOKEN from .env (the EXIT trap of
# run_train.sh uploads every POC arm, the eval leases checkpoints from HF).
# Plan row L7 (overleaf/official_review/other_papers/TODOs.md). One-stage RAW (G10) keeps ~97% of the staged gain;
# each new arm is the matching one-stage RAW seed config with exactly ONE part switched off, 3 seeds each = 9 runs,
# 1B V-JEPA 2.1, 10k set, same start checkpoint, clips, total samples, masks and seeds as one-stage RAW:
#   surgery_raw_onestage_emateacher_*  frozen teacher -> EMA teacher        (surgery.teacher_mode EMA)
#   surgery_raw_onestage_allblocks_*   first 6 of 40 blocks -> all 40       (the stage's unfreeze_below 1.0)
#   surgery_raw_onestage_nospd_*       selective projection decay -> off    (optimization.spd.enabled false)
# CPU proof: tests/test_l7_onestage_ablations.py, 9/9 pass (each merged config differs from its one-stage RAW twin
# in that one key and the output names only). The L2 drift anchor to the start weights (lambda 0.005) stays on in
# all 9, as in one-stage RAW: nospd removes SPD only.
# Measured cost (overleaf/run_times.json): 4.39 h per 1B training run, 0.55 h per held-out eval.
#   9 x 4.39 h + 9 x 0.55 h = 44.5, about 45 GPU-h. The allblocks runs compute weight gradients for all 40 blocks,
#   so they may take longer than 4.39 h (not measured yet).
# One training at a time (two trainings OOM the host).
set -o pipefail
cd /root/factorjepa && git pull -q && git log --oneline -1
source venv_walkindia/bin/activate
set -a; source .env; set +a
mkdir -p logs

# Step 0: inputs. Every line must say PRESENT. MISSING 10k data -> bash scripts/setup_new_box.sh --profile train-10k --skip-env;
# MISSING checkpoint -> python -u src/utils/hf_outputs.py download-data outputs/poc/vjepa_2_1_vitg_1B/train/m09a_pretrain_encoder;
# MISSING held-out clips or labels -> bash scripts/setup_new_box.sh --profile eval-heldout --skip-env (each with its own tee log).
for F in data/eval_10k_local/eval_10k.json data/eval_10k_local/m11_factor_datasets data/eval_10k_local/tags.json \
         outputs/poc/vjepa_2_1_vitg_1B/train/m09a_pretrain_encoder/m09a_ckpt_best.pt \
         data/heldout_video_local/manifest.json outputs/heldout_video/probe_action/action_labels.json; do
    if [ -e "$F" ]; then echo "PRESENT $F"; else echo "MISSING $F"; fi
done 2>&1 | tee logs/l7_inputs_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 1: the smallest SANITY of one new arm, seed 1 of the EMA-teacher arm (the one code path one-stage RAW never ran).
# WHERE: GPU box, in tmux, /root/factorjepa, nothing else training from this checkout: a SANITY rewrites
# data/eval_10k_local/*_split.json, and every POC run of step 2 rebuilds them before it builds its pool.
# Starts from the POC plain-pretrain checkpoint, as the G10 SANITY did (overleaf/box_scripts/sanity_lane.sh). A few minutes.
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
BACKBONE=vjepa_2_1_vitg CACHE_POLICY_ALL=1 \
SURGERY_INIT=outputs/poc/vjepa_2_1_vitg_1B/train/m09a_pretrain_encoder/m09a_ckpt_best.pt \
    ./scripts/run_train.sh surgery_raw_onestage_emateacher_encoder --SANITY \
    2>&1 | tee logs/l7_sanity_surgery_raw_onestage_emateacher_encoder_$(date +%Y%m%d_%H%M%S).log
echo "SANITY exit ${PIPESTATUS[0]}"
# Pass = exit 0 and these 4 lines: mode=EMA, Trainable prefix: 6/40 blocks, Optimizer: SPDAdamW, SURGERY COMPLETE
grep -h -E "mode=EMA|Trainable prefix: 6/40|Optimizer: SPDAdamW|SURGERY COMPLETE" logs/l7_sanity_surgery_raw_onestage_emateacher_encoder_*.log \
    2>&1 | tee logs/l7_sanity_check_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 2: the 9 POC trainings, one at a time, about 40 GPU-h. WHERE: GPU box, tmux (e.g. tmux new -s l7train), /root/factorjepa.
# Seed 1 of each part first, so a problem with any of the three shows up in the first ~13 h. A failed run does not
# stop the loop; rerun it alone afterwards (CACHE_POLICY_ALL=1 resumes from its last anchor).
# Pass per run = "train <arm> exit 0", and its m09c_ckpt_best.pt on HF under outputs/poc/vjepa_2_1_vitg_1B/train/m09c_<arm>.
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
for A in surgery_raw_onestage_emateacher_encoder surgery_raw_onestage_allblocks_encoder surgery_raw_onestage_nospd_encoder \
         surgery_raw_onestage_emateacher_seed2_encoder surgery_raw_onestage_allblocks_seed2_encoder surgery_raw_onestage_nospd_seed2_encoder \
         surgery_raw_onestage_emateacher_seed3_encoder surgery_raw_onestage_allblocks_seed3_encoder surgery_raw_onestage_nospd_seed3_encoder; do
    echo "== $(date '+%F %T') train $A"
    BACKBONE=vjepa_2_1_vitg CACHE_POLICY_ALL=1 ./scripts/run_train.sh "$A" --POC 2>&1 | tee "logs/l7_train_${A}_$(date +%Y%m%d_%H%M%S).log"
    echo "== $(date '+%F %T') train $A exit ${PIPESTATUS[0]}"
done 2>&1 | tee logs/l7_train_queue_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 3: held-out evaluation of the 9 arms, the way one-stage RAW was scored (overleaf/box_scripts/eval_icml.sh, plan
# "full"): Future-frame L1, Forward L1, Mask-ratio slope and Motion cosine on the 1,702 unseen-video clips, 20 GB cap,
# checkpoints leased from HF. About 5 GPU-h. WHERE: GPU box, a second tmux (e.g. tmux new -s l7eval), /root/factorjepa.
# Can start right after step 2 starts: each arm waits for its "train <arm> exit" line in step 2's queue log and is
# skipped (with a SKIP line) when that run did not exit 0.
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
for A in surgery_raw_onestage_emateacher_encoder surgery_raw_onestage_allblocks_encoder surgery_raw_onestage_nospd_encoder \
         surgery_raw_onestage_emateacher_seed2_encoder surgery_raw_onestage_allblocks_seed2_encoder surgery_raw_onestage_nospd_seed2_encoder \
         surgery_raw_onestage_emateacher_seed3_encoder surgery_raw_onestage_allblocks_seed3_encoder surgery_raw_onestage_nospd_seed3_encoder; do
    until grep -qhE "train $A exit [0-9]+" logs/l7_train_queue_*.log 2>/dev/null; do sleep 300; done
    if grep -qh "train $A exit 0" logs/l7_train_queue_*.log; then
        echo "== $(date '+%F %T') eval full vjepa_2_1_vitg_$A"
        CACHE_POLICY_ALL=1 bash scripts/heldout_video_eval.sh 20 anonymousML123/factorjepa-outputs outputs/poc/vjepa_2_1_vitg_1B/train \
            data/heldout_video_local outputs/heldout_video/probe_action outputs/heldout_video ckpt_lease_ev configs/model/vjepa2_1_vitg.yaml \
            "vjepa_2_1_vitg_${A}|m09c_${A}|m09c_ckpt_best.pt" 2>&1 | tee "logs/l7_eval_full_${A}_$(date +%Y%m%d_%H%M%S).log"
        echo "== $(date '+%F %T') eval full vjepa_2_1_vitg_$A exit ${PIPESTATUS[0]}"
    else
        echo "== $(date '+%F %T') SKIP eval $A: its training did not exit 0 (rerun the training, then this arm alone)"
    fi
done 2>&1 | tee logs/l7_eval_queue_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 4: results to HF (no-delete upload). WHERE: GPU box, after step 3 prints 9 "eval full ... exit 0" lines.
# The session then rescores Motion cosine on encoder features (src/utils/motion_cos_encoder_only.py, N32) and builds
# the paired comparison against one-stage RAW seeds 1 to 3 on the devbox CPU.
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
grep -h "eval full .* exit" logs/l7_eval_queue_*.log 2>&1 | tee logs/l7_eval_exits_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/hf_outputs.py upload-additive outputs/heldout_video 2>&1 | tee logs/upload_heldout_video_l7_$(date +%Y%m%d_%H%M%S).log
```
