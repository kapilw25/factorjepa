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
# Why and what passes: overleaf/v7_ICWM_2027/notes/g5_contssl_status.md. If an old June SANITY resume anchor of an arm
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

## 🧬 L6b: the ladder on a second model family, VideoMAE v2 ViT-g (living plan row G13; owner approved Sun Dec 27 2026, built the same day)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, venv_walkindia, HF_TOKEN from .env (run_train.sh's EXIT trap
# uploads every POC arm; the eval leases checkpoints from HF).
# Plan row L6b. Second family = VideoMAE v2 ViT-g (OpenGVLab; MAE pixel objective, UnlabeledHybrid-1M; 1.01B encoder,
# 224 px, patch 14, 40 blocks of width 1408 like the V-JEPA 2.1 ViT-g). Same 10k pool, same recipes as the 1B V-JEPA 2.1
# arms, 3 seeds each: plain continued pretraining, RAW, RAW plus the dispersion fix (lambda 100.0, the 1B pick, not
# re-swept), LoRA; plus the frozen row. Every merged config equals its 1B twin except the family lock and the names;
# what the backbone forces is listed in configs/model/videomae2_vitg.yaml. The big one: VideoMAE v2 ships no latent
# predictor, so the plain arm trains a FRESH V-JEPA 2.1 predictor with the encoder, and RAW, the fix and LoRA start from
# plain seed 1 (configs/arm_registry.yaml init_arm), as the 1B twins start from the 1B plain arm.
# Licence: the release is CC-BY-NC-4.0, so the 12 trained VideoMAE arms uploaded to HF are CC-BY-NC-4.0 too.
# CPU proof: tests/test_l6b_videomae.py, 14/14 pass (tiny encoder; the real 4.1 GB weights are first read in step 1).
# GPU-h ESTIMATE (overleaf/run_times.json, measured on the 1B V-JEPA 2.1 ViT-g; scaled by parameter count, 1.01B vs
# about 1.0B, so x1): 12 trainings x 4.39 h = 52.7 h, 12 held-out evals x 0.55 h = 6.6 h, frozen Motion cosine and
# 4 SANITY runs about 0.6 h: about 60 GPU-h, 2.5 days on one GPU. VideoMAE sees 2,048 tokens per clip against
# V-JEPA's 4,608, so the real time may be lower; not measured yet.
# One training per host at a time (L7: two trainings OOM the host): a second GPU box, or this box after L7.
set -o pipefail
cd /root/factorjepa && git pull -q && git log --oneline -1
source venv_walkindia/bin/activate
set -a; source .env; set +a
mkdir -p logs

# Step 0: inputs. Every line must say PRESENT. MISSING 10k data -> bash scripts/setup_new_box.sh --profile train-10k --skip-env;
# MISSING held-out clips or labels -> bash scripts/setup_new_box.sh --profile eval-heldout --skip-env (each with its own tee log).
for F in data/eval_10k_local/eval_10k.json data/eval_10k_local/m11_factor_datasets data/eval_10k_local/tags.json \
         data/eval_10k_local/m04d_motion_features/motion_features.npy \
         data/heldout_video_local/manifest.json outputs/heldout_video/probe_action/action_labels.json; do
    if [ -e "$F" ]; then echo "PRESENT $F"; else echo "MISSING $F"; fi
done 2>&1 | tee logs/l6b_inputs_$(date +%Y%m%d_%H%M%S).log
# The VideoMAE arms read their train / val / test split from the SAME action labels as the 1B arms: copy the 1B file
# into the VideoMAE backbone folder (run_train.sh would rebuild it with m04e otherwise). NO SOURCE -> run_train.sh builds it.
L1B=outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action/action_labels.json
LVM=outputs/poc/videomae_2_vitg_1B/eval/eval_10k/probe_action
if [ -f "$L1B" ]; then mkdir -p "$LVM" && cp -n "$L1B" "$LVM/"; echo "labels: $(ls -l "$LVM/action_labels.json")"; else echo "NO SOURCE $L1B"; fi \
    2>&1 | tee logs/l6b_labels_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 1: the weights. WHERE: GPU box, /root/factorjepa, CPU and network only (~10 min, ~8.2 GB disk: 4.1 GB release +
# 4.0 GB converted). Repo, pinned revision and file come from configs/model/videomae2_vitg.yaml (source block).
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
python -u src/utils/videomae_v2.py download --model-config configs/model/videomae2_vitg.yaml \
    --dest checkpoints/videomae2_vitg_release 2>&1 | tee logs/l6b_download_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/videomae_v2.py convert --model-config configs/model/videomae2_vitg.yaml \
    --safetensors checkpoints/videomae2_vitg_release/model.safetensors --out checkpoints/videomae2_vitg_224.pt \
    2>&1 | tee logs/l6b_convert_$(date +%Y%m%d_%H%M%S).log
# Pass = "Saved checkpoints/videomae2_vitg_224.pt: 530 encoder tensors (1.012B params), 6 fresh (...), 58 MAE-decoder tensors dropped"
```

```bash
# Step 2: the smallest SANITY of each new trainer path on the real weights, plain first (the other three start from
# its SANITY checkpoint through init_arm). A few minutes each. WHERE: GPU box, tmux, /root/factorjepa, nothing else
# training from this checkout: a SANITY rewrites data/eval_10k_local/*_split.json, and every POC run of step 3
# rebuilds them before it builds its pool.
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
for A in pretrain_videomae_encoder surgery_raw_videomae_encoder surgery_raw_dispersion_videomae_encoder peft_lora_videomae_encoder; do
    echo "== $(date '+%F %T') SANITY $A"
    BACKBONE=videomae_2_vitg CACHE_POLICY_ALL=1 ./scripts/run_train.sh "$A" --SANITY 2>&1 | tee "logs/l6b_sanity_${A}_$(date +%Y%m%d_%H%M%S).log"
    echo "== $(date '+%F %T') SANITY $A exit ${PIPESTATUS[0]}"
done 2>&1 | tee logs/l6b_sanity_queue_$(date +%Y%m%d_%H%M%S).log
# Pass = 4 "exit 0" lines, and in the logs: "family videomae_v2", "Predictor: FRESH init", "(530/530 keys = 100%)",
# "TRAINING COMPLETE" (plain), "Trainable prefix: 3/40 blocks" and "SURGERY COMPLETE" (RAW), "[G15] D_start=" (fix),
# "PEFT: LoRA r=16" (LoRA)
grep -h -E "SANITY .* exit|family videomae_v2|Predictor: FRESH init|530/530 keys|TRAINING COMPLETE|Trainable prefix: 3/40|SURGERY COMPLETE|\[G15\] D_start=|PEFT: LoRA" \
    logs/l6b_sanity_*_encoder_*.log logs/l6b_sanity_queue_*.log 2>&1 | tee logs/l6b_sanity_check_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 3: the 12 POC trainings, one at a time, about 53 GPU-h (estimate). WHERE: GPU box, tmux (e.g. tmux new -s l6btrain),
# /root/factorjepa. Seed 1 of all four first (plain first: the others start from it), then seeds 2, then seeds 3. A failed
# run does not stop the loop (rerun it alone; CACHE_POLICY_ALL=1 resumes from its last anchor), except plain seed 1:
# 9 arms start from it, so the queue stops there.
# Pass per run = "train <arm> exit 0" and its checkpoint on HF under outputs/poc/videomae_2_vitg_1B/train/<registry dir>.
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
for A in pretrain_videomae_encoder surgery_raw_videomae_encoder surgery_raw_dispersion_videomae_encoder peft_lora_videomae_encoder \
         pretrain_videomae_seed2_encoder surgery_raw_videomae_seed2_encoder surgery_raw_dispersion_videomae_seed2_encoder peft_lora_videomae_seed2_encoder \
         pretrain_videomae_seed3_encoder surgery_raw_videomae_seed3_encoder surgery_raw_dispersion_videomae_seed3_encoder peft_lora_videomae_seed3_encoder; do
    echo "== $(date '+%F %T') train $A"
    BACKBONE=videomae_2_vitg CACHE_POLICY_ALL=1 ./scripts/run_train.sh "$A" --POC 2>&1 | tee "logs/l6b_train_${A}_$(date +%Y%m%d_%H%M%S).log"
    RC=${PIPESTATUS[0]}
    echo "== $(date '+%F %T') train $A exit $RC"
    if [ "$A" = pretrain_videomae_encoder ] && [ "$RC" != 0 ]; then echo "== STOP: plain seed 1 failed; the other arms start from it"; break; fi
done 2>&1 | tee logs/l6b_train_queue_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 4: held-out evaluation on the 1,702 unseen-video clips, the way the 1B arms were scored (heldout plan: Future-frame
# L1, Forward L1, Mask-ratio slope, Motion cosine), 20 GB cap, checkpoints leased from HF, decode at 224 px (the model
# yaml). WHERE: GPU box, a second tmux (e.g. tmux new -s l6beval), /root/factorjepa; can start right after step 3 starts.
# 4a frozen row: VideoMAE v2 has no latent predictor, so the frozen row gets Motion cosine (and, on the CPU later, the
# dispersion) only; the predictor rows of the ladder compare with the plain arm. About 0.1 GPU-h (estimate).
# 4b each trained arm waits for its "train <arm> exit" line in step 3's queue log, skipped (SKIP line) when it did not
# exit 0. About 6.6 GPU-h (estimate, 0.55 h per arm).
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
V=videomae_2_vitg_frozen
FJ_GPU_MEM_GB=20 python -u src/m12b_motion_cos.py --POC --stage features --encoder "$V" --encoder-ckpt checkpoints/videomae2_vitg_224.pt \
    --action-probe-root outputs/heldout_video/probe_action --local-data data/heldout_video_local \
    --output-root outputs/heldout_video/probe_motion_cos --num-frames 16 --no-share-features --cache-policy 1 --no-wandb \
    2>&1 | tee logs/l6b_eval_frozen_m12b_features_$(date +%Y%m%d_%H%M%S).log
python -u src/m12b_motion_cos.py --POC --stage cosine --encoder "$V" --action-probe-root outputs/heldout_video/probe_action \
    --output-root outputs/heldout_video/probe_motion_cos --cache-policy 1 --no-wandb \
    2>&1 | tee logs/l6b_eval_frozen_m12b_cosine_$(date +%Y%m%d_%H%M%S).log
for A in pretrain_videomae_encoder surgery_raw_videomae_encoder surgery_raw_dispersion_videomae_encoder peft_lora_videomae_encoder \
         pretrain_videomae_seed2_encoder surgery_raw_videomae_seed2_encoder surgery_raw_dispersion_videomae_seed2_encoder peft_lora_videomae_seed2_encoder \
         pretrain_videomae_seed3_encoder surgery_raw_videomae_seed3_encoder surgery_raw_dispersion_videomae_seed3_encoder peft_lora_videomae_seed3_encoder; do
    until grep -qhE "train $A exit [0-9]+|== STOP:" logs/l6b_train_queue_*.log 2>/dev/null; do sleep 300; done
    if grep -qh "train $A exit 0" logs/l6b_train_queue_*.log; then
        D=$(python src/utils/arm_registry.py dir-for "$A")
        case "$D" in m09a_*) C=m09a_ckpt_best.pt ;; *) C=m09c_ckpt_best.pt ;; esac
        echo "== $(date '+%F %T') eval videomae_2_vitg_$A"
        CACHE_POLICY_ALL=1 bash scripts/heldout_video_eval.sh 20 anonymousML123/factorjepa-outputs outputs/poc/videomae_2_vitg_1B/train \
            data/heldout_video_local outputs/heldout_video/probe_action outputs/heldout_video ckpt_lease_l6b configs/model/videomae2_vitg.yaml \
            "videomae_2_vitg_${A}|${D}|${C}" 2>&1 | tee "logs/l6b_eval_${A}_$(date +%Y%m%d_%H%M%S).log"
        echo "== $(date '+%F %T') eval videomae_2_vitg_$A exit ${PIPESTATUS[0]}"
    else
        echo "== $(date '+%F %T') SKIP eval $A: its training did not exit 0 (rerun the training, then this arm alone)"
    fi
done 2>&1 | tee logs/l6b_eval_queue_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 5: results to HF (no-delete upload). WHERE: GPU box, after step 4 prints 12 "eval videomae_2_vitg_... exit 0" lines.
# The session then rescores Motion cosine on encoder features (src/utils/motion_cos_encoder_only.py, N32), computes the
# dispersion from the m12b pooled features, and builds the paired ladder (src/utils/paired_ladder.py, --arm-prefix
# videomae_2_vitg_) on the devbox CPU.
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
grep -h "eval videomae_2_vitg_.* exit\|SKIP eval" logs/l6b_eval_queue_*.log 2>&1 | tee logs/l6b_eval_exits_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/hf_outputs.py upload-additive outputs/heldout_video 2>&1 | tee logs/upload_heldout_video_l6b_$(date +%Y%m%d_%H%M%S).log
```

## 🩹 L9b: the dispersion fix's 8 unscored coherence rows (living plan row G15; owner approved Sun Dec 27 2026)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, venv_walkindia, HF_TOKEN from .env. Eval only, no training.
# Plan task L9b, G15 pass rule (ii). RAW plus the dispersion fix (m09g, seeds 1 to 3, trained Dec 9 to 11, checkpoints on
# HF) was scored on unseen videos only for Future-frame L1, Forward L1, Mask-ratio slope, Motion cosine and L1 vs delta t.
# The coherence rows the pass rule compares (frozen against adapted) exist for frozen and RAW seed 1 on the 1B 10k test
# clips (1,825 clips, outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k), written by run_eval.sh --POC:
#   temporal order, pace, arrow of time, TCC tau, TCC cycle error   m12f, Stage 8c
#   action top-1                                                    m12a, Stages 2 (features) and 3 (probe)
#   exposure bias, rollout drift                                    m12e, Stage 8b (--metric all also gives L1 vs delta t
#                                                                   on these clips, the 9th coherence row)
# This block runs those stages for the 3 fix arms with the same command and settings as the other 1B 10k arms.
# Code fix (Dec 27 2026): run_eval.sh's predictor-checkpoint resolver had no m09g case, so Stages 8 and 8b skipped
# these arms with only a warning. CPU proof: tests/test_l9b_fix_coherence_eval.py.
# GPU-h ESTIMATE (overleaf/run_times.json, 0.55 h per held-out eval per arm): 3 x 0.55 = 1.7, about 2 GPU-h. This pass
# also trains the action probe and the 3 temporal heads on the 10k training clips, which the held-out eval never ran,
# so it can take longer; not measured.
# Run it on a GPU that no training uses: every stage sizes its batches (and m12f its TCC pair chunks) from the free
# VRAM when it starts, so a training beside it can run out of memory.
set -o pipefail
cd /root/factorjepa && git pull -q && git log --oneline -1
source venv_walkindia/bin/activate
set -a; source .env; set +a
mkdir -p logs

# Step 0: inputs. Every line must say PRESENT, and the GPU list must show no training process.
# MISSING data or base checkpoint -> bash scripts/setup_new_box.sh --profile train-10k --skip-env (own tee log);
# MISSING action_labels.json -> step 1a; MISSING checkpoint files -> step 1b.
for F in data/eval_10k_local/eval_10k.json data/eval_10k_local/m04d_motion_features/motion_features.npy \
         checkpoints/vjepa2_1_vitg_384.pt outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action/action_labels.json; do
    if [ -e "$F" ]; then echo "PRESENT $F"; else echo "MISSING $F"; fi
done 2>&1 | tee logs/l9b_inputs_$(date +%Y%m%d_%H%M%S).log
for D in m09g_surgery_raw_dispersion_encoder m09g_surgery_raw_dispersion_seed2_encoder m09g_surgery_raw_dispersion_seed3_encoder; do
    for F in student_encoder.pt m09c_ckpt_best.pt motion_aux_head.pt; do
        P=outputs/poc/vjepa_2_1_vitg_1B/train/$D/$F
        if [ -e "$P" ]; then echo "PRESENT $P"; else echo "MISSING $P"; fi
    done
done 2>&1 | tee logs/l9b_ckpts_$(date +%Y%m%d_%H%M%S).log
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1 | tee logs/l9b_gpu_apps_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 1, only for what step 0 printed MISSING. WHERE: GPU box, CPU and network only, /root/factorjepa.
# 1a: the probe root of the 1B 10k arms (6.8 GB, whole tree): its action_labels.json holds the train / val / test split
#     and motion classes frozen and RAW were scored with; Stage 1 is skipped in step 2, so it is never rebuilt.
# 1b: the 3 fix arm folders (whole trees; 8.3 + 30.5 + 8.3 GB, seed 2's folder also keeps its resume anchors).
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
python -u src/utils/hf_outputs.py download-data outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action \
    2>&1 | tee logs/l9b_download_probe_action_$(date +%Y%m%d_%H%M%S).log
for D in m09g_surgery_raw_dispersion_encoder m09g_surgery_raw_dispersion_seed2_encoder m09g_surgery_raw_dispersion_seed3_encoder; do
    python -u src/utils/hf_outputs.py download-data outputs/poc/vjepa_2_1_vitg_1B/train/$D 2>&1 | tee logs/l9b_download_${D}_$(date +%Y%m%d_%H%M%S).log
done
```

```bash
# Step 2: the eval, about 2 GPU-h (estimate). WHERE: GPU box, tmux (e.g. tmux new -s l9b), /root/factorjepa.
# One run_eval.sh per arm, so a failed arm does not stop the next (rerun it alone; CACHE_POLICY_ALL=1 keeps what is done).
# Stages run: 2 and 3 (action top-1), 8b (m12e, all 6 predictor metrics), 8c (m12f, temporal order, pace, arrow of time,
# TCC). Skipped: 1 (labels: the HF file of step 1a), 5, 6 and 8 (Motion cosine and Future-frame L1, scored on unseen
# videos already), 11 (taxonomy), and 4, 7, 9, 9b, 9c, 10, 12, 13 (cross-arm summaries; the session builds the paired
# intervals on the devbox CPU).
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
for A in surgery_raw_dispersion_encoder surgery_raw_dispersion_seed2_encoder surgery_raw_dispersion_seed3_encoder; do
    echo "== $(date '+%F %T') eval_10k vjepa_2_1_vitg_$A"
    ITER18_BACKBONE=vjepa_2_1_vitg EVAL_CORPUS=eval_10k CACHE_POLICY_ALL=1 PT_METRIC=all ET_METRIC=all \
    SKIP_STAGES=1,4,5,6,7,8,9,9b,9c,10,11,12,13 ./scripts/run_eval.sh --POC --encoders "vjepa_2_1_vitg_$A" \
        2>&1 | tee "logs/l9b_eval_10k_${A}_$(date +%Y%m%d_%H%M%S).log"
    echo "== $(date '+%F %T') eval_10k vjepa_2_1_vitg_$A exit ${PIPESTATUS[0]}"
done 2>&1 | tee logs/l9b_eval_queue_$(date +%Y%m%d_%H%M%S).log
```

```bash
# Step 3: check and upload (no-delete). WHERE: GPU box, after step 2 prints 3 "exit 0" lines.
# Pass = 27 files listed and no "No such file": per arm the action-probe predictions, the exposure bias, rollout drift
# and L1 vs delta t arrays, and the temporal order, pace, arrow of time, TCC tau and TCC cycle error arrays.
# The session then downloads them on the devbox and scores pass rule (ii): each coherence gap of the fix to frozen
# against RAW's gap, with video-clustered intervals.
set -o pipefail
cd /root/factorjepa && source venv_walkindia/bin/activate; set -a; source .env; set +a
E=outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k
for A in surgery_raw_dispersion_encoder surgery_raw_dispersion_seed2_encoder surgery_raw_dispersion_seed3_encoder; do
    V=vjepa_2_1_vitg_$A
    ls "$E/probe_action/$V/test_predictions.npy" \
       "$E/predictor_temporal/$V/per_clip_teacher_free.npy" "$E/predictor_temporal/$V/per_clip_rollout.npy" \
       "$E/predictor_temporal/$V/per_clip_tdist.npy" \
       "$E/encoder_temporal/$V/per_clip_tov.npy" "$E/encoder_temporal/$V/per_clip_pace.npy" \
       "$E/encoder_temporal/$V/per_clip_aot.npy" "$E/encoder_temporal/$V/per_clip_tcc_tau.npy" \
       "$E/encoder_temporal/$V/per_clip_tcc_cycle.npy"
done 2>&1 | tee logs/l9b_outputs_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/hf_outputs.py upload-additive "$E" 2>&1 | tee logs/upload_eval_10k_l9b_$(date +%Y%m%d_%H%M%S).log
```

## 🧮 CPU scoring of L7, L6b and L9b

```bash
# WHERE: any CPU machine with the outputs/ tree (the GPU box ran L7 and L6b; the devbox ran L9b). Repo root, a venv
# with numpy, scipy, yaml. L7 and L6b reuse the M1 seed tool and the M2 contraction tool; L9b scores part (ii).
set -o pipefail
# L7: one part of one-stage RAW off at a time, three seeds each, on the 1,702 unseen-video clips
S=surgery_raw_onestage
python -u src/utils/variance_split.py --root outputs/heldout_video --arm-prefix vjepa_2_1_vitg_ \
  --family plain=pretrain_encoder,pretrain_encoder,pretrain_encoder \
  --family RAW=surgery_raw_encoder,surgery_raw_seed2_encoder,surgery_raw_seed3_encoder \
  --family RAW1stage=${S}_encoder,${S}_seed2_encoder,${S}_seed3_encoder \
  --family EMAteacher=${S}_emateacher_encoder,${S}_emateacher_seed2_encoder,${S}_emateacher_seed3_encoder \
  --family AllBlocks=${S}_allblocks_encoder,${S}_allblocks_seed2_encoder,${S}_allblocks_seed3_encoder \
  --family NoSPD=${S}_nospd_encoder,${S}_nospd_seed2_encoder,${S}_nospd_seed3_encoder \
  --pairs plain:RAW1stage plain:EMAteacher plain:AllBlocks plain:NoSPD RAW1stage:EMAteacher RAW1stage:AllBlocks RAW1stage:NoSPD plain:RAW \
  --metric future=probe_future_mse/{arm}/per_clip_mse.npy:probe_future_mse/{arm}/clip_keys.npy:lower \
  --metric forward=predictor_temporal/{arm}/per_clip_causal.npy:predictor_temporal/{arm}/clip_keys_causal.npy:lower \
  --metric maskratio=predictor_temporal/{arm}/per_clip_maskratio.npy:predictor_temporal/{arm}/clip_keys_maskratio.npy:lower \
  --seed-counts 3 5 10 --max-seeds 50 --out knowledge-base/results/l7_onestage_parts_1B10k_heldout.json \
  2>&1 | tee logs/l7_variance_split_$(date +%Y%m%d_%H%M%S).log
# L6b: the ladder on VideoMAE V2 g; plain = seed 1, the start of every other run (plain3 = its three seeds, a check)
P=videomae_2_vitg_; V=videomae_encoder
python -u src/utils/variance_split.py --root outputs/heldout_video --arm-prefix $P \
  --family plain=pretrain_$V,pretrain_$V,pretrain_$V \
  --family plain3=pretrain_$V,pretrain_videomae_seed2_encoder,pretrain_videomae_seed3_encoder \
  --family RAW=surgery_raw_$V,surgery_raw_videomae_seed2_encoder,surgery_raw_videomae_seed3_encoder \
  --family Fix=surgery_raw_dispersion_$V,surgery_raw_dispersion_videomae_seed2_encoder,surgery_raw_dispersion_videomae_seed3_encoder \
  --family LoRA=peft_lora_$V,peft_lora_videomae_seed2_encoder,peft_lora_videomae_seed3_encoder \
  --pairs plain:RAW plain:LoRA plain:Fix plain3:RAW plain3:LoRA RAW:Fix LoRA:RAW \
  --metric future=probe_future_mse/{arm}/per_clip_mse.npy:probe_future_mse/{arm}/clip_keys.npy:lower \
  --metric forward=predictor_temporal/{arm}/per_clip_causal.npy:predictor_temporal/{arm}/clip_keys_causal.npy:lower \
  --metric maskratio=predictor_temporal/{arm}/per_clip_maskratio.npy:predictor_temporal/{arm}/clip_keys_maskratio.npy:lower \
  --seed-counts 3 5 10 --max-seeds 50 --out knowledge-base/results/l6b_videomae_ladder_1B10k_heldout.json \
  2>&1 | tee logs/l6b_variance_split_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/contraction_tests.py --root outputs/heldout_video --arm-prefix $P \
  --family plain=pretrain_$V \
  --family RAW=surgery_raw_$V,surgery_raw_videomae_seed2_encoder,surgery_raw_videomae_seed3_encoder \
  --family Fix=surgery_raw_dispersion_$V,surgery_raw_dispersion_videomae_seed2_encoder,surgery_raw_dispersion_videomae_seed3_encoder \
  --family LoRA=peft_lora_$V,peft_lora_videomae_seed2_encoder,peft_lora_videomae_seed3_encoder \
  --pairs plain:RAW --c1-only-pairs plain:LoRA plain:Fix \
  --l1-metric future=probe_future_mse/{arm}/per_clip_mse.npy:probe_future_mse/{arm}/clip_keys.npy:lower \
  --l1-metric forward=predictor_temporal/{arm}/per_clip_causal.npy:predictor_temporal/{arm}/clip_keys_causal.npy:lower \
  --mcos-metric probe_motion_cos/{arm}/per_clip_motion_cos.npy:probe_motion_cos/{arm}/clip_keys_test.npy:higher \
  --pooled probe_motion_cos/{arm}/pooled_features_test.npy:probe_motion_cos/{arm}/clip_keys_test.npy \
  --action-labels outputs/heldout_video/probe_action/action_labels.json --model-config configs/model/videomae2_vitg.yaml \
  --motion-features data/full_local/m04d_motion_features/motion_features.npy \
  --motion-paths data/full_local/m04d_motion_features/motion_features.paths.npy \
  --motion-meta data/full_local/m04d_motion_features/motion_features.meta.json --motion-feature fg_mean_mag \
  --survive-min-held 1 --fail-below-held 1 --recompute-tol 1e-4 --workers 16 --boot-batch 200 \
  --prereg knowledge-base/results/m2v2_preregistration.json \
  --scale-label "VideoMAE V2 g 1B 10k arms, seeds 1 to 3 (plain: seed 1, the start of every other run), on the 1,702 unseen-video clips" \
  --out knowledge-base/results/l6b_videomae_m2v2_heldout.json 2>&1 | tee logs/l6b_contraction_$(date +%Y%m%d_%H%M%S).log
# L9b: part (ii) of the preregistered fix, nine coherence rows on the 1B 10k test clips (frozen and RAW seed 1 from HF)
python -u src/utils/fix_coherence_rows.py --root outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k \
  --config configs/eval/fix_coherence_rows.yaml --out knowledge-base/results/l9b_fix_coherence_1B10k.json \
  2>&1 | tee logs/l9b_fix_coherence_$(date +%Y%m%d_%H%M%S).log
```
