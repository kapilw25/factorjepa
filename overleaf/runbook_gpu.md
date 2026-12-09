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
