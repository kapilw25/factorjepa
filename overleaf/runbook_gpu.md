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
# The session then builds the paired comparison on the devbox CPU (src/utils/paired_ladder.py, 8 arms).
set -o pipefail
python -u src/utils/hf_outputs.py upload-additive outputs/western_ref 2>&1 | tee logs/upload_western_ref_g1_$(date +%Y%m%d_%H%M%S).log
```
