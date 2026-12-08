# 🧠 Retention on V-JEPA 2.1's pretraining distribution: Kinetics-700 clips (Mon Dec 7 2026)

Builder `src/utils/retention_ref.py`, config `configs/retention_ref.yaml`. The clip pipeline, motion labels and eval are the Western ones (G1 in [runbook_gpu.md](runbook_gpu.md)).

## 🛠️ Step 0: code, checkpoints, inputs

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa (the old box was /home/fj/factorjepa). CPU only.
# The devbox changes (retention_ref.py, the kinetics block in m01 / config.py / western_ref.py pack, the frozen
# arm in heldout_video_eval.sh) must be pushed first; git log must show that commit.
set -o pipefail
mkdir -p logs
cd /root/factorjepa && git pull -q 2>&1 | tee logs/retention_git_pull_$(date +%Y%m%d_%H%M%S).log
git log --oneline -1 2>&1 | tee logs/retention_git_head_$(date +%Y%m%d_%H%M%S).log
# Frozen 1B base checkpoint (encoder + predictor, ~14 GB); idempotent, skips a finished file.
python -u src/utils/download_checkpoints.py --registry configs/checkpoints_download.yaml --group trainable \
    --dest checkpoints 2>&1 | tee logs/retention_base_ckpt_$(date +%Y%m%d_%H%M%S).log
# Motion-class edges of the Indian held-out set, reused for the Kinetics labels (same as the Western run).
{ test -f data/heldout_video/class_edges.json && echo PRESENT || python -u src/utils/hf_outputs.py download-data \
    data/heldout_video; } 2>&1 | tee logs/retention_heldout_edges_$(date +%Y%m%d_%H%M%S).log
ls -l data/heldout_video/class_edges.json checkpoints/vjepa2_1_vitg_384.pt 2>&1 | tee logs/retention_inputs_$(date +%Y%m%d_%H%M%S).log
# Data-prep venv (yt-dlp + deno). Build it only when this prints MISSING.
{ test -x venv_dataprep/bin/yt-dlp && echo PRESENT || echo MISSING; } 2>&1 | tee logs/retention_dataprep_venv_$(date +%Y%m%d_%H%M%S).log
# ./setup_env_uv.sh --data-prep-min venv_dataprep 2>&1 | tee logs/setup_dataprep_$(date +%Y%m%d_%H%M%S).log
```

## 🎬 Step 1: Kinetics sources json, download, cut, pack (CPU, ~30 to 45 min)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa. CPU only.
# fetch: the official DeepMind Kinetics-700 annotation tarball into its own directory, validate.csv extracted.
# build: 400 classes x 1 validation clip, seed 2603, 10 s CSV windows -> data/retention_ref/kinetics_sources.json.
# Devbox build (Mon Dec 7, 7:28 PM PST): 400 candidates over 400 classes, validate.csv sha256 d02c59ab...;
# DeepMind regenerates the tarball, so a different sha256 here only changes a few per-class draws.
set -o pipefail
venv_dataprep/bin/python -I -u src/utils/retention_ref.py fetch --config configs/retention_ref.yaml \
    --download-dir data/retention_ref/k700_download 2>&1 | tee logs/retention_fetch_$(date +%Y%m%d_%H%M%S).log
venv_dataprep/bin/python -I -u src/utils/retention_ref.py build --config configs/retention_ref.yaml \
    --csv data/retention_ref/k700_download/kinetics700/validate.csv --out data/retention_ref/kinetics_sources.json \
    2>&1 | tee logs/retention_build_$(date +%Y%m%d_%H%M%S).log
# m01 (4 workers, 300 s x 2 attempts per 10 s window) + m02 (4 shards) + pack (50 clips per shard) + free.
# Removed YouTube videos only count as m01 "Failed"; the run goes on. Re-running resumes.
# CPUS: narrow the list if a training shares the box.
CPUS=0-$(( $(nproc) - 1 ))
bash scripts/western_ref_prep.sh venv_dataprep configs/retention_ref.yaml data/retention_ref /dev/shm/fj_retention 50 \
    "$CPUS" 2>&1 | tee logs/retention_ref_prep_$(date +%Y%m%d_%H%M%S).log
# Pass = "packed N clips from M videos" with M >= 250 (and READY in the local dir).
grep -h -E "Downloaded:|Failed:|packed .* clips" logs/m01_download_retention_*.log logs/retention_ref_prep_*.log \
    2>&1 | tee logs/retention_prep_summary_$(date +%Y%m%d_%H%M%S).log
```

## 🌊 Step 2: RAFT motion features and motion labels (GPU, ~30 min, most of it RAFT compile)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, eval venv active.
# Same flags as the Sun Nov 29 Western run (logs/box_fj_sync/western_motion_20261129_051222.log): m04d --FULL,
# m04e --POC with every clip in the test split and the held-out class edges (classes outside the 11 are dropped).
set -o pipefail
python -u src/m04d_motion_features.py --FULL --subset data/retention_ref/retention_ref.json \
    --local-data /dev/shm/fj_retention/retention_ref_local --output-dir data/retention_ref/m04d_motion_features \
    --cache-policy 1 --no-wandb 2>&1 | tee logs/retention_m04d_$(date +%Y%m%d_%H%M%S).log
python -u src/m04e_action_labels.py --POC --eval-subset data/retention_ref/retention_ref.json \
    --motion-features data/retention_ref/m04d_motion_features/motion_features.npy \
    --output-root outputs/retention_ref/probe_action --probe-split test-all \
    --class-edges data/heldout_video/class_edges.json --cache-policy 1 --no-wandb \
    2>&1 | tee logs/retention_m04e_$(date +%Y%m%d_%H%M%S).log
# Pass = "Loaded N labeled clips" with N >= 250; the dropped counts line says how many fell outside the 11 classes.
grep -h -E "Loaded .* labeled clips|kept .* clips, dropped" logs/retention_m04e_*.log \
    2>&1 | tee logs/retention_labels_summary_$(date +%Y%m%d_%H%M%S).log
```

## 📏 Step 3: eval, 4 saved 1B 10k arms plus the frozen encoder (GPU, ~1 h, one arm at a time)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, eval venv active. HF_TOKEN must be in the environment for the
# checkpoint lease (README: set -a; source .env; set +a). Same wrapper, cap and arm specs as the Sun Nov 29 Western
# eval (0.55 h per arm for 1,555 clips). The frozen spec has an empty HF dir: the local Meta checkpoint is scored with
# no lease and no motion_aux head (Motion cosine loads the same file).
set -o pipefail
bash scripts/heldout_video_eval.sh 22 anonymousML123/factorjepa-outputs outputs/poc/vjepa_2_1_vitg_1B/train \
    /dev/shm/fj_retention/retention_ref_local outputs/retention_ref/probe_action outputs/retention_ref \
    /dev/shm/fj_retention/ckpt_lease configs/model/vjepa2_1_vitg.yaml \
    "vjepa_2_1_vitg_pretrain_encoder|m09a_pretrain_encoder|m09a_ckpt_best.pt" \
    "vjepa_2_1_vitg_surgery_raw_encoder|m09c_surgery_raw_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder|m09c_surgery_3stage_DI_diheavy_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_peft_lora_encoder|m09b_peft_lora_encoder|m09c_ckpt_best.pt" \
    "vjepa_2_1_vitg_frozen||checkpoints/vjepa2_1_vitg_384.pt" \
    2>&1 | tee logs/retention_eval_$(date +%Y%m%d_%H%M%S).log
# Pass = "all arms done" and one per-clip file per arm and metric.
ls outputs/retention_ref/probe_future_mse/ outputs/retention_ref/predictor_temporal/ outputs/retention_ref/probe_motion_cos/ \
    2>&1 | tee logs/retention_eval_outputs_$(date +%Y%m%d_%H%M%S).log
```

## ☁️ Step 4: results to HF (no-delete upload)

```bash
# WHERE: GPU box, repo root /root/factorjepa, after step 3 prints "all arms done". The session then builds the paired
# comparison on the devbox CPU (src/utils/paired_ladder.py, Motion cosine on encoder features only).
set -o pipefail
python -u src/utils/hf_outputs.py upload-additive data/retention_ref 2>&1 | tee logs/upload_retention_meta_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/hf_outputs.py upload-additive outputs/retention_ref 2>&1 | tee logs/upload_retention_outputs_$(date +%Y%m%d_%H%M%S).log
```
