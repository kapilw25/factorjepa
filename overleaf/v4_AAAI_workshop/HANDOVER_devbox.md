# 🧳 Handover: Mac chat → devbox (Sun Nov 29 2026, 12:17 PM PST)

Owner order (~12 PM PST): this chat moves from the MacBook to the CPU devbox `root@159.195.236.123` (repo at
`/workspace/factorjepa`, secrets in `/root/.repo_env`, never printed). Everything below is pushed to `main`.

## ⏰ Open deadlines (PST)

| 📄 Draft | ⏰ Due | 🚦 State |
|---|---|---|
| 👥 v3 Cog2Soc | Mon Nov 30, 3:59 AM | 🔴 RAW seeds pending; owner e-mails chairs |
| 📦 v4 Data2AgentEx | Tue Dec 1, 9 PM | 🟡 built, gates pass |
| 🔁 v5 Continual Causality | Wed Dec 2, 4:59 AM | 🟡 built; tell chairs about preprint |
| 🚗 v1 Human-Centric | Fri Dec 25, 8:59 PM | 🟢 built |

## 🖥️ GPU box (vast.ai, keeps running)

- SSH: `ssh -o BatchMode=yes -p 29615 fj@162.43.170.108` (repo `/home/fj/factorjepa`, venv `venv_walkindia`).
- ⚠️ Until the owner adds the devbox key (`devbox-netcup`) to the vast.ai account, only the Mac key gets in.
- tmux sessions: `fj_queue` (GPU queue, `src/utils/gpu_queue.py`, jobs `logs/gpu_queue_jobs.txt`, done
  `logs/gpu_queue_done.txt`), `fj_watchdog` (15-min heartbeat `logs/gpu_heartbeat.log`, alerts
  `logs/gpu_watchdog_alerts.log`), plus one `train_*` / `eval_*` session for the running job.

| 🧩 Queue (in order) | 🚦 State |
|---|---|
| 🌱 RAW seed 2 retry, 16 workers (`train_raw23b`) | 🟡 training since 18:53 UTC, eval follows |
| 🌱 RAW seed 3, 9 workers (`train_raw33c`) | ⏳ next |
| 🌱 RAW seed 2 fallback, 9 workers (`train_raw23c`) | ⏳ skips itself if `eval_raw23b` exits 0 |
| 🌱 LoRA seeds 2, 3 (`train_lora23`, `train_lora33`) | ⏳ after RAW |

- Why the RAW runs use fewer workers: `train_raw23` and `train_raw33` (24 workers) both died ~4 min into stage 0 on
  `unable to allocate shared memory ... No space left on device`: the head-only stage uses ~24% VRAM, AdaptiveBatch
  keeps growing the batch, and 24 DataLoader workers overflow the 62 GB `/dev/shm`. `NGPU_CONCURRENCY=2` gives 16
  workers, `=3` gives 9; the recipe is unchanged.
- RAM disk: `/dev/shm/fj_ckpts/vjepa2_1_vitg_384.pt` (base checkpoint, read at finalize) stays; the m09a init now
  lives on disk; `/dev/shm/fj_western` was deleted (Western eval done, on HF).
- Box helper scripts (in `/home/fj/factorjepa/data/heldout_video/`): `rv_run.sh`, `rv_upload_free.sh`,
  `free_old_anchors_arm.py <arm dir>` (frees superseded resume anchors, keeps newest), `seed_means.py <arms...>`
  (held-out means), `queue_raw_seeds.py`, `requeue_raw2.py`, `requeue_raw_9w.py`, `shm_relief.sh`.

### 🚗 Road-user forecasting probe (Human-Centric, owner pick C; queued Mon Nov 30 2026 ~8:50 PM PST, lines 139-141)

```bash
# GPU box shell, in /home/fj/factorjepa. The three lines below were appended to logs/gpu_queue_jobs.txt;
# fj_queue runs them in order and each job's own logs land in logs/road_user_forecast_*.log.
# 1) m10 masks for the 1,171 held-out test clips that still lack one (2 shards x 11 GB, about 1.15 h)
# forecast_masks|EVAL_FRAME_CACHE_DIR=/dev/shm/fj_frame_cache_heldout bash scripts/road_user_forecast_eval.sh MASKS 22 11 anonymousML123/factorjepa-outputs outputs/poc/vjepa_2_1_vitg_1B/train data/heldout_video_local outputs/heldout_video/probe_action outputs/heldout_video/road_user_forecast ckpt_lease_forecast configs/model/vjepa2_1_vitg.yaml configs/train/surgery_3stage_DI_diheavy_encoder.yaml configs/eval/road_user_forecast.yaml data/full_local/tags.json
# 2) wait until step 1 has an EXIT line
# wait_forecast_masks|until grep -qE "^EXIT [0-9]+ forecast_masks " logs/gpu_queue_done.txt; do sleep 60; done
# 3) features + 5-fold probes for 5 arms, then summary.json (22 GB cap, about 0.75-1.1 h); repairs missing masks itself
# eval_forecast|EVAL_FRAME_CACHE_DIR=/dev/shm/fj_frame_cache_heldout bash scripts/road_user_forecast_eval.sh POC 22 11 ... "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder|m09c_surgery_3stage_DI_diheavy_encoder|student_encoder.pt" "vjepa_2_1_vitg_surgery_raw_encoder|m09c_surgery_raw_encoder|student_encoder.pt" "vjepa_2_1_vitg_peft_lora_encoder|m09b_peft_lora_encoder|student_encoder.pt" "vjepa_2_1_vitg_pretrain_encoder|m09a_pretrain_encoder|student_encoder.pt" "vjepa_2_1_vitg_frozen||checkpoints/vjepa2_1_vitg_384.pt"
# (same 13 positional args as step 1 before the arm specs)
# watch progress live:
set -o pipefail; tail -f logs/road_user_forecast_m10_forecast_w0_*.log 2>&1 | tee logs/watch_forecast_$(date +%Y%m%d_%H%M%S).log
# result: outputs/heldout_video/road_user_forecast/summary.json, copy to overleaf/v4_AAAI_workshop/common/results/
```

## 📊 Results so far (1B, video-disjoint set, 1,702 clips)

| Run | Fut. L1 | Fwd. L1 | Mask sl. | Mot. cos |
|---|---|---|---|---|
| FactorJEPA seed 1 | 0.5875 | 0.6122 | 0.0510 | 0.0534 |
| FactorJEPA seed 2 | 0.5884 | 0.6133 | 0.0550 | 0.0490 |
| FactorJEPA seed 3 | 0.5897 | 0.6148 | 0.0524 | 0.0559 |
| FactorJEPA mean (SD) | 0.5885 (0.0011) | 0.6134 (0.0013) | 0.0528 (0.0020) | 0.0528 (0.0035) |
| RAW seed 1 | 0.5849 | 0.6091 | 0.0523 | 0.0656 |

⚠️ FactorJEPA's 3-seed Mask-ratio mean (0.0528) is above RAW seed 1 (0.0523). The drafts' 1B sentence "Ours keeps a
flatter Mask-ratio slope than RAW" rests on seed 1. When the RAW seeds land: if RAW's mean is also near 0.0528, the
1B masking edge is run noise and the 1B masking sentences need softening (owner reviews the wording first).

## ▶️ Next steps

1. Each RAW eval that finishes (`EXIT 0 eval_raw23b` / `eval_raw33c` / `eval_raw23c` in the done file): run
   `python3 -I data/heldout_video/seed_means.py surgery_raw_encoder surgery_raw_seed2_encoder surgery_raw_seed3_encoder`
   on the box, fill the RAW rows in `make_previews.py` (this folder), run it from `overleaf/v4_AAAI_workshop`, then
   `latexmk -pdf` in each `preview_*_skeleton`, push, and report the RAW mean vs FactorJEPA's 0.0528 to the owner.
2. Then the owner's call on the 1B masking wording in all four drafts (shared text in `common/sec_eval.tex`).
3. Owner-only: e-mail the Cog2Soc chairs ([draft](v3_Cog2Soc_fixes/email_chairs_concurrent.md)), recruit 3 raters
   for the label check, new Gmail app password for watchdog e-mails, run `publish_research_skills.sh`, tell the
   Continual chairs about the preprint, and say "buttons on" for AskUserQuestion when back (buttons are on now).

## 🔁 Restart the 15-minute watchdog chat check on the devbox

The Mac chat ran a session cron (every 15 min at :09/:24/:39/:54) that: ssh-checks the box (`nvidia-smi`, `tmux ls`,
`df -h / /dev/shm`, last heartbeat, last 3 alerts, last 3 queue EXIT lines, `fj_watchdog` alive), sends a push
notification with the newest heartbeat, frees superseded anchors of the running arm with `free_old_anchors_arm.py`
when the disk is under 15 GB, copies `logs/` back with scp, and pushes finished draft work after a clean
`build_all.py`. Re-create it on the devbox with `/loop` or CronCreate using the same steps, once the devbox key can
reach the GPU box; local paths become `/workspace/factorjepa`. The box's own `fj_watchdog` keeps writing heartbeats
and alerts regardless.
