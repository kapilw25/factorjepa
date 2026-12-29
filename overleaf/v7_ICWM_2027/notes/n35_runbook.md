```bash
# ===== N35 runbook: BDD100K and nuScenes measured by the DENSEWORLD-115k pipeline =====
# Plan row N35 (owner pick Wed Dec 23 2026). Goal: occlusion and interaction pressure on scene-matched BDD100K and
# nuScenes clips with OUR pipeline (m02 cut, m04 tagger, m10 Grounding DINO + SAM 3, density_axes.py thresholds), each
# reference set on its own, and Figure 3 redrawn with 3 series (DENSEWORLD-115k, BDD100K, nuScenes) + 2 new panels.
# Answers the review point "Those measurements do not establish ... higher occlusion pressure, interaction pressure".
#
# WHERE each step runs (label on every block):
#   [owner's machine]  downloads that need your BDD100K / nuScenes accounts (any shell where you are logged in;
#                      downloading straight onto the devbox skips the copy in step 3)
#   [devbox]           /workspace/factorjepa on this CPU box (12 cores, ~210 GB free, 31 GB RAM): convert, m02 cut,
#                      pack, density_axes.py measure, figure
#   [GPU box]          m04 tagger + m10 segmentation (+ the small select step between them, to save two copies)
#
# Code: src/utils/driving_ref.py (prepare-bdd100k, prepare-nuscenes, pack, select), configs/driving_ref.yaml,
# src/utils/fig_denseworld_vs_bdd_nuscenes.py, src/m04_vlm_tag.py --output-dir, src/utils/density_axes.py
# --dataset-name / --published-comparison. CPU test: tests/test_n35_driving_ref.py (41 checks incl. crop-dashboard, 47 s).
#
# Scene matching: the scene type of every series is the m04 tagger's (Qwen3-VL-8B, prompt v1.0), the definition
# DENSEWORLD-115k was split by. The tagger needs a GPU, so the CPU convert steps only apply a documented metadata
# pre-filter (BDD100K label timeofday = daytime; nuScenes description without the word "night").
# Match rule for all 3 series (configs/driving_ref.yaml match): scene_type in residential_lane, promenade, market,
# heritage_tourist, flyover_underpass, commercial; capture mode drive; tagger time_of_day day; at most 600 clips per
# scene type per reference set.
#
# Sizes (as printed on the official pages; nuScenes in GiB from the AWS Open Data bucket listing, since the
# nuscenes.org download page shows sizes only after login):
#   BDD100K   bdd100k_labels.zip 107 MB, bdd100k_videos_train_00.zip 18 GB, bdd100k_videos_train_01.zip 18 GB
#   nuScenes  v1.0-trainval_meta.tgz 0.43, v1.0-trainval01..10_blobs_camera.tgz 16.38 15.38 15.46 16.60 13.83 13.48
#             14.96 15.59 17.98 25.45 (165.1 total, streamed; only CAM_FRONT is kept, about 28 GiB, estimate)
#             optional: v1.0-test_meta.tgz 0.07 + v1.0-test_blobs_camera.tgz 30.80 (150 more scenes, ~5 GiB kept)
# Clip yield (estimate): BDD100K 2 parts = ~2000 videos -> ~1060 daytime -> ~4200 clips; nuScenes 850 scenes (+150
# test) -> ~1400 (+250) daytime clips of 10-12 s; matched clips depend on the tagger, at most 3600 per set.
#
# ETA (ESTIMATES, not measured on these data):
#   downloads 36 GB + 197 GiB streamed       1.5 h at 50 MB/s, 3.5 h at 20 MB/s      [owner's machine]
#   convert + m02 cut + pack                 about 2.5 h                              [devbox]
#   m04 tagging ~5,700 clips                 about 75 min (1.33 clips/s measured on the 10k set, iter6)
#   m10 on the matched clips                 2 to 7 h (3.6 s/clip measured on 1k clips, iter8; 2,000 to 7,200 clips)
#   extract + measure + figure               about 5 min                              [devbox]
#   end to end                               about 8 to 15 h
#
# Licences: BDD100K (UC Regents, research / non-profit only) and nuScenes (CC BY-NC-SA 4.0 + Terms of Use). Do NOT
# upload the converted clips, shards or masks to a public HF repo; only the aggregate jsons go to knowledge-base/.
```

```bash
# ===== STEP 1 (run of Sun Dec 27 2026). BDD100K, 2,000 videos only | [GPU box] /root/factorjepa, no login =====
# The portal's Video Parts folder (bdd100k_videos_train_NN.zip) answers 404 since Dec 2026. The BDD100K server
# http://128.32.162.150/bdd100k/ ships bdd100k_labels.zip (190 MB: one record per video, 100k/<split>/<name>.json
# with the attributes of the frame at 10 s) and only the whole bdd100k_videos.zip (1.97 TB, 100,000 stored .mov,
# Accept-Ranges: bytes). src/utils/remote_zip.py reads the archive's central directory over HTTP Range requests
# (measured: 13.4 MiB in 3 requests, 5 s); plan-bdd100k applies the daytime pre-filter to the 70,000 train videos
# (36,800 pass; 28,028 night, 5,033 dawn/dusk, 139 undefined) and draws max_videos = 2,000 with the pipeline seed;
# extract fetches only those members (39.35 GB, CRC-checked, resumes; measured 42.5 min with 8 connections beside
# the nuScenes streams, ~15 MB/s, 6,698 requests, 0 retries). The .mov files are stored 720x1280 with a 90 degree
# display rotation; ffmpeg turns them upright in prepare-bdd100k (854x480). CPU test of the reader:
# tests/test_remote_zip.py (27 checks, ~9 s).
set -o pipefail; cd /root/factorjepa; source venv_walkindia/bin/activate; mkdir -p data/driving_ref/raw/bdd100k logs
curl -L --fail -sS -C - --retry 5 -o data/driving_ref/raw/bdd100k/bdd100k_labels.zip http://128.32.162.150/bdd100k/bdd100k_labels.zip \
    2>&1 | tee logs/n35_dl_bdd100k_labels_$(date +%Y%m%d_%H%M%S).log
unzip -n -q data/driving_ref/raw/bdd100k/bdd100k_labels.zip -d data/driving_ref/raw/bdd100k \
    2>&1 | tee logs/n35_unzip_bdd100k_labels_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/remote_zip.py list --config configs/driving_ref.yaml --key datasets.bdd100k.videos_zip \
    --out data/driving_ref/raw/bdd100k/videos_zip_index.json 2>&1 | tee logs/n35_bdd100k_zip_index_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/driving_ref.py plan-bdd100k --config configs/driving_ref.yaml \
    --index data/driving_ref/raw/bdd100k/videos_zip_index.json --labels data/driving_ref/raw/bdd100k/100k/train \
    --out data/driving_ref/raw/bdd100k/download_plan.json 2>&1 | tee logs/n35_plan_bdd100k_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/remote_zip.py extract --config configs/driving_ref.yaml --key datasets.bdd100k.videos_zip \
    --members data/driving_ref/raw/bdd100k/download_plan.json --out-dir data/driving_ref/raw/bdd100k \
    --summary-out data/driving_ref/raw/bdd100k/download_summary.json \
    2>&1 | tee logs/n35_bdd100k_zip_extract_$(date +%Y%m%d_%H%M%S).log
```

```bash
# ===== STEP 2. nuScenes download, CAM_FRONT only | [GPU box] (run of Dec 27 2026; no login needed) =====
# The AWS Open Data bucket s3://motional-nuscenes/public/v1.0/ (https://registry.opendata.aws/motional-nuscenes/)
# answers without login (checked Dec 27 2026: every file 200); the nuscenes.org page needs an account and the same
# Terms of Use. Run of Dec 27: on the GPU box into data/driving_ref/raw/nuscenes (replace ~/driving_raw below),
# trainval + test metas first, then the 11 camera blobs 6 at once (xargs -P 6 over the same curl | tar line; one
# stream gets ~13 MB/s, the box link ~110 MB/s in total).
# The camera blobs hold samples/ (2 Hz keyframes) and sweeps/ (the 12 Hz frames between them); each is streamed
# and only */CAM_FRONT/* is written to disk (the _keyframes archives are 2 Hz only: not enough for video).
set -o pipefail
NUS=https://motional-nuscenes.s3.amazonaws.com/public/v1.0
mkdir -p ~/driving_raw/nuscenes logs && curl -L --fail -o ~/driving_raw/nuscenes/v1.0-trainval_meta.tgz "$NUS/v1.0-trainval_meta.tgz" 2>&1 | tee logs/n35_dl_nuscenes_trainval_meta_$(date +%Y%m%d_%H%M%S).log
tar -xzf ~/driving_raw/nuscenes/v1.0-trainval_meta.tgz -C ~/driving_raw/nuscenes 2>&1 | tee logs/n35_untar_nuscenes_trainval_meta_$(date +%Y%m%d_%H%M%S).log
for P in 01 02 03 04 05 06 07 08 09 10; do
  { curl -L --fail -sS "$NUS/v1.0-trainval${P}_blobs_camera.tgz" | tar -xz -C ~/driving_raw/nuscenes --wildcards '*/CAM_FRONT/*'; } 2>&1 | tee logs/n35_dl_nuscenes_trainval${P}_camfront_$(date +%Y%m%d_%H%M%S).log
done
# optional: the 150 test scenes (31 GiB streamed); then pass --versions v1.0-trainval v1.0-test in step 4
curl -L --fail -o ~/driving_raw/nuscenes/v1.0-test_meta.tgz "$NUS/v1.0-test_meta.tgz" 2>&1 | tee logs/n35_dl_nuscenes_test_meta_$(date +%Y%m%d_%H%M%S).log
tar -xzf ~/driving_raw/nuscenes/v1.0-test_meta.tgz -C ~/driving_raw/nuscenes 2>&1 | tee logs/n35_untar_nuscenes_test_meta_$(date +%Y%m%d_%H%M%S).log
{ curl -L --fail -sS "$NUS/v1.0-test_blobs_camera.tgz" | tar -xz -C ~/driving_raw/nuscenes --wildcards '*/CAM_FRONT/*'; } 2>&1 | tee logs/n35_dl_nuscenes_test_camfront_$(date +%Y%m%d_%H%M%S).log
```

```bash
# ===== STEP 3. Copy to the devbox | [owner's machine] =====
# skip when steps 1-2 ran on the devbox straight into /workspace/factorjepa/data/driving_ref/raw
set -o pipefail
DEVBOX="<devbox ssh alias>"
rsync -avP ~/driving_raw/ "$DEVBOX":/workspace/factorjepa/data/driving_ref/raw/ 2>&1 | tee logs/n35_rsync_raw_to_devbox_$(date +%Y%m%d_%H%M%S).log
```

```bash
# ===== STEP 4. Convert to 480p source videos | [devbox] =====
set -o pipefail; cd /workspace/factorjepa
# one time: the CPU data-prep venv for m02 (scenedetect + opencv-headless; kept out of the GPU venv), ~2 min
./setup_env_uv.sh --data-prep-min venv_dataprep 2>&1 | tee logs/n35_setup_dataprep_$(date +%Y%m%d_%H%M%S).log
# unzip BDD100K (videos and the label jsons; ~10 min, 36 GB on disk)
for Z in data/driving_ref/raw/bdd100k/*.zip; do
  unzip -n -q "$Z" -d data/driving_ref/raw/bdd100k 2>&1 | tee logs/n35_unzip_$(basename "$Z" .zip)_$(date +%Y%m%d_%H%M%S).log
done
# BDD100K: daytime pre-filter on the image labels, then one 480p source video per kept video (frame rate kept),
# 8 ffmpeg processes at once (source_video.workers); about 45 min for ~1060 videos (estimate). Resumes.
/workspace/.venv_tools/bin/python -u src/utils/driving_ref.py prepare-bdd100k --config configs/driving_ref.yaml \
    --videos-root data/driving_ref/raw/bdd100k \
    --labels $(find data/driving_ref/raw/bdd100k -name 'bdd100k_labels_images_*.json' | sort) \
    --videos-out data/driving_ref/bdd100k/videos --sources-out data/driving_ref/bdd100k/sources.json \
    2>&1 | tee logs/n35_prepare_bdd100k_$(date +%Y%m%d_%H%M%S).log
# run of Dec 27 2026 (STEP 1 server layout; steps 4-5 on the GPU box with venv_walkindia, which has scenedetect
# 0.7.4, under nice -n 10 so the training's loaders keep priority): the videos sit under bdd100k/videos/100k/train/
# and the labels are the per-video record folder (all 2,000 extracted videos pass the same pre-filter again)
nice -n 10 python -u src/utils/driving_ref.py prepare-bdd100k --config configs/driving_ref.yaml \
    --videos-root data/driving_ref/raw/bdd100k/bdd100k/videos/100k --labels data/driving_ref/raw/bdd100k/100k/train \
    --videos-out data/driving_ref/bdd100k/videos --sources-out data/driving_ref/bdd100k/sources.json \
    2>&1 | tee logs/n35_prepare_bdd100k_$(date +%Y%m%d_%H%M%S).log
# measured Dec 27: ~0.22 videos/s with 8 ffmpeg beside the training (x264-bound, load ~70 on 20 cores), ~2.5 h
# Disk room (coordinator, Dec 27: keep >= 60 GB free for the L7 checkpoints): once a set is converted, prune-raw
# re-probes every converted video against sources.json (height, duration), refuses while any raw video was never
# converted, then deletes the raw inputs (BDD100K: the extracted videos_root, 39 GB; nuScenes: samples/, sweeps/
# and the meta .tgz, ~37 GB; the version tables stay). --cache-policy 2 authorizes the delete.
for D in bdd100k nuscenes; do
  python -u src/utils/driving_ref.py prune-raw --config configs/driving_ref.yaml --dataset $D \
      --sources data/driving_ref/$D/sources.json --videos-out data/driving_ref/$D/videos --cache-policy 2 \
      2>&1 | tee logs/n35_prune_raw_${D}_$(date +%Y%m%d_%H%M%S).log
done
# nuScenes: CAM_FRONT chain per scene (keyframes + sweeps, devkit order) -> 12 fps constant-rate 480p video;
# scenes whose frames are not on disk are skipped and counted; about 15 min (estimate). Drop v1.0-test when the
# optional test download of step 2 was skipped (a missing table fails loud).
/workspace/.venv_tools/bin/python -u src/utils/driving_ref.py prepare-nuscenes --config configs/driving_ref.yaml \
    --dataroot data/driving_ref/raw/nuscenes --versions v1.0-trainval v1.0-test \
    --videos-out data/driving_ref/nuscenes/videos --sources-out data/driving_ref/nuscenes/sources.json \
    2>&1 | tee logs/n35_prepare_nuscenes_$(date +%Y%m%d_%H%M%S).log
```

```bash
# ===== STEP 5. Cut with m02 (unchanged) and pack | [devbox] =====
set -o pipefail; cd /workspace/factorjepa
# m02 exactly as for DENSEWORLD-115k: PySceneDetect boundaries, greedy 4-10 s clips (a last piece under 4 s joins the
# clip before it, so up to 14 s), libx264 CRF 28. 4 shards at once per set; ~60 min BDD100K, ~15 min nuScenes (est.)
# (each shard needs at least one video: m02 --FULL waits for downloads while its shard is empty)
for D in bdd100k nuscenes; do
  for S in 0 1 2 3; do
    venv_dataprep/bin/python -u src/m02_scene_detect.py --FULL --input-json data/driving_ref/$D/sources.json \
        --videos-dir data/driving_ref/$D/videos --clips-dir data/driving_ref/$D/clips --poll-sec 5 --shard $S/4 \
        2>&1 | tee logs/n35_m02_${D}_s${S}_$(date +%Y%m%d_%H%M%S).log &
  done
  wait
done
# pack: m00d-layout shards + manifest.json (what m04 / m10 read), clips.csv (resampling cluster = BDD100K video,
# nuScenes log), all-clips subset, clip metadata. --cache-policy 2 only to repack over existing shards.
for D in bdd100k nuscenes; do
  /workspace/.venv_tools/bin/python -u src/utils/driving_ref.py pack --config configs/driving_ref.yaml --dataset $D \
      --sources data/driving_ref/$D/sources.json --clips-dir data/driving_ref/$D/clips \
      --local-data data/driving_ref/$D/local --clips-csv data/driving_ref/$D/clips.csv \
      --subset-out data/driving_ref/$D/all_clips.json --metadata-out data/driving_ref/$D/clips_meta.json \
      --cache-policy 1 2>&1 | tee logs/n35_pack_${D}_$(date +%Y%m%d_%H%M%S).log
done
# Disk room (run of Dec 27 on the GPU box): once a set is packed, prune-packed checks every shard member against its
# clip file (byte size) and the manifest against clips_meta.json, then deletes the source videos (BDD100K 33 GB,
# nuScenes 4.1 GB) and the loose clip .mp4 files; m04, m10, density_axes and the figure read only the shards,
# clips.csv and the metadata. m02's *.intervals.json stay. --cache-policy 2 authorizes the delete.
for D in bdd100k nuscenes; do
  python -u src/utils/driving_ref.py prune-packed --config configs/driving_ref.yaml --dataset $D \
      --sources data/driving_ref/$D/sources.json --videos-out data/driving_ref/$D/videos \
      --clips-dir data/driving_ref/$D/clips --local-data data/driving_ref/$D/local \
      --metadata data/driving_ref/$D/clips_meta.json --cache-policy 2 \
      2>&1 | tee logs/n35_prune_packed_${D}_$(date +%Y%m%d_%H%M%S).log
done
# push shards + metadata to the GPU box (~6 GB BDD100K, ~2 GB nuScenes, estimate). The code (this commit) must be
# pushed first and pulled there (step 6).
GPU="<gpu box ssh alias>"
for D in bdd100k nuscenes; do
  rsync -avP --relative data/driving_ref/./$D/local data/driving_ref/./$D/clips_meta.json data/driving_ref/./$D/clips.csv \
      "$GPU":/workspace/factorjepa/data/driving_ref/ 2>&1 | tee logs/n35_rsync_${D}_to_gpu_$(date +%Y%m%d_%H%M%S).log
done
```

```bash
# ===== STEP 6. Tag with m04, select, segment with m10 | [GPU box] =====
set -o pipefail; cd /workspace/factorjepa
git pull 2>&1 | tee logs/n35_git_pull_$(date +%Y%m%d_%H%M%S).log
# Run of Dec 27 2026 (GPU box /root/factorjepa, beside the 62 GB training of laneT): the steps below ran as lines of
# /root/lanes/laneG.txt (bash /root/lanes/lane_run.sh laneG in tmux laneG), nuScenes first, then BDD100K, m04 with
# --gpu-mem 28 (Qwen batch sized for 28 GB: up to 8 clips, ~22 GB est.; AdaptiveBatchSizer halves on OOM) and the
# Qwen attention from configs/pipeline.yaml vlm.attn_implementation (sdpa: this box's torch 2.16 cannot load the
# shipped flash-attn wheel). Owner rule: before each GPU step wait until >= 35 GB GPU memory is free and no
# evaluation runs, 3 checks 30 s apart:
ok=0; while [ $ok -lt 3 ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -ge 33379 ] && ! pgrep -f '^(bash (-[a-z ]+)?(\./)?scripts/(run_eval|heldout_video_eval)\.sh|([^ ]*/)?python[0-9.]* -u src/m1[23][a-z0-9_]*\.py)' > /dev/null; then ok=$((ok + 1)); else ok=0; fi
  [ $ok -lt 3 ] && sleep 30
done
# m04 SANITY first (64 clips into tags_sanity_qwen.json): the qwen backend has not run since iter6
venv_walkindia/bin/python -u src/m04_vlm_tag.py --model qwen --SANITY --local-data data/driving_ref/bdd100k/local \
    --output-dir data/driving_ref/bdd100k/m04_vlm_tag --no-wandb --cache-policy 1 \
    2>&1 | tee logs/n35_m04_sanity_bdd100k_$(date +%Y%m%d_%H%M%S).log
# m04 FULL on every packed clip, tags kept in their own folder (--output-dir), ~75 min for both sets (estimate)
for D in bdd100k nuscenes; do
  venv_walkindia/bin/python -u src/m04_vlm_tag.py --model qwen --FULL --local-data data/driving_ref/$D/local \
      --output-dir data/driving_ref/$D/m04_vlm_tag --no-wandb --cache-policy 1 \
      2>&1 | tee logs/n35_m04_full_${D}_$(date +%Y%m%d_%H%M%S).log
done
# select (CPU, seconds): merged tags.json (sidecar + VLM fields, every packed clip) + the scene-matched subset
for D in bdd100k nuscenes; do
  venv_walkindia/bin/python -u src/utils/driving_ref.py select --config configs/driving_ref.yaml --dataset $D \
      --vlm-tags data/driving_ref/$D/m04_vlm_tag/tags.json --metadata data/driving_ref/$D/clips_meta.json \
      --tags-out data/driving_ref/$D/tags.json --subset-out data/driving_ref/$D/matched.json \
      --report-out data/driving_ref/$D/match_report.json 2>&1 | tee logs/n35_select_${D}_$(date +%Y%m%d_%H%M%S).log
done
# m10 with the train config of the DENSEWORLD-115k run (factor_datasets of surgery_base.yaml, unchanged since May 7
# 2026; only the N29 object-id fix is newer, which matters only past 100 boxes per session). SANITY (20 matched
# clips) first, FULL then resumes in the same folder. 2 to 7 h for both sets (estimate).
venv_walkindia/bin/python -u src/m10_sam_segment.py --SANITY --train-config configs/train/surgery_3stage_DI_encoder.yaml \
    --local-data data/driving_ref/bdd100k/local --subset data/driving_ref/bdd100k/matched.json \
    --tags-json data/driving_ref/bdd100k/tags.json --no-wandb --cache-policy 1 \
    2>&1 | tee logs/n35_m10_sanity_bdd100k_$(date +%Y%m%d_%H%M%S).log
for D in bdd100k nuscenes; do
  venv_walkindia/bin/python -u src/m10_sam_segment.py --FULL --train-config configs/train/surgery_3stage_DI_encoder.yaml \
      --local-data data/driving_ref/$D/local --subset data/driving_ref/$D/matched.json \
      --tags-json data/driving_ref/$D/tags.json --no-wandb --cache-policy 1 \
      2>&1 | tee logs/n35_m10_full_${D}_$(date +%Y%m%d_%H%M%S).log
done
# masks -> tar shards (the form density_axes.py extract reads); loose .npz kept
for D in bdd100k nuscenes; do
  venv_walkindia/bin/python -u src/utils/tar_shard.py pack --input-dir data/driving_ref/$D/local/m10_sam_segment/masks \
      --shard-template "data/driving_ref/$D/local/m10_sam_segment/masks-{shard:05d}.tar" --keep-source \
      2>&1 | tee logs/n35_tar_masks_${D}_$(date +%Y%m%d_%H%M%S).log
done
```

```bash
# ===== STEP 6b. BDD100K: crop the dashboard band, segment again (owner pick Mon Dec 28 2026) | [GPU box] =====
# Why: BDD100K dashcams film the car's own hood and dashboard at the bottom of the frame, and m10 (Grounding DINO +
# SAM 3) segmented it with the road as one huge road user (clip 00be7020-457a6db4-000: one agent over 68% of the
# frame). Check on the step 6 run: 64% of the 1,685 matched BDD100K clips hold a road-user box that touches the bottom
# edge and covers more than a quarter of the frame (nuScenes, roof camera: 2.7%). nuScenes stays as it is. The
# uncropped BDD100K run stays in data/driving_ref/bdd100k/local/m10_sam_segment for comparison.
# crop-dashboard (CPU, niced beside the training): the band is measured per source video on every packed clip of the
# video (configs/driving_ref.yaml dashboard_crop: image edges that stay put in every clip while the scene moves; a
# video with no moving clip is not measurable and its clips are left out), the matched clips are cut to the rows
# above the band (same frames and frame rate, libx264 at the source_video settings) and packed into local_crop/ with
# matched_crop.json and crop_report.json. CPU test: tests/test_n35_driving_ref.py (synthetic dashcam clips).
set -o pipefail; cd /root/factorjepa; source venv_walkindia/bin/activate
nice -n 10 python -u src/utils/driving_ref.py crop-dashboard --config configs/driving_ref.yaml --dataset bdd100k \
    --local-data data/driving_ref/bdd100k/local --metadata data/driving_ref/bdd100k/clips_meta.json \
    --subset data/driving_ref/bdd100k/matched.json --local-data-out data/driving_ref/bdd100k/local_crop \
    --subset-out data/driving_ref/bdd100k/matched_crop.json \
    --report-out data/driving_ref/bdd100k/crop_report.json --cache-policy 1 \
    2>&1 | tee logs/n35_crop_dashboard_bdd100k_$(date +%Y%m%d_%H%M%S).log
# runs of Dec 28 2026 on the GPU box (beside the training, 8 niced processes): 1,056 videos, 4,459 clips decoded, 28 to
# 32 min each. Run 1 cut road in 10 of the 41 videos whose band came out above 40% of the height (distant traffic that
# slow clips held still passed as a dashboard edge) -> scene_below rule; run 2 then left glossy hoods (reflections below
# the outline look like moving road) in 12 of the 32 videos it changed -> scene_below.until; run 3 is the one used.
# Each repeat: --cache-policy 2 (rebuilds local_crop/). Look at cropped frames (original + crop line beside the cropped
# frame) before the GPU part: touch logs/n35_crop_checked releases the m10 SANITY lane line.
# GPU part, as lines of /root/lanes/laneG.txt, each GPU step behind bash /root/n35/gpu_gate.sh (step 6 owner rule):
# m10 SANITY (20 clips) -> look at the 20 overlays in local_crop/m10_sam_segment/m10_overlay_verify: no mask may cover
# a dashboard or hood (then touch logs/n35_crop_overlays_ok, or logs/n35_crop_overlays_bad to stop the lane) -> m10
# FULL resumes in the same folder -> masks into tar shards -> extract the compact box records on the box (the masks
# never leave it; step 7 pulls only the compact records, segments.json and summary.json).
# Measured Dec 28-29 2026 (laneG lines 31-34, beside the l7 allblocks training): SANITY 20 clips in 13 min (the gate
# opened in a dip of the training's memory during its probe phase, ~60 s/clip while the probe ran); FULL waited 44 min
# for the gate, then 1,597 clips in 4.0 h (22:21 to 02:20 UTC; ~8 s/clip beside training steps, ~45 s/clip during the
# training's probe phases); tar 2 s, extract 4 s. Mean agent pixels 17.5% of the cropped frame (37.4% uncropped).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash /root/n35/gpu_gate.sh && python -u src/m10_sam_segment.py --SANITY --train-config configs/train/surgery_3stage_DI_encoder.yaml \
    --local-data data/driving_ref/bdd100k/local_crop --subset data/driving_ref/bdd100k/matched_crop.json \
    --tags-json data/driving_ref/bdd100k/tags.json --no-wandb --cache-policy 1 \
    2>&1 | tee logs/n35_m10_sanity_bdd100k_crop_$(date +%Y%m%d_%H%M%S).log
until [ -f logs/n35_crop_overlays_ok ] || [ -f logs/n35_crop_overlays_bad ]; do sleep 60; done
[ -f logs/n35_crop_overlays_ok ] && bash /root/n35/gpu_gate.sh && python -u src/m10_sam_segment.py --FULL \
    --train-config configs/train/surgery_3stage_DI_encoder.yaml \
    --local-data data/driving_ref/bdd100k/local_crop --subset data/driving_ref/bdd100k/matched_crop.json \
    --tags-json data/driving_ref/bdd100k/tags.json --no-wandb --cache-policy 1 \
    2>&1 | tee logs/n35_m10_full_bdd100k_crop_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/tar_shard.py pack --input-dir data/driving_ref/bdd100k/local_crop/m10_sam_segment/masks \
    --shard-template "data/driving_ref/bdd100k/local_crop/m10_sam_segment/masks-{shard:05d}.tar" --keep-source \
    2>&1 | tee logs/n35_tar_masks_bdd100k_crop_$(date +%Y%m%d_%H%M%S).log
python -u src/utils/density_axes.py extract --shards data/driving_ref/bdd100k/local_crop/m10_sam_segment/masks-*.tar \
    --segments data/driving_ref/bdd100k/local_crop/m10_sam_segment/segments.json \
    --out-dir data/driving_ref/bdd100k/density_axes_crop/compact \
    2>&1 | tee logs/n35_density_extract_bdd100k_crop_$(date +%Y%m%d_%H%M%S).log
```

```bash
# ===== STEP 7. Measure with the DENSEWORLD-115k thresholds | [devbox] =====
set -o pipefail; cd /workspace/factorjepa
GPU="<gpu box ssh alias>"
# pull tags, subsets, the m04 tags and the m10 folder without its loose masks/ (segments.json, summary.json,
# masks-*.tar; ~2 GB, estimate)
for D in bdd100k nuscenes; do
  rsync -avP --relative --exclude 'masks/' \
      "$GPU":/workspace/factorjepa/data/driving_ref/./$D/tags.json \
      "$GPU":/workspace/factorjepa/data/driving_ref/./$D/matched.json \
      "$GPU":/workspace/factorjepa/data/driving_ref/./$D/match_report.json \
      "$GPU":/workspace/factorjepa/data/driving_ref/./$D/m04_vlm_tag \
      "$GPU":/workspace/factorjepa/data/driving_ref/./$D/local/m10_sam_segment \
      data/driving_ref/ 2>&1 | tee logs/n35_rsync_${D}_from_gpu_$(date +%Y%m%d_%H%M%S).log
done
for D in bdd100k nuscenes; do
  /workspace/.venv_tools/bin/python -u src/utils/density_axes.py extract \
      --shards data/driving_ref/$D/local/m10_sam_segment/masks-*.tar \
      --segments data/driving_ref/$D/local/m10_sam_segment/segments.json \
      --out-dir data/driving_ref/$D/density_axes/compact 2>&1 | tee logs/n35_density_extract_${D}_$(date +%Y%m%d_%H%M%S).log
done
# BDD100K after step 6b (Dec 28 2026): the compact records were extracted on the GPU box; pull them with the cropped
# run's segments.json, summary.json, subset and crop report (no masks, no clips leave the box)
rsync -avP --relative \
    "$GPU":/root/factorjepa/data/driving_ref/./bdd100k/density_axes_crop/compact \
    "$GPU":/root/factorjepa/data/driving_ref/./bdd100k/local_crop/m10_sam_segment/segments.json \
    "$GPU":/root/factorjepa/data/driving_ref/./bdd100k/local_crop/m10_sam_segment/summary.json \
    "$GPU":/root/factorjepa/data/driving_ref/./bdd100k/matched_crop.json \
    "$GPU":/root/factorjepa/data/driving_ref/./bdd100k/crop_report.json \
    data/driving_ref/ 2>&1 | tee logs/n35_rsync_bdd100k_crop_from_gpu_$(date +%Y%m%d_%H%M%S).log
# the same thresholds as knowledge-base/results/density_axes_denseworld115k.json (the figure script refuses to draw
# when any threshold differs); no published comparison for the reference runs. BDD100K is measured on the cropped
# run (step 6b); the uncropped step 6 run (dashboard segmented as a road user) is not used.
/workspace/.venv_tools/bin/python -u src/utils/density_axes.py measure --compact-dir data/driving_ref/bdd100k/density_axes_crop/compact \
    --segments data/driving_ref/bdd100k/local_crop/m10_sam_segment/segments.json --tags data/driving_ref/bdd100k/tags.json \
    --clips-csv data/driving_ref/bdd100k/clips.csv \
    --reference configs/density_axes_reference.yaml --train-config configs/train/surgery_3stage_DI_encoder.yaml \
    --anchor-frames 0 4 8 12 --allow-count-mismatch \
    --dup-iou 0.7 --drop-group-boxes --group-cover 0.8 --group-min-members 2 \
    --validity-note "Dashboard band cropped before m10 (Mon Dec 28 2026; src/utils/driving_ref.py crop-dashboard, configs/driving_ref.yaml dashboard_crop). BDD100K dashcams film the car's own hood and dashboard, which m10 had segmented with the road as one road user on the uncropped clips (64% of the 1,685 matched clips held a road-user box touching the bottom edge and covering over a quarter of the frame). Per source video the band is measured on all its packed clips (rows below the highest image edges that stay put in every clip while the scene moves) and the clips keep the rows above it: median 86 of 480 rows removed, 90th percentile 162, 186 of 1,011 videos without a band. The 45 videos (68 clips) whose car never moves were left out (band not measurable): 1,617 clips. Same m10 settings as DENSEWORLD-115k; agent pixels are a share of the cropped frame. A road-user box that touches the bottom edge, covers over a quarter of the frame and stays in place on all 4 anchor frames (the dashboard signature) is in 2.8% [2.0, 3.7] of the cropped clips, 29.6% before the crop (DENSEWORLD-115k drive clips 2.3%). Visual check by the analysis agent (one rater, not a human check): crops of about 130 videos and the m10 masks of 35 clips (no mask on a dashboard; a thin hood strip at the bottom edge masked in 3); a few videos lose 30 to 120 rows of near road above the hood. No human check of the boxes." \
    --occlusion-cover 0.3 --overlap-ious 0.3 0.5 --border-px 1 --nn-scale-k 2.0 --workers 12 \
    --dataset-name BDD100K --no-published-comparison \
    --clip-table data/driving_ref/bdd100k/density_axes_crop/clip_axes.npz \
    --out knowledge-base/results/density_axes_bdd100k.json \
    2>&1 | tee logs/n35_density_measure_bdd100k_$(date +%Y%m%d_%H%M%S).log
/workspace/.venv_tools/bin/python -u src/utils/density_axes.py measure --compact-dir data/driving_ref/nuscenes/density_axes/compact \
    --segments data/driving_ref/nuscenes/local/m10_sam_segment/segments.json --tags data/driving_ref/nuscenes/tags.json \
    --clips-csv data/driving_ref/nuscenes/clips.csv \
    --reference configs/density_axes_reference.yaml --train-config configs/train/surgery_3stage_DI_encoder.yaml \
    --anchor-frames 0 4 8 12 --allow-count-mismatch \
    --dup-iou 0.7 --drop-group-boxes --group-cover 0.8 --group-min-members 2 \
    --validity-note "No visual or human check of the nuScenes boxes yet; same detector, masks and rules as DENSEWORLD-115k (its check is in density_axes_denseworld115k.json)" \
    --occlusion-cover 0.3 --overlap-ious 0.3 0.5 --border-px 1 --nn-scale-k 2.0 --workers 12 \
    --dataset-name nuScenes --no-published-comparison \
    --clip-table data/driving_ref/nuscenes/density_axes/clip_axes.npz \
    --out knowledge-base/results/density_axes_nuscenes.json \
    2>&1 | tee logs/n35_density_measure_nuscenes_$(date +%Y%m%d_%H%M%S).log
```

```bash
# ===== STEP 8. Figure 3 with three series | [devbox] =====
set -o pipefail; cd /workspace/factorjepa
# DENSEWORLD-115k inputs are on this devbox since Dec 23 (data/full_local/: tags.json, m10_sam_segment/segments.json,
# density_axes/clip_axes.npz, checked to reproduce density_axes_denseworld115k.json). On a fresh box fetch the first
# two from the outputs repo (skipped when present); the clip table comes from density_axes.py extract + measure
# (its USAGE, 78 mask shards):
[ -f data/full_local/tags.json ] && [ -f data/full_local/m10_sam_segment/segments.json ] || \
  hf download anonymousML123/factorjepa-outputs data/full_local/m10_sam_segment/segments.json data/full_local/tags.json \
    --repo-type dataset --local-dir . 2>&1 | tee logs/n35_hf_denseworld_inputs_$(date +%Y%m%d_%H%M%S).log
# 4 panels top to bottom: agents per clip, agent pixels (%), occluded agents (%), close pairs per frame; bars per scene
# type for DENSEWORLD-115k (drive + day clips, the same match rule), BDD100K, nuScenes; 95% intervals over clusters.
/workspace/.venv_tools/bin/python -u src/utils/fig_denseworld_vs_bdd_nuscenes.py --config configs/driving_ref.yaml \
    --series denseworld knowledge-base/results/density_axes_denseworld115k.json data/full_local/density_axes/clip_axes.npz \
        data/full_local/m10_sam_segment/segments.json data/full_local/tags.json src/hf_denseworld_115k/clips.csv \
    --series bdd100k knowledge-base/results/density_axes_bdd100k.json data/driving_ref/bdd100k/density_axes_crop/clip_axes.npz \
        data/driving_ref/bdd100k/local_crop/m10_sam_segment/segments.json data/driving_ref/bdd100k/tags.json data/driving_ref/bdd100k/clips.csv \
    --series nuscenes knowledge-base/results/density_axes_nuscenes.json data/driving_ref/nuscenes/density_axes/clip_axes.npz \
        data/driving_ref/nuscenes/local/m10_sam_segment/segments.json data/driving_ref/nuscenes/tags.json data/driving_ref/nuscenes/clips.csv \
    --out-stem knowledge-base/figures/denseworld_vs_bdd_nuscenes_density \
    --data-out knowledge-base/results/density_by_scene_denseworld_bdd100k_nuscenes.json \
    2>&1 | tee logs/n35_figure_$(date +%Y%m%d_%H%M%S).log
# before the figure goes into any draft: the visual-audit agent (.claude/agents/visual-audit.md) + an eyeball of the PNG
# the CPU test of this whole chain (synthetic data, no weights), any time:
/workspace/.venv_tools/bin/python -u tests/test_n35_driving_ref.py 2>&1 | tee logs/test_n35_driving_ref_$(date +%Y%m%d_%H%M%S).log
```
