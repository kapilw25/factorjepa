# 🧑‍⚖️ H1 clips tonight (G7): cut, render, blind and verify the 300 rater clips (Mon Dec 7 2026)

Sample: [sample_v1.json](v6_ICML_2027/release/human_check_v1/sample_v1.json) (N18, N20), cut by `src/utils/hf_shard_subset.py` + `src/utils/hf_mask_subset.py`, rendered by `src/utils/human_label_kit.py build-from-sample` (the v0 renderer), blinded and checked by `src/utils/human_check_v1_verify.py`.

## 🛠️ Step 0: code, inputs, ffmpeg

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, CPU only
# Needs the devbox commit with src/utils/human_check_v1_verify.py, configs/human_label_check.yaml page_v1 and
# overleaf/v6_ICML_2027/release/human_check_v1/v0_clips.json (f5fb6554 or later); git log must show it.
# Every input of the sample is in git (the release copies are byte-identical to data/human_label_check/v1).
set -o pipefail
mkdir -p logs data/human_check_v1_local
cd /root/factorjepa && git pull -q 2>&1 | tee logs/g7_git_pull_$(date +%Y%m%d_%H%M%S).log
git log --oneline -1 2>&1 | tee logs/g7_git_head_$(date +%Y%m%d_%H%M%S).log
PY=/root/factorjepa/venv_walkindia/bin/python
REL=overleaf/v6_ICML_2027/release/human_check_v1
OUT=data/human_check_v1_local
ls -l $REL/sample_v1.json $REL/clips_to_fetch_v1.json $REL/strata_counts_v1.csv $REL/strata_counts_v1.json \
    $REL/dry_run_v1.json $REL/v0_clips.json src/utils/human_check_v1_verify.py \
    2>&1 | tee logs/g7_inputs_$(date +%Y%m%d_%H%M%S).log
# ffmpeg encodes the rater clips, ffprobe is read by the verify. Two paths printed = present.
{ command -v ffmpeg; command -v ffprobe; } 2>&1 | tee logs/g7_ffmpeg_check_$(date +%Y%m%d_%H%M%S).log
# Only when fewer than two paths printed (setup_env_uv.sh installs ffmpeg only from the Dec 7 devbox change on):
# apt-get update -qq 2>&1 | tee logs/g7_apt_update_$(date +%Y%m%d_%H%M%S).log
# apt-get install -y -qq ffmpeg 2>&1 | tee logs/g7_apt_ffmpeg_$(date +%Y%m%d_%H%M%S).log
# Corpus manifest (one 7 MB file, public repo): maps clip keys to corpus indices for the shard cut.
{ test -f data/full_local/full_local.json && echo PRESENT || venv_walkindia/bin/hf download \
    anonymousML123/factorjepa-outputs data/full_local/full_local.json --repo-type dataset --local-dir .; } \
    2>&1 | tee logs/g7_full_local_json_$(date +%Y%m%d_%H%M%S).log
```

## ✂️ Step 1: the 1,306 planned and reserve clips and their masks (CPU and network)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, CPU only
# Streams the HF shards and keeps only the wanted members; nothing else is stored. Measured on the devbox (Dec 7,
# HF tree listing + one range request per shard): video 111 of 116 shards, ~103 GB streamed; masks 75 of 78 shards,
# ~64 GB streamed; ~2.4 GB kept. At 200 MB/s about 0:14, at 100 MB/s about 0:28. Start it after setup_new_box.sh
# has finished its own downloads, so the two do not share the link.
# Box set up with --profile full or all: data/full_local already holds both. Skip this step and use, in step 2,
#   SHARDS=data/full_local/m00d_download_subset  MASKS=data/full_local/m10_sam_segment/masks
# Steps 1 to 4 run in the same tmux shell as step 0 (PY, REL, OUT are set there).
set -o pipefail
SHARDS=$OUT/clips_local/m00d_download_subset
MASKS=$OUT/masks
# Pass: "wrote 1306 clips in 111 shards". Not resumable: a FATAL re-runs the whole cut.
nice -n 19 $PY -I -u src/utils/hf_shard_subset.py --repo anonymousML123/factorjepa-outputs \
    --shard-prefix data/full_local/m00d_download_subset/ --corpus data/full_local/full_local.json \
    --subset $REL/clips_to_fetch_v1.json --output-dir $OUT/clips_local --workers 16 \
    --allow-missing tier2/varanasi/walking/XRU9omrRV64/XRU9omrRV64-135.mp4 tier2/varanasi/walking/XRU9omrRV64/XRU9omrRV64-174.mp4 tier2/varanasi/walking/_NQtEHy_AHE/_NQtEHy_AHE-027.mp4 \
    2>&1 | tee logs/g7_hf_shard_subset_$(date +%Y%m%d_%H%M%S).log
# Pass: "wrote 1306 masks". Resumable: a re-run fetches only the masks still missing.
nice -n 19 $PY -I -u src/utils/hf_mask_subset.py --repo anonymousML123/factorjepa-outputs \
    --shard-prefix data/full_local/m10_sam_segment/masks- --subset $REL/clips_to_fetch_v1.json \
    --output-dir $MASKS --workers 16 2>&1 | tee logs/g7_hf_mask_subset_$(date +%Y%m%d_%H%M%S).log
```

## 🎬 Step 2: select, draw the pairs, render the 300 rater clips (CPU)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, CPU only
# The v0 renderer: 320 px, 15 fps, crf 30, red and blue pair boxes, other road users in thin yellow, 3 to 5 s windows.
# 4 workers at nice 19, so a GPU job on the box keeps its loader cores.
# Pass (matches the devbox dry run on the real masks): "selection: {... items_final: 300, items_dropped: [],
# final_by_level: {city_other_mode_new_video: 6, planned: 267, same_video: 12, substratum_new_video: 15} ...}"
# then "build-from-sample: 300 items (0 dropped: []) -> data/human_check_v1_local/kit".
set -o pipefail
nice -n 19 $PY -I -u src/utils/human_label_kit.py build-from-sample \
    --sample $REL/sample_v1.json --strata-counts $REL/strata_counts_v1.csv \
    --clips-csv src/hf_denseworld_115k/clips.csv \
    --density-count knowledge-base/results/density_count_1B10k_heldout.json \
    --config configs/human_label_check.yaml --mining-config configs/train/surgery_base.yaml \
    --masks-dir $MASKS --shards-dir $SHARDS --shards-manifest $OUT/clips_local/manifest.json --out-dir $OUT/kit --workers 4 \
    2>&1 | tee logs/g7_human_label_kit_v1_$(date +%Y%m%d_%H%M%S).log
```

## 🙈 Step 3: blind, then verify ids, strata, source videos and blinding (CPU)

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, CPU only
# blind: page ids c001..c300 from OS entropy (the public sample keys every stratum by h101..h400, so the page never
# shows an h-id, a YouTube link, a source video or the automatic road-user groups); page items are {id, clip} only.
# Writes $OUT/page (rater files), $OUT/blind_key_private.json and $OUT/manifest_private_blinded.json (private:
# never HF, never git). A re-run reuses the key.
set -o pipefail
$PY -I -u src/utils/human_check_v1_verify.py blind --kit-dir $OUT/kit --config configs/human_label_check.yaml \
    --page-dir $OUT/page --key $OUT/blind_key_private.json --blinded-manifest $OUT/manifest_private_blinded.json \
    2>&1 | tee logs/g7_blind_$(date +%Y%m%d_%H%M%S).log
# verify: ids (300 = the sample, one clip and sheet each), membership (planned clip or the reserve at its slot, same
# as the dry run), strata (quota per stratum x density; density, stratum and city counts = strata_counts_v1.json),
# source (one item per source video, no v0 clip), render (320 px, h264, under 15 MB, no extra container tag),
# blinding (key, page files, byte-identical clips, blinded manifest). Exit 1 lists every failed check.
# Pass: "verify: PASS, 300 items, 22 cities, density {'high': 102, 'low': 99, 'med': 99}, 300 source videos,
# 0 v0 clips, 54 items share a v0 source video; page ids ['c001', 'c300']". The 54 are allowed: the sample has
# exclude_v0_source_videos false; pool v0 and v1 only with intervals clustered by source video.
$PY -I -u src/utils/human_check_v1_verify.py verify --kit-dir $OUT/kit --sample $REL/sample_v1.json \
    --dry-run $REL/dry_run_v1.json --shards-manifest $OUT/clips_local/manifest.json --strata-counts $REL/strata_counts_v1.json --v0-list $REL/v0_clips.json \
    --config configs/human_label_check.yaml --page-dir $OUT/page --key $OUT/blind_key_private.json \
    --blinded-manifest $OUT/manifest_private_blinded.json --report $OUT/verify_v1.json \
    2>&1 | tee logs/g7_verify_$(date +%Y%m%d_%H%M%S).log
```

## 📦 Step 4: one file for the devbox

```bash
# WHERE: GPU box, in tmux, repo root /root/factorjepa, CPU only
# kit/ (h-id clips, contact sheets, manifest with strata), page/ (blinded rater files), key, blinded manifest,
# verify report: about 60 MB. Never upload it to HF (public repo) or git.
set -o pipefail
tar -C $OUT -czf $OUT/h1_kit_v1.tgz kit page blind_key_private.json manifest_private_blinded.json verify_v1.json \
    2>&1 | tee logs/g7_pack_$(date +%Y%m%d_%H%M%S).log
sha256sum $OUT/h1_kit_v1.tgz 2>&1 | tee logs/g7_pack_sha256_$(date +%Y%m%d_%H%M%S).log
```

## 🚚 Step 5: copy to the devbox

```bash
# WHERE: MacBook Terminal. <box> and <devbox> = your ssh aliases; scp -3 relays through the Mac.
set -o pipefail
mkdir -p ~/logs
scp -3 <box>:/root/factorjepa/data/human_check_v1_local/h1_kit_v1.tgz <devbox>:/workspace/factorjepa/data/ \
    2>&1 | tee ~/logs/g7_scp_$(date +%Y%m%d_%H%M%S).log
```

## ✅ Step 6: re-verify on the devbox, then the session publishes the page

```bash
# WHERE: devbox shell (or this chat's ! prompt), repo root /workspace/factorjepa, CPU only
# The sha256 must equal step 4's line; the verify must print the same PASS line as on the box.
set -o pipefail
cd /workspace/factorjepa
sha256sum data/h1_kit_v1.tgz 2>&1 | tee logs/g7_devbox_sha256_$(date +%Y%m%d_%H%M%S).log
mkdir -p data/human_check_v1_local
tar -C data/human_check_v1_local -xzf data/h1_kit_v1.tgz 2>&1 | tee logs/g7_devbox_untar_$(date +%Y%m%d_%H%M%S).log
R=overleaf/v6_ICML_2027/release/human_check_v1
O=data/human_check_v1_local
/root/hfvenv/bin/python -I -u src/utils/human_check_v1_verify.py verify --kit-dir $O/kit --sample $R/sample_v1.json \
    --dry-run $R/dry_run_v1.json --shards-manifest $O/clips_local/manifest.json --strata-counts $R/strata_counts_v1.json --v0-list $R/v0_clips.json \
    --config configs/human_label_check.yaml --page-dir $O/page --key $O/blind_key_private.json \
    --blinded-manifest $O/manifest_private_blinded.json --report $O/verify_v1_devbox.json \
    2>&1 | tee logs/g7_devbox_verify_$(date +%Y%m%d_%H%M%S).log
# Then the session (not a shell command): v1 index.html from the v0 page (items = $O/page/items_page.json, the N28
# question below, answer records v 3 so v0's v 2 answers never mix, "300 short clips"), published to the existing
# artifact 15dFbZR5JVvphkwQwsD7q6 with publish_files in patch mode, two calls of at most 250 files (index.html +
# clips/c001..c249.mp4, then clips/c250..c300.mp4) from $O/page/clips. Only $O/page goes on the page; kit/, the key
# and both manifests stay in data/ (gitignored). The owner plays 3 clips before rater 1 starts.
# Scoring later: --manifest $O/manifest_private_blinded.json (its ids are the page ids the answers carry).
```

## 👁️ N28: the occlusion question goes on the page before rater 1

1. Third yes/no question, key `occluded`: "Is part of red or blue hidden behind another road user?" Hint: "Yes if, at any moment, another road user in front covers part of red or blue; red or blue in front of the other counts too. No if both boxes sit on the same thing (one object boxed twice) or on a group, if a box is only cut by the frame edge, or if nothing covers them." (Owner pick Thu Dec 24 2026, before any H1 answer: red or blue hiding the other counts; the first wording said "a different road user", which raters could read as a third one only.)
2. Page code: Y/N walks three questions, a clip saves after the third answer, records are v 3 with `occluded`, the export lists questions `[real, interact, occluded]`; `src/utils/human_label_check_yesno.py` must accept the third key before scoring.
3. Report occlusion per pair-overlap bin from the blinded manifest (`render.pair_mean_iou`, IoU at least 0.5 versus below, where N28 saw duplicate and group boxes) and per density level; if rating starts without it, H1 has to be rerun.

## 🖍️ Step 7: redraw the 300 clips with a red ring outside its box (owner picks Thu Dec 24 2026, before any H1 answer)

```bash
# WHERE: devbox shell (or this chat's ! prompt), repo root /workspace/factorjepa, CPU and network only
# Why: blue was drawn on top of red at the same 2 px, so a red edge on blue's edge vanished (practice clip 1, whose
# red box spans all 3 people with blue inside it, and a pixel scan flagged 17 of the 300 H1 clips for 5 or more
# frames). configs/human_label_check.yaml now draws red 2 px, 3 px outside its box and kept inside the frame, under a
# 2 px blue on its box (the first try, a 5 px red, filled small boxes solid). Same items, pairs, windows and page ids;
# rerender stops if anything but the overlay changes. Rescan after the redraw: 2 of 300 flagged, both false hits
# (boxes far apart), checked by eye. The one H1 answer saved before the redraw (rater1 c001, the owner's test on the
# old drawing) was deleted on the owner's pick; a private copy is in $K/deleted_answer_rater1_c001.json.
set -o pipefail
bash setup_env_uv.sh --render-min /workspace/venv_render 2>&1 | tee logs/setup_render_min_$(date +%Y%m%d_%H%M%S).log
PY=/workspace/venv_render/bin/python
O=data/human_check_v1_local
K=$O/redraw
MISS="tier2/varanasi/walking/XRU9omrRV64/XRU9omrRV64-135.mp4 tier2/varanasi/walking/XRU9omrRV64/XRU9omrRV64-174.mp4 tier2/varanasi/walking/_NQtEHy_AHE/_NQtEHy_AHE-027.mp4"
test -f data/full_local/full_local.json || /workspace/venv_render/bin/hf download anonymousML123/factorjepa-outputs \
    data/full_local/full_local.json --repo-type dataset --local-dir . 2>&1 | tee logs/h1_redraw_full_local_json_$(date +%Y%m%d_%H%M%S).log
# the 300 H1 clips (+ the 3 keys the first cut also lacked, so its 'missing' list is the same) and the 5 practice clips
$PY -u src/utils/human_label_kit.py fetch-list --manifest $O/kit/manifest_private.json --ids all --extra-keys $MISS \
    --out $K/clips_to_fetch.json 2>&1 | tee logs/h1_redraw_fetch_list_$(date +%Y%m%d_%H%M%S).log
$PY -u src/utils/human_label_kit.py fetch-list --manifest data/human_label_check/kit/manifest_private.json \
    --ids h063 h077 h006 h011 h024 --extra-keys --out $K/practice_to_fetch.json \
    2>&1 | tee logs/h1_redraw_fetch_list_practice_$(date +%Y%m%d_%H%M%S).log
# videos_to_fetch.json = both lists joined (308 keys); videos from the corpus shards, masks from each kit's own m10 run
jq -s '{clip_keys: (.[0].clip_keys + .[1].clip_keys)}' $K/clips_to_fetch.json $K/practice_to_fetch.json \
    > $K/videos_to_fetch.json
nice -n 19 $PY -I -u src/utils/hf_shard_subset.py --repo anonymousML123/factorjepa-outputs \
    --shard-prefix data/full_local/m00d_download_subset/ --corpus data/full_local/full_local.json \
    --subset $K/videos_to_fetch.json --output-dir $K/clips_local --workers 16 --allow-missing $MISS \
    2>&1 | tee logs/h1_redraw_hf_shard_subset_$(date +%Y%m%d_%H%M%S).log
nice -n 19 $PY -I -u src/utils/hf_mask_subset.py --repo anonymousML123/factorjepa-outputs \
    --shard-prefix data/full_local/m10_sam_segment/masks- --subset $K/clips_to_fetch.json --output-dir $K/masks \
    --workers 16 2>&1 | tee logs/h1_redraw_hf_mask_subset_$(date +%Y%m%d_%H%M%S).log
nice -n 19 $PY -I -u src/utils/hf_mask_subset.py --repo anonymousML123/factorjepa-outputs \
    --shard-prefix data/eval_10k_local/m10_sam_segment/masks- --subset $K/practice_to_fetch.json \
    --output-dir $K/masks_practice --workers 16 2>&1 | tee logs/h1_redraw_hf_mask_subset_practice_$(date +%Y%m%d_%H%M%S).log
# redraw: stops if any render fact other than mp4_bytes differs from the kit manifest
$PY -u src/utils/human_label_kit.py rerender --manifest $O/kit/manifest_private.json --ids all --items-public $O/kit/items_public.json \
    --config configs/human_label_check.yaml --masks-dir $K/masks --shards-dir $K/clips_local/m00d_download_subset \
    --note "red 2 px ring 3 px outside its box under blue 2 px (owner pick Thu Dec 24 2026)" --out-dir $O/kit_redraw --workers 8 \
    2>&1 | tee logs/h1_redraw_rerender_$(date +%Y%m%d_%H%M%S).log
$PY -u src/utils/human_label_kit.py rerender --manifest data/human_label_check/kit/manifest_private.json \
    --ids h063 h077 h006 h011 h024 --items-public none --config configs/human_label_check.yaml \
    --masks-dir $K/masks_practice --shards-dir $K/clips_local/m00d_download_subset \
    --note "practice clips p1 to p5, red ring 3 px outside its box under blue 2 px" --out-dir $O/practice_redraw --workers 5 \
    2>&1 | tee logs/h1_redraw_rerender_practice_$(date +%Y%m%d_%H%M%S).log
# re-blind under the same page ids (old checksums kept in the key), then the full verify on the redrawn kit. The verify
# wants only items_page.json and clips/ in the page dir: the Dec 21 page files move out first (kept, not deleted).
mkdir -p $O/page_extras_legacy
test ! -f $O/page/index.html || mv $O/page/index.html $O/page/index_template.html $O/page_extras_legacy/
$PY -I src/utils/human_check_v1_verify.py blind --kit-dir $O/kit_redraw --config configs/human_label_check.yaml \
    --page-dir $O/page --key $O/blind_key_private.json --blinded-manifest $O/manifest_private_blinded.json \
    --redraw-note "red ring 3 px outside its box under blue 2 px (owner pick Thu Dec 24 2026); the one H1 answer, rater1 c001 on the old drawing, deleted on owner pick" \
    2>&1 | tee logs/h1_redraw_blind_$(date +%Y%m%d_%H%M%S).log
$PY -I src/utils/human_check_v1_verify.py verify --kit-dir $O/kit_redraw \
    --sample overleaf/v6_ICML_2027/release/human_check_v1/sample_v1.json \
    --dry-run overleaf/v6_ICML_2027/release/human_check_v1/dry_run_v1.json --shards-manifest $K/clips_local/manifest.json \
    --strata-counts overleaf/v6_ICML_2027/release/human_check_v1/strata_counts_v1.json \
    --v0-list overleaf/v6_ICML_2027/release/human_check_v1/v0_clips.json --config configs/human_label_check.yaml \
    --page-dir $O/page --key $O/blind_key_private.json --blinded-manifest $O/manifest_private_blinded.json \
    --report $O/verify_v1_redraw.json 2>&1 | tee logs/h1_redraw_verify_$(date +%Y%m%d_%H%M%S).log
# Pass (Thu Dec 24 2026 11:02 PM PST): "verify: PASS, 300 items, 22 cities, density {'high': 102, 'low': 99, 'med': 99},
# 300 source videos, 0 v0 clips, 54 items share a v0 source video; page ids ['c001', 'c300']" (same line as step 6).
# Then the session: rebuild rounds_kit (practice p1 = h063, p2 to p5 redrawn), rescan every page clip for a red edge
# hidden under blue, and update the page: index.html + clips/c001..c300 + clips/p1..p5 in two publish_files calls
# (done 11:07 PM PST; all 305 served checksums equal the local build).
```
