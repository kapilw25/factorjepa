"""Human-validation kit for the automatic road-user and interaction labels: sample 100 rater items, render clips. CPU only.

Owner order (Sat Nov 28 2026): 3 independent raters check the m10 labels (Grounding DINO + SAM 3 per-object boxes,
mine_interactions pairs) on short low-resolution video items, sampled across scene types, source videos and crowd
density, with automatic interaction candidates AND negatives so precision and (detection-conditional) recall can be
estimated. Ratings are collected on a private Artifact page; src/utils/human_label_check.py scores them.

  build  1. scan every <masks-dir>/*.npz (json fields only): each pair of detected road users that share
            >= min_overlap_frames sampled frames (the eligibility mine_interactions applies) is one population unit,
            stratified by its automatic label: candidate (a mined interaction run), near_negative (no run, closest
            centre distance < near_factor * d_max), far_negative (the rest).
         2. sample per (stratum, crowd_density) cell: clips drawn at random, round-robin over scene_type, at most one
            item per source video over the whole kit, then one pair drawn uniformly inside the clip. Design weight
            w = (eligible clips in cell / items in cell) * (stratum pairs in that clip); sum(w) estimates the cell's
            pair total (cluster sampling), so recall and population precision are design-weighted estimates.
         3. render each item: the detection window (4 sampled frames) plus context, at the source frame rate
            subsampled to render.fps, downscaled to render.width (never upscaled): the pair in red / blue, other
            detected road users in thin yellow, a bottom timeline (white = detection window). Boxes between sampled
            frames are interpolated; outside the window they are held and drawn thin.
         Writes <out-dir>/clips/<id>.mp4, <out-dir>/sheets/<id>.jpg (4-frame contact sheet for checking),
         <out-dir>/items_public.json (what the page shows: no stratum) and <out-dir>/manifest_private.json
         (strata, weights, population counts; never published).
  build-from-sample  the same kit from a sample drawn in advance on CPU (human check v1, TODOs rows N18/N20/H1:
         data/human_label_check/v1/sample_v1.json by src/utils/human_check_v1_sample.py, ids h101..h400 so v1
         answers never collide with v0's on the rating page). No population scan and no sampling here:
         1. scan_clip (step 1 above) on the masks of every planned and reserve clip of the sample;
         2. utils/human_label_presampled.py applies the sample's reserve rule (a clip narrower than render.width
            or without a pair of the planned stratum gives way to the item's next reserve, skipping a reserve
            whose source video already carries a final item; an item with no usable reserve is dropped and
            reported), draws the pair as v0 did (uniform among the clip's pairs of the planned stratum, seeded
            per item and slot) and fills n_stratum_pairs_in_clip and weight = clip_weight x pairs, with the
            sub-stratum item counts recounted after replacements;
         3. render_item (step 3 above) on the chosen clips; the same four outputs as build, with the item records
            in the sample's schema plus the v0 fields (pair, render, weight, youtube_t_sec) and a "selection"
            record per item (slot, reserve level, rejected clips and why).
  dry-run-sample  steps 1 and 2 of build-from-sample only (masks, no video, no shard sidecars; CPU): which items
         keep a usable clip, which reserves they use, what was rejected and why, and the per-clip pair facts (frame
         width, co-visible pairs per stratum) that utils/human_check_v1_topup.py derives its count threshold from.
  clean  guarded_delete (--cache-policy 2) of the scratch out dir once the kit is copied off the box.
  fetch-list  the clip keys of chosen items of a built kit manifest (plus extra keys), as the {"clip_keys": [...]}
         subset json hf_shard_subset.py and hf_mask_subset.py read, so a redraw fetches only the kit's own clips.
  rerender  redraw chosen items of a built kit with the current render config (same items, pairs, windows and
         masks; only the overlay changes, e.g. render.red_thickness). Writes a full kit dir (clips, sheets,
         items_public.json copied, manifest_private.json with the new mp4_bytes and a "redraw" record) and stops if
         any redrawn item's render facts other than mp4_bytes differ from the manifest's: that would mean other
         frames, windows or boxes, not a redraw.
  render-copies  draw chosen items again at their source clip's own width (never upscaled; owner, Sat Dec 26 2026:
         "The page plays 320 BUT, DOWNLOAD the video at HIGHEST QUALITY [640 px or higher] possible"), every overlay
         pixel size scaled by source width / render.width. Writes <out-dir>/clips/<id>.mp4, sheets and
         copies_report.json (sizes per item) and stops if any render fact other than id (renamed by blinding),
         mp4_bytes and size_px differs from the manifest's. The rating page plays the render.width clips; its Download button saves these copies.

The YouTube link per item points at the clip's approximate start in the source video: the corpus clips are a
contiguous greedy split (src/hf_denseworld_115k/reconstruct.py), so the offset is the sum of the earlier clips'
durations in the release manifest (rounded to 0.01 s each). Chunked source videos have no reliable offset and are
excluded from sampling.

USAGE (on the box, from the repo root, a few cores at low priority; the GPU job is not touched):
    nice -n 19 python -u src/utils/human_label_kit.py build --config configs/human_label_check.yaml \\
        --mining-config configs/train/surgery_base.yaml \\
        --masks-dir data/eval_10k_local/m10_sam_segment/masks \\
        --segments-json data/eval_10k_local/m10_sam_segment/segments.json \\
        --tags-json data/eval_10k_local/tags.json --shards-dir data/eval_10k_local/m00d_download_subset \\
        --release-csv src/hf_denseworld_115k/clips.csv --out-dir /dev/shm/fj_hlc/kit --workers 4 \\
        2>&1 | tee logs/human_label_kit_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/human_label_kit.py clean --out-dir /dev/shm/fj_hlc/kit --cache-policy 2

USAGE build-from-sample, human check v1 (WHERE: GPU box, repo root, in tmux; CPU only, a few cores at low priority,
the GPU job is not touched; about 3 GB in /dev/shm). Needs on the box: data/human_label_check/v1/{sample_v1.json,
clips_to_fetch_v1.json, strata_counts_v1.csv} (data/ is not in git: plan row N22) and data/full_local/full_local.json.
    set -o pipefail
    cd /home/fj/factorjepa && git pull -q && git log --oneline -1
    test -f data/full_local/full_local.json || hf download anonymousML123/factorjepa-outputs \\
        data/full_local/full_local.json --repo-type dataset --local-dir .
    # 1. the planned + reserve clips (1,306 after the Dec 3 top-up; mp4 + sidecar json), out of the corpus shards on HF
    nice -n 19 python -u src/utils/hf_shard_subset.py --repo anonymousML123/factorjepa-outputs \\
        --shard-prefix data/full_local/m00d_download_subset/ --corpus data/full_local/full_local.json \\
        --subset data/human_label_check/v1/clips_to_fetch_v1.json --output-dir /dev/shm/fj_hc1/clips_local \\
        --workers 8 2>&1 | tee logs/hf_shard_subset_hc1_$(date +%Y%m%d_%H%M%S).log
    # 2. their m10 masks, streamed out of the 78 mask shards on HF
    nice -n 19 python -u src/utils/hf_mask_subset.py --repo anonymousML123/factorjepa-outputs \\
        --shard-prefix data/full_local/m10_sam_segment/masks- \\
        --subset data/human_label_check/v1/clips_to_fetch_v1.json --output-dir /dev/shm/fj_hc1/masks \\
        --workers 8 2>&1 | tee logs/hf_mask_subset_hc1_$(date +%Y%m%d_%H%M%S).log
    # 3. select, draw the pairs, render the 300 rater clips
    nice -n 19 python -u src/utils/human_label_kit.py build-from-sample \\
        --sample data/human_label_check/v1/sample_v1.json \\
        --strata-counts data/human_label_check/v1/strata_counts_v1.csv \\
        --clips-csv src/hf_denseworld_115k/clips.csv \\
        --density-count overleaf/v4_AAAI_workshop/common/results/density_count_1B10k_heldout.json \\
        --config configs/human_label_check.yaml --mining-config configs/train/surgery_base.yaml \\
        --masks-dir /dev/shm/fj_hc1/masks --shards-dir /dev/shm/fj_hc1/clips_local/m00d_download_subset \\
        --shards-manifest /dev/shm/fj_hc1/clips_local/manifest.json \\
        --out-dir /dev/shm/fj_hc1/kit --workers 4 \\
        2>&1 | tee logs/human_label_kit_v1_$(date +%Y%m%d_%H%M%S).log
    # 4. one file to copy off the box (manifest_private.json holds the strata: never publish it)
    tar -C /dev/shm/fj_hc1 -czf /dev/shm/fj_hc1/human_check_v1_kit.tgz kit

USAGE fetch-list + rerender, redraw a built kit's clips with the current overlay (WHERE: any CPU box, repo root;
venv from `bash setup_env_uv.sh --render-min <venv_dir>`). H1 example, Thu Dec 24 2026 (red under blue fix):
    set -o pipefail
    K=data/human_check_v1_local
    python -u src/utils/human_label_kit.py fetch-list --manifest $K/kit/manifest_private.json --ids all \\
        --extra-keys tier2/varanasi/walking/XRU9omrRV64/XRU9omrRV64-135.mp4 \\
        tier2/varanasi/walking/XRU9omrRV64/XRU9omrRV64-174.mp4 tier2/varanasi/walking/_NQtEHy_AHE/_NQtEHy_AHE-027.mp4 \\
        --out $K/redraw/clips_to_fetch.json 2>&1 | tee logs/h1_redraw_fetch_list_$(date +%Y%m%d_%H%M%S).log
    # then hf_shard_subset.py (same --allow-missing keys) and hf_mask_subset.py on that list, as in steps 1 and 2
    python -u src/utils/human_label_kit.py rerender --manifest $K/kit/manifest_private.json --ids all \\
        --items-public $K/kit/items_public.json --config configs/human_label_check.yaml --masks-dir $K/redraw/masks \\
        --shards-dir $K/redraw/clips_local/m00d_download_subset --note "red 5 px under blue 2 px" \\
        --out-dir $K/kit_redraw --workers 8 2>&1 | tee logs/h1_redraw_rerender_$(date +%Y%m%d_%H%M%S).log

USAGE render-copies, full-resolution download copies of the H1 page clips (WHERE: any CPU box, repo root, same venv):
    python -u src/utils/human_label_kit.py render-copies --manifest $K/manifest_private_blinded.json --ids all \\
        --config configs/human_label_check.yaml --masks-dir $K/redraw/masks \\
        --shards-dir $K/redraw/clips_local/m00d_download_subset --note "download copies at source width" \\
        --out-dir $K/download_copies/h1 --workers 8 2>&1 | tee logs/h1_render_copies_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import copy
import csv
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.cache_policy import add_cache_policy_arg, guarded_delete, resolve_cache_policy_interactive  # noqa: E402
from utils.city_heldout_split import load_clips  # noqa: E402
from utils.human_check_v1_sample import load_count_bins  # noqa: E402
from utils import human_label_presampled as presampled  # noqa: E402

N_SAMPLED_FRAMES = 16   # m10 decode_video_bytes(num_frames=16): the frame grid every mask / box lives on
STRATA = ("candidate", "near_negative", "far_negative")
# render config keys in pixels at render.width: render-copies scales them by source width / render.width
OVERLAY_PX_KEYS = ("red_thickness", "blue_thickness", "other_thickness", "red_outset_px", "timeline_px")


# ── population scan ──────────────────────────────────────────────────────────

def _pair_key(a: str, b: str) -> tuple:
    return (a, b) if a < b else (b, a)


def scan_clip(job: tuple) -> dict:
    """All co-visible detected pairs of one clip with their automatic stratum. Reads the npz json fields only."""
    clip_key, npz_path, d_max_frac, min_frames, near_factor = job
    d = np.load(npz_path, allow_pickle=False)
    width = int(d["mid_frame_rgb"].shape[1])   # m10 frame width (agent_mask is never decompressed here)
    cen = json.loads(str(d["centroids_json"]))
    o2c = json.loads(str(d["obj_id_to_cat_json"]))
    inter = json.loads(str(d["interactions_json"]))
    mined = {_pair_key(e["obj_a"], e["obj_b"]) for e in inter}
    d_max = d_max_frac * width
    oids = sorted(cen.keys())
    frames = {o: {int(t): np.asarray(v, dtype=float) for t, v in cen[o].items()} for o in oids}
    pairs = []
    n_recomputed_pos = 0
    for i in range(len(oids)):
        for j in range(i + 1, len(oids)):
            a, b = oids[i], oids[j]
            shared = sorted(set(frames[a]) & set(frames[b]))
            if len(shared) < min_frames:
                continue
            dist = np.array([np.linalg.norm(frames[a][t] - frames[b][t]) for t in shared])
            close = [t for t, dd in zip(shared, dist) if dd < d_max]
            run, best = 1, 1 if close else 0
            for k in range(1, len(close)):
                run = run + 1 if close[k] == close[k - 1] + 1 else 1
                best = max(best, run)
            recomputed_pos = best >= min_frames
            n_recomputed_pos += int(recomputed_pos)
            key = _pair_key(a, b)
            if key in mined:
                stratum = "candidate"
            elif dist.min() < near_factor * d_max:
                stratum = "near_negative"
            else:
                stratum = "far_negative"
            pairs.append({"a": key[0], "b": key[1], "stratum": stratum, "shared": shared,
                          "min_dist_frac": float(dist.min() / width),
                          "cat_a": o2c.get(key[0]), "cat_b": o2c.get(key[1])})
    return {"clip_key": clip_key, "pairs": pairs, "n_mined": len(inter), "n_mined_pairs": len(mined),
            "n_recomputed_pos": n_recomputed_pos, "width": width}


# ── metadata ─────────────────────────────────────────────────────────────────

def load_release_offsets(release_csv: Path) -> dict:
    """clip_key -> (base_video_id, approx start second in the source video). Chunked videos are left out."""
    by_video = defaultdict(list)
    chunked = set()
    with open(release_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["chunk"] != "":
                chunked.add(row["base_video_id"])
                continue
            by_video[row["base_video_id"]].append((int(row["clip_index"]), float(row["duration_sec"]), row["clip_key"]))
    out = {}
    for vid, rows in by_video.items():
        if vid in chunked:
            continue
        rows.sort()
        if [r[0] for r in rows] != list(range(len(rows))):
            continue   # a gap in the clip index makes the cumulative offset unreliable
        t = 0.0
        for _, dur, key in rows:
            out[key] = (vid, t)
            t += dur
    return out


def load_tags(tags_json: Path, density_field: str, scene_field: str) -> dict:
    tags = json.loads(Path(tags_json).read_text())
    out = {}
    for r in tags:
        key = f"{r['section']}/{r['video_id']}/{r['source_file']}"
        out[key] = {"density": r[density_field], "scene": r[scene_field], "city": r["city"],
                    "tour_type": r["tour_type"]}
    return out


def shard_sidecars(shards_dir: Path, wanted: set) -> dict:
    """clip_key -> (tar path, mp4 member name, sidecar json) for the wanted clips (reads the json sidecars only)."""
    idx = {}
    for tar_path in sorted(Path(shards_dir).glob("*.tar")):
        with tarfile.open(tar_path) as tf:
            for m in tf:
                if not m.name.endswith(".json"):
                    continue
                meta = json.loads(tf.extractfile(m).read())
                key = f"{meta['section']}/{meta['video_id']}/{meta['source_file']}"
                if key in wanted:
                    idx[key] = (str(tar_path), m.name[:-5] + ".mp4", meta)
    missing = wanted - set(idx)
    if missing:
        raise RuntimeError(f"index_shards: {len(missing)} selected clips not found in {shards_dir}: "
                           f"{sorted(missing)[:3]}")
    return idx


def index_shards(shards_dir: Path, wanted: set) -> dict:
    """clip_key -> (tar path, mp4 member name) for the wanted clips (reads the json sidecars only)."""
    return {k: (tar, member) for k, (tar, member, _) in shard_sidecars(shards_dir, wanted).items()}


# ── sampling ─────────────────────────────────────────────────────────────────

def sample_items(scans: dict, tags: dict, offsets: dict, scfg: dict, min_width: int,
                 rng: np.random.Generator) -> tuple:
    """Stratified cluster sample. Returns (items, examples, population). A clip is eligible when it has tags, a
    reliable source offset and a frame at least the render width wide (a few sources are 144p; never upscaled)."""
    eligible = [k for k in scans if k in tags and k in offsets and scans[k]["width"] >= min_width]
    densities = sorted({tags[k]["density"] for k in eligible})
    pop = {s: {c: {"pairs": 0, "clips": 0} for c in densities} for s in STRATA}
    pop_all = {s: 0 for s in STRATA}
    for k, sc in scans.items():
        for p in sc["pairs"]:
            pop_all[p["stratum"]] += 1
    clips_by_cell = {s: {c: [] for c in densities} for s in STRATA}
    for k in eligible:
        c = tags[k]["density"]
        n_by_s = defaultdict(int)
        for p in scans[k]["pairs"]:
            n_by_s[p["stratum"]] += 1
        for s, n in n_by_s.items():
            pop[s][c]["pairs"] += n
            pop[s][c]["clips"] += 1
            clips_by_cell[s][c].append(k)
    used_videos = set()

    def draw(stratum: str, density: str, n: int) -> list:
        pool = list(clips_by_cell[stratum][density])
        rng.shuffle(pool)
        by_scene = defaultdict(list)
        for k in pool:
            by_scene[tags[k]["scene"]].append(k)
        scenes = sorted(by_scene)
        rng.shuffle(scenes)
        picked = []
        while len(picked) < n and any(by_scene[s] for s in scenes):
            for s in scenes:
                if len(picked) >= n:
                    break
                while by_scene[s]:
                    k = by_scene[s].pop()
                    vid = offsets[k][0]
                    if scfg["one_item_per_source_video"] and vid in used_videos:
                        continue
                    used_videos.add(vid)
                    cand = [p for p in scans[k]["pairs"] if p["stratum"] == stratum]
                    p = cand[int(rng.integers(len(cand)))]
                    picked.append({"clip_key": k, "pair": p, "stratum": stratum, "density": density,
                                   "scene": tags[k]["scene"], "city": tags[k]["city"],
                                   "tour_type": tags[k]["tour_type"], "video_id": vid,
                                   "n_stratum_pairs_in_clip": len(cand)})
                    break
        if len(picked) < n:
            raise RuntimeError(f"sample: cell ({stratum}, {density}) has only {len(picked)} clips from unused "
                               f"source videos, quota {n}")
        return picked

    items = []
    for stratum in STRATA:
        for density in densities:
            got = draw(stratum, density, int(scfg["quota"][stratum][density]))
            m_cell = pop[stratum][density]["clips"]
            for it in got:
                it["weight"] = m_cell / len(got) * it["n_stratum_pairs_in_clip"]
                it["cell_items"] = len(got)
                it["cell_eligible_clips"] = m_cell
            items.extend(got)
    population = {"cells": pop, "all_pairs_by_stratum_incl_ineligible": pop_all,
                  "n_clips_scanned": len(scans), "n_clips_eligible": len(eligible)}
    return items, draw, densities, population


def sample_examples(scfg: dict, densities: list, draw) -> list:
    """Worked-example pool (never rated), drawn after the rated items (and their id shuffle) from source videos
    the rated items do not use, so the pool size never changes the rated sample or its order."""
    examples = []
    for stratum, n in scfg["example_pool"].items():
        for density in densities:
            examples.extend(draw(stratum, density, int(np.ceil(n / len(densities)))))
    return examples


# ── rendering ────────────────────────────────────────────────────────────────

def _boxes_of(bboxes: dict, oid: str) -> list:
    return sorted((int(t), np.asarray(v, dtype=float)) for t, v in bboxes[oid].items())


def _box_at(keys: list, f: float):
    """keys: [(source frame, box)] sorted. Returns (box, inside) at source frame f (linear between keys)."""
    fs = [k[0] for k in keys]
    if f <= fs[0]:
        return keys[0][1], f == fs[0]
    if f >= fs[-1]:
        return keys[-1][1], f == fs[-1]
    j = int(np.searchsorted(fs, f))
    f0, b0 = keys[j - 1]
    f1, b1 = keys[j]
    w = (f - f0) / (f1 - f0)
    return b0 * (1 - w) + b1 * w, True


def render_item(job: tuple) -> dict:
    """Render one rater clip + its contact sheet. Returns the item's render facts."""
    item, tar_path, member, mask_path, out_dir, rcfg, groups_of = job
    with tarfile.open(tar_path) as tf:
        mp4_bytes = tf.extractfile(member).read()
    d = np.load(mask_path, allow_pickle=False)
    bboxes = json.loads(str(d["per_object_bboxes_json"]))
    o2c = json.loads(str(d["obj_id_to_cat_json"]))
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=out_dir) as tmp:
        tmp.write(mp4_bytes)
        tmp.flush()
        container = av.open(tmp.name)
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        total = stream.frames
        if total == 0:   # same rule as utils.video_io._load_av, so the sampled grid matches m10's
            total = int(float(stream.duration * stream.time_base) * float(stream.average_rate))
        fps = float(stream.average_rate)
        frames = [fr.to_ndarray(format="rgb24") for fr in container.decode(video=0)]
        container.close()
    grid = np.linspace(0, max(total - 1, 0), N_SAMPLED_FRAMES, dtype=int)
    H0, W0 = frames[0].shape[:2]
    if rcfg["width"] > W0:
        raise RuntimeError(f"render: width {rcfg['width']} > source width {W0} (never upscale)")
    s = rcfg["width"] / W0
    W, H = rcfg["width"], int(round(H0 * s / 2)) * 2
    p = item["pair"]
    a, b = p["a"], p["b"]
    det_t = p["shared"]
    f_lo, f_hi = int(grid[min(det_t)]), int(grid[max(det_t)])
    span = (f_hi - f_lo) / fps
    L = float(np.clip(span + 2 * rcfg["pad_sec"], rcfg["min_window_sec"], rcfg["max_window_sec"]))
    n_dec = len(frames)
    t_end_clip = (n_dec - 1) / fps
    centre = (f_lo + f_hi) / 2 / fps
    t0 = max(0.0, centre - L / 2)
    t1 = min(t_end_clip, t0 + L)
    t0 = max(0.0, t1 - L)
    out_times = np.arange(t0, t1 + 1e-9, 1.0 / rcfg["fps"])
    det_set = set(det_t)
    keys = {}
    for oid in bboxes:
        ks = [(int(grid[t]), bx) for t, bx in _boxes_of(bboxes, oid)]
        if ks:
            keys[oid] = ks
    others = [o for o in keys if o not in (a, b) and set(int(t) for t in bboxes[o]) & det_set]
    red, blue, oth = (tuple(int(c) for c in rcfg[k]) for k in ("color_red", "color_blue", "color_other"))
    tl = rcfg["timeline_px"]
    rendered = []
    for tt in out_times:
        f = int(min(n_dec - 1, round(tt * fps)))
        img = cv2.resize(frames[f], (W, H), interpolation=cv2.INTER_AREA)
        for o in others:
            bx, inside = _box_at(keys[o], f)
            if inside:
                y1, x1, y2, x2 = (bx * s).round().astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), oth, rcfg["other_thickness"])
        # red drawn render.red_outset_px outside its box, blue on its box on top: an edge the two boxes share stays
        # two parallel lines, so a red box that stops at blue and one that runs on under it look different
        for o, col, th, out in ((a, red, rcfg["red_thickness"], rcfg["red_outset_px"]),
                                (b, blue, rcfg["blue_thickness"], 0)):
            bx, inside = _box_at(keys[o], f)
            if inside:   # outside the detection window there is no box (a held box drifts onto other people)
                y1, x1, y2, x2 = (bx * s).round().astype(int)
                if out:   # the ring stays inside the frame, or a box at the frame edge loses its red edges
                    x1, y1 = max(th // 2, x1 - out), max(th // 2, y1 - out)
                    x2, y2 = min(W - 1 - th // 2, x2 + out), min(H - 1 - th // 2, y2 + out)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, th)
        # timeline: grey = shown clip, white = detection window, red tick = playhead
        img[H - tl:, :] = (70, 70, 70)
        xa = int((f_lo / fps - t0) / (t1 - t0) * (W - 1))
        xb = int((f_hi / fps - t0) / (t1 - t0) * (W - 1))
        img[H - tl:, max(0, xa):max(0, xb) + 1] = (255, 255, 255)
        xp = int((tt - t0) / (t1 - t0) * (W - 1))
        img[H - tl:, max(0, xp - 1):xp + 1] = red
        rendered.append(img)
    out_mp4 = Path(out_dir) / "clips" / f"{item['id']}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(rcfg["fps"]), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(rcfg["crf"]),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "1", str(out_mp4)]
    res = subprocess.run(cmd, input=np.stack(rendered).tobytes(), capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {item['id']}: {res.stderr.decode()[-400:]}")
    pick = np.linspace(0, len(rendered) - 1, 4).round().astype(int)
    sheet = np.concatenate([rendered[i] for i in pick], axis=1)
    cv2.imwrite(str(Path(out_dir) / "sheets" / f"{item['id']}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])

    def grp(cat):
        if cat not in groups_of:
            raise RuntimeError(f"render: category {cat!r} of {item['clip_key']} has no group in the config")
        return groups_of[cat]
    window_objs = [o for o in keys if set(int(t) for t in bboxes[o]) & det_set]
    auto_groups = sorted({grp(o2c[o]) for o in window_objs if o in o2c})
    ious = []
    for t in det_t:
        ba, bb = np.asarray(bboxes[a][str(t)], float), np.asarray(bboxes[b][str(t)], float)
        iy = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]) + 1)
        ix = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]) + 1)
        inter = iy * ix
        area = lambda q: (q[2] - q[0] + 1) * (q[3] - q[1] + 1)  # noqa: E731
        ious.append(inter / (area(ba) + area(bb) - inter))
    return {"id": item["id"], "auto_groups": auto_groups, "red_cat": o2c.get(a), "blue_cat": o2c.get(b),
            "red_group": grp(o2c[a]) if a in o2c else None, "blue_group": grp(o2c[b]) if b in o2c else None,
            "n_other_boxes": len(others), "clip_window_sec": [round(t0, 2), round(t1, 2)],
            "detection_window_sec": [round(f_lo / fps, 2), round(f_hi / fps, 2)], "fps_source": fps,
            "pair_mean_iou": float(np.mean(ious)), "mp4_bytes": out_mp4.stat().st_size,
            "size_px": [W, H]}


# ── kit records ──────────────────────────────────────────────────────────────

def public_record(it: dict, fa: dict, video_id: str, t_link: int) -> dict:
    """One item of items_public.json: what the rating page shows (no stratum, no weight)."""
    return {"id": it["id"], "clip": f"clips/{it['id']}.mp4",
            "youtube": f"https://www.youtube.com/watch?v={video_id}&t={t_link}s",
            "auto_groups": fa["auto_groups"], "red_group": fa["red_group"],
            "blue_group": fa["blue_group"], "example": it["id"].startswith("ex")}


def private_record(it: dict, fa: dict, t_link: int, offset_sec: float) -> dict:
    """One item of manifest_private.json: the sampling record, its pair, the render facts, the YouTube second."""
    return {**{k: v for k, v in it.items() if k != "pair"},
            "pair": {k: v for k, v in it["pair"].items()}, "render": fa,
            "youtube_t_sec": t_link, "clip_offset_in_source_sec": round(offset_sec, 2)}


# ── main ─────────────────────────────────────────────────────────────────────

def cmd_build(args) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text())
    mcfg = yaml.safe_load(Path(args.mining_config).read_text())["interaction_mining"]
    scfg, rcfg = cfg["sampling"], cfg["render"]
    groups_of = {cat: g for g, cats in cfg["category_groups"].items() for cat in cats}
    out = Path(args.out_dir)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    segments = json.loads(Path(args.segments_json).read_text())
    masks = Path(args.masks_dir)
    jobs = []
    for k in segments:
        pth = masks / (k.replace("/", "__") + ".npz")
        if not pth.exists():
            raise RuntimeError(f"build: mask file missing for {k}: {pth}")
        jobs.append((k, str(pth), mcfg["max_distance_frame_fraction"], mcfg["min_overlap_frames"],
                     scfg["near_factor"]))
    t_start = time.time()
    scans = {}
    n_mined, n_mined_pairs, n_recomp = 0, 0, 0
    with Pool(args.workers) as pool:
        for r in tqdm(pool.imap_unordered(scan_clip, jobs, chunksize=16), total=len(jobs), desc="scan masks"):
            scans[r["clip_key"]] = r
            n_mined += r["n_mined"]
            n_mined_pairs += r["n_mined_pairs"]
            n_recomp += r["n_recomputed_pos"]
    n_cand = sum(1 for r in scans.values() for p in r["pairs"] if p["stratum"] == "candidate")
    print(f"scan: {len(scans)} clips in {time.time() - t_start:.0f}s; mined events {n_mined}, mined pairs "
          f"{n_mined_pairs}, candidate pairs found among co-visible pairs {n_cand}, recomputed-close pairs {n_recomp}")
    if n_cand != n_mined_pairs:
        raise RuntimeError(f"build: {n_mined_pairs - n_cand} mined pairs are not co-visible pairs; the "
                           f"eligibility rule does not match mine_interactions")
    tags = load_tags(Path(args.tags_json), scfg["density_field"], scfg["scene_field"])
    offsets = load_release_offsets(Path(args.release_csv))
    rng = np.random.default_rng(scfg["seed"])
    n_narrow = sum(1 for r in scans.values() if r["width"] < rcfg["width"])
    n_no_offset = sum(1 for k in scans if k not in offsets)
    print(f"eligibility: {n_narrow} clips narrower than {rcfg['width']} px, {n_no_offset} clips without a "
          f"reliable source offset, {sum(1 for k in scans if k not in tags)} clips without tags")
    items, draw, densities, population = sample_items(scans, tags, offsets, scfg, rcfg["width"], rng)
    population["excluded"] = {"narrower_than_render_width": n_narrow, "no_source_offset": n_no_offset}
    order = rng.permutation(len(items))
    for rank, i in enumerate(order):
        items[i]["id"] = f"h{rank + 1:03d}"
    examples = sample_examples(scfg, densities, draw)
    for i, it in enumerate(examples):
        it["id"] = f"ex{i + 1}"
    allit = items + examples
    idx = index_shards(Path(args.shards_dir), {it["clip_key"] for it in allit})
    rjobs = [(it, idx[it["clip_key"]][0], idx[it["clip_key"]][1],
              str(masks / (it["clip_key"].replace("/", "__") + ".npz")), str(out), rcfg, groups_of) for it in allit]
    facts = {}
    with Pool(args.workers) as pool:
        for r in tqdm(pool.imap_unordered(render_item, rjobs), total=len(rjobs), desc="render clips"):
            facts[r["id"]] = r
    public, private = [], []
    for it in sorted(allit, key=lambda x: (x["id"].startswith("ex"), x["id"])):
        fa = facts[it["id"]]
        vid, off = offsets[it["clip_key"]]
        t_link = int(off + fa["clip_window_sec"][0])
        public.append(public_record(it, fa, vid, t_link))
        private.append(private_record(it, fa, t_link, off))
    (out / "items_public.json").write_text(json.dumps(public, indent=1))
    (out / "manifest_private.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "config": cfg, "mining": mcfg,
        "population": population, "items": private}, indent=1))
    sizes = [f["mp4_bytes"] for f in facts.values()]
    print(f"build: {len(items)} items + {len(examples)} example-pool items -> {out}; mp4 total "
          f"{sum(sizes) / 1e6:.1f} MB (max {max(sizes) / 1e3:.0f} KB)")


def scan_sample_clips(sample: dict, masks: Path, mcfg: dict, near_factor: float, workers: int,
                      no_video: set) -> dict:
    """v0 scan (scan_clip) of every planned and reserve clip of a drawn sample, with v0's check that every mined
    pair is a co-visible pair (the eligibility rule matches mine_interactions). Each scan carries no_video: the clip
    has masks but no mp4 or json in the corpus shards (the cut's manifest 'missing' list), so the reserve rule skips
    it (presampled.NO_VIDEO)."""
    unknown = set(no_video) - set(presampled.candidate_keys(sample))
    if unknown:
        raise RuntimeError(f"scan: no-video keys outside the sample: {sorted(unknown)[:3]}")
    jobs = []
    for k in presampled.candidate_keys(sample):
        pth = masks / (k.replace("/", "__") + ".npz")
        if not pth.exists():
            raise RuntimeError(f"build-from-sample: mask file missing for {k}: {pth}")
        jobs.append((k, str(pth), mcfg["max_distance_frame_fraction"], mcfg["min_overlap_frames"], near_factor))
    scans = {}
    with Pool(workers) as pool:
        for r in tqdm(pool.imap_unordered(scan_clip, jobs, chunksize=16), total=len(jobs), desc="scan masks"):
            scans[r["clip_key"]] = {**r, "no_video": r["clip_key"] in no_video}
    n_mined_pairs = sum(r["n_mined_pairs"] for r in scans.values())
    n_cand = sum(1 for r in scans.values() for p in r["pairs"] if p["stratum"] == "candidate")
    if n_cand != n_mined_pairs:
        raise RuntimeError(f"build-from-sample: {n_mined_pairs - n_cand} mined pairs are not co-visible pairs; the "
                           f"eligibility rule does not match mine_interactions")
    return scans


def plan_from_sample(sample: dict, scans: dict, shards_dir: Path, clips_csv: Path, density_count: Path,
                     strata_counts: Path, min_width: int) -> tuple:
    """Reserve rule, pair draw and v0 fields (utils/human_label_presampled.py) for a drawn sample.
    Returns (final item records sorted by id, shard index of their clips, rejected clips per item, dropped ids)."""
    hc, sc = sample["config"]["human_check_v1"], sample["config"]["sections"]
    choice, rejected, dropped = presampled.select_final(sample["items"], sample["reserves"], scans, min_width,
                                                        hc["one_item_per_source_video"])
    final_keys = {c["clip_key"] for c in choice.values()}
    side = shard_sidecars(shards_dir, final_keys)
    rows, group = load_clips(clips_csv, sc["site_city"], sc["monument_mode"])
    clip_rows = {r["clip_key"]: r for r in rows if r["clip_key"] in final_keys}
    if set(clip_rows) != final_keys:
        raise RuntimeError(f"plan: {len(final_keys - set(clip_rows))} chosen clips are not in {clips_csv}")
    edges, bin_names, _ = load_count_bins(density_count, hc["count_measure"])
    items = presampled.final_items(sample, choice, rejected, scans, {k: v[2] for k, v in side.items()}, clip_rows,
                                   group, (edges, bin_names), presampled.load_substratum_eligible(strata_counts))
    return items, side, rejected, dropped


def cmd_build_from_sample(args) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text())
    mcfg = yaml.safe_load(Path(args.mining_config).read_text())["interaction_mining"]
    scfg, rcfg = cfg["sampling"], cfg["render"]
    groups_of = {cat: g for g, cats in cfg["category_groups"].items() for cat in cats}
    sample = json.loads(Path(args.sample).read_text())
    out = Path(args.out_dir)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    masks = Path(args.masks_dir)
    t_start = time.time()
    no_video = set(json.loads(Path(args.shards_manifest).read_text())["missing"])
    scans = scan_sample_clips(sample, masks, mcfg, scfg["near_factor"], args.workers, no_video)
    print(f"scan: {len(scans)} planned + reserve clips in {time.time() - t_start:.0f}s; {len(no_video)} without video "
          f"in the corpus shards: {sorted(no_video)}")
    items, side, rejected, dropped = plan_from_sample(
        sample, scans, Path(args.shards_dir), Path(args.clips_csv), Path(args.density_count),
        Path(args.strata_counts), rcfg["width"])
    summary = presampled.selection_summary(sample, items, rejected, dropped)
    print(f"selection: {json.dumps(summary)}")
    rjobs = [(it, side[it["clip_key"]][0], side[it["clip_key"]][1],
              str(masks / (it["clip_key"].replace("/", "__") + ".npz")), str(out), rcfg, groups_of) for it in items]
    facts = {}
    with Pool(args.workers) as pool:
        for r in tqdm(pool.imap_unordered(render_item, rjobs), total=len(rjobs), desc="render clips"):
            facts[r["id"]] = r
    public, private = [], []
    for it in items:
        fa = facts[it["id"]]
        off = it["clip_offset_in_source_sec"]
        t_link = int(off + fa["clip_window_sec"][0])
        public.append(public_record(it, fa, it["video_id"], t_link))
        private.append(private_record({k: v for k, v in it.items() if k != "clip_offset_in_source_sec"},
                                      fa, t_link, off))
    (out / "items_public.json").write_text(json.dumps(public, indent=1))
    (out / "manifest_private.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "config": cfg, "mining": mcfg,
        "population": presampled.population_after(sample, items, dropped), "items": private,
        "sample": {"path": str(args.sample), "created": sample["created"], "seed": sample["seed"],
                   "config": sample["config"], "inputs": sample["inputs"]},
        "selection": summary}, indent=1))
    sizes = [f["mp4_bytes"] for f in facts.values()]
    print(f"build-from-sample: {len(items)} items ({len(dropped)} dropped: {dropped}) -> {out}; mp4 total "
          f"{sum(sizes) / 1e6:.1f} MB (max {max(sizes) / 1e3:.0f} KB)")


def cmd_dry_run_sample(args) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text())
    mcfg = yaml.safe_load(Path(args.mining_config).read_text())["interaction_mining"]
    sample = json.loads(Path(args.sample).read_text())
    hc = sample["config"]["human_check_v1"]
    # The dry run reads masks only (no shards on the devbox), so no clip is known to lack its video here.
    scans = scan_sample_clips(sample, Path(args.masks_dir), mcfg, cfg["sampling"]["near_factor"], args.workers, set())
    choice, rejected, dropped = presampled.select_final(sample["items"], sample["reserves"], scans,
                                                        cfg["render"]["width"], hc["one_item_per_source_video"])
    rep = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sample": str(args.sample),
           **presampled.dry_run_report(sample, scans, choice, rejected, dropped, cfg["render"]["width"])}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["summary"], indent=1))
    print(f"dry-run-sample: {len(choice)} of {len(sample['items'])} items usable -> {args.out}")


def chosen_items(manifest: dict, ids: list, path: str) -> list:
    """The manifest's items named by --ids, in manifest order; ['all'] means every item. Unknown ids stop the run."""
    items = manifest["items"]
    if ids == ["all"]:
        return items
    have = {it["id"] for it in items}
    unknown = sorted(set(ids) - have)
    if unknown:
        raise RuntimeError(f"{path}: no item with id {unknown}")
    return [it for it in items if it["id"] in set(ids)]


def cmd_fetch_list(args) -> None:
    man = json.loads(Path(args.manifest).read_text())
    keys = [it["clip_key"] for it in chosen_items(man, args.ids, args.manifest)] + list(args.extra_keys)
    if len(set(keys)) != len(keys):
        raise RuntimeError("fetch-list: a clip key is listed twice (an --extra-keys entry is already a kit item?)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"clip_keys": keys}, indent=1))
    print(f"fetch-list: {len(keys) - len(args.extra_keys)} kit clips + {len(args.extra_keys)} extra keys -> {args.out}")


def cmd_rerender(args) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text())
    rcfg = cfg["render"]
    groups_of = {cat: g for g, cats in cfg["category_groups"].items() for cat in cats}
    man = json.loads(Path(args.manifest).read_text())
    items = chosen_items(man, args.ids, args.manifest)
    out = Path(args.out_dir)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    masks = Path(args.masks_dir)
    side = index_shards(Path(args.shards_dir), {it["clip_key"] for it in items})
    for it in items:
        pth = masks / (it["clip_key"].replace("/", "__") + ".npz")
        if not pth.exists():
            raise RuntimeError(f"rerender: mask file missing for {it['clip_key']}: {pth}")
    rjobs = [(it, side[it["clip_key"]][0], side[it["clip_key"]][1],
              str(masks / (it["clip_key"].replace("/", "__") + ".npz")), str(out), rcfg, groups_of) for it in items]
    facts = {}
    with Pool(args.workers) as pool:
        for r in tqdm(pool.imap_unordered(render_item, rjobs), total=len(rjobs), desc="redraw clips"):
            facts[r["id"]] = json.loads(json.dumps(r))   # the JSON round trip the manifest's facts went through
    changed = {}
    for it in items:
        diff = sorted(k for k in set(facts[it["id"]]) | set(it["render"])
                      if k != "mp4_bytes" and facts[it["id"]].get(k) != it["render"].get(k))
        if diff:
            changed[it["id"]] = {k: [it["render"].get(k), facts[it["id"]].get(k)] for k in diff}
    if changed:
        raise RuntimeError(f"rerender: {len(changed)} items differ from {args.manifest} beyond the overlay (other "
                           f"frames, windows or boxes), e.g. {dict(list(changed.items())[:2])}")
    ids = {it["id"] for it in items}
    new = copy.deepcopy(man)
    new["items"] = [{**it, "render": facts[it["id"]]} for it in items]
    new["redraw"] = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "from_manifest": str(args.manifest),
                     "note": args.note, "render": rcfg, "n_items": len(items),
                     "render_facts_equal": "every fact but mp4_bytes equals the source manifest's"}
    (out / "manifest_private.json").write_text(json.dumps(new, indent=1))
    if args.items_public != "none":   # 'none': the source kit keeps only its manifest (the v0 kit on the devbox)
        public = json.loads(Path(args.items_public).read_text())
        kept = [p for p in public if p["id"] in ids]
        if len(kept) != len(ids):
            raise RuntimeError(f"rerender: {args.items_public} lacks {sorted(ids - {p['id'] for p in kept})[:3]}")
        (out / "items_public.json").write_text(json.dumps(kept, indent=1))
    sizes = [facts[i]["mp4_bytes"] for i in ids]
    print(f"rerender: {len(items)} items redrawn, render facts equal the manifest's -> {out}; mp4 total "
          f"{sum(sizes) / 1e6:.1f} MB (max {max(sizes) / 1e3:.0f} KB)")


def render_item_full_width(job: tuple) -> dict:
    """render_item at the source clip's own width (never upscaled), every pixel size of the overlay scaled by
    source width / render.width, so the copy shows the page clip's boxes, pair, window and times in full detail."""
    item, tar_path, member, mask_path, out_dir, rcfg, groups_of = job
    with tarfile.open(tar_path) as tf:
        head = tf.extractfile(member).read()
    with av.open(io.BytesIO(head)) as c:
        w0 = int(c.streams.video[0].codec_context.width)
    if w0 % 2:
        raise RuntimeError(f"render-copies: {item['clip_key']} is {w0} px wide; libx264 yuv420p needs an even width")
    k = w0 / rcfg["width"]
    full = dict(rcfg, width=w0)
    for key in OVERLAY_PX_KEYS:
        full[key] = max(1, int(round(rcfg[key] * k)))
    return render_item((item, tar_path, member, mask_path, out_dir, full, groups_of))


def cmd_render_copies(args) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text())
    rcfg = cfg["render"]
    groups_of = {cat: g for g, cats in cfg["category_groups"].items() for cat in cats}
    man = json.loads(Path(args.manifest).read_text())
    items = chosen_items(man, args.ids, args.manifest)
    out = Path(args.out_dir)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    masks = Path(args.masks_dir)
    for it in items:
        pth = masks / (it["clip_key"].replace("/", "__") + ".npz")
        if not pth.exists():
            raise RuntimeError(f"render-copies: mask file missing for {it['clip_key']}: {pth}")
    side = index_shards(Path(args.shards_dir), {it["clip_key"] for it in items})
    jobs = [(it, side[it["clip_key"]][0], side[it["clip_key"]][1],
             str(masks / (it["clip_key"].replace("/", "__") + ".npz")), str(out), rcfg, groups_of) for it in items]
    facts = {}
    with Pool(args.workers) as pool:
        for r in tqdm(pool.imap_unordered(render_item_full_width, jobs), total=len(jobs), desc="full-width copies"):
            facts[r["id"]] = json.loads(json.dumps(r))
    changed = {}
    for it in items:
        diff = sorted(k for k in set(facts[it["id"]]) | set(it["render"])
                      # id: a blinded manifest renames items (render.id keeps the kit id h268, the item is c021)
                      if k not in ("id", "mp4_bytes", "size_px") and facts[it["id"]].get(k) != it["render"].get(k))
        if diff:
            changed[it["id"]] = {k: [it["render"].get(k), facts[it["id"]].get(k)] for k in diff}
    if changed:
        raise RuntimeError(f"render-copies: {len(changed)} items differ from {args.manifest} beyond size (other frames, "
                           f"windows or boxes), e.g. {dict(list(changed.items())[:2])}")
    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "from_manifest": str(args.manifest), "note": args.note,
              "render": rcfg, "overlay_px_scaled": list(OVERLAY_PX_KEYS), "n_items": len(items),
              "render_facts_equal": "every fact but id, mp4_bytes and size_px equals the source manifest's",
              "size_px": {i: facts[i]["size_px"] for i in sorted(facts)},
              "mp4_bytes": {i: facts[i]["mp4_bytes"] for i in sorted(facts)}}
    (out / "copies_report.json").write_text(json.dumps(report, indent=1))
    widths = sorted({facts[i]["size_px"][0] for i in facts})
    sizes = [facts[i]["mp4_bytes"] for i in facts]
    print(f"render-copies: {len(items)} items at source width ({widths} px), render facts equal the manifest's -> "
          f"{out}; mp4 total {sum(sizes) / 1e6:.1f} MB (max {max(sizes) / 1e3:.0f} KB)")


def cmd_clean(args) -> None:
    policy = resolve_cache_policy_interactive(args.cache_policy)
    guarded_delete(Path(args.out_dir), policy, label="human-label kit scratch")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", required=True)
    b.add_argument("--mining-config", required=True)
    b.add_argument("--masks-dir", required=True)
    b.add_argument("--segments-json", required=True)
    b.add_argument("--tags-json", required=True)
    b.add_argument("--shards-dir", required=True)
    b.add_argument("--release-csv", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--workers", type=int, required=True)
    s = sub.add_parser("build-from-sample")
    s.add_argument("--sample", required=True, help="sample_v1.json of src/utils/human_check_v1_sample.py")
    s.add_argument("--strata-counts", required=True, help="strata_counts_v1.csv of the same sampler run")
    s.add_argument("--clips-csv", required=True, help="release clips.csv the sampler read")
    s.add_argument("--density-count", required=True, help="density_count result json the sampler read")
    s.add_argument("--config", required=True)
    s.add_argument("--mining-config", required=True)
    s.add_argument("--masks-dir", required=True)
    s.add_argument("--shards-dir", required=True)
    s.add_argument("--shards-manifest", required=True,
                   help="manifest.json hf_shard_subset.py wrote with the shards; its 'missing' list (clips with masks "
                        "but no mp4 or json in the corpus shards) gives way to the reserves")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--workers", type=int, required=True)
    r = sub.add_parser("dry-run-sample")
    r.add_argument("--sample", required=True, help="sample_v1.json of src/utils/human_check_v1_sample.py")
    r.add_argument("--config", required=True)
    r.add_argument("--mining-config", required=True)
    r.add_argument("--masks-dir", required=True)
    r.add_argument("--out", required=True, help="dry-run json (summary, choices, per-clip pair facts)")
    r.add_argument("--workers", type=int, required=True)
    c = sub.add_parser("clean")
    c.add_argument("--out-dir", required=True)
    add_cache_policy_arg(c)
    fl = sub.add_parser("fetch-list")
    fl.add_argument("--manifest", required=True, help="a built kit's manifest_private.json")
    fl.add_argument("--ids", nargs="+", required=True, help="item ids, or the single word all")
    fl.add_argument("--extra-keys", nargs="*", required=True,
                    help="more clip keys to list (e.g. the keys hf_shard_subset.py --allow-missing names); none: "
                         "give the flag with no value")
    fl.add_argument("--out", required=True, help="subset json for hf_shard_subset.py / hf_mask_subset.py")
    rr = sub.add_parser("rerender")
    rr.add_argument("--manifest", required=True, help="the built kit's manifest_private.json")
    rr.add_argument("--ids", nargs="+", required=True, help="item ids, or the single word all")
    rr.add_argument("--items-public", required=True,
                    help="the built kit's items_public.json (filtered to --ids and copied), or the word none when the "
                         "kit has none")
    rr.add_argument("--config", required=True)
    rr.add_argument("--masks-dir", required=True)
    rr.add_argument("--shards-dir", required=True)
    rr.add_argument("--note", required=True, help="why the clips are redrawn (kept in the manifest's redraw record)")
    rr.add_argument("--out-dir", required=True)
    rr.add_argument("--workers", type=int, required=True)
    rc = sub.add_parser("render-copies")
    rc.add_argument("--manifest", required=True, help="a manifest_private.json whose items carry clip_key, pair and "
                                                       "render (the page clips' facts)")
    rc.add_argument("--ids", nargs="+", required=True, help="item ids, or the single word all")
    rc.add_argument("--config", required=True)
    rc.add_argument("--masks-dir", required=True)
    rc.add_argument("--shards-dir", required=True)
    rc.add_argument("--note", required=True, help="why the copies are made (kept in copies_report.json)")
    rc.add_argument("--out-dir", required=True)
    rc.add_argument("--workers", type=int, required=True)
    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "build-from-sample":
        cmd_build_from_sample(args)
    elif args.cmd == "dry-run-sample":
        cmd_dry_run_sample(args)
    elif args.cmd == "fetch-list":
        cmd_fetch_list(args)
    elif args.cmd == "rerender":
        cmd_rerender(args)
    elif args.cmd == "render-copies":
        cmd_render_copies(args)
    else:
        cmd_clean(args)


if __name__ == "__main__":
    main()
