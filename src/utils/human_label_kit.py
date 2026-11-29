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
  clean  guarded_delete (--cache-policy 2) of the scratch out dir once the kit is copied off the box.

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
"""
import argparse
import csv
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

N_SAMPLED_FRAMES = 16   # m10 decode_video_bytes(num_frames=16): the frame grid every mask / box lives on
STRATA = ("candidate", "near_negative", "far_negative")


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


def index_shards(shards_dir: Path, wanted: set) -> dict:
    """clip_key -> (tar path, mp4 member name) for the wanted clips (reads the json sidecars only)."""
    idx = {}
    for tar_path in sorted(Path(shards_dir).glob("*.tar")):
        with tarfile.open(tar_path) as tf:
            for m in tf:
                if not m.name.endswith(".json"):
                    continue
                meta = json.loads(tf.extractfile(m).read())
                key = f"{meta['section']}/{meta['video_id']}/{meta['source_file']}"
                if key in wanted:
                    idx[key] = (str(tar_path), m.name[:-5] + ".mp4")
    missing = wanted - set(idx)
    if missing:
        raise RuntimeError(f"index_shards: {len(missing)} selected clips not found in {shards_dir}: "
                           f"{sorted(missing)[:3]}")
    return idx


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
        for o, col in ((a, red), (b, blue)):
            bx, inside = _box_at(keys[o], f)
            if inside:   # outside the detection window there is no box (a held box drifts onto other people)
                y1, x1, y2, x2 = (bx * s).round().astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, rcfg["pair_thickness"])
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
        public.append({"id": it["id"], "clip": f"clips/{it['id']}.mp4",
                       "youtube": f"https://www.youtube.com/watch?v={vid}&t={t_link}s",
                       "auto_groups": fa["auto_groups"], "red_group": fa["red_group"],
                       "blue_group": fa["blue_group"], "example": it["id"].startswith("ex")})
        private.append({**{k: v for k, v in it.items() if k != "pair"},
                        "pair": {k: v for k, v in it["pair"].items()}, "render": fa,
                        "youtube_t_sec": t_link, "clip_offset_in_source_sec": round(off, 2)})
    (out / "items_public.json").write_text(json.dumps(public, indent=1))
    (out / "manifest_private.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "config": cfg, "mining": mcfg,
        "population": population, "items": private}, indent=1))
    sizes = [f["mp4_bytes"] for f in facts.values()]
    print(f"build: {len(items)} items + {len(examples)} example-pool items -> {out}; mp4 total "
          f"{sum(sizes) / 1e6:.1f} MB (max {max(sizes) / 1e3:.0f} KB)")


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
    c = sub.add_parser("clean")
    c.add_argument("--out-dir", required=True)
    add_cache_policy_arg(c)
    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    else:
        cmd_clean(args)


if __name__ == "__main__":
    main()
