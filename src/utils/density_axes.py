"""Density axes 3 to 5 of DENSEWORLD-115k (occlusion, interaction pressure, heterogeneity) from the m10 SAM 3 masks.
CPU only: reads the per-clip .npz files inside the m10 mask tar shards; nothing is recomputed on a GPU.

Built Thu Dec 3 2026 for plan row N3 and the benchmark gate "density on all 5 axes" (overleaf/TODOs.md). Axes 1 and 2
(agent count, agent pixel occupancy) are already in m10 segments.json; this module adds the other three.

What m10 saves per clip (src/m10_sam_segment.py save_clip_masks): Grounding DINO boxes on the anchor frames seed SAM 3,
which tracks each box over its 4-frame segment; per_object_bboxes_json = {obj_id: {frame: [y1, x1, y2, x2]}} (inclusive
pixel box of the object's mask), obj_id_to_cat_json = {obj_id: DINO category} for the objects accepted on their anchor
frame (these are the agents that n_agents counts). Per-object masks are not saved (only the dilated union), so every
geometric measure below uses the per-object mask boxes.

Agents: per anchor frame f (--anchor-frames, checked against the data: every categorized object must start on one),
the categorized objects with a box on f. Overlapping boxes are often one agent boxed twice (one vehicle as both car
and truck, a scooter and the scooter plus its neighbour) or one box around a group: boxes are visited in object-id
order and a box whose IoU with an already kept box is >= --dup-iou is dropped; with --drop-group-boxes, a box that
holds >= --group-min-members boxes of its own road-user group, each covered >= --group-cover by it, is dropped as a
group box. Raw, duplicate and group-box counts are all reported (the raw count is m10's n_agents, checked).

Per-clip axes (anchor frames pooled; NaN when the clip has no agent, or no pair where a pair is needed):
  Occlusion (axis 3)
    occluded_share       share of agents whose box is covered >= --occlusion-cover by another single agent's box
                         (cover = |box_i intersect box_j| / |box_i|)
    truncated_share      share of agents whose box touches the frame border (within --border-px pixels)
    overlap_pairs_iou>t  agent pairs per anchor frame with box IoU > t, for each t in --overlap-ious
    person_overlap_pairs_iou>t  the same for person-group pairs only (the CrowdHuman pair statistic)
  Interaction pressure (axis 4)
    close_pairs          agent pairs per anchor frame whose box centres are closer than d_max = W x
                         interaction_mining.max_distance_frame_fraction of --train-config (the spatial part of the
                         m10 candidate-interaction rule; the temporal part is m10's n_interactions, also reported)
    close_neighbour_share share of agents whose nearest other agent is within --nn-scale-k box scales, distance
                         divided by the mean of the two box scales sqrt(w h) (a lone agent counts as not close)
    median_nn_scaled     median over agents with a neighbour of that scaled nearest-neighbour distance
  Heterogeneity (axis 5)
    group_entropy_bits   Shannon entropy (bits) of the agents' shared road-user groups (--reference denseworld_group_map)
    n_groups             number of groups present; dominant_group = most frequent group (ties: --reference order)

Corpus statistics: clip means (clips with the measure defined) and pooled agent-level shares (sum over clips of the
numerator over the sum of the denominator, the way BDD100K reports occluded/truncated instances), with 95% percentile
intervals from resampling whole source videos of the scope (base_video_id of the release manifest; it equals
utils.action_labels._extract_video_id except for the 3 chunked long videos, where that helper gives one id per clip;
n_resamples / ci_level / seed from configs/pipeline.yaml via utils.bootstrap), overall, per capture mode and per VLM
crowd-density level (tags.json).
Comparison with BDD100K, nuScenes and CityPersons uses the published numbers in --reference (each with page and quote);
the output marks which comparisons share the definition and which do not.

USAGE (masks from HF: data/full_local/m10_sam_segment/masks-*.tar, 78 shards of ~1 GB, plus segments.json):
  python -u src/utils/density_axes.py extract \\
      --shards data/full_local/m10_sam_segment/masks-00000.tar data/full_local/m10_sam_segment/masks-00001.tar \\
      --segments data/full_local/m10_sam_segment/segments.json \\
      --out-dir data/full_local/density_axes/compact \\
      2>&1 | tee logs/density_axes_extract_$(date +%Y%m%d_%H%M%S).log
  python -u src/utils/density_axes.py measure \\
      --compact-dir data/full_local/density_axes/compact \\
      --segments data/full_local/m10_sam_segment/segments.json --tags data/full_local/tags.json \\
      --clips-csv src/hf_denseworld_115k/clips.csv \\
      --reference configs/density_axes_reference.yaml --train-config configs/train/surgery_3stage_DI_encoder.yaml \\
      --anchor-frames 0 4 8 12 --allow-count-mismatch <clip keys whose saved agents differ from n_agents> \\
      --dup-iou 0.7 --drop-group-boxes --group-cover 0.8 --group-min-members 2 \\
      --validity-note "<what the visual or human check of sampled box pairs found>" \\
      --occlusion-cover 0.3 --overlap-ious 0.3 0.5 --border-px 1 --nn-scale-k 2.0 --workers 12 \\
      --dataset-name DENSEWORLD-115k --published-comparison \\
      --clip-table data/full_local/density_axes/clip_axes.npz \\
      --out overleaf/v4_AAAI_workshop/common/results/density_axes_denseworld115k.json \\
      2>&1 | tee logs/density_axes_measure_$(date +%Y%m%d_%H%M%S).log

N35 reference sets (src/utils/driving_ref.py; BDD100K shown, nuScenes the same): the same thresholds, the reference
set's own segments / merged tags / clips.csv, --dataset-name BDD100K --no-published-comparison, --allow-count-mismatch
with no keys; the full command is in overleaf/v6_ICML_2027/notes/n35_runbook.md.
"""
import argparse
import csv
import gzip
import io
import json
import os
import sys
import tarfile
import time
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.video_ids import _extract_video_id  # noqa: E402  (same function utils.action_labels re-exports; no sklearn)
from utils.bootstrap import N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.config import load_train_config_with_extends  # noqa: E402


# ── extract ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def _npy_shape(zf: zipfile.ZipFile, name: str) -> tuple:
    """Shape of an .npy member from its header only (the mask array itself is never decompressed)."""
    with zf.open(name) as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            return np.lib.format.read_array_header_1_0(fh)[0]
        if version == (2, 0):
            return np.lib.format.read_array_header_2_0(fh)[0]
        raise RuntimeError(f"unsupported .npy format version {version} for {name}")


def _json_member(zf: zipfile.ZipFile, name: str):
    with zf.open(name) as fh:
        arr = np.lib.format.read_array(fh, allow_pickle=False)
    return json.loads(arr.item())


def extract_shard(tar_path: Path, safe_to_key: dict, out_path: Path) -> int:
    """One compact record per clip: frame size, and per categorized object its category and per-frame boxes."""
    recs = {}
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf:
            if not m.isfile():
                continue
            base = Path(m.name).name
            if not base.endswith(".npz"):
                raise RuntimeError(f"{tar_path}: unexpected member {m.name}")
            safe = base[:-len(".npz")]
            if safe not in safe_to_key:
                raise RuntimeError(f"{tar_path}: {base} matches no clip key of the segments file")
            key = safe_to_key[safe]
            if key in recs:
                raise RuntimeError(f"{tar_path}: duplicate member for {key}")
            zf = zipfile.ZipFile(io.BytesIO(tf.extractfile(m).read()))
            t, h, w = _npy_shape(zf, "agent_mask.npy")
            boxes = _json_member(zf, "per_object_bboxes_json.npy")
            cats = _json_member(zf, "obj_id_to_cat_json.npy")
            lacking = set(cats) - set(boxes)
            if lacking:
                raise RuntimeError(f"{key}: categorized objects {sorted(lacking)} have no box")
            recs[key] = {"t": int(t), "h": int(h), "w": int(w),
                         "agents": [[cats[o], boxes[o]] for o in sorted(cats, key=int)],
                         "n_uncategorized": len(set(boxes) - set(cats))}
    tmp = out_path.with_name(out_path.name + ".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(recs, f)
    os.replace(tmp, out_path)
    return len(recs)


def cmd_extract(a) -> None:
    seg = json.loads(a.segments.read_text())
    safe_to_key = {}
    for k in seg:
        s = k.replace("/", "__")
        if s in safe_to_key:
            raise RuntimeError(f"two clip keys map to the same mask file name {s}")
        safe_to_key[s] = k
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for sp in a.shards:
        out = a.out_dir / (sp.stem + ".json.gz")
        if out.exists():
            print(f"  keep {out} (already extracted)")
            continue
        t0 = time.time()
        n = extract_shard(sp, safe_to_key, out)
        print(f"  {sp.name}: {n} clips -> {out.name} in {time.time() - t0:.1f}s")


# ── measure ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def pair_geometry(b: np.ndarray) -> tuple:
    """Areas, IoU and cover (row i covered by column j) of inclusive pixel boxes [y1, x1, y2, x2]."""
    y1, x1, y2, x2 = b.T
    area = (y2 - y1 + 1) * (x2 - x1 + 1)
    ih = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]) + 1, 0, None)
    iw = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]) + 1, 0, None)
    inter = ih * iw
    iou = inter / (area[:, None] + area[None] - inter)
    cover = inter / area[:, None]
    return area, iou, cover


def dedup(b: np.ndarray, iou_thr: float) -> np.ndarray:
    """Indices kept after dropping boxes whose IoU with an earlier kept box is >= iou_thr (object-id order)."""
    if len(b) < 2:
        return np.arange(len(b))
    _, iou, _ = pair_geometry(b)
    keep = []
    for i in range(len(b)):
        if not keep or np.max(iou[i, keep]) < iou_thr:
            keep.append(i)
    return np.array(keep)


def group_boxes(b: np.ndarray, g: np.ndarray, cover_thr: float, min_members: int) -> np.ndarray:
    """Boolean mask of container boxes: boxes that hold >= min_members boxes of their own road-user group, each
    covered >= cover_thr by the container (a detection of a row of parked bikes or a group of people, not an agent)."""
    if len(b) <= min_members:
        return np.zeros(len(b), dtype=bool)
    _, _, cover = pair_geometry(b)          # cover[j, i] = share of box j inside box i
    np.fill_diagonal(cover, 0.0)
    same = g[:, None] == g[None]
    held = (cover >= cover_thr) & same       # held[j, i]: box j sits inside container i, same group
    return held.sum(axis=0) >= min_members


def entropy_bits(counts: np.ndarray) -> float:
    n = counts.sum()
    if n <= 0:
        return float("nan")
    p = counts[counts > 0] / n
    return float(-(p * np.log2(p)).sum())


def clip_axes(rec: dict, p: dict) -> dict:
    """All per-clip quantities for one compact record (p = thresholds, anchors, group map)."""
    anchors = p["anchors"]
    per = {f: ([], []) for f in anchors}
    for cat, fr in rec["agents"]:
        t0 = min(int(t) for t in fr)
        if t0 not in per:
            raise RuntimeError(f"agent first seen on frame {t0}, not one of the anchor frames {anchors}")
        if cat not in p["group_of"]:
            raise RuntimeError(f"DINO category {cat!r} is not in denseworld_group_map")
        per[t0][0].append(fr[str(t0)])
        per[t0][1].append(p["group_idx"][p["group_of"][cat]])
    h, w = rec["h"], rec["w"]
    d_max = p["close_frac"] * w
    ng = len(p["groups"])
    tot = Counter()
    gcount = np.zeros(ng)
    nn_all = []
    ov = {t: 0 for t in p["overlap_ious"]}
    pov = {t: 0 for t in p["overlap_ious"]}
    person = p["group_idx"]["person"]
    for f in anchors:
        boxes, grp = per[f]
        tot["n_raw"] += len(boxes)
        if not boxes:
            continue
        b = np.asarray(boxes, dtype=np.float64)
        g = np.asarray(grp)
        keep = dedup(b, p["dup_iou"])
        b, g = b[keep], g[keep]
        if p["drop_group_boxes"]:
            grp_box = group_boxes(b, g, p["group_cover"], p["group_min_members"])
            tot["n_group_boxes"] += int(grp_box.sum())
            b, g = b[~grp_box], g[~grp_box]
        n = len(b)
        tot["n"] += n
        gcount += np.bincount(g, minlength=ng)
        y1, x1, y2, x2 = b.T
        b_px = p["border_px"]
        tot["truncated"] += int(np.sum((y1 <= b_px) | (x1 <= b_px) | (y2 >= h - 1 - b_px) | (x2 >= w - 1 - b_px)))
        if n < 2:
            continue
        area, iou, cover = pair_geometry(b)
        np.fill_diagonal(cover, 0.0)
        tot["occluded"] += int(np.sum(cover.max(axis=1) >= p["occlusion_cover"]))
        iu = np.triu_indices(n, 1)
        both_person = (g[iu[0]] == person) & (g[iu[1]] == person)
        for t in p["overlap_ious"]:
            over = iou[iu] > t
            ov[t] += int(over.sum())
            pov[t] += int((over & both_person).sum())
        cy, cx = (y1 + y2) / 2.0, (x1 + x2) / 2.0
        dist = np.hypot(cy[:, None] - cy[None], cx[:, None] - cx[None])
        tot["close_pairs"] += int(np.sum(dist[iu] < d_max))
        scale = np.sqrt(area)
        dn = dist / ((scale[:, None] + scale[None]) / 2.0)
        np.fill_diagonal(dn, np.inf)
        nn = dn.min(axis=1)
        nn_all.append(nn)
        tot["close_nb"] += int(np.sum(nn <= p["nn_k"]))
    n_fr = len(anchors)
    n = tot["n"]
    nn_cat = np.concatenate(nn_all) if nn_all else np.array([])
    out = {"hw": (h, w), "n_agents_raw": tot["n_raw"], "n_agents": n, "n_group_boxes": tot["n_group_boxes"],
           "n_duplicates": tot["n_raw"] - n - tot["n_group_boxes"],
           "agents_per_frame": n / n_fr,
           "occluded": tot["occluded"], "truncated": tot["truncated"], "close_nb": tot["close_nb"],
           "occluded_share": tot["occluded"] / n if n else np.nan,
           "truncated_share": tot["truncated"] / n if n else np.nan,
           "close_pairs": tot["close_pairs"] / n_fr,
           "close_neighbour_share": tot["close_nb"] / n if n else np.nan,
           "median_nn_scaled": float(np.median(nn_cat)) if len(nn_cat) else np.nan,
           "group_entropy_bits": entropy_bits(gcount), "n_groups": int(np.sum(gcount > 0)),
           "dominant_group": p["groups"][int(np.argmax(gcount))] if n else "none",
           "group_counts": gcount}
    for t in p["overlap_ious"]:
        out[f"overlap_pairs_iou>{t}"] = ov[t] / n_fr
        out[f"person_overlap_pairs_iou>{t}"] = pov[t] / n_fr
    return out


def _measure_file(args) -> dict:
    path, p = args
    with gzip.open(path, "rt") as f:
        recs = json.load(f)
    return {k: clip_axes(r, p) for k, r in recs.items()}


def video_weights(n_videos: int) -> np.ndarray:
    """Bootstrap weights (n_resamples x n_videos): how often each source video is drawn when n_videos videos are
    drawn with replacement (multinomial counts), one row per resample."""
    rng = np.random.default_rng(_DEFAULT_SEED)
    return rng.multinomial(n_videos, np.full(n_videos, 1.0 / n_videos), size=N_BOOTSTRAP).astype(np.float64)


def ratio_ci(num: np.ndarray, den: np.ndarray, vid_idx: np.ndarray, n_videos: int, W: np.ndarray) -> dict:
    """sum(num) / sum(den) with a percentile interval over resampled source videos."""
    sn = np.bincount(vid_idx, weights=num, minlength=n_videos)
    sd = np.bincount(vid_idx, weights=den, minlength=n_videos)
    if sd.sum() <= 0:
        raise RuntimeError("empty denominator")
    point = sn.sum() / sd.sum()
    present = sd > 0
    Wp = W[:, present]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (Wp @ sn[present]) / (Wp @ sd[present])
    boot = boot[np.isfinite(boot)]
    a = (1.0 - CI_LEVEL) / 2.0
    lo, hi = np.quantile(boot, [a, 1.0 - a])
    return {"value": round(float(point), 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6),
            "n_videos": int(present.sum()), "n_valid_resamples": int(len(boot))}


def mean_ci(x: np.ndarray, vid_idx: np.ndarray, n_videos: int, W: np.ndarray) -> dict:
    """Clip mean of a per-clip value (NaN clips dropped), percentile interval over resampled source videos."""
    ok = np.isfinite(x)
    r = ratio_ci(np.where(ok, x, 0.0), ok.astype(np.float64), vid_idx, n_videos, W)
    xs = x[ok]
    r.update({"n_clips": int(ok.sum()), "median": round(float(np.median(xs)), 6),
              "p10": round(float(np.quantile(xs, 0.1)), 6), "p90": round(float(np.quantile(xs, 0.9)), 6)})
    return r


def entropy_ci(counts: np.ndarray, vid_idx: np.ndarray, n_videos: int, W: np.ndarray) -> dict:
    """Entropy (bits) of the pooled group counts, percentile interval over resampled source videos."""
    M = np.zeros((n_videos, counts.shape[1]))
    np.add.at(M, vid_idx, counts)
    present = M.sum(axis=1) > 0
    tot = W[:, present] @ M[present]
    tot = tot[tot.sum(axis=1) > 0]           # a resample drawing only agent-free videos has no entropy
    p_ = tot / tot.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = -np.where(p_ > 0, p_ * np.log2(p_), 0.0).sum(axis=1)
    a = (1.0 - CI_LEVEL) / 2.0
    lo, hi = np.quantile(boot, [a, 1.0 - a])
    return {"value": round(entropy_bits(M.sum(axis=0)), 6), "ci_lo": round(float(lo), 6),
            "ci_hi": round(float(hi), 6), "n_videos": int(present.sum()), "n_valid_resamples": int(len(boot))}


def group_shares(counts: np.ndarray, groups: list) -> dict:
    s = counts.sum()
    return {g: round(float(c / s), 6) for g, c in zip(groups, counts)}


AXES = {  # name -> (axis, per-clip key, pooled numerator/denominator keys or None)
    "occluded_share": ("occlusion", ("occluded", "n_agents")),
    "truncated_share": ("occlusion", ("truncated", "n_agents")),
    "close_pairs": ("interaction_pressure", None),
    "close_neighbour_share": ("interaction_pressure", ("close_nb", "n_agents")),
    "median_nn_scaled": ("interaction_pressure", None),
    "n_interactions_m10": ("interaction_pressure", None),
    "group_entropy_bits": ("heterogeneity", None),
    "n_groups": ("heterogeneity", None),
    "agents_per_frame": ("count_context", None),
    "person_per_frame": ("count_context", None),
}


def summarize(tab: dict, sel: np.ndarray, vid_idx: np.ndarray, names: list, groups: list) -> dict:
    """Statistics of the clips in sel; intervals resample the source videos of this scope only."""
    uniq, v = np.unique(vid_idx[sel], return_inverse=True)
    n_videos = len(uniq)
    W = video_weights(n_videos)
    out = {"n_clips": int(sel.sum()), "n_videos": int(n_videos),
           "share_clips_with_agents": round(float(np.mean(tab["n_agents"][sel] > 0)), 6),
           "clip_means": {}, "pooled_agent_shares": {}}
    for nm in names:
        out["clip_means"][nm] = mean_ci(tab[nm][sel], v, n_videos, W)
    for nm, (_, pooled) in AXES.items():
        if pooled:
            out["pooled_agent_shares"][nm] = ratio_ci(tab[pooled[0]][sel], tab[pooled[1]][sel], v, n_videos, W)
    gc = tab["group_counts"][sel]
    out["pooled_group_entropy_bits"] = entropy_ci(gc, v, n_videos, W)
    out["pooled_group_shares"] = group_shares(gc.sum(axis=0), groups)
    out["dominant_group_share_of_clips"] = {g: round(float(n / sel.sum()), 6)
                                            for g, n in Counter(tab["dominant_group"][sel]).most_common()}
    raw = tab["n_agents_raw"][sel].sum()
    if raw <= 0:
        raise RuntimeError("no raw agents in this scope")
    out["duplicate_share_of_raw_agents"] = round(float(tab["n_duplicates"][sel].sum() / raw), 6)
    out["group_box_share_of_raw_agents"] = round(float(tab["n_group_boxes"][sel].sum() / raw), 6)
    out["raw_agents_per_frame_mean"] = round(float(tab["agents_per_frame_raw"][sel].mean()), 6)
    return out


def reference_entropy(counts: dict, group_map: dict, excluded: list, groups: list) -> dict:
    """Pooled group entropy from published per-category counts (every category must be mapped or excluded)."""
    cat_to_group = {c: g for g, cs in group_map.items() for c in cs}
    unknown = set(counts) - set(cat_to_group) - set(excluded) - {"total"}
    if unknown:
        raise RuntimeError(f"published categories {sorted(unknown)} are neither mapped nor excluded")
    vec = np.zeros(len(groups))
    for c, n in counts.items():
        if c in cat_to_group:
            vec[groups.index(cat_to_group[c])] += n
    return {"entropy_bits": round(entropy_bits(vec), 6), "group_shares": group_shares(vec, groups),
            "n_boxes_mapped": int(vec.sum()), "max_entropy_bits_over_groups_present": round(float(np.log2(
                np.sum(vec > 0))), 6)}


def comparisons(summ: dict, ref: dict, groups: list, overlap_ious: list) -> dict:
    """DENSEWORLD (all clips and drive clips) next to the published numbers, each marked for definition match."""
    pub = ref["published"]
    allc, drive = summ["overall"], summ["by_capture_mode"]["drive"]
    bd, bm, ns, cp = pub["bdd100k_detection"], pub["bdd100k_mot"], pub["nuscenes"], pub["citypersons_pair_overlap"]

    def src(r):
        return {k: r[k] for k in ("citation", "url", "page", "where", "quote")}

    def dw(nm, kind):
        return {"all_clips": allc[kind][nm], "drive_clips": drive[kind][nm]}

    occl_det = bd["occluded"] / (bd["occluded"] + bd["not_occluded"])
    trunc_det = bd["truncated"] / (bd["truncated"] + bd["not_truncated"])
    out = {
        "truncation": {
            "denseworld_pooled_agent_share": dw("truncated_share", "pooled_agent_shares"),
            "bdd100k_detection_share": round(trunc_det, 6),
            "bdd100k_detection_source": src(bd),
            "bdd100k_mot_share": round(bm["truncated"]["total"] / bm["boxes"]["total"], 6),
            "bdd100k_mot_source": src(bm),
            "same_definition": "close",
            "note": "BDD100K flags an instance as truncated when it extends outside the image (annotator judgement); "
                    "DENSEWORLD counts an agent as truncated when its mask box touches the frame border. BDD100K "
                    "detection counts cover all 10 classes including signs and lights; the MOT numbers cover the 8 "
                    "dynamic classes and are printed rounded."},
        "occlusion": {
            "denseworld_pooled_agent_share": dw("occluded_share", "pooled_agent_shares"),
            "bdd100k_detection_share": round(occl_det, 6), "bdd100k_detection_source": src(bd),
            "bdd100k_mot_share": round(bm["occluded"]["total"] / bm["boxes"]["total"], 6),
            "bdd100k_mot_person_share": round(bm["occluded"]["person"] / bm["boxes"]["person"], 6),
            "bdd100k_mot_car_share": round(bm["occluded"]["car"] / bm["boxes"]["car"], 6),
            "bdd100k_mot_source": src(bm),
            "nuscenes": "no published visibility distribution found; visibility is defined over the 360-degree "
                        "panorama of six cameras (" + ns["visibility_definition"] + ")",
            "same_definition": False,
            "note": "Not the same quantity. BDD100K's occluded flag is an annotator judgement of occlusion by anything "
                    "(other road users, poles, signs, parked objects); DENSEWORLD's share counts only occlusion by "
                    "another detected agent, measured from mask boxes, and the detector misses heavily occluded "
                    "agents, so the DENSEWORLD number is closer to a lower bound of the BDD100K-style quantity."},
        "interaction_pressure": {
            "denseworld_person_overlap_pairs_per_frame": {
                str(t): dw(f"person_overlap_pairs_iou>{t}", "clip_means") for t in overlap_ious},
            "citypersons_person_pairs_per_image": cp["person_pairs_per_image"], "citypersons_source": src(cp),
            "denseworld_close_pairs_per_frame": dw("close_pairs", "clip_means"),
            "same_definition": False,
            "note": "Neither BDD100K nor nuScenes publishes a pair-proximity statistic, so no same-definition "
                    "comparison with them is possible without their annotations (both need a registered download). "
                    "The closest published pair statistic is CrowdHuman's person-pair overlap for CityPersons "
                    "(German driving frames); it uses full-body boxes, which overlap more than the visible-extent "
                    "mask boxes used here, so the comparison favours CityPersons. CityPersons frames are 2048x1024, "
                    "DENSEWORLD frames 854x480: small far persons are labelled there and often missed here."},
        "heterogeneity": {
            "denseworld_pooled_group_entropy_bits": {"all_clips": allc["pooled_group_entropy_bits"],
                                                     "drive_clips": drive["pooled_group_entropy_bits"]},
            "denseworld_pooled_group_shares": {"all_clips": allc["pooled_group_shares"],
                                               "drive_clips": drive["pooled_group_shares"]},
            "bdd100k_detection": reference_entropy(bd["instance_counts"], bd["group_map"], bd["excluded"], groups),
            "bdd100k_detection_source": src(bd),
            "bdd100k_mot": reference_entropy(bm["boxes"], bm["group_map"], bm["excluded"], groups),
            "bdd100k_mot_source": src(bm),
            "nuscenes": reference_entropy(ns["cuboid_counts"], ns["group_map"], ns["excluded"], groups),
            "nuscenes_source": {"url": ns["cuboid_counts_source"]["url"],
                                "secondary_url": ns["cuboid_counts_source"]["secondary_url"],
                                "note": ns["cuboid_counts_source"]["note"]},
            "same_definition": "corpus level only",
            "note": "Same formula on the same 6 shared groups: entropy of the pooled box counts per group. Per-clip "
                    "entropy cannot be computed from published numbers. The label sets differ: BDD100K has no "
                    "animal or rickshaw/cart class and nuScenes no rickshaw/cart class, so part of any gap is "
                    "what each dataset labels; DENSEWORLD boxes come from a detector (with duplicates removed), the "
                    "others from annotators."},
        "count_context": {
            "denseworld_persons_per_frame": dw("person_per_frame", "clip_means"),
            "bdd100k_persons_per_image": pub["bdd100k_persons_per_image"]["persons_per_image"],
            "bdd100k_source": src(pub["bdd100k_persons_per_image"]),
            "nuscenes_pedestrians_per_keyframe": ns["pedestrians_per_keyframe"], "nuscenes_source": src(ns),
            "note": "Context for the detector's recall, not a density axis of this module: nuScenes counts are over "
                    "six cameras (360 degrees) and lidar range, BDD100K over one 1280x720 frame."},
    }
    return out


def cmd_measure(a) -> None:
    ref = yaml.safe_load(a.reference.read_text())
    groups = list(ref["groups"])
    if "person" not in groups:
        raise RuntimeError("the shared taxonomy needs a 'person' group (person-pair statistics)")
    group_of = {}
    for g, cats in ref["denseworld_group_map"].items():
        if g not in groups:
            raise RuntimeError(f"denseworld_group_map group {g} is not in groups {groups}")
        for c in cats:
            if c in group_of:
                raise RuntimeError(f"category {c} is mapped twice")
            group_of[c] = g
    train_cfg = load_train_config_with_extends(str(a.train_config))
    close_frac = float(train_cfg["interaction_mining"]["max_distance_frame_fraction"])
    p = {"anchors": list(a.anchor_frames), "dup_iou": a.dup_iou, "occlusion_cover": a.occlusion_cover,
         "overlap_ious": list(a.overlap_ious), "border_px": a.border_px, "nn_k": a.nn_scale_k,
         "close_frac": close_frac, "groups": groups, "group_idx": {g: i for i, g in enumerate(groups)},
         "group_of": group_of, "drop_group_boxes": a.drop_group_boxes, "group_cover": a.group_cover,
         "group_min_members": a.group_min_members}

    files = sorted(a.compact_dir.glob("*.json.gz"))
    if not files:
        raise RuntimeError(f"no compact files in {a.compact_dir}")
    t0 = time.time()
    with Pool(a.workers) as pool:
        parts = pool.map(_measure_file, [(f, p) for f in files])
    res = {}
    for part in parts:
        dupe = set(res) & set(part)
        if dupe:
            raise RuntimeError(f"{len(dupe)} clips appear in two shards, e.g. {sorted(dupe)[:3]}")
        res.update(part)
    print(f"measured {len(res)} clips from {len(files)} shards in {time.time() - t0:.1f}s")

    seg = json.loads(a.segments.read_text())
    missing = sorted(set(seg) - set(res))
    extra = sorted(set(res) - set(seg))
    if missing or extra:
        raise RuntimeError(f"mask records vs segments.json: {len(missing)} missing (e.g. {missing[:3]}), "
                           f"{len(extra)} extra")
    keys = sorted(res)
    bad = {k: [res[k]["n_agents_raw"], seg[k]["n_agents"]] for k in keys
           if res[k]["n_agents_raw"] != seg[k]["n_agents"]}
    unexpected = sorted(set(bad) - set(a.allow_count_mismatch))
    if unexpected:
        raise RuntimeError(f"{len(unexpected)} clips: categorized anchor objects != segments.json n_agents "
                           f"(saved vs counted): {[(k, bad[k]) for k in unexpected[:5]]}")
    print(f"count mismatches allowed by --allow-count-mismatch: {bad}")
    tags = {f"{r['section']}/{r['video_id']}/{r['source_file']}": r for r in json.loads(a.tags.read_text())}
    lacking = [k for k in keys if k not in tags]
    if lacking:
        raise RuntimeError(f"{len(lacking)} clips have no tag record, e.g. {lacking[:3]}")

    per_clip_names = ["occluded_share", "truncated_share", "close_pairs", "close_neighbour_share",
                      "median_nn_scaled", "group_entropy_bits", "n_groups", "agents_per_frame"] + \
        [f"{pre}overlap_pairs_iou>{t}" for pre in ("", "person_") for t in a.overlap_ious]
    tab = {nm: np.array([res[k][nm] for k in keys], dtype=np.float64) for nm in per_clip_names}
    for nm in ("n_agents_raw", "n_agents", "n_duplicates", "n_group_boxes", "occluded", "truncated", "close_nb"):
        tab[nm] = np.array([res[k][nm] for k in keys], dtype=np.float64)
    tab["agents_per_frame_raw"] = tab["n_agents_raw"] / len(a.anchor_frames)
    tab["group_counts"] = np.stack([res[k]["group_counts"] for k in keys])
    tab["dominant_group"] = np.array([res[k]["dominant_group"] for k in keys])
    tab["n_interactions_m10"] = np.array([seg[k]["n_interactions"] for k in keys], dtype=np.float64)
    tab["person_per_frame"] = tab["group_counts"][:, groups.index("person")] / len(a.anchor_frames)
    names = per_clip_names + ["n_interactions_m10", "person_per_frame"]

    # Cluster on the source video. _extract_video_id is the directory above the clip, which for the chunked long
    # videos of the release manifest (chunk column set) is one directory per clip: use base_video_id there.
    with open(a.clips_csv, newline="") as f:
        manifest = {r["clip_key"]: r for r in csv.DictReader(f)}
    lacking = [k for k in keys if k not in manifest]
    if lacking:
        raise RuntimeError(f"{len(lacking)} clips are not in {a.clips_csv}, e.g. {lacking[:3]}")
    odd = [k for k in keys if manifest[k]["chunk"] == "" and manifest[k]["base_video_id"] != _extract_video_id(k)]
    if odd:
        raise RuntimeError(f"{len(odd)} unchunked clips whose base_video_id differs from the clip directory: {odd[:3]}")
    vids = np.array([manifest[k]["base_video_id"] for k in keys])
    uniq, vid_idx = np.unique(vids, return_inverse=True)
    cluster_note = {"cluster_id": "release manifest base_video_id",
                    "n_source_videos": int(len(uniq)),
                    "n_ids_from_extract_video_id": int(len({_extract_video_id(k) for k in keys})),
                    "n_chunked_clips": int(sum(manifest[k]["chunk"] != "" for k in keys)),
                    "note": "utils.action_labels._extract_video_id returns one id per clip for the chunked source "
                            "videos (clip directories <id>-<chunk>), which would treat their clips as independent"}
    print(f"clusters: {cluster_note}")
    mode = np.array([tags[k]["tour_type"] for k in keys])
    crowd = np.array([tags[k]["crowd_density"] for k in keys])
    summ = {"overall": summarize(tab, np.ones(len(keys), bool), vid_idx, names, groups),
            "by_capture_mode": {m: summarize(tab, mode == m, vid_idx, names, groups) for m in sorted(set(mode))},
            "by_crowd_density_tag": {c: summarize(tab, crowd == c, vid_idx, names, groups)
                                     for c in sorted(set(crowd))}}
    for scope, s in [("overall", summ["overall"])] + list(summ["by_capture_mode"].items()):
        cm = s["clip_means"]
        print(f"{scope:9s} n={s['n_clips']:6d} occl={s['pooled_agent_shares']['occluded_share']['value']:.4f} "
              f"trunc={s['pooled_agent_shares']['truncated_share']['value']:.4f} "
              f"close_pairs={cm['close_pairs']['value']:.3f} nn_share="
              f"{s['pooled_agent_shares']['close_neighbour_share']['value']:.4f} "
              f"H={s['pooled_group_entropy_bits']['value']:.4f} clipH={cm['group_entropy_bits']['value']:.4f}")

    definitions = {
        "agents": f"categorized m10 objects on their anchor frame (frames {list(a.anchor_frames)}); a box with IoU >= "
                  f"{a.dup_iou} to an earlier kept box on the same frame is the same agent boxed twice and dropped; "
                  + (f"then a box that holds >= {a.group_min_members} boxes of its own road-user group, each covered "
                     f">= {a.group_cover} by it, is a group box (a row of parked bikes, a cluster of people) and "
                     "dropped" if a.drop_group_boxes else "group boxes are kept (no container rule)"),
        "occluded_share": f"share of agents whose mask box is covered >= {a.occlusion_cover} by another single "
                          "agent's mask box (|A intersect B| / |A|); boxes carry no depth, so this counts an agent "
                          "behind another and also a small agent in front of a large one",
        "truncated_share": "share of agents whose mask box touches the frame border (within %d px)" % a.border_px,
        "overlap_pairs_iou>t": "agent pairs per anchor frame with mask-box IoU > t; person_ prefix: both agents in "
                               "the person group",
        "close_pairs": "agent pairs per anchor frame with box-centre distance < %.2f x frame width (spatial part of "
                       "the m10 candidate-interaction rule, interaction_mining.max_distance_frame_fraction of %s)"
                       % (close_frac, a.train_config),
        "close_neighbour_share": "share of agents whose nearest other agent on the same frame is within %.2f box "
                                 "scales (centre distance / mean of the two sqrt(w h)); a lone agent is not close"
                                 % a.nn_scale_k,
        "median_nn_scaled": "median over agents with a neighbour of that scaled nearest-neighbour distance",
        "n_interactions_m10": "m10 candidate interactions per clip: pairs whose mask centroids stay within the same "
                              "d_max for >= interaction_mining.min_overlap_frames consecutive frames (segments.json)",
        "group_entropy_bits": "Shannon entropy (bits) of the agents' shared road-user groups pooled over the anchor "
                              "frames of the clip",
        "pooled_group_entropy_bits": "entropy (bits) of the group counts pooled over all clips in scope",
        "groups": ref["denseworld_group_map"],
        "intervals": f"{100 * CI_LEVEL:.0f}% percentile intervals, whole source videos resampled "
                     f"({N_BOOTSTRAP} resamples, seed {_DEFAULT_SEED})",
    }
    if a.published_comparison:
        published = comparisons(summ, ref, groups, a.overlap_ious)
    else:
        published = {"skipped": "--no-published-comparison: the published BDD100K / nuScenes / CityPersons numbers "
                                "are compared with DENSEWORLD-115k only (its output keys are named denseworld_*)"}
    out = {"dataset": a.dataset_name, "n_clips": len(keys), "n_videos": int(len(uniq)),
           "segments": str(a.segments), "tags": str(a.tags), "reference": str(a.reference),
           "thresholds": {"anchor_frames": list(a.anchor_frames), "dup_iou": a.dup_iou,
                          "drop_group_boxes": a.drop_group_boxes, "group_cover": a.group_cover,
                          "group_min_members": a.group_min_members,
                          "occlusion_cover": a.occlusion_cover, "overlap_ious": list(a.overlap_ious),
                          "border_px": a.border_px, "nn_scale_k": a.nn_scale_k, "close_frac": close_frac},
           "clusters": cluster_note,
           "validity_note": a.validity_note,
           "count_mismatches_saved_vs_segments": {
               "clips": bad, "note": "agents saved in the mask file vs n_agents counted by m10; m10 reserves 100 "
                                     "object ids per (anchor, category) session, so a session with more than 100 "
                                     "boxes reuses ids of the next session and the saved file loses those agents"},
           "frame_size_hw": {f"{h}x{w}": n for (h, w), n in Counter(res[k]["hw"] for k in keys).most_common()},
           "definitions": definitions, "summary": summ,
           "comparison_published": published}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")
    a.clip_table.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.clip_table, keys=np.array(keys), groups=np.array(groups),
                        **{nm.replace(">", "_gt_"): tab[nm] for nm in tab})
    print(f"wrote {a.clip_table}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="mask tar shards -> compact per-shard records")
    e.add_argument("--shards", nargs="+", required=True, type=Path)
    e.add_argument("--segments", required=True, type=Path, help="m10 segments.json (clip-key universe)")
    e.add_argument("--out-dir", required=True, type=Path)
    m = sub.add_parser("measure", help="compact records -> per-clip axes table + corpus JSON")
    m.add_argument("--compact-dir", required=True, type=Path)
    m.add_argument("--segments", required=True, type=Path)
    m.add_argument("--tags", required=True, type=Path, help="data/full_local/tags.json (capture mode, crowd tag)")
    m.add_argument("--clips-csv", required=True, type=Path, help="release manifest (base_video_id = source video)")
    m.add_argument("--reference", required=True, type=Path, help="configs/density_axes_reference.yaml")
    m.add_argument("--train-config", required=True, type=Path, help="train yaml with interaction_mining (m10's)")
    m.add_argument("--anchor-frames", nargs="+", required=True, type=int)
    m.add_argument("--allow-count-mismatch", nargs="*", required=True,
                   help="clip keys whose saved agents may differ from segments.json n_agents (recorded in the output)")
    m.add_argument("--dup-iou", required=True, type=float)
    m.add_argument("--drop-group-boxes", required=True, action=argparse.BooleanOptionalAction,
                   help="drop container boxes that hold several boxes of their own road-user group")
    m.add_argument("--group-cover", required=True, type=float)
    m.add_argument("--group-min-members", required=True, type=int)
    m.add_argument("--validity-note", required=True, help="what the visual or human check of the boxes found")
    m.add_argument("--occlusion-cover", required=True, type=float)
    m.add_argument("--overlap-ious", nargs="+", required=True, type=float)
    m.add_argument("--border-px", required=True, type=int)
    m.add_argument("--nn-scale-k", required=True, type=float)
    m.add_argument("--workers", required=True, type=int)
    m.add_argument("--dataset-name", required=True,
                   help="the output's dataset field (DENSEWORLD-115k, or a N35 reference set such as BDD100K)")
    m.add_argument("--published-comparison", required=True, action=argparse.BooleanOptionalAction,
                   help="add the comparison with the published BDD100K / nuScenes / CityPersons numbers "
                        "(DENSEWORLD-115k run only; N35 reference runs pass --no-published-comparison)")
    m.add_argument("--clip-table", required=True, type=Path, help="per-clip axes .npz (input of scene_breakdown)")
    m.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.cmd == "extract":
        cmd_extract(a)
    else:
        cmd_measure(a)


if __name__ == "__main__":
    main()
