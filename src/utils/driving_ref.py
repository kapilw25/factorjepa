"""Scene-matched driving reference sets (BDD100K, nuScenes) in the DENSEWORLD-115k clip format. CPU only.

Plan row N35 (owner pick Wed Dec 23 2026): measure occlusion and interaction pressure on scene-matched BDD100K and
nuScenes clips with the DENSEWORLD-115k pipeline itself (same cut, tagger, detector, masks and density_axes.py
rules), each reference set on its own, so the comparison uses one definition on every side and Figure 3's pooled
"Representative West" series splits into BDD100K and nuScenes. Settings: configs/driving_ref.yaml.
Runbook: overleaf/v7_ICWM_2027/notes/n35_runbook.md.

Steps (CPU here; the GPU steps in parentheses are the corpus scripts themselves, unchanged):
  plan-bdd100k      index of the remote bdd100k_videos.zip (src/utils/remote_zip.py list) + the image labels ->
                    the members to extract: videos of datasets.bdd100k.download_splits, the same pre-filter, a
                    seeded sample of max_videos (then src/utils/remote_zip.py extract fetches only those members).
  prepare-bdd100k  BDD100K videos (<videos-root>/<split>/<name>.mov, 1280x720, 30 fps, 40 s) + the 100K image labels
                    (bdd100k_labels_images_{train,val}.json: attributes of the frame at 10 s, image name = video
                    name) -> documented pre-filter (datasets.bdd100k.prefilter) -> one source video per BDD100K video
                    (<videos-out>/<name>.mp4, height = pipeline.yaml data.download_resolution, the m01 download
                    height of DENSEWORLD-115k, frame rate kept) + the sources json in the window schema m02 reads
                    ({block: {city: {mode: [{id, window, cluster_id, ...}]}}}).
  prepare-nuscenes  nuScenes CAM_FRONT image chain of each scene (keyframes + sweeps in the devkit's
                    render_scene_channel order: the first sample's CAM_FRONT keyframe, then sample_data.next until
                    empty) -> one constant-frame-rate source video per scene (frames placed at their sample_data
                    timestamps, resampled to datasets.nuscenes.fps, same height) + the sources json.
  prune-raw         after prepare-<set>: re-checks every converted video against the sources json, then deletes the
                    raw downloads (BDD100K videos_root; nuScenes samples/, sweeps/, *.tgz) through utils.cache_policy
                    (--cache-policy 2); disk room on the GPU box.
  (src/m02_scene_detect.py --FULL cuts every source video exactly as DENSEWORLD-115k was cut: PySceneDetect content
   boundaries, greedy scene_detection.clip_min/max_duration clips, a last piece under the minimum absorbed,
   libx264 CRF data_prep.reencode_crf.)
  pack              m02 clips -> <local-data>/m00d_download_subset/subset-NNNNN.tar (<index>.mp4 + <index>.json sidecar,
                    the m03 schema m04/m10 read), <local-data>/manifest.json, clips.csv (release-manifest columns;
                    base_video_id = resampling cluster: the BDD100K video, the nuScenes log), the all-clips subset json
                    and the clip metadata json.
  prune-packed      after pack: checks every shard member against its clip file (byte size) and the manifest against
                    the metadata json, then deletes the source videos and the loose clip .mp4 files (policy 2).
  crop-dashboard    (BDD100K, owner pick Mon Dec 28 2026: crop and resegment) dashcams film the car's own hood and
                    dashboard at the bottom of the frame, which m10 segmented with the road as one huge road user. The
                    band is measured per source video on every packed clip of the video (configs/driving_ref.yaml
                    dashboard_crop: edges that stay put in every clip), the selected clips are cut to the rows above it
                    (same frame rate and frame count, libx264 at the source_video settings) and packed into a new
                    <local-data-out> in the same shard format, with a per-video crop report json.
  (src/m04_vlm_tag.py --FULL --output-dir <dir> tags every packed clip with the DENSEWORLD-115k tagger, Qwen3-VL-8B
   with the same prompt version and taxonomy; GPU.)
  select            m04 tags + pack metadata -> tags.json in the DENSEWORLD-115k schema (sidecar + VLM fields) for
                    every packed clip, and the scene-matched subset json (match block: tagger scene_type in the 6
                    Figure 3 scene types, capture mode, tagger time_of_day, a seeded cap per scene type).
  (src/m10_sam_segment.py --FULL --subset <matched> runs Grounding DINO + SAM 3 on the GPU, then
   src/utils/density_axes.py extract + measure with the DENSEWORLD-115k thresholds.)

Scene matching: the tagger needs a GPU (Qwen3-VL-8B), so the CPU steps only apply a documented metadata pre-filter
(BDD100K timeofday label, nuScenes description words); the scene type every series is split by is the tagger's,
the same definition as DENSEWORLD-115k (a rule on BDD100K's own scene label can name only residential and tunnel,
not market, promenade, heritage or commercial).

Clip key: <block>/<city>/<mode>/<cluster>/<source id>-NNN.mp4 (utils.video_ids._extract_video_id(key) = cluster).
BDD100K: bdd100k/us/drive/<video>/<video>-000.mp4. nuScenes: nuscenes/<location>/drive/<log>/<scene>-000.mp4.

USAGE (paths are examples; every path is a CLI argument):
    python -u src/utils/driving_ref.py plan-bdd100k --config configs/driving_ref.yaml \\
        --index data/driving_ref/raw/bdd100k/videos_zip_index.json \\
        --labels data/driving_ref/raw/bdd100k/100k/train \\
        --out data/driving_ref/raw/bdd100k/download_plan.json \\
        2>&1 | tee logs/n35_plan_bdd100k_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/driving_ref.py prepare-bdd100k--config configs/driving_ref.yaml \\
        --videos-root data/driving_ref/raw/bdd100k/videos \\
        --labels data/driving_ref/raw/bdd100k/labels/bdd100k_labels_images_train.json \\
        --videos-out data/driving_ref/bdd100k/videos --sources-out data/driving_ref/bdd100k/sources.json \\
        2>&1 | tee logs/n35_prepare_bdd100k_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/driving_ref.py prepare-nuscenes --config configs/driving_ref.yaml \\
        --dataroot data/driving_ref/raw/nuscenes --versions v1.0-trainval \\
        --videos-out data/driving_ref/nuscenes/videos --sources-out data/driving_ref/nuscenes/sources.json \\
        2>&1 | tee logs/n35_prepare_nuscenes_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/driving_ref.py pack --config configs/driving_ref.yaml --dataset bdd100k \\
        --sources data/driving_ref/bdd100k/sources.json --clips-dir data/driving_ref/bdd100k/clips \\
        --local-data data/driving_ref/bdd100k/local --clips-csv data/driving_ref/bdd100k/clips.csv \\
        --subset-out data/driving_ref/bdd100k/all_clips.json --metadata-out data/driving_ref/bdd100k/clips_meta.json \\
        --cache-policy 1 2>&1 | tee logs/n35_pack_bdd100k_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/driving_ref.py select --config configs/driving_ref.yaml --dataset bdd100k \\
        --vlm-tags data/driving_ref/bdd100k/m04_vlm_tag/tags.json --metadata data/driving_ref/bdd100k/clips_meta.json \\
        --tags-out data/driving_ref/bdd100k/tags.json --subset-out data/driving_ref/bdd100k/matched.json \\
        --report-out data/driving_ref/bdd100k/match_report.json \\
        2>&1 | tee logs/n35_select_bdd100k_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/driving_ref.py crop-dashboard --config configs/driving_ref.yaml --dataset bdd100k \\
        --local-data data/driving_ref/bdd100k/local --metadata data/driving_ref/bdd100k/clips_meta.json \\
        --subset data/driving_ref/bdd100k/matched.json --local-data-out data/driving_ref/bdd100k/local_crop \\
        --subset-out data/driving_ref/bdd100k/matched_crop.json \\
        --report-out data/driving_ref/bdd100k/crop_report.json --cache-policy 1 \\
        2>&1 | tee logs/n35_crop_dashboard_bdd100k_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.cache_policy import (  # noqa: E402
    add_cache_policy_arg, guarded_delete, guarded_glob_delete, is_recompute, resolve_cache_policy_interactive)
from utils.config import get_pipeline_config  # noqa: E402
from utils.data_paths import artifact, shards_dir  # noqa: E402
from utils.video_ids import _extract_video_id  # noqa: E402

_MB = 1024 * 1024
_US = 1e6                       # nuScenes timestamps are microseconds
_SETTINGS_NAME = "source_video_settings.json"
_CLIP_COLUMNS = ["clip_key", "section", "base_video_id", "chunk", "video_id", "clip_index", "duration_sec", "size_mb",
                 "status", "source_video", "clip_start_sec", "clip_end_sec", "width", "height"]
_VLM_FIELDS = ("scene_type", "time_of_day", "crowd_density")   # read by select, density_axes.py and the figure


# ── shared ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def load_cfg(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def dataset_cfg(cfg: dict, dataset: str) -> dict:
    """The datasets.<dataset> block; its block name must be one m02 maps (pipeline.yaml data.window_source_blocks)."""
    d = cfg["datasets"][dataset]
    blocks = get_pipeline_config()["data"]["window_source_blocks"]
    if d["block"] not in blocks:
        raise RuntimeError(f"datasets.{dataset}.block={d['block']!r} is not in pipeline.yaml "
                           f"data.window_source_blocks {blocks}: m02 would put its clips in 'unsorted/'")
    return d


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def probe(path: Path, count_frames: bool) -> dict:
    """Displayed width and height, mean frame rate and duration of the first video stream (+ decoded frame count);
    fails loud. A display-matrix rotation of +-90 degrees (BDD100K .mov files are stored 720x1280 with rotation 90;
    ffmpeg turns them upright when it transcodes) swaps the coded width and height."""
    entries = "stream=width,height,avg_frame_rate" + (",nb_read_frames" if count_frames else "")
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           entries + ":stream_side_data=rotation:format=duration",
           "-of", "json"] + (["-count_frames"] if count_frames else []) + [str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {res.stderr[-400:]}")
    j = json.loads(res.stdout)
    if not j.get("streams"):  # audit-ok: ffprobe output schema, an audio-only or broken file has no streams key
        raise RuntimeError(f"{path}: no video stream")
    s = j["streams"][0]
    num, den = (float(x) for x in s["avg_frame_rate"].split("/"))
    if den <= 0 or num <= 0:
        raise RuntimeError(f"{path}: unreadable frame rate {s['avg_frame_rate']}")
    rot = [int(d["rotation"]) for d in s["side_data_list"] if "rotation" in d] if "side_data_list" in s else []
    if len(rot) > 1:
        raise RuntimeError(f"{path}: {len(rot)} rotation entries {rot}")
    rot = rot[0] % 360 if rot else 0
    if rot not in (0, 90, 180, 270):
        raise RuntimeError(f"{path}: display rotation {rot} is not a multiple of 90 degrees")
    w, h = (int(s["height"]), int(s["width"])) if rot in (90, 270) else (int(s["width"]), int(s["height"]))
    out = {"width": w, "height": h, "rotation": rot, "fps": round(num / den, 3),
           "duration_sec": round(float(j["format"]["duration"]), 3)}
    if count_frames:
        out["n_frames"] = int(s["nb_read_frames"])
    return out


def source_video_args(sv: dict, height: int, pre_filters: list) -> list:
    """ffmpeg output options of a source video: optional frame-rate filter, scale to the DENSEWORLD-115k download
    height keeping the aspect ratio (even width), no audio, libx264 at the near-lossless intermediate CRF."""
    vf = ",".join(pre_filters + [f"scale=-2:{height}"])
    return ["-vf", vf, "-an", "-c:v", sv["codec"], "-crf", str(sv["crf"]), "-preset", sv["preset"],
            "-pix_fmt", sv["pix_fmt"], "-movflags", "+faststart", "-f", "mp4"]


def run_ffmpeg(in_args: list, out_args: list, out: Path) -> None:
    """ffmpeg into <out>.part (not *.mp4, so m02's *.mp4 glob never sees a half-written file), then atomic rename."""
    part = out.with_name(out.name + ".part")
    cmd = ["ffmpeg", "-y", "-nostdin", "-loglevel", "error", *in_args, *out_args, str(part)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not part.exists() or part.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg failed for {out.name}: {res.stderr[-600:]}")
    os.replace(part, out)


def check_settings(videos_out: Path, settings: dict) -> None:
    """Reuse of earlier source videos is only safe under the same encode settings: record them once, fail on change."""
    videos_out.mkdir(parents=True, exist_ok=True)
    f = videos_out / _SETTINGS_NAME
    if f.exists():
        old = json.loads(f.read_text())
        if old != settings:
            raise RuntimeError(f"{videos_out} holds source videos made with other settings {old} (now {settings}); "
                               "use a new --videos-out")
    else:
        write_json(f, settings)


def seeded_sample(items: list, k: int) -> list:
    """k items in their original order, drawn without replacement with pipeline.yaml data_prep.default_seed."""
    if len(items) <= k:
        return list(items)
    rng = np.random.default_rng(get_pipeline_config()["data_prep"]["default_seed"])
    return [items[i] for i in sorted(rng.choice(len(items), size=k, replace=False))]


def sources_doc(block: str, tree: dict, provenance: dict) -> dict:
    n = sum(len(v) for m in tree.values() for v in m.values())
    if n == 0:
        raise RuntimeError("no source video passed the pre-filter")
    return {block: tree, "provenance": provenance}


# ── prepare-bdd100k ─────────────────────────────────────────────────────────────────────────────────────────────────

def _bdd_label_records(p: Path) -> list:
    """Records of one labels path: a bdd100k_labels_images_<split>.json list file (the portal's layout), or a folder
    of per-video record files <name>.json (bdd100k_labels.zip on the BDD100K server since 2025: 100k/<split>/, each a
    dict with name, attributes and frames; the frame is the one at 10 s, as in the images json)."""
    p = Path(p)
    if p.is_dir():
        files = sorted(p.glob("*.json"))
        if not files:
            raise RuntimeError(f"{p}: folder holds no <name>.json label record")
        recs = []
        for f in files:
            r = json.loads(f.read_text())
            if not isinstance(r, dict) or r["name"].rsplit(".", 1)[0] != f.stem:
                raise RuntimeError(f"{f}: expected one record named {f.stem}")
            recs.append(r)
        return recs
    recs = json.loads(p.read_text())
    if not isinstance(recs, list):
        raise RuntimeError(f"{p}: expected a list of image records")
    return recs


def load_bdd_labels(paths: list) -> dict:
    """{video name: attributes} from BDD100K labels (one record per video: its frame at 10 s); each path is a list
    file or a folder of per-video records (_bdd_label_records)."""
    out = {}
    for p in paths:
        for r in _bdd_label_records(p):
            stem = r["name"].rsplit(".", 1)[0]
            if stem in out:
                raise RuntimeError(f"{p}: image {r['name']} appears twice")
            out[stem] = r["attributes"]
    return out


def bdd_prefilter(items: list, labels: dict, rule: dict) -> tuple:
    """(kept [(obj, attributes)], skipped Counter) for items [(video name, obj)] under the image-label rule
    {attribute: allowed values}; a video with no label record is skipped. Shared by plan-bdd100k (archive members)
    and prepare-bdd100k (files on disk)."""
    skipped, kept = Counter(), []
    for stem, obj in items:
        if stem not in labels:
            skipped["no label record"] += 1
            continue
        attrs = labels[stem]
        bad = [k for k, allowed in rule.items() if attrs[k] not in allowed]
        if bad:
            skipped[f"{bad[0]}={attrs[bad[0]]}"] += 1
            continue
        kept.append((obj, attrs))
    return kept, skipped


def plan_bdd100k(a) -> None:
    """Members of the remote bdd100k_videos.zip to extract: videos of datasets.bdd100k.download_splits with a video
    extension, the prefilter, then a seeded sample of max_videos (the same rule and sample size prepare-bdd100k applies
    to the files on disk, so it keeps every extracted video)."""
    cfg = load_cfg(a.config)
    d = dataset_cfg(cfg, "bdd100k")
    idx = json.loads(a.index.read_text())
    if idx["url"] != d["videos_zip"]["url"]:
        raise RuntimeError(f"{a.index} lists {idx['url']}, config datasets.bdd100k.videos_zip.url is "
                           f"{d['videos_zip']['url']}")
    splits = set(d["download_splits"])
    vids = sorted((m["name"] for m in idx["members"] if not m["name"].endswith("/")
                   and Path(m["name"]).suffix.lower() in d["video_exts"]
                   and Path(m["name"]).parent.name in splits), key=lambda n: Path(n).stem)
    if not vids:
        raise RuntimeError(f"{a.index}: no {d['video_exts']} member in a split folder {sorted(splits)}")
    dup = [s for s, n in Counter(Path(v).stem for v in vids).items() if n > 1]
    if dup:
        raise RuntimeError(f"{len(dup)} video names appear twice in {a.index}, e.g. {dup[:3]}")
    by_split = Counter(Path(v).parent.name for v in vids)
    rule = d["prefilter"]["attributes"]
    kept, skipped = bdd_prefilter([(Path(v).stem, v) for v in vids], load_bdd_labels(a.labels), rule)
    n_pass = len(kept)
    chosen = seeded_sample(kept, d["max_videos"])
    size = {m["name"]: m["file_size"] for m in idx["members"]}
    n_bytes = sum(size[v] for v, _ in chosen)
    print(f"BDD100K archive: {idx['n_members']} members, {len(vids)} videos in {dict(by_split)}, {n_pass} pass "
          f"{rule}, {len(chosen)} chosen ({n_bytes / 1e9:.2f} GB); skipped {dict(skipped)}")
    write_json(a.out, {"members": [v for v, _ in chosen], "n_members_in_zip": idx["n_members"],
                       "n_videos_in_splits": dict(by_split), "n_pass": n_pass, "skipped": dict(skipped),
                       "prefilter": {"attributes": rule, "rule": "BDD100K image-label attributes of the frame at 10 s"},
                       "max_videos": d["max_videos"], "seed": get_pipeline_config()["data_prep"]["default_seed"],
                       "bytes": n_bytes, "url": idx["url"], "index": str(a.index),
                       "labels": [str(x) for x in a.labels],
                       "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"wrote {a.out}")


def _bdd_one(p: Path, attrs: dict, a, sv: dict, height: int) -> dict:
    out = a.videos_out / f"{p.stem}.mp4"
    src = probe(p, count_frames=False)
    if not out.exists():
        run_ffmpeg(["-i", str(p)], source_video_args(sv, height, []), out)
    got = probe(out, count_frames=False)
    if got["height"] != height:
        raise RuntimeError(f"{out}: height {got['height']} != {height}")
    return {"id": p.stem, "title": f"BDD100K {p.parent.name} {p.stem}", "window": [0.0, got["duration_sec"]],
            "cluster_id": p.stem, "split": p.parent.name, "source_path": str(p),
            "native_wh": [src["width"], src["height"]], "native_fps": src["fps"],
            "out_wh": [got["width"], got["height"]], "out_fps": got["fps"], "attributes": attrs}


def prepare_bdd100k(a) -> None:
    cfg = load_cfg(a.config)
    d = dataset_cfg(cfg, "bdd100k")
    sv = cfg["source_video"]
    height = get_pipeline_config()["data"]["download_resolution"]
    check_settings(a.videos_out, {"source_video": {k: sv[k] for k in ("codec", "crf", "preset", "pix_fmt")},
                                  "height": height, "dataset": "bdd100k"})
    labels = load_bdd_labels(a.labels)
    vids = sorted(p for ext in d["video_exts"] for p in a.videos_root.rglob(f"*{ext}"))
    if not vids:
        raise RuntimeError(f"no {d['video_exts']} video under {a.videos_root}")
    dup = [s for s, n in Counter(p.stem for p in vids).items() if n > 1]
    if dup:
        raise RuntimeError(f"{len(dup)} video names appear twice under {a.videos_root}, e.g. {dup[:3]}")
    rule = d["prefilter"]["attributes"]
    kept, skipped = bdd_prefilter([(p.stem, p) for p in vids], labels, rule)
    n_pass = len(kept)
    kept = seeded_sample(kept, d["max_videos"])
    print(f"BDD100K: {len(vids)} videos, {n_pass} pass {rule}, {len(kept)} kept; skipped {dict(skipped)}")
    t0 = time.time()
    with ThreadPoolExecutor(sv["workers"]) as pool:     # threads only wait on ffmpeg subprocesses
        entries = list(pool.map(lambda pa: _bdd_one(pa[0], pa[1], a, sv, height), kept))
    print(f"  {len(entries)} source videos in {a.videos_out} ({time.time() - t0:.0f} s)")
    prov = {"built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": str(a.config),
            "dataset": d["name"], "videos_root": str(a.videos_root), "labels": [str(x) for x in a.labels],
            "n_videos_found": len(vids), "prefilter": {"attributes": rule, "n_pass": n_pass, "skipped": dict(skipped),
                                                       "rule": "BDD100K image-label attributes of the frame at 10 s"},
            "max_videos": d["max_videos"], "seed": get_pipeline_config()["data_prep"]["default_seed"],
            "height": height, "source_video": sv}
    write_json(a.sources_out, sources_doc(d["block"], {d["city"]: {d["mode"]: entries}}, prov))
    print(f"wrote {a.sources_out}")


# ── prepare-nuscenes ────────────────────────────────────────────────────────────────────────────────────────────────

def load_table(root: Path, version: str, name: str) -> list:
    p = root / version / f"{name}.json"
    if not p.exists():
        raise RuntimeError(f"nuScenes table {p} missing (extract {version}_meta.tgz into {root})")
    return json.loads(p.read_text())


def camera_chains(root: Path, version: str, channel: str) -> tuple:
    """(scenes, logs by token, {scene token: CAM chain}) of one nuScenes version. A chain starts at the first sample's
    keyframe of the channel and follows sample_data.next to the end (the devkit's render_scene_channel order); it
    must hold exactly the scene's nbr_samples keyframes, all of samples of this scene, with rising timestamps."""
    sensors = [s["token"] for s in load_table(root, version, "sensor") if s["channel"] == channel]
    if len(sensors) != 1:
        raise RuntimeError(f"{version}: {len(sensors)} sensors named {channel}")
    cs = {c["token"] for c in load_table(root, version, "calibrated_sensor") if c["sensor_token"] == sensors[0]}
    sd = {r["token"]: r for r in load_table(root, version, "sample_data") if r["calibrated_sensor_token"] in cs}
    kf = {}
    for r in sd.values():
        if r["is_key_frame"]:
            if r["sample_token"] in kf:
                raise RuntimeError(f"{version}: two {channel} keyframes for sample {r['sample_token']}")
            kf[r["sample_token"]] = r
    sample_scene = {s["token"]: s["scene_token"] for s in load_table(root, version, "sample")}
    logs = {lg["token"]: lg for lg in load_table(root, version, "log")}
    scenes = load_table(root, version, "scene")
    chains = {}
    for sc in scenes:
        if sc["first_sample_token"] not in kf:
            raise RuntimeError(f"{version} {sc['name']}: no {channel} keyframe for its first sample")
        chain = [kf[sc["first_sample_token"]]]
        while chain[-1]["next"]:
            chain.append(sd[chain[-1]["next"]])
        ts = np.array([r["timestamp"] for r in chain])
        if np.any(np.diff(ts) <= 0):
            raise RuntimeError(f"{version} {sc['name']}: {channel} timestamps do not rise along the chain")
        keys = [r for r in chain if r["is_key_frame"]]
        foreign = [r["sample_token"] for r in keys if sample_scene[r["sample_token"]] != sc["token"]]
        if len(keys) != sc["nbr_samples"] or foreign:
            raise RuntimeError(f"{version} {sc['name']}: chain holds {len(keys)} keyframes ({len(foreign)} of other "
                               f"scenes), scene.json says nbr_samples={sc['nbr_samples']}")
        chains[sc["token"]] = chain
    return scenes, logs, chains


def _concat_list(files: list, ts_us: np.ndarray) -> str:
    """ffconcat list placing each frame at its own timestamp (the last frame repeated so its duration counts)."""
    dt = np.diff(ts_us) / _US
    lines = ["ffconcat version 1.0"]
    for f, dur in zip(files, list(dt) + [float(np.median(dt))]):
        lines += ["file '" + str(f).replace("'", "'\\''") + "'", f"duration {dur:.6f}"]
    lines.append("file '" + str(files[-1]).replace("'", "'\\''") + "'")
    return "\n".join(lines) + "\n"


def _nus_one(item: dict, a, sv: dict, height: int, fps: float) -> dict:
    out = a.videos_out / f"{item['id']}.mp4"
    if not out.exists():
        with tempfile.TemporaryDirectory(prefix="n35_concat_") as td:
            lst = Path(td) / "frames.ffconcat"
            lst.write_text(_concat_list(item.pop("_files"), item.pop("_ts")))
            run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst)],
                       source_video_args(sv, height, [f"fps={fps}"]), out)
    else:
        item.pop("_files")
        item.pop("_ts")
    got = probe(out, count_frames=False)
    if got["height"] != height:
        raise RuntimeError(f"{out}: height {got['height']} != {height}")
    item.update({"window": [0.0, got["duration_sec"]], "out_wh": [got["width"], got["height"]],
                 "out_fps": got["fps"]})
    return item


def prepare_nuscenes(a) -> None:
    cfg = load_cfg(a.config)
    d = dataset_cfg(cfg, "nuscenes")
    sv = cfg["source_video"]
    height = get_pipeline_config()["data"]["download_resolution"]
    check_settings(a.videos_out, {"source_video": {k: sv[k] for k in ("codec", "crf", "preset", "pix_fmt")},
                                  "height": height, "fps": d["fps"], "channel": d["channel"], "dataset": "nuscenes"})
    excl = {w.lower() for w in d["prefilter"]["description_exclude_words"]}
    skipped, cands, seen = Counter(), [], set()
    for version in a.versions:
        scenes, logs, chains = camera_chains(a.dataroot, version, d["channel"])
        for sc in sorted(scenes, key=lambda s: s["name"]):
            if sc["name"] in seen:
                raise RuntimeError(f"scene {sc['name']} appears in two versions")
            seen.add(sc["name"])
            hit = sorted(excl & set(re.findall(r"[a-z0-9]+", sc["description"].lower())))
            if hit:
                skipped[f"description word {hit[0]!r}"] += 1
                continue
            chain = chains[sc["token"]]
            files = [(a.dataroot / r["filename"]).resolve() for r in chain]   # ffconcat resolves relative paths
                                                                                # against the list file's folder
            present = [f.exists() for f in files]
            if not any(present):
                skipped["frames not on disk (blob not downloaded)"] += 1
                continue
            if not all(present):
                miss = [str(f) for f, ok in zip(files, present) if not ok]
                raise RuntimeError(f"{sc['name']}: {len(miss)} of {len(files)} {d['channel']} frames missing, "
                                   f"e.g. {miss[:3]} (partly extracted blob?)")
            log = logs[sc["log_token"]]
            if not log["logfile"]:
                raise RuntimeError(f"{sc['name']}: log {sc['log_token']} has no logfile name (the cluster id)")
            ts = np.array([r["timestamp"] for r in chain], dtype=np.float64)
            span = (ts[-1] - ts[0]) / _US
            cands.append({"id": sc["name"], "title": sc["description"], "cluster_id": log["logfile"],
                          "log": log["logfile"], "location": log["location"], "date_captured": log["date_captured"],
                          "scene_token": sc["token"], "version": version, "n_source_frames": len(chain),
                          "n_keyframes": sc["nbr_samples"], "source_span_sec": round(span, 3),
                          "native_wh": [chain[0]["width"], chain[0]["height"]],
                          "native_fps": round((len(chain) - 1) / span, 3), "_files": files, "_ts": ts})
    n_pass = len(cands)
    cands = seeded_sample(cands, d["max_scenes"])
    print(f"nuScenes: {len(seen)} scenes in {a.versions}, {n_pass} pass, {len(cands)} kept; skipped {dict(skipped)}")
    t0 = time.time()
    with ThreadPoolExecutor(sv["workers"]) as pool:     # threads only wait on ffmpeg subprocesses
        entries = list(pool.map(lambda it: _nus_one(it, a, sv, height, d["fps"]), cands))
    print(f"  {len(entries)} source videos in {a.videos_out} ({time.time() - t0:.0f} s)")
    tree = {}
    for e in entries:
        tree.setdefault(e["location"], {}).setdefault(d["mode"], []).append(e)
    prov = {"built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": str(a.config),
            "dataset": d["name"], "dataroot": str(a.dataroot), "versions": list(a.versions), "channel": d["channel"],
            "n_scenes_found": len(seen), "prefilter": {"description_exclude_words": sorted(excl), "n_pass": n_pass,
                                                       "skipped": dict(skipped)},
            "max_scenes": d["max_scenes"], "seed": get_pipeline_config()["data_prep"]["default_seed"],
            "height": height, "fps": d["fps"], "source_video": sv,
            "chain_rule": "first sample's keyframe of the channel, then sample_data.next until empty "
                          "(nuscenes-devkit NuScenesExplorer.render_scene_channel order)"}
    write_json(a.sources_out, sources_doc(d["block"], tree, prov))
    print(f"wrote {a.sources_out}")


# ── prune-raw ───────────────────────────────────────────────────────────────────────────────────────────────────────

def prune_raw(a) -> None:
    """Delete the raw downloads of a set once prepare-<set> has converted them (disk room on the GPU box, Dec 27 2026).
    Every source entry's converted video must exist with the download height and the duration recorded in the sources
    json (re-probed). BDD100K: every raw video under the provenance videos_root must be a listed source (an unconverted
    download is never deleted), then videos_root goes. nuScenes: samples/, sweeps/ and the *.tgz meta archives under
    the provenance dataroot go (the version tables stay). Deletes only through utils.cache_policy (policy 2)."""
    a.cache_policy = resolve_cache_policy_interactive(a.cache_policy)
    cfg = load_cfg(a.config)
    d = dataset_cfg(cfg, a.dataset)
    src = json.loads(a.sources.read_text())
    prov = src["provenance"]
    if prov["dataset"] != d["name"]:
        raise RuntimeError(f"{a.sources} is a {prov['dataset']} sources json, not {d['name']}")
    entries = [v for modes in src[d["block"]].values() for vids in modes.values() for v in vids]
    height = get_pipeline_config()["data"]["download_resolution"]

    def check(e):
        out = a.videos_out / f"{e['id']}.mp4"
        if not out.exists():
            return f"{out} missing"
        pr = probe(out, count_frames=False)
        if pr["height"] != height or pr["duration_sec"] != e["window"][1]:
            return f"{out}: height {pr['height']}, {pr['duration_sec']} s (sources json: {height}, {e['window'][1]} s)"
        return None

    with ThreadPoolExecutor(cfg["source_video"]["workers"]) as pool:     # threads only wait on ffprobe
        bad = [m for m in pool.map(check, entries) if m]
    if bad:
        raise RuntimeError(f"{len(bad)} of {len(entries)} converted videos fail the check, e.g. {bad[:3]}")
    if a.dataset == "bdd100k":
        root = Path(prov["videos_root"])
        on_disk = {p.resolve() for ext in d["video_exts"] for p in root.rglob(f"*{ext}")}
        listed = {Path(e["source_path"]).resolve() for e in entries}
        unconverted = sorted(on_disk - listed)
        if unconverted:
            raise RuntimeError(f"{len(unconverted)} raw videos under {root} are not in {a.sources}, e.g. "
                               f"{[str(p) for p in unconverted[:3]]}: refusing to delete them")
        targets = [root]
    else:
        root = Path(prov["dataroot"])
        targets = [root / "samples", root / "sweeps"] + sorted(root.glob("*.tgz"))
    gb = sum(f.stat().st_size for t in targets if t.exists()
             for f in ([t] if t.is_file() else t.rglob("*")) if f.is_file()) / 1e9
    print(f"{d['name']}: {len(entries)} converted videos checked in {a.videos_out}; raw inputs {gb:.1f} GB: "
          f"{[str(t) for t in targets]}")
    for t in targets:
        guarded_delete(t, a.cache_policy, label=f"{d['name']} raw input (converted into {a.videos_out})")


# ── pack ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def pack(a) -> None:
    a.cache_policy = resolve_cache_policy_interactive(a.cache_policy)
    cfg = load_cfg(a.config)
    d = dataset_cfg(cfg, a.dataset)
    blk = d["block"]
    sources = json.loads(a.sources.read_text())
    if blk not in sources:
        raise RuntimeError(f"{a.sources} has no {blk!r} block (keys {list(sources)})")
    entries, rows, meta, videos = [], [], [], []
    for city, modes in sources[blk].items():
        for mode, vids in modes.items():
            section = f"{blk}/{city}/{mode}"
            for v in vids:
                videos.append(v)
                plan_f = a.clips_dir / section / f"{v['id']}.intervals.json"
                if not plan_f.exists():
                    raise RuntimeError(f"m02 has not cut {v['id']} ({plan_f} missing)")
                plan = json.loads(plan_f.read_text())["intervals"]
                for i, (s, e) in enumerate(plan):
                    clip = a.clips_dir / section / f"{v['id']}-{i:03d}.mp4"
                    if not clip.exists():
                        raise RuntimeError(f"m02 planned {clip} but it is not on disk (failed encode?)")
                    pr = probe(clip, count_frames=False)
                    key = f"{section}/{v['cluster_id']}/{clip.name}"
                    if _extract_video_id(key) != v["cluster_id"]:
                        raise RuntimeError(f"{key}: video id {_extract_video_id(key)} != cluster {v['cluster_id']}")
                    side = {"video_id": v["cluster_id"], "section": section, "tier": blk, "city": city,
                            "tour_type": mode, "duration_sec": round(pr["duration_sec"], 2),
                            "size_mb": round(clip.stat().st_size / _MB, 2), "source_file": clip.name,
                            "source_video": v["id"], "dataset": d["name"]}
                    entries.append((clip, side))
                    rows.append({"clip_key": key, "section": section, "base_video_id": v["cluster_id"], "chunk": "",
                                 "video_id": v["cluster_id"], "clip_index": i, "duration_sec": side["duration_sec"],
                                 "size_mb": side["size_mb"], "status": "ok", "source_video": v["id"],
                                 "clip_start_sec": s, "clip_end_sec": e, "width": pr["width"], "height": pr["height"]})
                    meta.append({"clip_key": key, "sidecar": side, "clip_start_sec": s, "clip_end_sec": e,
                                 "width": pr["width"], "height": pr["height"], "fps": pr["fps"]})
    if not entries:
        raise RuntimeError("no clips to pack")
    keys = [r["clip_key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate clip keys")
    out_dir = shards_dir(a.local_data)
    out_dir.mkdir(parents=True, exist_ok=True)
    glob = artifact("video_shard_glob")
    if any(out_dir.glob(glob)):
        if not is_recompute(a.cache_policy):
            raise RuntimeError(f"{out_dir} already holds {glob} shards; pass --cache-policy 2 to repack")
        guarded_glob_delete(out_dir, glob, a.cache_policy, label=f"{blk} video shards (repack)")
    shards = []
    per = cfg["pack"]["clips_per_shard"]
    for b in range(0, len(entries), per):
        name = f"subset-{b // per:05d}.tar"
        with tarfile.open(out_dir / name, "w") as tar:
            for j, (clip, side) in enumerate(entries[b:b + per]):
                prefix = f"{b + j:06d}"
                tar.add(str(clip), arcname=f"{prefix}.mp4")
                data = json.dumps(side, ensure_ascii=False).encode("utf-8")
                info = tarfile.TarInfo(name=f"{prefix}.json")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        shards.append(name)
    durs = np.array([r["duration_sec"] for r in rows])
    write_json(Path(a.local_data) / artifact("manifest"),
               {"shards": shards, "n_clips": len(keys), "subset": str(a.subset_out), "sources": str(a.sources),
                "method": f"driving_ref pack ({blk})"})
    a.clips_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(a.clips_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CLIP_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    write_json(a.subset_out, {"clip_keys": keys, "n": len(keys), "sources": str(a.sources),
                              "sampling": "every m02 clip of every prepared source video"})
    pc = get_pipeline_config()
    write_json(a.metadata_out, {
        "name": f"{d['name']} reference clips (FactorJEPA N35, DENSEWORLD-115k clip pipeline)", "dataset": a.dataset,
        "n_clips": len(keys), "n_clusters": len({r["base_video_id"] for r in rows}), "n_source_videos": len(videos),
        "cluster_unit": d["cluster"], "clip_duration_sec": {"min": float(durs.min()), "median": float(np.median(durs)),
                                                            "max": float(durs.max())},
        "frame_size_hw": dict(Counter(f"{m['height']}x{m['width']}" for m in meta).most_common()),
        "pipeline": {"download_resolution": pc["data"]["download_resolution"],
                     "scene_detection": pc["scene_detection"], "reencode_crf": pc["data_prep"]["reencode_crf"],
                     "scripts": [f"src/utils/driving_ref.py prepare-{a.dataset}", "src/m02_scene_detect.py",
                                 "src/utils/driving_ref.py pack"]},
        "sources_provenance": sources["provenance"], "clips": meta})
    print(f"packed {len(keys)} clips of {len(videos)} source videos ({len({r['base_video_id'] for r in rows})} "
          f"clusters) into {len(shards)} shards in {out_dir}; clip length {durs.min():.2f}-{durs.max():.2f} s")


# ── prune-packed ────────────────────────────────────────────────────────────────────────────────────────────────────

def prune_packed(a) -> None:
    """Delete a set's source videos (prepare --videos-out) and the clip .mp4 files m02 wrote once pack put every clip
    into the shards (disk room on the GPU box, Dec 27 2026; m04, m10 and every later step read the shards, clips.csv
    and the metadata json, never these files). The manifest must list the metadata's clip count from these sources,
    and every shard member <index>.mp4 must have the byte size of its clip file. m02's *.intervals.json and processed
    files stay. Deletes only through utils.cache_policy (policy 2)."""
    a.cache_policy = resolve_cache_policy_interactive(a.cache_policy)
    cfg = load_cfg(a.config)
    d = dataset_cfg(cfg, a.dataset)
    meta = json.loads(a.metadata.read_text())
    man = json.loads((Path(a.local_data) / artifact("manifest")).read_text())
    clips, per = meta["clips"], cfg["pack"]["clips_per_shard"]
    if meta["dataset"] != a.dataset or man["n_clips"] != len(clips) or man["sources"] != str(a.sources):
        raise RuntimeError(f"manifest ({man['n_clips']} clips from {man['sources']}) does not match {a.metadata} "
                           f"({meta['dataset']}, {len(clips)} clips) and --sources {a.sources}")
    if len(man["shards"]) != -(-len(clips) // per):
        raise RuntimeError(f"{len(man['shards'])} shards for {len(clips)} clips at {per} per shard")
    sdir, bad, n_bytes = shards_dir(a.local_data), [], 0
    for si, name in enumerate(man["shards"]):
        with tarfile.open(sdir / name) as tar:
            sizes = {m.name: m.size for m in tar.getmembers()}
        for j, c in enumerate(clips[si * per:(si + 1) * per]):
            f = a.clips_dir / c["sidecar"]["section"] / c["sidecar"]["source_file"]
            mem = f"{si * per + j:06d}.mp4"
            if not f.exists() or mem not in sizes or sizes[mem] != f.stat().st_size:
                bad.append(f"{name}:{mem} vs {f}")
            else:
                n_bytes += sizes[mem]
    if bad:
        raise RuntimeError(f"{len(bad)} of {len(clips)} clips are not byte-size equal in the shards, e.g. {bad[:3]}")
    sections = sorted({c["sidecar"]["section"] for c in clips})
    vid_gb = sum(f.stat().st_size for f in a.videos_out.glob("*") if f.is_file()) / 1e9
    print(f"{d['name']}: {len(clips)} clips ({n_bytes / 1e9:.1f} GB) verified in {len(man['shards'])} shards; deleting "
          f"the source videos ({vid_gb:.1f} GB in {a.videos_out}) and the clip files under {len(sections)} sections")
    guarded_delete(a.videos_out, a.cache_policy, label=f"{d['name']} source videos (cut and packed)")
    for s in sections:
        guarded_glob_delete(a.clips_dir / s, "*.mp4", a.cache_policy, label=f"{d['name']} packed clip")


# ── crop-dashboard ──────────────────────────────────────────────────────────────────────────────────────────────────

def decode_gray(mp4: bytes, w: int, h: int, fps: float) -> np.ndarray:
    """Gray frames (T, h, w) uint8 of an mp4 at fps (ffmpeg fps filter); fails loud on a short or broken decode."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(mp4)
        f.flush()
        res = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", f.name, "-vf", f"fps={fps}", "-f", "rawvideo",
                              "-pix_fmt", "gray", "pipe:1"], capture_output=True)
    n = len(res.stdout) // (w * h)
    if res.returncode != 0 or n == 0 or n * w * h != len(res.stdout):
        raise RuntimeError(f"ffmpeg gray decode failed ({len(res.stdout)} bytes for {w}x{h}): "
                           f"{res.stderr.decode(errors='replace')[-400:]}")
    return np.frombuffer(res.stdout, np.uint8).reshape(n, h, w)


def _centre_cols(dc: dict, width: int) -> tuple:
    return tuple(int(round(c * width)) for c in dc["centre_cols"])


def car_edges(frames: np.ndarray, dc: dict) -> tuple:
    """(car-edge map, moving-texture map, scene stability) of one clip's frames (T, H, W). A car edge does not move
    during the clip, by either test of the dashboard_crop block: stable (the mean frame keeps the edge: local sums of
    |gradient of the mean| over mean |gradient| >= stable.min_ratio, and |gradient of the mean| >= stable.min_edge), or
    persistent (a near-horizontal edge, |d/dy| >= persistent.min_grad and >= |d/dx|, within +-vtol_px rows in >=
    min_share of the frames, either polarity: the outline of a glossy hood whose reflections move). Moving texture =
    mean |gradient| >= moving_texture.min_grad with that local ratio < moving_texture.max_ratio (road and traffic seen
    while driving). Scene stability = median over scene_rows of the row ratio sum |gradient of the mean| / sum mean
    |gradient| on the centre columns: about 0.2 to 0.35 while the car drives, near 1 when nothing moves."""
    st, pe, mt = dc["stable"], dc["persistent"], dc["moving_texture"]
    t, h, w = frames.shape
    f = frames.astype(np.float32)
    mag = np.zeros((h, w), np.float32)
    hits = np.zeros((h, w), np.float32)
    for fr in f:
        gx, gy = ndimage.sobel(fr, axis=1), ndimage.sobel(fr, axis=0)
        mag += np.hypot(gx, gy)
        edge = ((np.abs(gy) >= pe["min_grad"]) & (np.abs(gy) >= np.abs(gx))).astype(np.uint8)
        hits += ndimage.maximum_filter1d(edge, 2 * pe["vtol_px"] + 1, axis=0)
    mag /= t
    mean = f.mean(axis=0)
    gm = np.hypot(ndimage.sobel(mean, axis=1), ndimage.sobel(mean, axis=0))
    ratio = ndimage.uniform_filter(gm, st["blur_px"]) / np.maximum(ndimage.uniform_filter(mag, st["blur_px"]), 1e-6)
    edges = ((ratio >= st["min_ratio"]) & (gm >= st["min_edge"])) | (hits / t >= pe["min_share"])
    moving = (mag >= mt["min_grad"]) & (ratio < mt["max_ratio"])
    c0, c1 = _centre_cols(dc, w)
    row = gm[:, c0:c1].sum(axis=1) / np.maximum(mag[:, c0:c1].sum(axis=1), 1e-6)
    r0, r1 = (int(round(x * h)) for x in dc["scene_rows"])
    return edges, moving, float(np.median(row[r0:r1]))


def _band_tops(e: np.ndarray, y0: int, gap: int, c0: int, c1: int) -> np.ndarray:
    """Per centre column, the top of the first run of car-edge rows below y0 (runs split by > gap edge-free rows) whose
    top lies more than gap below y0 (a run reaching up to y0 is scene); the frame height where there is none."""
    h = e.shape[0]
    tops = np.full(c1 - c0, h)
    for j in range(c1 - c0):
        rows = np.flatnonzero(e[y0:, c0 + j]) + y0
        if rows.size:
            starts = rows[np.r_[True, np.diff(rows) > gap]]
            starts = starts[starts - y0 > gap]
            if starts.size:
                tops[j] = starts[0]
    return tops


def dashboard_band(maps: list, moving: list, scenes: list, dc: dict) -> dict:
    """Band of one source video from the car-edge and moving-texture maps of all its clips. A car edge must hold in
    every clip and belong to a connected car-edge component at least min_width wide (8-connectivity; the hood outline
    and the dashboard edges span the frame, scene texture that passes a test by chance leaves specks). Band tops per
    centre column (_band_tops, from search_from down); the candidate crop line is their column_quantile-th percentile (a
    column without one counts as the frame bottom). Below a dashboard edge there is car, not road: a candidate above
    scene_below.until whose scene_below.rows under it (after cluster_gap) hold >= scene_below.max_share moving texture
    in every moving clip (scene stability < max_scene_stability) is scene (distant traffic or the horizon that slow
    clips held still) and the search restarts at it. Lower in the frame only the car itself holds still in every clip
    (near objects move fast in the image), so a candidate there is kept even with moving texture below it: the
    outline of a glossy hood whose reflections move. Crop line = accepted candidate minus margin, rounded down to an
    even row (yuv420p)."""
    e = np.logical_and.reduce(maps)
    h, w = e.shape
    lab, n = ndimage.label(e, structure=np.ones((3, 3), bool))
    if n:
        sl = ndimage.find_objects(lab)
        wide = np.array([False] + [s[1].stop - s[1].start >= dc["min_width"] * w for s in sl])
        e = wide[lab]
    y0, gap = int(round(dc["search_from"] * h)), int(round(dc["cluster_gap"] * h))
    c0, c1 = _centre_cols(dc, w)
    sb = dc["scene_below"]
    mov = [m for m, s in zip(moving, scenes) if s < dc["max_scene_stability"]]
    rejected = []
    while True:
        tops = _band_tops(e, y0, gap, c0, c1)
        q = float(np.percentile(tops, dc["column_quantile"]))
        r0 = int(q) + gap
        r1 = min(h, r0 + int(round(sb["rows"] * h)))
        if q >= h or q >= sb["until"] * h or r1 <= r0 or not mov:
            break
        below = [float(m[r0:r1, c0:c1].mean()) for m in mov]
        if min(below) < sb["max_share"]:
            break
        rejected.append({"top": int(q), "moving_texture_below": round(min(below), 4)})
        y0 = int(q)
    keep = h
    if q < h:
        keep = int(q) - int(round(dc["margin"] * h))
        keep -= keep % 2
    return {"frame_hw": [h, w], "keep_rows": keep, "band_rows": h - keep, "band_frac": round((h - keep) / h, 4),
            "band_top_quantile": round(q, 1), "share_cols_with_band": round(float((tops < h).mean()), 4),
            "band_top_p10_p50_p90": [round(float(x), 1) for x in np.percentile(tops, [10, 50, 90])],
            "rejected_scene_tops": rejected, "scene_stability_per_clip": [round(s, 4) for s in scenes],
            "moving": bool(min(scenes) < dc["max_scene_stability"])}


def crop_mp4(mp4: bytes, keep: int, sv: dict) -> bytes:
    """The rows 0..keep-1 of every frame, same frames and timestamps, libx264 at the source_video settings (near-lossless:
    the crop adds almost no second-generation loss to the m02 clip)."""
    with tempfile.TemporaryDirectory(prefix="n35_crop_") as td:
        src, out = Path(td) / "in.mp4", Path(td) / "out.mp4"
        src.write_bytes(mp4)
        run_ffmpeg(["-i", str(src)], ["-vf", f"crop=iw:{keep}:0:0", "-an", "-c:v", sv["codec"], "-crf", str(sv["crf"]),
                                      "-preset", sv["preset"], "-pix_fmt", sv["pix_fmt"], "-movflags", "+faststart",
                                      "-f", "mp4"], out)
        a, b = probe(src, count_frames=True), probe(out, count_frames=True)
        if (b["width"], b["height"]) != (a["width"], keep) or b["n_frames"] != a["n_frames"] or b["fps"] != a["fps"]:
            raise RuntimeError(f"crop to {keep} rows changed the clip: {a} -> {b}")
        return out.read_bytes()


def _crop_video(job: tuple) -> tuple:
    """Worker (one process per source video): read every packed clip of the video, check its sidecar key, measure the
    band, crop the selected clips. Returns (source video, band, {clip key: (sidecar, mp4 bytes)})."""
    vid, clips, sdir, dc, sv = job
    maps, moving, scenes, n_frames, picked = [], [], [], [], {}
    for c in clips:
        with tarfile.open(sdir / c["shard"]) as tar:
            side = json.loads(tar.extractfile(f"{c['member']}.json").read())
            mp4 = tar.extractfile(f"{c['member']}.mp4").read()
        if f"{side['section']}/{side['video_id']}/{side['source_file']}" != c["key"]:
            raise RuntimeError(f"{c['shard']}:{c['member']} holds {side['source_file']}, metadata says {c['key']}")
        frames = decode_gray(mp4, c["width"], c["height"], dc["sample_fps"])
        e, m, s = car_edges(frames, dc)
        maps.append(e)
        moving.append(m)
        scenes.append(s)
        n_frames.append(len(frames))
        if c["selected"]:
            picked[c["key"]] = (side, mp4)
    band = dashboard_band(maps, moving, scenes, dc)
    band.update({"n_clips_measured": len(clips), "n_frames_measured": int(sum(n_frames)),
                 "n_clips_selected": len(picked)})
    out = {}
    if band["moving"]:
        for k, (side, mp4) in picked.items():
            crop = mp4 if band["band_rows"] == 0 else crop_mp4(mp4, band["keep_rows"], sv)
            out[k] = ({**side, "dashboard_crop": {"keep_rows": band["keep_rows"], "frame_hw": band["frame_hw"]}}, crop)
    return vid, band, out


def crop_dashboard(a) -> None:
    a.cache_policy = resolve_cache_policy_interactive(a.cache_policy)
    cfg = load_cfg(a.config)
    d = dataset_cfg(cfg, a.dataset)
    dc, sv, per = cfg["dashboard_crop"], cfg["source_video"], cfg["pack"]["clips_per_shard"]
    meta = json.loads(a.metadata.read_text())
    man = json.loads((Path(a.local_data) / artifact("manifest")).read_text())
    clips = meta["clips"]
    if meta["dataset"] != a.dataset or man["n_clips"] != len(clips) or len(man["shards"]) != -(-len(clips) // per):
        raise RuntimeError(f"{a.local_data} manifest ({man['n_clips']} clips, {len(man['shards'])} shards) does not "
                           f"match {a.metadata} ({meta['dataset']}, {len(clips)} clips at {per} per shard)")
    sel = json.loads(a.subset.read_text())["clip_keys"]
    unknown = sorted(set(sel) - {c["clip_key"] for c in clips})
    if unknown:
        raise RuntimeError(f"{len(unknown)} --subset clips are not packed in {a.local_data}, e.g. {unknown[:3]}")
    sel = set(sel)
    by_src = {}
    for i, c in enumerate(clips):
        by_src.setdefault(c["sidecar"]["source_video"], []).append(
            {"shard": man["shards"][i // per], "member": f"{i:06d}", "width": c["width"], "height": c["height"],
             "key": c["clip_key"], "selected": c["clip_key"] in sel})
    sdir = shards_dir(a.local_data)
    jobs = [(v, cl, sdir, dc, sv) for v, cl in by_src.items() if any(x["selected"] for x in cl)]
    out_dir = shards_dir(a.local_data_out)
    glob = artifact("video_shard_glob")
    if out_dir.exists() and any(out_dir.glob(glob)):
        if not is_recompute(a.cache_policy):
            raise RuntimeError(f"{out_dir} already holds {glob} shards; pass --cache-policy 2 to rebuild")
        guarded_glob_delete(out_dir, glob, a.cache_policy, label=f"{d['name']} cropped video shards (rebuild)")
    print(f"{d['name']}: {len(sel)} selected clips of {len(jobs)} source videos; measuring each band on all "
          f"{sum(len(j[1]) for j in jobs)} packed clips of these videos, {dc['workers']} processes")
    t0, t_last, n_last = time.time(), time.time(), 0
    bands, cropped = {}, {}
    with ProcessPoolExecutor(dc["workers"]) as pool:
        for n, (vid, band, out) in enumerate(pool.map(_crop_video, jobs), 1):
            bands[vid] = band
            cropped.update(out)
            if n % 50 == 0 or n == len(jobs):
                now = time.time()
                print(f"  {n}/{len(jobs)} videos, {len(cropped)} clips written; {(n - n_last) / (now - t_last):.2f} "
                      f"videos/s over the last {n - n_last}", flush=True)
                t_last, n_last = now, n
    order = [c["clip_key"] for c in clips if c["clip_key"] in cropped]      # pack order
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = []
    for b in range(0, len(order), per):
        name = f"subset-{b // per:05d}.tar"
        with tarfile.open(out_dir / name, "w") as tar:
            for j, k in enumerate(order[b:b + per]):
                side, mp4 = cropped[k]
                for ext, data in (("mp4", mp4), ("json", json.dumps(side, ensure_ascii=False).encode("utf-8"))):
                    info = tarfile.TarInfo(name=f"{b + j:06d}.{ext}")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
        shards.append(name)
    dropped = sorted(k for k in sel if k not in cropped)
    write_json(Path(a.local_data_out) / artifact("manifest"),
               {"shards": shards, "n_clips": len(order), "subset": str(a.subset_out), "source_local_data":
                str(a.local_data), "crop_report": str(a.report_out), "method": f"driving_ref crop-dashboard ({d['block']})"})
    write_json(a.subset_out, {"clip_keys": order, "n": len(order), "source_subset": str(a.subset),
                              "n_dropped_band_not_measurable": len(dropped), "crop_report": str(a.report_out)})
    fr = np.array([b["band_frac"] for b in bands.values() if b["moving"]])
    not_moving = sorted(v for v, b in bands.items() if not b["moving"])
    if not order or fr.size == 0:
        raise RuntimeError(f"no measurable band: {len(not_moving)} of {len(bands)} videos have no moving clip")
    write_json(a.report_out, {
        "dataset": a.dataset, "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "local_data": str(a.local_data), "local_data_out": str(a.local_data_out), "subset": str(a.subset),
        "dashboard_crop": dc, "encode": {k: sv[k] for k in ("codec", "crf", "preset", "pix_fmt")},
        "n_source_videos": len(bands), "n_clips_selected": len(sel), "n_clips_written": len(order),
        "videos_band_not_measurable": {"rule": f"no clip with scene stability < {dc['max_scene_stability']} (the car "
                                               "does not move in any clip): the clips are not written",
                                       "videos": not_moving, "n_clips_dropped": len(dropped), "clips": dropped},
        "band_frac_of_height": {"n_videos": int(fr.size), "no_band": int((fr == 0).sum()),
                                **{f"p{p}": round(float(np.percentile(fr, p)), 4) for p in (0, 10, 25, 50, 75, 90, 100)}},
        "per_video": bands})
    print(f"wrote {len(order)} of {len(sel)} selected clips into {len(shards)} shards in {out_dir} "
          f"({time.time() - t0:.0f} s); band as a share of the height over {fr.size} measured videos: median "
          f"{np.median(fr):.3f}, p10 {np.percentile(fr, 10):.3f}, p90 {np.percentile(fr, 90):.3f}, {(fr == 0).sum()} "
          f"without a band; {len(not_moving)} videos not measurable ({len(dropped)} clips not written)")


# ── select ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def select(a) -> None:
    cfg = load_cfg(a.config)
    dataset_cfg(cfg, a.dataset)
    m = cfg["match"]
    meta = {c["clip_key"]: c["sidecar"] for c in json.loads(a.metadata.read_text())["clips"]}
    recs = json.loads(a.vlm_tags.read_text())
    tagged = {}
    for r in recs:
        k = f"{r['section']}/{r['video_id']}/{r['source_file']}"
        if k in tagged:
            raise RuntimeError(f"{a.vlm_tags}: {k} tagged twice")
        missing = [f for f in _VLM_FIELDS if f not in r]
        if missing:
            raise RuntimeError(f"{a.vlm_tags}: {k} lacks {missing}")
        tagged[k] = r
    extra, lacking = sorted(set(tagged) - set(meta)), sorted(set(meta) - set(tagged))
    if extra or lacking:
        raise RuntimeError(f"tags vs packed clips: {len(extra)} tagged clips not packed (e.g. {extra[:3]}), "
                           f"{len(lacking)} packed clips not tagged (e.g. {lacking[:3]})")
    keys = sorted(meta)
    merged = [{**tagged[k], **meta[k]} for k in keys]   # sidecar fields (section, video_id, tour_type ...) win
    for r, k in zip(merged, keys):
        if f"{r['section']}/{r['video_id']}/{r['source_file']}" != k:
            raise RuntimeError(f"merged record of {k} rebuilds another key")
    elig = {st: [] for st in m["scene_types"]}
    for r, k in zip(merged, keys):
        if r["tour_type"] in m["capture_modes"] and r["time_of_day"] in m["time_of_day"] \
                and r["scene_type"] in elig:
            elig[r["scene_type"]].append(k)
    chosen, report = [], {}
    for st, ks in elig.items():
        pick = seeded_sample(ks, m["max_clips_per_scene_type"])
        chosen += pick
        report[st] = {"n_eligible": len(ks), "n_selected": len(pick),
                      "n_videos_selected": len({_extract_video_id(k) for k in pick})}
    chosen = sorted(chosen)
    if not chosen:
        raise RuntimeError("no clip matches the match block")
    write_json(a.tags_out, merged)
    rule = {"scene_types": m["scene_types"], "capture_modes": m["capture_modes"], "time_of_day": m["time_of_day"],
            "max_clips_per_scene_type": m["max_clips_per_scene_type"],
            "seed": get_pipeline_config()["data_prep"]["default_seed"], "scene_type_source": "m04 tagger scene_type"}
    write_json(a.subset_out, {"clip_keys": chosen, "n": len(chosen), "rule": rule, "tags": str(a.tags_out)})
    write_json(a.report_out, {
        "dataset": a.dataset, "n_packed": len(keys), "n_selected": len(chosen), "rule": rule, "by_scene_type": report,
        "all_packed": {f: dict(Counter(r[f] for r in merged).most_common()) for f in _VLM_FIELDS}})
    for st, r in report.items():
        print(f"  {st:18s} eligible {r['n_eligible']:5d}  selected {r['n_selected']:4d}  "
              f"videos {r['n_videos_selected']:4d}")
    print(f"selected {len(chosen)} of {len(keys)} clips -> {a.subset_out}; merged tags -> {a.tags_out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("prepare-bdd100k", help="BDD100K videos -> 480p source videos + sources json")
    b.add_argument("--config", type=Path, required=True)
    b.add_argument("--videos-root", type=Path, required=True, help="unzipped bdd100k/videos (split subfolders)")
    b.add_argument("--labels", type=Path, nargs="+", required=True,
                   help="bdd100k_labels_images_{train,val}.json files or per-video record folders 100k/<split>/")
    b.add_argument("--videos-out", type=Path, required=True)
    b.add_argument("--sources-out", type=Path, required=True)
    q = sub.add_parser("plan-bdd100k", help="remote bdd100k_videos.zip index + labels -> members to extract")
    q.add_argument("--config", type=Path, required=True)
    q.add_argument("--index", type=Path, required=True, help="src/utils/remote_zip.py list --out")
    q.add_argument("--labels", type=Path, nargs="+", required=True,
                   help="bdd100k_labels_images_{train,val}.json files or per-video record folders 100k/<split>/")
    q.add_argument("--out", type=Path, required=True, help='members json (remote_zip.py extract --members)')
    n = sub.add_parser("prepare-nuscenes", help="nuScenes CAM_FRONT chains -> 480p source videos + sources json")
    n.add_argument("--config", type=Path, required=True)
    n.add_argument("--dataroot", type=Path, required=True, help="holds samples/, sweeps/ and <version>/ tables")
    n.add_argument("--versions", nargs="+", required=True, help="e.g. v1.0-trainval v1.0-test")
    n.add_argument("--videos-out", type=Path, required=True)
    n.add_argument("--sources-out", type=Path, required=True)
    r = sub.add_parser("prune-raw", help="delete a set's raw downloads once prepare-<set> converted them")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--dataset", required=True, choices=["bdd100k", "nuscenes"])
    r.add_argument("--sources", type=Path, required=True, help="prepare-<set> --sources-out")
    r.add_argument("--videos-out", type=Path, required=True, help="prepare-<set> --videos-out")
    add_cache_policy_arg(r)
    k = sub.add_parser("pack", help="m02 clips -> m00d-layout shards + manifest + clips.csv + subset + metadata")
    k.add_argument("--config", type=Path, required=True)
    k.add_argument("--dataset", required=True, choices=["bdd100k", "nuscenes"])
    k.add_argument("--sources", type=Path, required=True)
    k.add_argument("--clips-dir", type=Path, required=True)
    k.add_argument("--local-data", type=Path, required=True)
    k.add_argument("--clips-csv", type=Path, required=True, help="release-manifest csv (density_axes --clips-csv)")
    k.add_argument("--subset-out", type=Path, required=True)
    k.add_argument("--metadata-out", type=Path, required=True)
    add_cache_policy_arg(k)
    w = sub.add_parser("prune-packed", help="delete a set's source videos and loose clips once pack verified them")
    w.add_argument("--config", type=Path, required=True)
    w.add_argument("--dataset", required=True, choices=["bdd100k", "nuscenes"])
    w.add_argument("--sources", type=Path, required=True, help="pack --sources")
    w.add_argument("--videos-out", type=Path, required=True, help="prepare-<set> --videos-out")
    w.add_argument("--clips-dir", type=Path, required=True, help="pack --clips-dir")
    w.add_argument("--local-data", type=Path, required=True, help="pack --local-data")
    w.add_argument("--metadata", type=Path, required=True, help="pack --metadata-out")
    add_cache_policy_arg(w)
    c = sub.add_parser("crop-dashboard", help="measure the dashboard band per source video, crop + repack the subset")
    c.add_argument("--config", type=Path, required=True)
    c.add_argument("--dataset", required=True, choices=["bdd100k", "nuscenes"])
    c.add_argument("--local-data", type=Path, required=True, help="pack --local-data (the packed clips)")
    c.add_argument("--metadata", type=Path, required=True, help="pack --metadata-out")
    c.add_argument("--subset", type=Path, required=True, help="clips to crop (select --subset-out)")
    c.add_argument("--local-data-out", type=Path, required=True, help="new folder for the cropped shards + manifest")
    c.add_argument("--subset-out", type=Path, required=True, help="the clips written (m10 --subset)")
    c.add_argument("--report-out", type=Path, required=True, help="per-video crop report json")
    add_cache_policy_arg(c)
    s = sub.add_parser("select", help="m04 tags + pack metadata -> merged tags.json + scene-matched subset")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--dataset", required=True, choices=["bdd100k", "nuscenes"])
    s.add_argument("--vlm-tags", type=Path, required=True, help="m04_vlm_tag tags.json of the packed clips")
    s.add_argument("--metadata", type=Path, required=True, help="pack --metadata-out")
    s.add_argument("--tags-out", type=Path, required=True)
    s.add_argument("--subset-out", type=Path, required=True)
    s.add_argument("--report-out", type=Path, required=True)
    a = p.parse_args()
    {"plan-bdd100k": plan_bdd100k, "prepare-bdd100k": prepare_bdd100k, "prepare-nuscenes": prepare_nuscenes,
     "prune-raw": prune_raw, "pack": pack, "prune-packed": prune_packed, "crop-dashboard": crop_dashboard,
     "select": select}[a.cmd](a)


if __name__ == "__main__":
    main()
