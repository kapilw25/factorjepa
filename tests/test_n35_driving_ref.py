"""CPU end-to-end test for plan row N35: BDD100K and nuScenes reference clips in the DENSEWORLD-115k format
(src/utils/driving_ref.py), the unchanged m02 cut on them, the m04 --output-dir wiring, and the density_axes.py
measurement plus the Figure 3 redraw (src/utils/fig_denseworld_vs_bdd_nuscenes.py) on synthetic m10 output.
No model weights, no GPU, no real dataset.

Built in a temp dir:
  BDD100K   4 fake .mov videos (1280x720, 30 fps, ffmpeg testsrc) under videos/train/ and an image-label json:
            a daytime 14 s video, a daytime 8 s video, a night video (dropped by the pre-filter) and a video with no
            label record (dropped).
  nuScenes  a v1.0-mini table set (sensor, calibrated_sensor, sample, sample_data, scene, log) with a CAM_FRONT and a
            decoy CAM_BACK sensor, 12 Hz jittered timestamps, a keyframe every 6th frame, 1600x900 jpg frames:
            scene-0001 (12 s, log n015, singapore-onenorth), scene-0004 (5 s, log n008, boston-seaport),
            scene-0002 ("Night, ..." description, dropped) and scene-0003 (no frames on disk, skipped).
Chain: prepare-bdd100k / prepare-nuscenes -> the real src/m02_scene_detect.py --FULL (a stub scenedetect package
that finds no boundary stands in for PySceneDetect, which this devbox lacks; m02's own split plan, encode, section
map and bookkeeping run) -> pack (and the repack guard) -> the shard reader m04 and m10 use
(utils.data_download.iter_clips_parallel) -> select on fake m04 tags (and its fail-loud key check) -> synthetic m10
masks + segments with hand-computable boxes -> src/utils/tar_shard.py pack -> density_axes.py extract + measure with
the thresholds of knowledge-base/results/density_axes_denseworld115k.json -> the figure script on DENSEWORLD-like,
BDD100K and nuScenes series (and its fail-loud threshold check). m04's --output-dir is checked on its source (AST),
since importing m04 needs torch.
crop-dashboard (test_crop_dashboard): 5 synthetic source videos of 2 clips each (854x480, 30 fps; a scene texture flows
down the frame while the car drives) packed by the real pack: a matte dashboard band, a glossy hood whose reflections
move, no band, a parked car (nothing moves) and a still stripe pattern near the horizon with moving road below it.

Not covered (needs the real data or a GPU): PySceneDetect boundaries on real dashcam video, m04 (Qwen3-VL-8B) and
m10 (Grounding DINO + SAM 3) on these clips, the real BDD100K container (.mov assumed, .mp4 also accepted) and the
real nuScenes sample_data chains (the converter fails loud on a chain that breaks its checks).

USAGE (repo root):
    set -o pipefail; /workspace/.venv_tools/bin/python -u tests/test_n35_driving_ref.py \\
        2>&1 | tee logs/test_n35_driving_ref_$(date +%Y%m%d_%H%M%S).log
"""
import ast
import csv
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
from utils.data_download import iter_clips_parallel  # noqa: E402
from utils.video_ids import _extract_video_id  # noqa: E402

PY = sys.executable
CFG = REPO / "configs" / "driving_ref.yaml"
KB_JSON = REPO / "knowledge-base" / "results" / "density_axes_denseworld115k.json"
TRAIN_CFG = REPO / "configs" / "train" / "surgery_3stage_DI_encoder.yaml"
REF_YAML = REPO / "configs" / "density_axes_reference.yaml"
H, W = 480, 854
ANCHORS = [0, 4, 8, 12]
FAILS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def sh(cmd: list, env: dict = None, expect_fail: bool = False) -> subprocess.CompletedProcess:
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=REPO, env=env)
    if (res.returncode != 0) != expect_fail:
        print(res.stdout[-3000:])
        print(res.stderr[-3000:])
        raise RuntimeError(f"exit {res.returncode} (expected {'failure' if expect_fail else 'success'}): "
                           f"{' '.join(str(c) for c in cmd)[:300]}")
    return res


def ffmpeg(*args) -> None:
    sh(["ffmpeg", "-y", "-nostdin", "-loglevel", "error", *args])


def probe(path: Path) -> dict:
    res = sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
              "stream=width,height,avg_frame_rate,nb_read_frames:format=duration", "-of", "json", path])
    j = json.loads(res.stdout)
    s = j["streams"][0]
    num, den = (float(x) for x in s["avg_frame_rate"].split("/"))
    return {"w": int(s["width"]), "h": int(s["height"]), "fps": num / den, "n": int(s["nb_read_frames"]),
            "dur": float(j["format"]["duration"])}


# ── fake datasets ───────────────────────────────────────────────────────────────────────────────────────────────────

BDD = {"aaaa0001-00000001": (14, "daytime"), "aaaa0002-00000002": (8, "daytime"),
       "aaaa0003-00000003": (6, "night"), "aaaa0004-00000004": (5, None)}


def make_bdd(root: Path) -> tuple:
    vdir = root / "videos" / "train"
    vdir.mkdir(parents=True)
    for name, (dur, _) in BDD.items():
        ffmpeg("-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30", "-t", dur, "-c:v", "libx264",
               "-preset", "ultrafast", "-pix_fmt", "yuv420p", vdir / f"{name}.mov")
    labels = [{"name": f"{n}.jpg", "attributes": {"weather": "clear", "scene": "city street", "timeofday": tod},
               "timestamp": 10000, "labels": []} for n, (_, tod) in BDD.items() if tod]
    lab = root / "labels" / "bdd100k_labels_images_train.json"
    lab.parent.mkdir(parents=True)
    lab.write_text(json.dumps(labels))
    return root / "videos", lab


LOG_A = "n015-2018-07-18-11-07-57+0800"
LOG_B = "n008-2018-08-01-15-16-36-0400"
NUS = [("scene-0001", "Peds on sidewalk, bus stop", "log_a", 12.0, True),
       ("scene-0002", "Night, big street, parked cars", "log_a", 6.0, True),
       ("scene-0003", "Wait at intersection, construction", "log_b", 6.0, False),
       ("scene-0004", "Narrow street, parked cars", "log_b", 5.0, True)]


def make_nuscenes(root: Path) -> None:
    ver = "v1.0-mini"
    (root / ver).mkdir(parents=True)
    rng = np.random.default_rng(0)
    tables = {"sensor": [{"token": "s_front", "channel": "CAM_FRONT", "modality": "camera"},
                         {"token": "s_back", "channel": "CAM_BACK", "modality": "camera"}],
              "calibrated_sensor": [{"token": "cs_front", "sensor_token": "s_front"},
                                    {"token": "cs_back", "sensor_token": "s_back"}],
              "log": [{"token": "log_a", "logfile": LOG_A, "vehicle": "n015", "date_captured": "2018-07-18",
                       "location": "singapore-onenorth"},
                      {"token": "log_b", "logfile": LOG_B, "vehicle": "n008", "date_captured": "2018-08-01",
                       "location": "boston-seaport"}],
              "scene": [], "sample": [], "sample_data": []}
    t_base = 1_532_000_000_000_000
    for si, (name, desc, log, dur, on_disk) in enumerate(NUS):
        n = int(round(dur * 12)) + 1
        ts = t_base + si * 100_000_000 + np.arange(n) * 83_333 + rng.integers(-3000, 3000, n)
        ts[0] = t_base + si * 100_000_000
        kf_idx = list(range(0, n, 6))
        samples = [f"{name}_smp{i:03d}" for i in range(len(kf_idx))]
        for i, k in enumerate(kf_idx):
            tables["sample"].append({"token": samples[i], "timestamp": int(ts[k]), "scene_token": f"{name}_tok",
                                     "prev": samples[i - 1] if i else "",
                                     "next": samples[i + 1] if i + 1 < len(samples) else ""})
        tables["scene"].append({"token": f"{name}_tok", "name": name, "description": desc, "log_token": log,
                                "nbr_samples": len(samples), "first_sample_token": samples[0],
                                "last_sample_token": samples[-1]})
        sd_tok = [f"{name}_front_{k:04d}" for k in range(n)]
        files = []
        for k in range(n):
            is_kf = k % 6 == 0
            smp = samples[min(k // 6 + (0 if is_kf else 1), len(samples) - 1)]
            fn = f"{'samples' if is_kf else 'sweeps'}/CAM_FRONT/{name}__CAM_FRONT__{int(ts[k])}.jpg"
            files.append(fn)
            tables["sample_data"].append({"token": sd_tok[k], "sample_token": smp, "ego_pose_token": f"ep_{k}",
                                          "calibrated_sensor_token": "cs_front", "timestamp": int(ts[k]),
                                          "fileformat": "jpg", "is_key_frame": is_kf, "height": 900, "width": 1600,
                                          "filename": fn, "prev": sd_tok[k - 1] if k else "",
                                          "next": sd_tok[k + 1] if k + 1 < n else ""})
        for i, k in enumerate(kf_idx):          # decoy channel: CAM_BACK keyframes of the same samples
            tables["sample_data"].append({"token": f"{name}_back_{i:04d}", "sample_token": samples[i],
                                          "ego_pose_token": f"epb_{i}", "calibrated_sensor_token": "cs_back",
                                          "timestamp": int(ts[k]) + 10, "fileformat": "jpg", "is_key_frame": True,
                                          "height": 900, "width": 1600,
                                          "filename": f"samples/CAM_BACK/{name}__CAM_BACK__{int(ts[k])}.jpg",
                                          "prev": f"{name}_back_{i - 1:04d}" if i else "",
                                          "next": f"{name}_back_{i + 1:04d}" if i + 1 < len(kf_idx) else ""})
        if on_disk:
            with tempfile.TemporaryDirectory() as td:
                ffmpeg("-f", "lavfi", "-i", "testsrc=size=1600x900:rate=12", "-frames:v", n, "-q:v", "5",
                       Path(td) / "f_%05d.jpg")
                for k, fn in enumerate(files):
                    (root / fn).parent.mkdir(parents=True, exist_ok=True)
                    os.replace(Path(td) / f"f_{k + 1:05d}.jpg", root / fn)
    for t, rows in tables.items():
        (root / ver / f"{t}.json").write_text(json.dumps(rows))


def stub_scenedetect(d: Path) -> Path:
    pkg = d / "scenedetect"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        '"""Test stand-in for PySceneDetect (absent on the CPU devbox): finds no scene boundary."""\n'
        "class SceneManager:\n"
        "    def add_detector(self, detector):\n        self.detector = detector\n"
        "    def detect_scenes(self, video, show_progress=False):\n        self.video = video\n"
        "    def get_scene_list(self):\n        return []\n\n\n"
        "def open_video(path):\n    return path\n")
    (pkg / "detectors.py").write_text("class ContentDetector:\n    def __init__(self, threshold):\n"
                                      "        self.threshold = threshold\n")
    return d


# ── synthetic m10 output ────────────────────────────────────────────────────────────────────────────────────────────

PAIR = {"agents": [("car", [100, 100, 199, 199]), ("car", [150, 150, 229, 229])], "pix": 0.08}
SINGLE = {"agents": [("person", [200, 300, 349, 359])], "pix": 0.02}
EMPTY = {"agents": [], "pix": 0.0}
# PAIR per anchor frame: box B lies 2500/6400 = 0.39 >= 0.3 inside box A (A only 0.25 inside B), IoU 0.18 < 0.7 (no
# duplicate), centre distance 56.6 px < 0.2 x 854 -> 2 agents, 1 occluded, 1 close pair per frame (8, 4, 1 per clip).


def write_m10(local: Path, design: dict) -> Path:
    masks = local / "m10_sam_segment" / "masks"
    masks.mkdir(parents=True)
    seg = {}
    for key, kind in design.items():
        boxes, cats, oid = {}, {}, 0
        for f in ANCHORS:
            for cat, b in kind["agents"]:
                boxes[str(oid)] = {str(t): b for t in range(f, f + 4)}
                cats[str(oid)] = cat
                oid += 1
        np.savez_compressed(masks / f"{key.replace('/', '__')}.npz",
                            agent_mask=np.zeros((16, H, W), np.uint8), layout_mask=np.zeros((16, H, W), np.uint8),
                            centroids_json=np.array("{}"), interactions_json=np.array("[]"),
                            per_object_bboxes_json=np.array(json.dumps(boxes)),
                            obj_id_to_cat_json=np.array(json.dumps(cats)))
        seg[key] = {"n_agents": oid, "n_expected": 0, "concept_recall": 0.0, "n_frames": 16,
                    "agent_pixel_ratio": kind["pix"], "mean_mask_confidence": 0.9 if oid else 0.0,
                    "detected_categories": sorted(set(cats.values())), "n_interactions": 0, "quality": {}}
    out = local / "m10_sam_segment" / "segments.json"
    out.write_text(json.dumps(seg))
    return out


def measure(name: str, local: Path, seg: Path, tags: Path, clips_csv: Path, out_json: Path, table: Path,
            published: bool, th: dict) -> None:
    sh([PY, "-u", SRC / "utils" / "tar_shard.py", "pack", "--input-dir", local / "m10_sam_segment" / "masks",
        "--shard-template", str(local / "m10_sam_segment" / "masks-{shard:05d}.tar"), "--keep-source"])
    shards = sorted((local / "m10_sam_segment").glob("masks-*.tar"))
    compact = local / "density_axes" / "compact"
    sh([PY, "-u", SRC / "utils" / "density_axes.py", "extract", "--shards", *shards, "--segments", seg,
        "--out-dir", compact])
    sh([PY, "-u", SRC / "utils" / "density_axes.py", "measure", "--compact-dir", compact, "--segments", seg,
        "--tags", tags, "--clips-csv", clips_csv, "--reference", REF_YAML, "--train-config", TRAIN_CFG,
        "--anchor-frames", *th["anchor_frames"], "--allow-count-mismatch", "--dup-iou", th["dup_iou"],
        "--drop-group-boxes" if th["drop_group_boxes"] else "--no-drop-group-boxes",
        "--group-cover", th["group_cover"], "--group-min-members", th["group_min_members"],
        "--validity-note", "synthetic test boxes", "--occlusion-cover", th["occlusion_cover"],
        "--overlap-ious", *th["overlap_ious"], "--border-px", th["border_px"], "--nn-scale-k", th["nn_scale_k"],
        "--workers", 2, "--dataset-name", name,
        "--published-comparison" if published else "--no-published-comparison",
        "--clip-table", table, "--out", out_json])


# ── tests ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_m04_output_dir() -> None:
    """get_tags_file's --output-dir branch (executed from m04's source) and its wiring to every call and the worker."""
    src = (SRC / "m04_vlm_tag.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_tags_file")
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "get_tags_file"]
    check("m04: every get_tags_file call passes output_dir=args.output_dir",
          len(calls) == 4 and all(any(k.arg == "output_dir" and ast.unparse(k.value) == "args.output_dir"
                                      for k in c.keywords) for c in calls), f"{len(calls)} calls")
    check("m04: --output-dir is an argument and the worker command forwards it",
          "parser.add_argument(\"--output-dir\"" in src and "cmd.extend([\"--output-dir\", args.output_dir])" in src)
    with tempfile.TemporaryDirectory() as td:
        ns = {"Path": Path, "BAKEOFF_DIR": Path(td) / "bake", "artifact": lambda k: {"tags": "tags.json"}[k],
              "get_module_output_dir": lambda *a, **k: Path(td) / "outputs_full_m04"}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "m04_get_tags_file", "exec"), ns)
        g = ns["get_tags_file"]
        own = g("qwen", False, None, is_sanity=False, output_dir=str(Path(td) / "ref_tags"))
        corpus = g("qwen", False, None, is_sanity=False, output_dir=None)
        check("m04: --output-dir FULL -> <dir>/tags.json; without it the corpus folder",
              own == Path(td) / "ref_tags" / "tags.json" and corpus == Path(td) / "outputs_full_m04" / "tags.json"
              and (Path(td) / "ref_tags").is_dir(), f"{own}, {corpus}")
        try:
            g("qwen", True, None, is_sanity=False, output_dir="x")
            check("m04: --output-dir with --BAKEOFF fails loud", False)
        except ValueError:
            check("m04: --output-dir with --BAKEOFF fails loud", True)


def run_pipeline(tmp: Path) -> None:
    th = json.loads(KB_JSON.read_text())["thresholds"]
    stubs = stub_scenedetect(tmp / "stubs")
    env = {**os.environ, "PYTHONPATH": str(stubs)}
    D = {}
    # 1. prepare
    vroot, lab = make_bdd(tmp / "raw_bdd")
    make_nuscenes(tmp / "raw_nus")
    for ds in ("bdd100k", "nuscenes"):
        D[ds] = tmp / ds
    sh([PY, "-u", SRC / "utils" / "driving_ref.py", "prepare-bdd100k", "--config", CFG, "--videos-root", vroot,
        "--labels", lab, "--videos-out", D["bdd100k"] / "videos", "--sources-out", D["bdd100k"] / "sources.json"])
    sh([PY, "-u", SRC / "utils" / "driving_ref.py", "prepare-nuscenes", "--config", CFG, "--dataroot",
        tmp / "raw_nus", "--versions", "v1.0-mini", "--videos-out", D["nuscenes"] / "videos",
        "--sources-out", D["nuscenes"] / "sources.json"])
    sb = json.loads((D["bdd100k"] / "sources.json").read_text())
    sn = json.loads((D["nuscenes"] / "sources.json").read_text())
    bdd_ids = sorted(v["id"] for v in sb["bdd100k"]["us"]["drive"])
    check("prepare-bdd100k keeps the 2 daytime labelled videos (night and unlabelled dropped)",
          bdd_ids == ["aaaa0001-00000001", "aaaa0002-00000002"]
          and sb["provenance"]["prefilter"]["skipped"] == {"no label record": 1, "timeofday=night": 1},
          f"{bdd_ids}, {sb['provenance']['prefilter']['skipped']}")
    pb = probe(D["bdd100k"] / "videos" / "aaaa0001-00000001.mp4")
    check("BDD100K source video: height 480, even width, 30 fps, 14 s",
          pb["h"] == H and pb["w"] % 2 == 0 and abs(pb["w"] - W) <= 2 and abs(pb["fps"] - 30) < 0.01
          and abs(pb["dur"] - 14) < 0.1, str(pb))
    nus = {v["id"]: (loc, v) for loc, m in sn["nuscenes"].items() for v in m["drive"]}
    check("prepare-nuscenes keeps scene-0001 and scene-0004 under their log locations (night / no frames skipped)",
          sorted(nus) == ["scene-0001", "scene-0004"] and nus["scene-0001"][0] == "singapore-onenorth"
          and nus["scene-0004"][0] == "boston-seaport" and nus["scene-0001"][1]["cluster_id"] == LOG_A
          and sn["provenance"]["prefilter"]["skipped"] == {"description word 'night'": 1,
                                                           "frames not on disk (blob not downloaded)": 1},
          f"{sorted(nus)}, {sn['provenance']['prefilter']['skipped']}")
    pn = probe(D["nuscenes"] / "videos" / "scene-0001.mp4")
    check("nuScenes source video: 145 CAM_FRONT frames at their timestamps -> 12 fps, 480 high, about 12 s",
          pn["h"] == H and abs(pn["fps"] - 12) < 0.01 and abs(pn["dur"] - 12.08) < 0.15
          and abs(pn["n"] - 145) <= 1 and nus["scene-0001"][1]["n_source_frames"] == 145, str(pn))
    # 1b. prune-raw (disk room on the GPU box): refuses while a raw video was never converted, refuses on a missing
    # converted video, keeps everything under policy 1, deletes only the raw inputs under policy 2
    def prune(ds, pol):
        return [PY, "-u", SRC / "utils" / "driving_ref.py", "prune-raw", "--config", CFG, "--dataset", ds,
                "--sources", D[ds] / "sources.json", "--videos-out", D[ds] / "videos", "--cache-policy", pol]
    r = sh(prune("bdd100k", "2"), expect_fail=True)
    raw_b = sorted(vroot.rglob("*.mov"))
    check("prune-raw refuses while unconverted BDD100K videos (night, unlabelled) sit under videos_root",
          "refusing" in r.stderr and len(raw_b) == 4, f"{len(raw_b)} raw videos; {r.stderr.strip()[-160:]}")
    aside = tmp / "raw_bdd_unconverted"
    aside.mkdir()
    for p in raw_b:
        if p.stem not in bdd_ids:
            os.replace(p, aside / p.name)
    sh(prune("bdd100k", "1"))
    check("prune-raw under policy 1 keeps the raw BDD100K videos", len(list(vroot.rglob("*.mov"))) == 2)
    sh(prune("bdd100k", "2"))
    check("prune-raw deletes the BDD100K videos_root, the converted videos stay",
          not vroot.exists() and len(list((D["bdd100k"] / "videos").glob("*.mp4"))) == 2)
    v4 = D["nuscenes"] / "videos" / "scene-0004.mp4"
    os.replace(v4, v4.with_name("scene-0004.mp4.aside"))
    r = sh(prune("nuscenes", "2"), expect_fail=True)
    os.replace(v4.with_name("scene-0004.mp4.aside"), v4)
    nroot = tmp / "raw_nus"
    check("prune-raw refuses when a converted nuScenes video is missing",
          "missing" in r.stderr and (nroot / "samples").exists(), r.stderr.strip()[-160:])
    sh(prune("nuscenes", "2"))
    check("prune-raw deletes nuScenes samples/ and sweeps/, keeps the tables and the converted videos",
          not (nroot / "samples").exists() and not (nroot / "sweeps").exists()
          and (nroot / "v1.0-mini" / "scene.json").exists() and v4.exists())
    # 2. the real m02 (stub scene detector), 3. pack
    meta, keys = {}, {}
    for ds in ("bdd100k", "nuscenes"):
        sh([PY, "-u", SRC / "m02_scene_detect.py", "--FULL", "--input-json", D[ds] / "sources.json",
            "--videos-dir", D[ds] / "videos", "--clips-dir", D[ds] / "clips", "--poll-sec", 1, "--shard", "0/1"],
           env=env)
        pack = [PY, "-u", SRC / "utils" / "driving_ref.py", "pack", "--config", CFG, "--dataset", ds,
                "--sources", D[ds] / "sources.json", "--clips-dir", D[ds] / "clips", "--local-data", D[ds] / "local",
                "--clips-csv", D[ds] / "clips.csv", "--subset-out", D[ds] / "all_clips.json",
                "--metadata-out", D[ds] / "clips_meta.json", "--cache-policy"]
        sh(pack + ["1"])
        sh(pack + ["1"], expect_fail=True)
        sh(pack + ["2"])
        meta[ds] = json.loads((D[ds] / "clips_meta.json").read_text())
        keys[ds] = sorted(c["clip_key"] for c in meta[ds]["clips"])
    want_b = ["bdd100k/us/drive/aaaa0001-00000001/aaaa0001-00000001-000.mp4",
              "bdd100k/us/drive/aaaa0001-00000001/aaaa0001-00000001-001.mp4",
              "bdd100k/us/drive/aaaa0002-00000002/aaaa0002-00000002-000.mp4"]
    want_n = [f"nuscenes/boston-seaport/drive/{LOG_B}/scene-0004-000.mp4",
              f"nuscenes/singapore-onenorth/drive/{LOG_A}/scene-0001-000.mp4"]
    check("pack: m02 cut + clip keys <block>/<city>/<mode>/<cluster>/<source>-NNN.mp4",
          keys["bdd100k"] == want_b and keys["nuscenes"] == want_n, f"{keys}")
    durs = {c["clip_key"]: c["sidecar"]["duration_sec"] for ds in meta for c in meta[ds]["clips"]}
    check("clip lengths follow the m02 rule (14 s -> 10 + 4, 8 s and 5 s whole, 12 s whole as the 2 s rest merges)",
          [round(durs[k]) for k in want_b] == [10, 4, 8] and [round(durs[k]) for k in want_n] == [5, 12],
          str({k.rsplit('/', 1)[1]: v for k, v in durs.items()}))
    # m02 writes <clips>/<section>/<source>-NNN.mp4; section = the first 3 key levels, block = the first
    clip_probe = {k: probe(D[k.split("/")[0]] / "clips" / "/".join(k.split("/")[:3]) / k.split("/")[-1])
                  for k in want_b + want_n}
    check("every clip: 480 high, >= 16 frames for m10's 16-frame decode, fps kept (30 / 12)",
          all(p["h"] == H and p["n"] >= 16 for p in clip_probe.values())
          and all(abs(clip_probe[k]["fps"] - 30) < 0.01 for k in want_b)
          and all(abs(clip_probe[k]["fps"] - 12) < 0.01 for k in want_n),
          str({k.rsplit('/', 1)[1]: (p['w'], p['h'], round(p['fps'], 2), p['n']) for k, p in clip_probe.items()}))
    for ds in ("bdd100k", "nuscenes"):
        q, stop, _ = iter_clips_parallel(str(D[ds] / "local"), max_queue=16)
        got = []
        while True:
            item = q.get(timeout=60)
            if item is None:
                break
            got.append(item[0])
        stop.set()
        with open(D[ds] / "clips.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        man = json.loads((D[ds] / "local" / "manifest.json").read_text())
        check(f"{ds}: the m04/m10 shard reader yields exactly the packed keys; manifest n_clips; clips.csv clusters",
              sorted(got) == keys[ds] and man["n_clips"] == len(keys[ds])
              and all(r["base_video_id"] == _extract_video_id(r["clip_key"]) and r["chunk"] == "" for r in rows),
              f"{len(got)} read, {man['n_clips']} in manifest")
        with tarfile.open(sorted((D[ds] / "local" / "m00d_download_subset").glob("subset-*.tar"))[0]) as tf:
            side = json.loads(tf.extractfile("000000.json").read())
        check(f"{ds}: shard sidecar has the m03 fields (section, video_id, source_file, tour_type, city)",
              all(f in side for f in ("section", "video_id", "source_file", "tour_type", "city", "duration_sec"))
              and side["tour_type"] == "drive", str(side))
    # 3b. prune-packed (disk room on the GPU box): refuses when a clip file and its shard member differ, then deletes
    # the source videos and the loose clips; m02's interval files and the shards stay
    def prune_p(ds, pol):
        return [PY, "-u", SRC / "utils" / "driving_ref.py", "prune-packed", "--config", CFG, "--dataset", ds,
                "--sources", D[ds] / "sources.json", "--videos-out", D[ds] / "videos", "--clips-dir", D[ds] / "clips",
                "--local-data", D[ds] / "local", "--metadata", D[ds] / "clips_meta.json", "--cache-policy", pol]
    first = D["nuscenes"] / "clips" / "/".join(want_n[0].split("/")[:3]) / want_n[0].split("/")[-1]
    n0 = first.stat().st_size
    with open(first, "ab") as fh:
        fh.write(b"x")
    r = sh(prune_p("nuscenes", "2"), expect_fail=True)
    with open(first, "r+b") as fh:
        fh.truncate(n0)
    check("prune-packed refuses when a clip file differs from its shard member",
          "byte-size" in r.stderr and (D["nuscenes"] / "videos" / "scene-0004.mp4").exists(), r.stderr.strip()[-160:])
    for ds in ("bdd100k", "nuscenes"):
        sh(prune_p(ds, "2"))
    check("prune-packed deletes the source videos and loose clips, keeps intervals and shards",
          all(not (D[ds] / "videos").exists() and not list((D[ds] / "clips").rglob("*.mp4"))
              and len(list((D[ds] / "clips").rglob("*.intervals.json"))) == 2       # 2 source videos per set
              and list((D[ds] / "local" / "m00d_download_subset").glob("subset-*.tar")) for ds in ("bdd100k", "nuscenes")))
    # 4. select on fake m04 tags (m04's local-data path splits the key at its first two slashes)
    scene = {want_b[0]: ("market", "day"), want_b[1]: ("commercial", "day"), want_b[2]: ("highway", "day"),
             want_n[0]: ("commercial", "night"), want_n[1]: ("residential_lane", "day")}
    for ds in ("bdd100k", "nuscenes"):
        recs = []
        for k in keys[ds]:
            p = k.split("/", 2)
            recs.append({"__key__": k, "section": p[0], "video_id": p[1], "source_file": p[2],
                         "scene_type": scene[k][0], "time_of_day": scene[k][1], "crowd_density": "low",
                         "_model": "Qwen/Qwen3-VL-8B-Instruct", "_prompt_version": "v1.0"})
        (D[ds] / "m04").mkdir()
        (D[ds] / "m04" / "tags.json").write_text(json.dumps(recs))
        (D[ds] / "m04" / "tags_short.json").write_text(json.dumps(recs[1:]))
        sel = [PY, "-u", SRC / "utils" / "driving_ref.py", "select", "--config", CFG, "--dataset", ds,
               "--metadata", D[ds] / "clips_meta.json", "--tags-out", D[ds] / "tags.json",
               "--subset-out", D[ds] / "matched.json", "--report-out", D[ds] / "match_report.json", "--vlm-tags"]
        sh(sel + [D[ds] / "m04" / "tags_short.json"], expect_fail=True)
        sh(sel + [D[ds] / "m04" / "tags.json"])
    mb = json.loads((D["bdd100k"] / "matched.json").read_text())["clip_keys"]
    mn = json.loads((D["nuscenes"] / "matched.json").read_text())["clip_keys"]
    merged = {f"{r['section']}/{r['video_id']}/{r['source_file']}": r
              for r in json.loads((D["bdd100k"] / "tags.json").read_text())}
    check("select: tagger scene type in the 6 Figure 3 types + day (highway and night dropped); fail loud on a "
          "packed clip without tags", mb == want_b[:2] and mn == [want_n[1]], f"{mb}, {mn}")
    check("select: merged tags rebuild the clip key and carry tour_type + the VLM fields",
          sorted(merged) == keys["bdd100k"] and merged[want_b[0]]["tour_type"] == "drive"
          and merged[want_b[0]]["scene_type"] == "market" and merged[want_b[0]]["section"] == "bdd100k/us/drive")
    # 5. synthetic m10 output -> density_axes with the DENSEWORLD-115k thresholds
    seg_b = write_m10(D["bdd100k"] / "local", {want_b[0]: PAIR, want_b[1]: SINGLE})
    seg_n = write_m10(D["nuscenes"] / "local", {want_n[1]: PAIR})
    for ds, seg, name in (("bdd100k", seg_b, "BDD100K"), ("nuscenes", seg_n, "nuScenes")):
        measure(name, D[ds] / "local", seg, D[ds] / "tags.json", D[ds] / "clips.csv",
                D[ds] / f"density_axes_{ds}.json", D[ds] / "clip_axes.npz", False, th)
    dw = tmp / "denseworld"
    dkeys = {"tier1/mumbai/drive/DWVID00001/DWVID00001-000.mp4": (PAIR, "market", "drive"),
             "tier1/mumbai/drive/DWVID00001/DWVID00001-001.mp4": (PAIR, "commercial", "drive"),
             "tier1/delhi/drive/DWVID00002/DWVID00002-000.mp4": (SINGLE, "residential_lane", "drive"),
             "tier1/delhi/walking/DWVID00003/DWVID00003-000.mp4": (PAIR, "market", "walking")}
    seg_d = write_m10(dw, {k: v[0] for k, v in dkeys.items()})
    dtags = [{"section": k.rsplit("/", 2)[0], "video_id": k.split("/")[-2], "source_file": k.split("/")[-1],
              "tour_type": mode, "scene_type": st, "time_of_day": "day", "crowd_density": "high"}
             for k, (_, st, mode) in dkeys.items()]
    (dw / "tags.json").write_text(json.dumps(dtags))
    with open(dw / "clips.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_key", "section", "base_video_id", "chunk", "video_id", "clip_index", "duration_sec",
                    "size_mb", "status"])
        for k in dkeys:
            w.writerow([k, k.rsplit("/", 2)[0], k.split("/")[-2], "", k.split("/")[-2], 0, 9.0, 1.0, "ok"])
    measure("DENSEWORLD-115k", dw, seg_d, dw / "tags.json", dw / "clips.csv", dw / "density_axes_dw.json",
            dw / "clip_axes.npz", True, th)
    jb = json.loads((D["bdd100k"] / "density_axes_bdd100k.json").read_text())
    jd = json.loads((dw / "density_axes_dw.json").read_text())
    ob = jb["summary"]["overall"]
    check("measure (BDD100K): same thresholds as knowledge-base density_axes_denseworld115k.json, incl. close_frac",
          jb["thresholds"] == th and jb["dataset"] == "BDD100K", str(jb["thresholds"]))
    check("measure (BDD100K): pooled occluded share 4/12, clip-mean close pairs 0.5 (hand-computed boxes)",
          abs(ob["pooled_agent_shares"]["occluded_share"]["value"] - 1 / 3) < 1e-6
          and abs(ob["clip_means"]["close_pairs"]["value"] - 0.5) < 1e-6
          and "skipped" in jb["comparison_published"],
          f"{ob['pooled_agent_shares']['occluded_share']['value']}, {ob['clip_means']['close_pairs']['value']}")
    check("measure (DENSEWORLD-like, published comparison on): occluded share 12/28 and the comparison block",
          abs(jd["summary"]["overall"]["pooled_agent_shares"]["occluded_share"]["value"] - 12 / 28) < 1e-6
          and "occlusion" in jd["comparison_published"])
    # 6. figure
    out_stem = tmp / "fig" / "denseworld_vs_bdd_nuscenes_density"
    data_out = tmp / "fig" / "density_by_scene.json"
    series = [["denseworld", dw / "density_axes_dw.json", dw / "clip_axes.npz", seg_d, dw / "tags.json",
               dw / "clips.csv"],
              ["bdd100k", D["bdd100k"] / "density_axes_bdd100k.json", D["bdd100k"] / "clip_axes.npz", seg_b,
               D["bdd100k"] / "tags.json", D["bdd100k"] / "clips.csv"],
              ["nuscenes", D["nuscenes"] / "density_axes_nuscenes.json", D["nuscenes"] / "clip_axes.npz", seg_n,
               D["nuscenes"] / "tags.json", D["nuscenes"] / "clips.csv"]]
    fig_cmd = [PY, "-u", SRC / "utils" / "fig_denseworld_vs_bdd_nuscenes.py", "--config", CFG,
               "--out-stem", out_stem, "--data-out", data_out]
    sh(fig_cmd + [x for s in series for x in ["--series", *s]])
    fd = json.loads(data_out.read_text())
    s = fd["series"]
    m = {n: {st: s[n]["by_scene_type"][st]["metrics"] for st in s[n]["by_scene_type"]} for n in s}
    check("figure data: BDD100K market 50% occluded, 1 close pair, 8 agents; commercial 0%, 4 agents",
          m["bdd100k"]["market"]["occluded_share"]["value"] == 50.0
          and m["bdd100k"]["market"]["close_pairs"]["value"] == 1.0
          and m["bdd100k"]["market"]["n_agents"]["value"] == 8.0
          and m["bdd100k"]["commercial"]["occluded_share"]["value"] == 0.0
          and m["bdd100k"]["commercial"]["n_agents"]["value"] == 4.0
          and m["bdd100k"]["promenade"]["occluded_share"]["value"] is None)
    check("figure data: nuScenes residential 50%; DENSEWORLD walking clip filtered out (3 of 4 matched, 8/20 = 40%)",
          m["nuscenes"]["residential_lane"]["occluded_share"]["value"] == 50.0
          and s["denseworld"]["all_matched"]["n_clips"] == 3
          and s["denseworld"]["all_matched"]["metrics"]["occluded_share"]["value"] == 40.0
          and m["denseworld"]["market"]["agent_pixel_ratio"]["value"] == 8.0)
    png, pdf = out_stem.with_suffix(".png"), out_stem.with_suffix(".pdf")
    check("figure written as .png and .pdf", png.exists() and pdf.exists() and png.stat().st_size > 10_000)
    bad = json.loads((D["nuscenes"] / "density_axes_nuscenes.json").read_text())
    bad["thresholds"]["occlusion_cover"] = 0.5
    (tmp / "bad.json").write_text(json.dumps(bad))
    series[2][1] = tmp / "bad.json"
    res = sh(fig_cmd + [x for s_ in series for x in ["--series", *s_]], expect_fail=True)
    check("figure fails loud when one measure run used other thresholds", "thresholds differ" in res.stderr)
    keep = os.environ.get("N35_TEST_KEEP")  # audit-ok: optional env, set it to a folder to keep the test figure
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        for f in (png, pdf, data_out):
            os.replace(f, Path(keep) / f.name)
        print(f"  kept the test figure in {keep}")


# ── crop-dashboard on synthetic dashcam clips ───────────────────────────────────────────────────────────────────────

CROP_FPS, CROP_SEC = 30, 4
DASH_TOP, HOOD_TOP = 408, 392          # first band row of the matte dashboard video and of the glossy-hood video
HORIZON_TOP = 282                      # a still stripe pattern near the horizon (distant traffic held still), road below
CROP_VIDEOS = {"cccc0001-00000001": "dashboard", "cccc0002-00000002": "no_band",
               "cccc0003-00000003": "static", "cccc0004-00000004": "glossy_hood",
               "cccc0005-00000005": "horizon_still"}


def _texture(rng, h: int, w: int) -> np.ndarray:
    """Smooth random gray texture (mean 128) standing in for a street scene."""
    t = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (h, w)), 4.0)
    return np.clip(128 + 45 * t / t.std(), 0, 255)


def _dash_frames(kind: str, clip: int, rng) -> np.ndarray:
    """CROP_SEC s at CROP_FPS of one synthetic clip (T, H, W) uint8: the scene flows down the frame (the car drives),
    the band below DASH_TOP / HOOD_TOP stays put. dashboard: dark matte band with fixed stripes; glossy_hood: dark band
    whose reflections flow up; no_band: scene only; static: nothing moves (a parked car); horizon_still: no band, but a
    still stripe pattern across the frame at HORIZON_TOP with the moving road below it."""
    n, tall = CROP_FPS * CROP_SEC, H * 4
    scene, refl = _texture(rng, tall, W), _texture(rng, tall, W)
    out = np.empty((n, H, W), np.uint8)
    for t in range(n):
        s = 0 if kind == "static" else (7 * (t + clip * n)) % (tall - H)
        f = scene[tall - H - s:tall - s].copy()
        if kind in ("dashboard", "static"):
            f[DASH_TOP:] = 60
            f[DASH_TOP + 22:DASH_TOP + 26] = 150
            f[DASH_TOP + 47:DASH_TOP + 50, 200:650] = 170
        elif kind == "glossy_hood":     # strong reflections: moving texture below the outline, as on a real glossy hood
            r = refl[s:s + H - HOOD_TOP]
            f[HOOD_TOP:] = 50 + 0.9 * (r - 128)
        elif kind == "horizon_still":
            f[HORIZON_TOP:HORIZON_TOP + 5] = 200
            f[HORIZON_TOP + 5:HORIZON_TOP + 10] = 40
        out[t] = f.astype(np.uint8)
    return out


def _encode_gray(frames: np.ndarray, out: Path) -> None:
    p = subprocess.run(["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                        "-s", f"{W}x{H}", "-r", str(CROP_FPS), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast",
                        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                       input=frames.tobytes(), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[-600:])


def test_crop_dashboard(tmp: Path) -> None:
    """crop-dashboard on 4 synthetic source videos of 2 clips each, packed by the real pack: the band is found from the
    data (matte dashboard and glossy hood), a video without a band is copied unchanged, a video whose car never moves is
    not written, and the cropped shards are read by the m04/m10 shard reader with the original clip keys."""
    rng = np.random.default_rng(0)
    section = "bdd100k/us/drive"
    cdir = tmp / "clips" / section
    cdir.mkdir(parents=True)
    entries = []
    for vid, kind in CROP_VIDEOS.items():
        for i in range(2):
            _encode_gray(_dash_frames(kind, i, rng), cdir / f"{vid}-{i:03d}.mp4")
        (cdir / f"{vid}.intervals.json").write_text(json.dumps({"intervals": [[0.0, 4.0], [4.0, 8.0]]}))
        entries.append({"id": vid, "cluster_id": vid, "window": [0.0, 8.0]})
    (tmp / "sources.json").write_text(json.dumps({"bdd100k": {"us": {"drive": entries}},
                                                  "provenance": {"dataset": "BDD100K", "synthetic": True}}))
    sh([PY, "-u", SRC / "utils" / "driving_ref.py", "pack", "--config", CFG, "--dataset", "bdd100k",
        "--sources", tmp / "sources.json", "--clips-dir", tmp / "clips", "--local-data", tmp / "local",
        "--clips-csv", tmp / "clips.csv", "--subset-out", tmp / "all_clips.json",
        "--metadata-out", tmp / "clips_meta.json", "--cache-policy", "1"])
    keys = sorted(json.loads((tmp / "all_clips.json").read_text())["clip_keys"])
    sel = [k for k in keys if not k.endswith("cccc0001-00000001-001.mp4")]   # measured on both clips, 1 written
    (tmp / "matched.json").write_text(json.dumps({"clip_keys": sel, "n": len(sel)}))
    cmd = [PY, "-u", SRC / "utils" / "driving_ref.py", "crop-dashboard", "--config", CFG, "--dataset", "bdd100k",
           "--local-data", tmp / "local", "--metadata", tmp / "clips_meta.json", "--subset", tmp / "matched.json",
           "--local-data-out", tmp / "local_crop", "--subset-out", tmp / "matched_crop.json",
           "--report-out", tmp / "crop_report.json", "--cache-policy"]
    sh(cmd + ["1"])
    rep = json.loads((tmp / "crop_report.json").read_text())
    pv = rep["per_video"]
    margin = round(yaml.safe_load(CFG.read_text())["dashboard_crop"]["margin"] * H)
    dash, hood = pv["cccc0001-00000001"], pv["cccc0004-00000004"]
    check("crop-dashboard: matte dashboard band found from the data (every band row removed, at most margin + 8 rows "
          "of scene lost)", DASH_TOP - margin - 8 <= dash["keep_rows"] <= DASH_TOP and dash["moving"]
          and dash["n_clips_measured"] == 2 and dash["n_clips_selected"] == 1, str(dash))
    check("crop-dashboard: glossy hood (strong reflections flow below it) found by its persistent outline",
          HOOD_TOP - margin - 8 <= hood["keep_rows"] <= HOOD_TOP and hood["moving"]
          and not hood["rejected_scene_tops"], str(hood))
    hz = pv["cccc0005-00000005"]
    check("crop-dashboard: a still structure near the horizon with moving road below is scene, not a band",
          hz["band_rows"] == 0 and hz["moving"] and len(hz["rejected_scene_tops"]) >= 1
          and abs(hz["rejected_scene_tops"][0]["top"] - HORIZON_TOP) <= 6, str(hz))
    check("crop-dashboard: a video without a band keeps all rows; a parked car (nothing moves) is not measurable",
          pv["cccc0002-00000002"]["band_rows"] == 0 and pv["cccc0002-00000002"]["moving"]
          and not pv["cccc0003-00000003"]["moving"]
          and rep["videos_band_not_measurable"]["videos"] == ["cccc0003-00000003"], str(rep["band_frac_of_height"]))
    want = [k for k in sel if "cccc0003" not in k]
    q, stop, _ = iter_clips_parallel(str(tmp / "local_crop"), max_queue=16)
    got = {}
    while True:
        item = q.get(timeout=60)
        if item is None:
            break
        got[item[0]] = item[1]
    stop.set()
    sub = json.loads((tmp / "matched_crop.json").read_text())
    check("crop-dashboard: the m04/m10 shard reader yields the selected clips with their keys (parked video dropped)",
          sorted(got) == sorted(want) and sorted(sub["clip_keys"]) == sorted(want)
          and sub["n_dropped_band_not_measurable"] == 2, f"{len(got)} read, want {len(want)}")
    with tarfile.open(tmp / "local" / "m00d_download_subset" / "subset-00000.tar") as tf:
        orig = {}
        for m in tf.getmembers():
            if m.name.endswith(".json"):
                s = json.loads(tf.extractfile(m).read())
                orig[f"{s['section']}/{s['video_id']}/{s['source_file']}"] = tf.extractfile(m.name[:-5] + ".mp4").read()
    k_dash = next(k for k in want if "cccc0001" in k)
    k_none = next(k for k in want if "cccc0002" in k)
    (tmp / "probe.mp4").write_bytes(got[k_dash])
    pc = probe(tmp / "probe.mp4")
    check("crop-dashboard: cropped clip = full width, keep_rows high, every frame kept at 30 fps",
          (pc["w"], pc["h"]) == (W, dash["keep_rows"]) and pc["n"] == CROP_FPS * CROP_SEC
          and abs(pc["fps"] - CROP_FPS) < 0.01, str(pc))
    check("crop-dashboard: a clip without a band is copied byte for byte", got[k_none] == orig[k_none])
    with tarfile.open(tmp / "local_crop" / "m00d_download_subset" / "subset-00000.tar") as tf:
        sides = [json.loads(tf.extractfile(m).read()) for m in tf.getmembers() if m.name.endswith(".json")]
    check("crop-dashboard: sidecars carry the crop (keep_rows, frame size)",
          all(s["dashboard_crop"]["frame_hw"] == [H, W] for s in sides)
          and {s["dashboard_crop"]["keep_rows"] for s in sides if s["video_id"] == "cccc0001-00000001"}
          == {dash["keep_rows"]})
    r = sh(cmd + ["1"], expect_fail=True)
    check("crop-dashboard: refuses to overwrite cropped shards under policy 1", "--cache-policy 2" in r.stderr)
    (tmp / "bad.json").write_text(json.dumps({"clip_keys": sel + ["bdd100k/us/drive/x/x-000.mp4"]}))
    r = sh([tmp / "bad.json" if c == tmp / "matched.json" else c for c in cmd] + ["2"], expect_fail=True)
    check("crop-dashboard: fails loud on a subset clip that is not packed", "not packed" in r.stderr)


def main() -> int:
    t0 = time.time()
    print("== m04 --output-dir")
    test_m04_output_dir()
    print("== crop-dashboard on synthetic dashcam clips")
    with tempfile.TemporaryDirectory(prefix="n35_crop_test_") as td:
        try:
            test_crop_dashboard(Path(td))
        except Exception:
            traceback.print_exc()
            FAILS.append("crop-dashboard raised")
    print("== converter -> m02 -> pack -> select -> density_axes -> figure")
    with tempfile.TemporaryDirectory(prefix="n35_test_") as td:
        try:
            run_pipeline(Path(td))
        except Exception:
            traceback.print_exc()
            FAILS.append("pipeline raised")
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'} ({time.time() - t0:.0f} s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
