"""CPU tests for the G4 city held-out test set on the 10k clips (src/utils/city_heldout_10k_eval.py).

  1. utils.city_heldout_split.cap_per_video, the draw the 10k set reuses, rebuilds the release's city test set
     (data/city_heldout/city_heldout_test.json) exactly from clips.csv, with the release's per_video and the seed in
     configs/pipeline.yaml;
  2. `select`: every kept clip is in one of the 5 held-out cities (city from clips.csv, checked apart from the split
     file), in the split file the cityout arms exclude, in the 10k manifest and labelled; every labelled 10k city clip
     is kept unless its source video holds more than per_video of them, and then exactly per_video are kept; two runs
     write identical bytes, a re-run keeps the file, another seed draws other clips; the counts per city and video add up;
  3. `labels`: the probe root reads like m04e --probe-split test-all (entry fields, class_counts.json layout, every
     clip "test"), test keys as m12b/m12d/m12e extract them = the kept clips, class and class_id = the 10k labels
     (and the 10k class_edges.json order, and the video held-out probe root's ids, when those files are present);
  4. `cut`: the local dir is read by utils.data_download.iter_clips_parallel (the reader m12b/m12d/m12e use) into
     exactly the kept clips with byte-identical mp4s, ensure_local_data accepts it without a download, a re-run keeps
     it, and an absent clip or a different selection stops the run before anything is written or replaced;
  5. scripts/heldout_video_eval.sh, unchanged, passes the new local dir, probe root and output root to every m12 call
     (a stub `python` records the calls; yaml values come from the real configs/pipeline.yaml), for a cityout arm
     leased from HF and for a local checkpoint; the 4 cityout eval names are in configs/eval/probe_encoders.yaml;
  6. every CLI path of the module is required=True with no default.

Data: the real 10k manifest and 1B action labels when they are on disk under G4_TEST_DATA_ROOT (default: the repo
root, the GPU box layout; paths from pipeline.yaml and utils.output_paths). Otherwise a SYNTHETIC 10k set: real clip
keys from src/hf_denseworld_115k/clips.csv (held-out-city videos above and below the cap, a monument site, other
cities), seeded labels with some city clips left unlabelled. The 10k video shards are never local here, so the
shards are always SYNTHETIC: m00d layout, one json sidecar per clip, small unique mp4 payloads, one shard per
pipeline.yaml data.clips_per_shard clips of the manifest (smaller shards for a small manifest, so there are at least
4). The run prints which data it used.

Runs without pytest (same collector as tests/test_g10_g4_configs.py).
USAGE (repo root, any venv with yaml + numpy + sklearn):
    set -o pipefail; python -u tests/test_g4_city_eval.py 2>&1 | tee logs/test_g4_city_eval_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import ast
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils.action_labels import load_action_labels  # noqa: E402
from utils.city_heldout_10k_eval import select  # noqa: E402
from utils.city_heldout_split import cap_per_video, load_clips  # noqa: E402
from utils.data_download import ensure_local_data, iter_clips_parallel  # noqa: E402
from utils.data_paths import artifact, find_video_shards, shards_dir  # noqa: E402
from utils.output_paths import eval_dir  # noqa: E402

MOD = REPO / "src" / "utils" / "city_heldout_10k_eval.py"
CITY = REPO / "data" / "city_heldout"
CLIPS_CSV = REPO / "src" / "hf_denseworld_115k" / "clips.csv"
RELEASE_CFG = REPO / "configs" / "denseworld_release.yaml"
BACKBONE = "vjepa_2_1_vitg"                                            # G4 arms are 1B arms
HELDOUT_CITIES = ["hyderabad", "indore", "lucknow", "mysuru", "pune"]   # TODOs G4 / N16
CITYOUT_VARIANTS = ["vjepa_2_1_vitg_pretrain_cityout_encoder", "vjepa_2_1_vitg_surgery_raw_cityout_encoder",
                    "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_cityout_encoder",
                    "vjepa_2_1_vitg_peft_lora_cityout_encoder"]
SYN_CLASSES = ["fast__upward", "medium__upward", "slow__downward", "still__rightward"]
_FX = {}
_TMP = tempfile.TemporaryDirectory()   # removed when the interpreter exits


# ── fixtures ──────────────────────────────────────────────────────────────

def _pipe() -> dict:
    return yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())


def _rows() -> dict:
    if "rows" not in _FX:
        sc = yaml.safe_load(RELEASE_CFG.read_text())["sections"]
        rows, _ = load_clips(CLIPS_CSV, sc["site_city"], sc["monument_mode"])
        _FX["rows"] = {r["clip_key"]: r for r in rows}
    return _FX["rows"]


def _data_root() -> Path:
    """Where data/ and outputs/ are looked up: G4_TEST_DATA_ROOT, else the repo root (the box layout)."""
    return Path(os.environ.get("G4_TEST_DATA_ROOT", REPO))


def _real_paths() -> tuple:
    pipe = _pipe()
    root = _data_root()
    manifest = root / pipe["data"]["local_data_dir"] / pipe["data"]["master_manifest_name"]
    corpus = pipe["data"]["master_manifest_name"].removesuffix(".json").removesuffix("_local")
    probe = root / eval_dir("poc", BACKBONE, corpus, "probe_action")
    return manifest, probe


def _synthetic_inputs(tmp: Path) -> tuple:
    """A small 10k-like manifest of real clip keys + seeded labels (every 7th city clip unlabelled)."""
    rows = _rows()
    by_video = defaultdict(list)
    for k, r in rows.items():
        by_video[r["video"]].append(k)
    city_videos = defaultdict(list)
    for v in sorted(by_video):
        city_videos[rows[by_video[v][0]]["city"]].append(v)
    keys = []
    for c in HELDOUT_CITIES:   # one video over the cap, one under it, per held-out city
        big = [v for v in city_videos[c] if len(by_video[v]) >= 25][0]
        small = [v for v in city_videos[c] if 6 <= len(by_video[v]) < 25 and v != big][0]
        keys += sorted(by_video[big])[:25] + sorted(by_video[small])[:6]
    keys += sorted(k for k in rows if rows[k]["mode"] == "monument" and rows[k]["city"] == "mysuru")[:5]
    for c in ("kolkata", "chennai", "goa"):
        for v in city_videos[c][:3]:
            keys += sorted(by_video[v])[:10]
    random.Random(0).shuffle(keys)
    manifest = tmp / "eval_10k.json"
    manifest.write_text(json.dumps({"n": len(keys), "clip_keys": keys}))
    labels, n_city = {}, 0
    for i, k in enumerate(keys):
        if rows[k]["city"] in HELDOUT_CITIES:
            n_city += 1
            if n_city % 7 == 0:
                continue
        name = SYN_CLASSES[i % len(SYN_CLASSES)]
        labels[k] = {"class": name, "class_id": SYN_CLASSES.index(name),
                     "split": ("train", "train", "train", "train", "train", "train", "train", "val", "test",
                               "test")[i % 10]}
    probe = tmp / "probe_10k"
    probe.mkdir()
    (probe / artifact("action_labels")).write_text(json.dumps(labels))
    return manifest, probe, f"SYNTHETIC 10k set ({len(keys)} real clip keys, {len(labels)} labelled)"


def _write_source_shards(keys: list, local: Path) -> dict:
    """m00d-layout shards for every manifest clip, at least 4 shards so the cut spans several; returns
    {clip_key: mp4 bytes}."""
    out = shards_dir(local)
    out.mkdir(parents=True)
    per = min(_pipe()["data"]["clips_per_shard"], -(-len(keys) // 4))
    payload = {}
    for s in range(0, len(keys), per):
        with tarfile.open(out / f"subset-{s // per:05d}.tar", "w") as t:
            for j, k in enumerate(keys[s:s + per], start=s):
                section, vid, src = k.rsplit("/", 2)
                mp4 = hashlib.sha256(k.encode()).digest() * (1 + j % 5)
                side = json.dumps({"section": section, "video_id": vid, "source_file": src, "hf_index": j}).encode()
                payload[k] = mp4
                for name, data in ((f"{j:06d}.mp4", mp4), (f"{j:06d}.json", side)):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    t.addfile(info, io.BytesIO(data))
    (local / artifact("manifest")).write_text(json.dumps({"n": len(keys)}))
    return payload


def _cli(*args, cwd=REPO) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-u", str(MOD), *map(str, args)], cwd=cwd, capture_output=True, text=True)


def _select_args(manifest: Path, labels: Path, out: Path) -> list:
    return ["select", "--eval-subset", manifest, "--action-labels", labels,
            "--city-split", CITY / "city_heldout_split.json", "--release-test", CITY / "city_heldout_test.json",
            "--clips-csv", CLIPS_CSV, "--config", RELEASE_CFG, "--output", out]


def _fx() -> dict:
    """Builds once: inputs, selection, probe root, source shards and the cut local dir."""
    if "sel" in _FX:
        return _FX
    tmp = Path(_TMP.name)
    manifest, probe10k = _real_paths()
    if manifest.is_file() and (probe10k / artifact("action_labels")).is_file():
        label = f"REAL 10k manifest {manifest} + {probe10k / artifact('action_labels')}"
    else:
        manifest, probe10k, label = _synthetic_inputs(tmp)
    labels10k = probe10k / artifact("action_labels")
    print(f"    data: {label}; video shards: SYNTHETIC")
    sel = tmp / "city_heldout_10k_test.json"
    r = _cli(*_select_args(manifest, labels10k, sel))
    assert r.returncode == 0, r.stdout + r.stderr
    print("    " + "\n    ".join(r.stdout.strip().splitlines()))
    probe = tmp / "city_heldout_10k" / "probe_action"
    r = _cli("labels", "--selection", sel, "--action-labels", labels10k, "--out-dir", probe)
    assert r.returncode == 0, r.stdout + r.stderr
    src_local = tmp / "eval_10k_local"
    payload = _write_source_shards(json.loads(manifest.read_text())["clip_keys"], src_local)
    local = tmp / "city_heldout_10k_local"
    r = _cli("cut", "--selection", sel, "--source-local-data", src_local, "--output-dir", local)
    assert r.returncode == 0, r.stdout + r.stderr
    _FX.update(tmp=tmp, manifest=manifest, probe10k=probe10k, labels10k=labels10k, sel=sel, probe=probe,
               src_local=src_local, payload=payload, local=local)
    return _FX


def _sel() -> dict:
    return json.loads(_fx()["sel"].read_text())


# ── 1: the shared draw rebuilds the release city test set ─────────────────

def test_cap_per_video_rebuilds_release_city_test():
    split = json.loads((CITY / "city_heldout_split.json").read_text())
    release = json.loads((CITY / "city_heldout_test.json").read_text())
    seed = _pipe()["data_prep"]["default_seed"]
    assert release["seed"] == seed, f"release drew with seed {release['seed']}, pipeline.yaml says {seed}"
    by_video = defaultdict(list)
    for k, r in _rows().items():
        if r["city"] in split["heldout_cities"]:
            by_video[r["video"]].append(k)
    assert cap_per_video(by_video, release["per_video"], seed) == release["clip_keys"]
    print(f"    release city test: {release['n']} clips, per_video {release['per_video']}, seed {seed}: rebuilt")


# ── 2: select ─────────────────────────────────────────────────────────────

def test_select_keeps_only_labelled_10k_clips_of_the_five_cities():
    fx, sel, rows = _fx(), _sel(), _rows()
    keys = sel["clip_keys"]
    split = json.loads((CITY / "city_heldout_split.json").read_text())
    assert sel["heldout_cities"] == split["heldout_cities"] == HELDOUT_CITIES
    assert keys and len(set(keys)) == len(keys)
    assert {rows[k]["city"] for k in keys} == set(HELDOUT_CITIES), "every city should be present, no other"
    assert set(keys) <= set(split["clip_keys"]), "a kept clip is not in the split file the cityout arms exclude"
    assert set(keys) <= set(json.loads(fx["manifest"].read_text())["clip_keys"]), "a kept clip is not in the 10k set"
    assert set(keys) <= set(json.loads(fx["labels10k"].read_text())), "a kept clip has no 10k action label"


def test_select_per_video_cap_holds():
    fx, sel, rows = _fx(), _sel(), _rows()
    cap = json.loads((CITY / "city_heldout_test.json").read_text())["per_video"]
    assert sel["per_video"] == cap
    labels = json.loads(fx["labels10k"].read_text())
    city_labelled = defaultdict(set)
    for k in json.loads(fx["manifest"].read_text())["clip_keys"]:
        if rows[k]["city"] in HELDOUT_CITIES and k in labels:
            city_labelled[rows[k]["video"]].add(k)
    kept = defaultdict(set)
    for k in sel["clip_keys"]:
        kept[rows[k]["video"]].add(k)
    assert set(kept) == set(city_labelled), "every source video with a labelled city clip keeps clips"
    for v, ks in city_labelled.items():
        assert kept[v] <= ks and len(kept[v]) == min(cap, len(ks)), f"video {v}: {len(kept[v])} of {len(ks)}"
    n_capped = sum(len(ks) > cap for ks in city_labelled.values())
    assert n_capped == sel["counts"]["videos_capped"]
    assert n_capped > 0, "no video above the cap: the cap is not exercised by this data"
    print(f"    cap {cap}: {n_capped} of {len(city_labelled)} videos capped, max kept {max(map(len, kept.values()))}")


def test_select_is_deterministic():
    fx = _fx()
    again = fx["tmp"] / "again.json"
    r = _cli(*_select_args(fx["manifest"], fx["labels10k"], again))
    assert r.returncode == 0, r.stdout + r.stderr
    assert again.read_bytes() == fx["sel"].read_bytes(), "two runs wrote different selections"
    r = _cli(*_select_args(fx["manifest"], fx["labels10k"], fx["sel"]))
    assert r.returncode == 0 and "[keep]" in r.stdout, r.stdout + r.stderr
    seed = _pipe()["data_prep"]["default_seed"]
    other = select(fx["manifest"], fx["labels10k"], CITY / "city_heldout_split.json", CITY / "city_heldout_test.json",
                   CLIPS_CSV, RELEASE_CFG, seed + 1)
    assert other["clip_keys"] != _sel()["clip_keys"], "another seed drew the same clips although videos are capped"
    assert other["n"] == _sel()["n"], "the seed may change which clips, never how many"


def test_select_counts_per_city_and_video_add_up():
    sel, rows = _sel(), _rows()
    c = sel["counts"]
    keys = sel["clip_keys"]
    assert c["selected"] == sel["n"] == len(keys)
    assert sum(v["selected"] for v in c["by_city"].values()) == len(keys)
    assert sum(v["selected"] for v in c["by_video"].values()) == len(keys)
    assert c["labelled"] - c["dropped_by_cap"] == len(keys)
    assert c["city_clips_in_eval_subset"] - c["unlabelled_dropped"] == c["labelled"]
    per_city = Counter(rows[k]["city"] for k in keys)
    assert {city: v["selected"] for city, v in c["by_city"].items()} == {city: per_city[city] for city in HELDOUT_CITIES}
    assert sum(c["split_10k_of_selected"].values()) == len(keys)
    assert c["videos"] == len(c["by_video"]) == len({rows[k]["video"] for k in keys})
    for city, v in c["by_city"].items():
        print(f"    {city:10s} {v['selected']:5d} clips, {v['videos']:3d} videos")


# ── 3: labels ─────────────────────────────────────────────────────────────

def test_labels_match_m04e_test_all_format_and_10k_classes():
    fx, sel = _fx(), _sel()
    labels = load_action_labels(fx["probe"] / artifact("action_labels"))
    test_keys = [k for k, info in labels.items() if info["split"] == "test"]   # as m12b / m12d / m12e
    assert sorted(test_keys) == sorted(sel["clip_keys"]) and len(labels) == len(test_keys)
    src = json.loads(fx["labels10k"].read_text())
    for k, info in labels.items():
        assert set(info) == {"class", "class_id", "split"}
        assert isinstance(info["class_id"], int)
        assert (info["class"], info["class_id"]) == (src[k]["class"], src[k]["class_id"])
    ids = {}
    for info in labels.values():
        assert ids.setdefault(info["class"], info["class_id"]) == info["class_id"], "one class, two ids"
    assert len(set(ids.values())) == len(ids), "two classes share an id"
    counts = json.loads((fx["probe"] / artifact("class_counts")).read_text())
    assert all(set(v) == {"train", "val", "test"} and v["train"] == v["val"] == 0 for v in counts.values())
    assert sum(v["test"] for v in counts.values()) == len(labels)
    edges = fx["probe10k"] / artifact("class_edges")
    if edges.is_file():
        names = json.loads(edges.read_text())["class_names"]
        assert all(names[i] == c for c, i in ids.items()), "class ids differ from the 10k class_edges.json order"
        print(f"    class ids = the 10k class_edges.json order ({len(names)} classes)")
    hv = _data_root() / "outputs" / "heldout_video" / "probe_action" / artifact("action_labels")
    if hv.is_file():
        hv_ids = {v["class"]: v["class_id"] for v in json.loads(hv.read_text()).values()}
        shared = set(hv_ids) & set(ids)
        assert shared and all(hv_ids[c] == ids[c] for c in shared), "ids differ from the video held-out probe root"
        hv_entry = next(iter(json.loads(hv.read_text()).values()))
        assert set(hv_entry) == {"class", "class_id", "split"}
        print(f"    same fields and class ids as {hv} ({len(shared)} shared classes)")
    print(f"    probe root: {len(labels)} test clips, {len(counts)} classes")


def test_labels_rerun_keeps_and_a_different_set_stops():
    fx = _fx()
    path = fx["probe"] / artifact("action_labels")
    before = path.read_bytes()
    r = _cli("labels", "--selection", fx["sel"], "--action-labels", fx["labels10k"], "--out-dir", fx["probe"])
    assert r.returncode == 0 and "[keep]" in r.stdout, r.stdout + r.stderr
    smaller = fx["tmp"] / "smaller.json"
    smaller.write_text(json.dumps({"clip_keys": _sel()["clip_keys"][1:]}))
    r = _cli("labels", "--selection", smaller, "--action-labels", fx["labels10k"], "--out-dir", fx["probe"])
    assert r.returncode != 0 and "FATAL" in (r.stdout + r.stderr)
    assert path.read_bytes() == before, "a refused re-run changed the probe root"


# ── 4: cut ────────────────────────────────────────────────────────────────

def _read_all(local: Path, subset: set) -> list:
    q, stop, reader = iter_clips_parallel(local_data=str(local), subset_keys=subset)
    got = []
    while True:
        item = q.get(timeout=60)
        if item is None:
            break
        got.append(item)
    stop.set()
    reader.join(timeout=60)
    return got


def test_cut_dir_reads_like_heldout_video_local():
    fx, sel = _fx(), _sel()
    local = fx["local"]
    args = argparse.Namespace(local_data=str(local), subset=None, SANITY=False)
    assert ensure_local_data(args) == str(local), "ensure_local_data would try to download"
    manifest = json.loads((local / artifact("manifest")).read_text())
    assert {"shards", "n_clips", "subset", "method", "missing"} <= set(manifest)   # utils/hf_shard_subset.py fields
    assert manifest["n_clips"] == sel["n"] and manifest["missing"] == []
    shards = find_video_shards(local)
    assert [p.name for p in shards] == manifest["shards"]
    assert all(p.parent == shards_dir(local) for p in shards)
    assert set(manifest["shards"]) <= {p.name for p in find_video_shards(fx["src_local"])}
    test_keys = {k for k, v in load_action_labels(fx["probe"] / artifact("action_labels")).items()
                 if v["split"] == "test"}
    for subset in (test_keys, set()):   # the eval filter, and no filter at all (nothing else is in the dir)
        got = _read_all(local, subset)
        keys = [k for k, _ in got]
        assert len(keys) == len(set(keys)) and set(keys) == set(sel["clip_keys"])
        assert all(mp4 == fx["payload"][k] for k, mp4 in got), "an mp4 changed in the cut"
    sides = {}
    for p in find_video_shards(fx["src_local"]):
        with tarfile.open(p) as t:
            sides.update({m.name: t.extractfile(m).read() for m in t.getmembers() if m.name.endswith(".json")})
    for p in shards:
        with tarfile.open(p) as t:
            for m in t.getmembers():
                if m.name.endswith(".json"):
                    assert t.extractfile(m).read() == sides[m.name], f"sidecar {m.name} changed"
    print(f"    cut: {manifest['n_clips']} clips in {len(shards)} shards, read back by iter_clips_parallel")


def test_cut_rerun_keeps_absent_clip_or_other_set_stops():
    fx = _fx()
    local = fx["local"]
    before = (local / artifact("manifest")).read_bytes()
    r = _cli("cut", "--selection", fx["sel"], "--source-local-data", fx["src_local"], "--output-dir", local)
    assert r.returncode == 0 and "[keep]" in r.stdout, r.stdout + r.stderr
    smaller = fx["tmp"] / "smaller_cut.json"
    smaller.write_text(json.dumps({"clip_keys": _sel()["clip_keys"][1:]}))
    r = _cli("cut", "--selection", smaller, "--source-local-data", fx["src_local"], "--output-dir", local)
    assert r.returncode != 0 and "FATAL" in (r.stdout + r.stderr)
    assert (local / artifact("manifest")).read_bytes() == before
    rows = _rows()
    absent = next(k for k in sorted(rows) if rows[k]["city"] == "pune" and k not in fx["payload"])
    bad = fx["tmp"] / "absent.json"
    bad.write_text(json.dumps({"clip_keys": _sel()["clip_keys"] + [absent]}))
    fresh = fx["tmp"] / "fresh_local"
    r = _cli("cut", "--selection", bad, "--source-local-data", fx["src_local"], "--output-dir", fresh)
    assert r.returncode != 0 and absent in (r.stdout + r.stderr)
    assert not (fresh / artifact("manifest")).exists() and not find_video_shards(fresh), "a failed cut wrote files"


# ── 5: the eval wrapper, unchanged ────────────────────────────────────────

def test_heldout_video_eval_sh_scores_city_set_unchanged():
    fx = _fx()
    pipe = _pipe()
    plan = pipe["probe"]["heldout_eval_plans"]["heldout"]
    registered = yaml.safe_load((REPO / "configs" / "eval" / "probe_encoders.yaml").read_text())["encoders"]
    assert all(v in registered for v in CITYOUT_VARIANTS), "a cityout eval name is not in probe_encoders.yaml"
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        for d in ("scripts", "configs", "src"):
            (work / d).symlink_to(REPO / d)
        bin_dir = work / "bin"
        bin_dir.mkdir()
        calls = work / "calls.log"
        stub = bin_dir / "python"
        stub.write_text(f'#!/bin/bash\nif [ "$1" = "scripts/lib/yaml_extract.py" ]; then exec "{sys.executable}" "$@"; fi\n'
                        f'echo "$*" >> "{calls}"\n')
        stub.chmod(0o755)
        ckpt = work / "frozen.pt"
        ckpt.write_bytes(b"stub")
        out = work / "outputs" / "city_heldout_10k"
        env = {k: v for k, v in os.environ.items() if k not in ("HELDOUT_EVAL_PLAN", "EVAL_FRAME_CACHE_DIR")}
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        specs = [f"{CITYOUT_VARIANTS[0]}|m09a_pretrain_cityout_encoder|m09a_ckpt_best.pt",
                 f"vjepa_2_1_vitg_frozen||{ckpt}"]
        r = subprocess.run(["bash", str(REPO / "scripts" / "heldout_video_eval.sh"), "20", "hf/repo",
                            "outputs/poc/vjepa_2_1_vitg_1B/train", str(fx["local"]), str(fx["probe"]), str(out),
                            str(work / "lease"), "configs/model/vjepa2_1_vitg.yaml", *specs],
                           cwd=work, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        lines = calls.read_text().splitlines()
    m12 = [ln for ln in lines if ln.startswith("-u src/m12")]
    n_m12e = len(plan["m12e_metrics"].split())
    per_arm = 1 + n_m12e + (2 if plan["motion_cos"] else 0)
    assert len(m12) == per_arm * len(specs), f"{len(m12)} m12 calls for {len(specs)} arms:\n" + "\n".join(m12)
    for ln in m12:
        assert f"--action-probe-root {fx['probe']} " in ln, ln
        assert f"--output-root {out}/" in ln, ln
        if "--stage cosine" not in ln:
            assert f"--local-data {fx['local']} " in ln, ln
    for v in (CITYOUT_VARIANTS[0], "vjepa_2_1_vitg_frozen"):
        assert sum(v in ln for ln in m12) == per_arm, v
    print(f"    heldout_video_eval.sh: {len(m12)} m12 calls on the city set ({per_arm} per arm), script unchanged")


# ── 6: CLI rule ───────────────────────────────────────────────────────────

def test_cli_paths_required_no_defaults():
    tree = ast.parse(MOD.read_text())
    adds = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
    assert adds
    for n in adds:
        kw = {k.arg: k.value for k in n.keywords}
        assert "default" not in kw, ast.unparse(n)
        assert isinstance(kw.get("required"), ast.Constant) and kw["required"].value is True, ast.unparse(n)


# ── collector ─────────────────────────────────────────────────────────────

def _collect():
    return [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]


if __name__ == "__main__":
    results = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    for name, fn in _collect():
        try:
            fn()
            results["PASS"] += 1
            print(f"PASS  {name}")
        except AssertionError:
            results["FAIL"] += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
        except Exception:
            results["ERROR"] += 1
            print(f"ERROR {name}")
            traceback.print_exc()
    total = sum(results.values())
    print(f"\n{results['PASS']}/{total} passed · {results['FAIL']} failed · {results['ERROR']} errors")
    sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)
