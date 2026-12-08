"""Retention reference set: Kinetics-700 clips (V-JEPA 2.1's own pretraining distribution) as a sources json. CPU-only.

Mon Dec 7 2026: the Continual abstract leaves retention on the pretraining distribution unmeasured. V-JEPA 2.1
(arXiv 2603.14482, Sec. 2.3.3, Table 3, VisionMix163M) lists Kinetics (Carreira et al. 2019, Kinetics-700) among its
video sources. The official annotation CSV gives a YouTube id and a [time_start, time_end] window per clip, so the
Western clip pipeline runs unchanged on it (scripts/western_ref_prep.sh with configs/retention_ref.yaml):

  fetch   download the annotation tarball (configs/retention_ref.yaml source.url) into --download-dir and extract only
          source.csv_member next to it. The tarball and CSV are read as data only.
  build   read the CSV, keep source.split rows, draw sample.n_classes classes with sample.seed and
          sample.clips_per_class row(s) per class (one window per YouTube video), and write --out in the
          YT_videos_raw.json window schema m01 / m02 / western_ref.py pack read:
          {<sources.block>: {<sanitised class>: {<sources.mode>: [{id, url, title, window, ...}]}}} plus provenance.

Every value (URL, split, class count, seed, block, mode) comes from the config; paths come from the command line.
Standalone (stdlib + PyYAML), so it runs with python -I on the downloaded files.

USAGE (devbox or box, CPU only):
    python -I -u src/utils/retention_ref.py fetch --config configs/retention_ref.yaml \\
        --download-dir data/retention_ref/k700_download 2>&1 | tee logs/retention_fetch_$(date +%Y%m%d_%H%M%S).log
    python -I -u src/utils/retention_ref.py build --config configs/retention_ref.yaml \\
        --csv data/retention_ref/k700_download/kinetics700/validate.csv \\
        --out data/retention_ref/kinetics_sources.json 2>&1 | tee logs/retention_build_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import yaml


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitise(label: str) -> str:
    """Kinetics class name -> directory-safe city key ("massaging person's head" -> "massaging_person_s_head")."""
    key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    if not key:
        raise ValueError(f"class name {label!r} sanitises to an empty key")
    return key


def fetch(a) -> None:
    cfg = yaml.safe_load(a.config.read_text())["source"]
    a.download_dir.mkdir(parents=True, exist_ok=True)
    tar_path = a.download_dir / Path(cfg["url"]).name
    if tar_path.exists():
        print(f"[keep] {tar_path} already present")
    else:
        print(f"downloading {cfg['url']} -> {tar_path}", flush=True)
        part = tar_path.with_name(tar_path.name + ".part")
        with urllib.request.urlopen(cfg["url"]) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        part.replace(tar_path)
    member = cfg["csv_member"]
    with tarfile.open(tar_path, "r:gz") as tar:
        info = tar.getmember(member)   # KeyError (fail loud) when the tarball layout changed
        if not info.isfile() or Path(member).is_absolute() or ".." in Path(member).parts:
            raise RuntimeError(f"unsafe or non-file tar member {member!r}")
        tar.extract(info, a.download_dir, filter="data")
    csv_path = a.download_dir / member
    print(f"tarball sha256 {sha256_of(tar_path)} ({tar_path.stat().st_size} bytes)")
    print(f"extracted {csv_path} (sha256 {sha256_of(csv_path)})")


def build(a) -> None:
    cfg = yaml.safe_load(a.config.read_text())
    src, smp, scfg = cfg["source"], cfg["sample"], cfg["sources"]
    with open(a.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != src["columns"]:
            raise RuntimeError(f"CSV header {reader.fieldnames} != configured columns {src['columns']}")
        rows = [r for r in reader if r["split"] == src["split"]]
    if not rows:
        raise RuntimeError(f"no {src['split']!r} rows in {a.csv}")

    by_class = {}
    for r in rows:
        t0, t1 = float(r["time_start"]), float(r["time_end"])
        win = [int(t0) if t0.is_integer() else t0, int(t1) if t1.is_integer() else t1]
        by_class.setdefault(r["label"], []).append({"youtube_id": r["youtube_id"], "window": win})
    keys = {}
    for label in by_class:
        k = sanitise(label)
        if k in keys:
            raise RuntimeError(f"class names {keys[k]!r} and {label!r} both sanitise to {k!r}")
        keys[k] = label
    n_classes, per_class = smp["n_classes"], smp["clips_per_class"]
    if n_classes > len(by_class):
        raise RuntimeError(f"sample.n_classes={n_classes} > {len(by_class)} classes in the {src['split']} split")

    rng = random.Random(smp["seed"])
    picked_classes = sorted(rng.sample(sorted(by_class), n_classes))
    used_ids, block = set(), {}
    for label in picked_classes:
        cands = sorted(by_class[label], key=lambda c: (c["youtube_id"], c["window"][0]))
        rng.shuffle(cands)
        picked = []
        for c in cands:
            if len(picked) == per_class:
                break
            if c["youtube_id"] in used_ids or c["window"][1] - c["window"][0] < smp["min_window_sec"]:
                continue
            used_ids.add(c["youtube_id"])
            vid = c["youtube_id"]
            picked.append({"id": vid, "url": f"https://www.youtube.com/watch?v={vid}",
                           "title": f"Kinetics-700 {src['split']} '{label}' {vid}", "window": c["window"],
                           "city": sanitise(label), "mode": scfg["mode"], "label": label, "split": src["split"]})
        if len(picked) < per_class:
            raise RuntimeError(f"class {label!r}: only {len(picked)} of {per_class} usable rows")
        block[sanitise(label)] = {scfg["mode"]: picked}

    n = sum(len(m[scfg["mode"]]) for m in block.values())
    out = {scfg["block"]: block, "provenance": {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": str(a.config),
        "annotations_url": src["url"], "csv_member": src["csv_member"], "csv_sha256": sha256_of(a.csv),
        "split": src["split"], "n_split_rows": len(rows), "n_split_classes": len(by_class),
        "n_classes": n_classes, "clips_per_class": per_class, "seed": smp["seed"],
        "min_window_sec": smp["min_window_sec"], "n_candidates": n,
        "method": "random.Random(seed): sample n_classes of the sorted class names, then per class shuffle its "
                  "rows sorted by (youtube_id, time_start) and keep the first clips_per_class rows whose YouTube id "
                  "is not yet used and whose window is at least min_window_sec long"}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{src['split']} split: {len(rows)} rows, {len(by_class)} classes; drew {n_classes} classes x {per_class}")
    print(f"wrote {n} candidate windows ({len(block)} classes) to {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--config", type=Path, required=True)
    f.add_argument("--download-dir", type=Path, required=True, help="its own new directory (data only)")
    b = sub.add_parser("build")
    b.add_argument("--config", type=Path, required=True)
    b.add_argument("--csv", type=Path, required=True, help="extracted Kinetics-700 annotation CSV")
    b.add_argument("--out", type=Path, required=True, help="sources json (window schema)")
    a = p.parse_args()
    {"fetch": fetch, "build": build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
