"""City held-out test set on the 10k clips for G4 (city held-out retrain): key list, probe root, local clips. CPU-only.

The release's own city test set (data/city_heldout/city_heldout_test.json) is drawn from the 115k corpus. Under the
10k-only rule (owner, Tue Dec 8 2026) the four *_cityout_encoder arms and the ordinary arms (references) are scored
instead on the clips of the 10k set that come from the five held-out cities. Three subcommands; the selection is
computed once by `select` and the other two read its key list (src/CLAUDE.md shared-derivation rule):

  select  candidates = 10k eval-subset clips that are in city_heldout_split.json "clip_keys" (the same file the
          cityout arms drop from their pool, training_pool.exclude_split) and carry a 10k action label (the eval
          scripts score labelled clips only); then at most per_video clips per source video (clips.csv
          base_video_id), drawn by utils.city_heldout_split.cap_per_video, the draw of the release's city test set.
          per_video comes from the release test set itself (--release-test, its "per_video"), the seed from
          configs/pipeline.yaml data_prep.default_seed (the release's seed source). Writes {"clip_keys", ...} with
          counts per city and per source video, and the 10k label split of the kept clips (train = clips in the
          ordinary arms' training pool).
  labels  <out-dir>/action_labels.json + class_counts.json in the m04e --probe-split test-all format: every kept clip
          has split "test", class and class_id copied from the 10k labels (the 10k motion-bin edges, so the class
          ids match the 10k and the video held-out probe roots). This is <probe_root> of scripts/heldout_video_eval.sh.
  cut     <output-dir>/m00d_download_subset/subset-NNNNN.tar + manifest.json from the local 10k shards: each kept
          clip's mp4 and json sidecar copied byte for byte under its source member names, one output shard per source
          shard that holds kept clips (the layout of utils/hf_shard_subset.py). This is <local_data> of the same script.
          Clip keys come from the sidecars through utils.data_download._get_clip_key, the function the eval readers use.

Re-runs never delete anything: an output that already holds the same content is kept, a different one stops the run
(write to a new path instead).

USAGE (repo root, GPU box; inputs are the box's 10k files):
    python -u src/utils/city_heldout_10k_eval.py select \\
        --eval-subset data/eval_10k_local/eval_10k.json \\
        --action-labels outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action/action_labels.json \\
        --city-split data/city_heldout/city_heldout_split.json \\
        --release-test data/city_heldout/city_heldout_test.json \\
        --clips-csv src/hf_denseworld_115k/clips.csv --config configs/denseworld_release.yaml \\
        --output data/city_heldout/city_heldout_10k_test.json \\
        2>&1 | tee logs/city_heldout_10k_select_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/city_heldout_10k_eval.py labels --selection data/city_heldout/city_heldout_10k_test.json \\
        --action-labels outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action/action_labels.json \\
        --out-dir outputs/city_heldout_10k/probe_action \\
        2>&1 | tee logs/city_heldout_10k_labels_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/city_heldout_10k_eval.py cut --selection data/city_heldout/city_heldout_10k_test.json \\
        --source-local-data data/eval_10k_local --output-dir data/city_heldout_10k_local \\
        2>&1 | tee logs/city_heldout_10k_cut_$(date +%Y%m%d_%H%M%S).log
Then scripts/heldout_video_eval.sh (unchanged) scores any arm with <local_data> = data/city_heldout_10k_local,
<probe_root> = outputs/city_heldout_10k/probe_action and <out_root> = outputs/city_heldout_10k.
"""
import argparse
import io
import json
import os
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.action_labels import write_action_labels_json  # noqa: E402
from utils.city_heldout_split import cap_per_video, load_clips  # noqa: E402
from utils.config import get_pipeline_config  # noqa: E402
from utils.data_download import _get_clip_key  # noqa: E402
from utils.data_paths import artifact, find_video_shards, shards_dir  # noqa: E402

SPLITS = ("train", "val", "test")   # the split names m04e writes (utils.action_labels.write_action_labels_json)


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def select(eval_subset: Path, action_labels: Path, city_split: Path, release_test: Path, clips_csv: Path,
           config: Path, seed: int) -> dict:
    """The 10k city test set: labelled 10k clips of the held-out cities, at most per_video per source video."""
    sub = _read(eval_subset)["clip_keys"]
    sub_set = set(sub)
    if len(sub_set) != len(sub):
        raise RuntimeError(f"{eval_subset}: duplicate clip keys")
    labels = _read(action_labels)
    outside = [k for k in labels if k not in sub_set]
    if outside:
        raise RuntimeError(f"{len(outside)} labelled clips of {action_labels} are not in {eval_subset}, "
                           f"e.g. {outside[:2]}: labels and eval-subset are not one 10k set")
    split = _read(city_split)
    release = _read(release_test)
    held = split["heldout_cities"]
    if release["heldout_cities"] != held:
        raise RuntimeError(f"{release_test} holds out {release['heldout_cities']}, {city_split} holds out {held}")
    per_video = release["per_video"]
    sections = yaml.safe_load(Path(config).read_text())["sections"]
    rows, _ = load_clips(clips_csv, sections["site_city"], sections["monument_mode"])
    row = {r["clip_key"]: r for r in rows}
    unknown = [k for k in sub if k not in row]
    if unknown:
        raise RuntimeError(f"{len(unknown)} eval-subset keys are not in {clips_csv}, e.g. {unknown[:2]}")

    city_keys = set(split["clip_keys"])
    in_city = [k for k in sub if k in city_keys]
    wrong = sorted({row[k]["city"] for k in in_city} - set(held))
    if wrong:
        raise RuntimeError(f"{city_split} clip_keys hold clips of cities {wrong}, outside its heldout_cities {held}")
    missed = [k for k in sub if k not in city_keys and row[k]["city"] in held]
    if missed:
        raise RuntimeError(f"{len(missed)} eval-subset clips of the held-out cities are not in {city_split}, "
                           f"e.g. {missed[:2]}")
    labelled = [k for k in in_city if k in labels]
    by_video = defaultdict(list)
    for k in labelled:
        by_video[row[k]["video"]].append(k)
    keys = cap_per_video(by_video, per_video, seed)
    kept = set(keys)

    def tally(ks: list) -> dict:
        s = Counter(labels[k]["split"] for k in ks)
        return {name: s[name] for name in SPLITS}

    by_city = {}
    for c in held:
        c_all = [k for k in in_city if row[k]["city"] == c]
        c_lab = [k for k in labelled if row[k]["city"] == c]
        c_sel = [k for k in keys if row[k]["city"] == c]
        c_vid = {row[k]["video"] for k in c_lab}
        by_city[c] = {"city_clips_in_eval_subset": len(c_all), "labelled": len(c_lab), "selected": len(c_sel),
                      "videos": len(c_vid),
                      "videos_capped": sum(len(by_video[v]) > per_video for v in c_vid),
                      "split_10k_of_selected": tally(c_sel)}
    by_vid = {v: {"city": row[ks[0]]["city"], "labelled": len(ks), "selected": sum(k in kept for k in ks)}
              for v, ks in sorted(by_video.items())}
    return {
        "clip_keys": keys, "n": len(keys), "seed": seed, "per_video": per_video, "heldout_cities": held,
        "sampling": "city held-out on the 10k set: 10k eval-subset clips of the held-out cities that carry a 10k "
                    "action label, then at most per_video clips per source video (clips.csv base_video_id), "
                    "seeded, the draw of the release's city test set (utils.city_heldout_split.cap_per_video)",
        "sources": {"eval_subset": str(eval_subset), "action_labels": str(action_labels),
                    "city_split": str(city_split), "release_test": str(release_test), "clips_csv": str(clips_csv)},
        "counts": {
            "eval_subset_clips": len(sub), "city_clips_in_eval_subset": len(in_city),
            "unlabelled_dropped": len(in_city) - len(labelled), "labelled": len(labelled),
            "dropped_by_cap": len(labelled) - len(keys), "selected": len(keys), "videos": len(by_video),
            "videos_capped": sum(len(ks) > per_video for ks in by_video.values()),
            "split_10k_of_selected": tally(keys), "by_city": by_city, "by_video": by_vid,
        },
    }


def label_records(keys: list, labels: dict) -> tuple:
    """(records, splits) for utils.action_labels.write_action_labels_json: every kept clip is test (m04e test-all)."""
    missing = [k for k in keys if k not in labels]
    if missing:
        raise RuntimeError(f"{len(missing)} selected clips have no 10k action label, e.g. {missing[:2]}")
    records = [{"clip_key": k, "class": labels[k]["class"], "class_id": labels[k]["class_id"]} for k in keys]
    return records, {k: "test" for k in keys}


def plan_cut(source_local: Path, keys: list) -> dict:
    """{source shard path: [(mp4 member, json member, clip key)]} for the kept clips, in source member order.
    Fails loud on a kept clip that is absent, duplicated, or lacks its mp4."""
    want = set(keys)
    tars = find_video_shards(source_local)
    if not tars:
        raise FileNotFoundError(f"no video shards under {source_local}")
    plan, seen = {}, {}
    for tar_path in tars:
        parts = defaultdict(dict)
        with tarfile.open(tar_path, "r") as src:
            for m in src.getmembers():
                base, _, ext = m.name.rpartition(".")
                parts[base][ext] = m
            for base, p in parts.items():
                if "json" not in p:
                    continue
                key = _get_clip_key(src.extractfile(p["json"]).read())
                if key not in want:
                    continue
                if key in seen:
                    raise RuntimeError(f"clip {key} is in {seen[key]} and {tar_path.name}")
                if "mp4" not in p or p["mp4"].size == 0:
                    raise RuntimeError(f"clip {key} in {tar_path.name} has no mp4 or an empty one")
                seen[key] = tar_path.name
                plan.setdefault(tar_path, []).append((p["mp4"].name, p["json"].name, key))
    absent = sorted(want - set(seen))
    if absent:
        raise RuntimeError(f"{len(absent)} selected clips are not in the shards of {source_local}, e.g. {absent[:3]}")
    return plan


def write_cut(plan: dict, out_shards: Path) -> list:
    """Copy each planned clip's mp4 + json members byte for byte into out_shards/<source shard name>."""
    out_shards.mkdir(parents=True, exist_ok=True)
    written = []
    for tar_path, clips in plan.items():
        tmp = out_shards / f"{tar_path.name}.tmp{os.getpid()}"
        with tarfile.open(tar_path, "r") as src, tarfile.open(tmp, "w") as out:
            for mp4_name, json_name, key in clips:
                side = src.extractfile(json_name).read()
                if _get_clip_key(side) != key:
                    raise RuntimeError(f"{tar_path.name}:{json_name} changed between the plan and the copy")
                for name, data in ((mp4_name, src.extractfile(mp4_name).read()), (json_name, side)):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    out.addfile(info, io.BytesIO(data))
        os.replace(tmp, out_shards / tar_path.name)
        written.append(tar_path.name)
        print(f"  {tar_path.name}: {len(clips)} clips", flush=True)
    return sorted(written)


def _keep_or_stop(path: Path, new: dict, what: str) -> bool:
    """True if path already holds `new` (keep it); stop if it holds something else; False if absent."""
    if not path.exists():
        return False
    if _read(path) == new:
        print(f"  [keep] {path} already holds this {what}")
        return True
    sys.exit(f"FATAL: {path} holds a different {what}; nothing is deleted here, write to a new path")


def cmd_select(a) -> None:
    seed = get_pipeline_config()["data_prep"]["default_seed"]
    out = select(a.eval_subset, a.action_labels, a.city_split, a.release_test, a.clips_csv, a.config, seed)
    c = out["counts"]
    for city, v in c["by_city"].items():
        print(f"  {city:10s} {v['selected']:5d} clips from {v['videos']:3d} videos "
              f"(labelled {v['labelled']}, in 10k {v['city_clips_in_eval_subset']}, capped videos "
              f"{v['videos_capped']}, 10k split {v['split_10k_of_selected']})")
    print(f"  total {c['selected']} clips from {c['videos']} videos; dropped {c['unlabelled_dropped']} unlabelled and "
          f"{c['dropped_by_cap']} over the cap of {out['per_video']} per video (seed {out['seed']})")
    if not _keep_or_stop(a.output, out, "selection"):
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(out, indent=1))
        print(f"wrote {a.output}")


def cmd_labels(a) -> None:
    keys = _read(a.selection)["clip_keys"]
    records, splits = label_records(keys, _read(a.action_labels))
    labels_path = a.out_dir / artifact("action_labels")
    expected = {r["clip_key"]: {"class": r["class"], "class_id": r["class_id"], "split": "test"} for r in records}
    if _keep_or_stop(labels_path, expected, "label set"):
        return
    write_action_labels_json(records, splits, labels_path)
    n_cls = len(_read(a.out_dir / artifact("class_counts")))
    print(f"wrote {labels_path} + {artifact('class_counts')}: {len(records)} test clips, {n_cls} classes")


def cmd_cut(a) -> None:
    keys = sorted(_read(a.selection)["clip_keys"])
    manifest_path = a.output_dir / artifact("manifest")
    out_shards = shards_dir(a.output_dir)
    if manifest_path.exists():
        m = _read(manifest_path)
        if "clip_keys" in m and m["clip_keys"] == keys and all((out_shards / s).is_file() for s in m["shards"]):
            print(f"  [keep] {a.output_dir} already holds these {len(keys)} clips")
            return
        sys.exit(f"FATAL: {a.output_dir} holds a different clip set; nothing is deleted here, use a new --output-dir")
    plan = plan_cut(a.source_local_data, keys)
    stale = sorted(p.name for p in out_shards.glob(artifact("video_shard_glob"))
                   if p.name not in {t.name for t in plan})
    if stale:
        sys.exit(f"FATAL: {out_shards} holds shards this cut does not write ({stale[:3]}); use a new --output-dir")
    shards = write_cut(plan, out_shards)
    manifest = {"shards": shards, "n_clips": len(keys), "subset": str(a.selection), "method": "city_heldout_10k_eval",
                "source_local_data": str(a.source_local_data), "missing": [], "clip_keys": keys}
    tmp = manifest_path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, manifest_path)
    print(f"wrote {len(keys)} clips in {len(shards)} shards to {out_shards} + {manifest_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("select", help="compute the key list once")
    s.add_argument("--eval-subset", type=Path, required=True, help="the 10k manifest (eval_10k.json)")
    s.add_argument("--action-labels", type=Path, required=True, help="the 10k action_labels.json")
    s.add_argument("--city-split", type=Path, required=True, help="city_heldout_split.json")
    s.add_argument("--release-test", type=Path, required=True, help="city_heldout_test.json (gives per_video)")
    s.add_argument("--clips-csv", type=Path, required=True)
    s.add_argument("--config", type=Path, required=True, help="configs/denseworld_release.yaml")
    s.add_argument("--output", type=Path, required=True)
    s.set_defaults(fn=cmd_select)
    lb = sp.add_parser("labels", help="probe root for the selected clips")
    lb.add_argument("--selection", type=Path, required=True)
    lb.add_argument("--action-labels", type=Path, required=True, help="the 10k action_labels.json")
    lb.add_argument("--out-dir", type=Path, required=True)
    lb.set_defaults(fn=cmd_labels)
    c = sp.add_parser("cut", help="local clip dir for the selected clips")
    c.add_argument("--selection", type=Path, required=True)
    c.add_argument("--source-local-data", type=Path, required=True, help="the local 10k dir (data/eval_10k_local)")
    c.add_argument("--output-dir", type=Path, required=True)
    c.set_defaults(fn=cmd_cut)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
