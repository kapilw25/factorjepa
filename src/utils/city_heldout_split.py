"""City-disjoint split of DENSEWORLD-115k for the city held-out retrain (TODOs row G4). CPU-only.

Unit = city. Every clip of a held-out city (its monument site included, configs/denseworld_release.yaml
sections.site_city) is test and every other clip is train, so no city and no source video is on both sides. The
held-out cities are drawn ONCE here; trainers and evaluators consume the output files (CLAUDE.md shared-derivation
rule) and never re-derive a city set.

Rule (fixed before any model is trained or evaluated on it):
  1. Enumerate every proper, non-empty set of cities (2^n - 2 sets).
  2. Keep the sets whose test share of clips is within --tolerance of --target-frac and whose train side still holds
     every capture mode.
  3. Among them keep the sets whose test side holds the most capture modes (every mode where possible), then, among
     those, the sets whose test side holds a city of the most groups in city_split.cover_groups (tier 1 and tier 2).
  4. Draw one of those uniformly with the seed configs/pipeline.yaml data_prep.default_seed.

Outputs in --output-dir:
  city_heldout_split.json   held-out and train cities; "clip_keys" = every held-out-city clip (pass it as --test-split
                            to utils/clip_splits.py, so a training pool drawn from any universe drops every
                            held-out-city clip); counts per side; the rule; the number of qualifying sets; where the
                            existing 1B 10k training pool (eval-subset minus labelled val and test) sits.
  city_heldout_test.json    evaluation test set ({"clip_keys"}, the eval-subset schema m04e reads): at most --per-video
                            clips per held-out source video, seeded, the same cap rule as utils/video_heldout_split.py.
  city_heldout_counts.csv   clips, source videos and hours per city and capture mode, with the side.

USAGE:
    python -u src/utils/city_heldout_split.py --clips-csv src/hf_denseworld_115k/clips.csv \\
        --config configs/denseworld_release.yaml --target-frac 0.15 --tolerance 0.01 --per-video 15 \\
        --eval-subset data/eval_10k_local/eval_10k.json \\
        --action-labels outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action/action_labels.json \\
        --output-dir data/city_heldout 2>&1 | tee logs/city_heldout_split_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import get_pipeline_config  # noqa: E402


def section_city_mode(section: str, site_city: dict, monument_mode: str) -> tuple:
    """(city, capture mode, group) of a clips.csv section; group is the first path part (tier1, tier2, goa, ...).

    Three parts = <group>/<city>/<mode>; two parts = <site> under a monument group when the second part is a listed
    monument site, else <city>/<mode>. Fails loud on any other layout."""
    p = section.split("/")
    if len(p) == 3:
        return p[1], p[2], p[0]
    if len(p) == 2 and p[1] in site_city:
        return site_city[p[1]], monument_mode, None   # group comes from the city's other sections
    if len(p) == 2:
        return p[0], p[1], p[0]
    raise RuntimeError(f"section {section!r}: unknown layout (expected <group>/<city>/<mode>, <city>/<mode> or "
                       f"<monument group>/<site>)")


def load_clips(clips_csv: Path, site_city: dict, monument_mode: str) -> tuple:
    """Rows of clips.csv with city and mode, plus {city: group}. Fails loud if a source video spans two cities or a
    monument city has no other section to take its group from."""
    rows, group, video_city = [], {}, {}
    with open(clips_csv, newline="") as f:
        for r in csv.DictReader(f):
            city, mode, g = section_city_mode(r["section"], site_city, monument_mode)
            if g is not None:
                if group.setdefault(city, g) != g:
                    raise RuntimeError(f"city {city!r} appears under two groups: {group[city]!r} and {g!r}")
            vid = r["base_video_id"]
            if video_city.setdefault(vid, city) != city:
                raise RuntimeError(f"source video {vid} spans cities {video_city[vid]!r} and {city!r}")
            rows.append({"clip_key": r["clip_key"], "video": vid, "city": city, "mode": mode,
                         "dur": float(r["duration_sec"])})
    missing = sorted({r["city"] for r in rows} - set(group))
    if missing:
        raise RuntimeError(f"cities with only monument clips have no group: {missing}")
    keys = [r["clip_key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"{clips_csv}: duplicate clip keys")
    return rows, group


def side_counts(rows: list) -> dict:
    by_mode_clips, by_mode_videos = defaultdict(int), defaultdict(set)
    for r in rows:
        by_mode_clips[r["mode"]] += 1
        by_mode_videos[r["mode"]].add(r["video"])
    return {"clips": len(rows), "videos": len({r["video"] for r in rows}),
            "hours": round(sum(r["dur"] for r in rows) / 3600, 1), "cities": len({r["city"] for r in rows}),
            "modes": {m: {"clips": by_mode_clips[m], "videos": len(by_mode_videos[m])} for m in sorted(by_mode_clips)}}


def _popcount(x: np.ndarray, n_bits: int) -> np.ndarray:
    out = np.zeros(len(x), dtype=np.int64)
    for b in range(n_bits):
        out += (x >> b) & 1
    return out


def qualifying_sets(n_clips: np.ndarray, mode_bits: np.ndarray, n_modes: int, group_bits: np.ndarray, n_groups: int,
                    target: float, tol: float) -> tuple:
    """Bitmask ids (bit i = city i held out) of every city set passing steps 2-3 of the rule, then the step counts.

    Step 3 is lexicographic: most capture modes on the held-out side first, then most cover groups."""
    n = len(n_clips)
    all_modes = (1 << n_modes) - 1
    ids = np.arange(1, (1 << n) - 1, dtype=np.int64)
    share = np.zeros(len(ids))
    test_modes = np.zeros(len(ids), dtype=np.int64)
    train_modes = np.zeros(len(ids), dtype=np.int64)
    test_groups = np.zeros(len(ids), dtype=np.int64)
    for c in range(n):
        inside = ((ids >> c) & 1).astype(bool)
        share += np.where(inside, n_clips[c], 0)
        test_modes |= np.where(inside, mode_bits[c], 0)
        train_modes |= np.where(inside, 0, mode_bits[c])
        test_groups |= np.where(inside, group_bits[c], 0)
    share /= n_clips.sum()
    ok = (np.abs(share - target) <= tol) & (train_modes == all_modes)
    if not ok.any():
        raise RuntimeError(f"no city set has a test share within {tol} of {target} with every mode left in train")
    mode_cover = _popcount(test_modes, n_modes)
    best_modes = int(mode_cover[ok].max())
    ok_modes = ok & (mode_cover == best_modes)
    group_cover = _popcount(test_groups, n_groups)
    best_groups = int(group_cover[ok_modes].max())
    keep = ok_modes & (group_cover == best_groups)
    steps = {"sets_within_tolerance": int(ok.sum()), "test_modes_covered": best_modes,
             "sets_with_most_modes": int(ok_modes.sum()), "cover_groups_covered": best_groups,
             "sets_drawn_from": int(keep.sum())}
    return ids[keep], steps


def cap_per_video(by_video: dict, per_video: int, seed: int) -> list:
    """At most per_video clips of each source video ({video: [clip_key]}), a seeded draw: one random.Random(seed)
    walks the videos in sorted order and samples from each video's sorted keys. The city test set of the release
    (city_heldout_test.json) and the 10k city test set (utils/city_heldout_10k_eval.py) both draw with this."""
    if per_video < 1:
        raise ValueError(f"per_video must be >= 1, got {per_video}")
    rng = random.Random(seed)
    keys = []
    for vid in sorted(by_video):
        ks = sorted(by_video[vid])
        keys += sorted(rng.sample(ks, min(per_video, len(ks))))
    return keys


def build(clips_csv: Path, cfg: dict, target: float, tol: float, per_video: int, seed: int, eval_subset: Path,
          action_labels: Path) -> tuple:
    sc = cfg["sections"]
    rows, group = load_clips(clips_csv, sc["site_city"], sc["monument_mode"])
    cities = sorted({r["city"] for r in rows})
    modes = sorted({r["mode"] for r in rows})
    per_city = defaultdict(int)
    for r in rows:
        per_city[r["city"]] += 1
    n_clips = np.array([per_city[c] for c in cities], dtype=np.float64)
    mode_bits = np.zeros(len(cities), dtype=np.int64)
    for r in rows:
        mode_bits[cities.index(r["city"])] |= 1 << modes.index(r["mode"])
    cover_groups = cfg["city_split"]["cover_groups"]
    unknown_groups = sorted(set(cover_groups) - set(group.values()))
    if unknown_groups:
        raise RuntimeError(f"city_split.cover_groups {unknown_groups} name no section group in {clips_csv}")
    group_bits = np.array([1 << cover_groups.index(group[c]) if group[c] in cover_groups else 0 for c in cities],
                          dtype=np.int64)
    sets, steps = qualifying_sets(n_clips, mode_bits, len(modes), group_bits, len(cover_groups), target, tol)
    rng = random.Random(seed)
    pick = int(sets[rng.randrange(len(sets))])
    held = [c for i, c in enumerate(cities) if (pick >> i) & 1]
    train = [c for c in cities if c not in held]
    test_rows = [r for r in rows if r["city"] in held]
    train_rows = [r for r in rows if r["city"] not in held]
    if {r["video"] for r in test_rows} & {r["video"] for r in train_rows}:
        raise RuntimeError("a source video is on both sides")

    by_video = defaultdict(list)
    for r in test_rows:
        by_video[r["video"]].append(r["clip_key"])
    eval_keys = cap_per_video(by_video, per_video, seed)

    # Where the existing 1B 10k models' training pool sits (pool = eval-subset - labelled val - labelled test,
    # the utils/clip_splits.py rule): any pool clip in a held-out city means those models saw the city.
    city_of = {r["clip_key"]: r["city"] for r in rows}
    sub = json.loads(eval_subset.read_text())["clip_keys"]
    labels = json.loads(action_labels.read_text())
    val = {k for k, v in labels.items() if v["split"] == "val"}
    lab_test = {k for k, v in labels.items() if v["split"] == "test"}
    unknown = [k for k in list(sub) + list(labels) if k not in city_of]
    if unknown:
        raise RuntimeError(f"{len(unknown)} eval-subset or label keys are not in {clips_csv}, e.g. {unknown[:2]}")
    pool = [k for k in sub if k not in val and k not in lab_test]
    pool_by_city = defaultdict(int)
    for k in pool:
        pool_by_city[city_of[k]] += 1
    in_held = sum(pool_by_city[c] for c in held)

    held_keys = sorted(r["clip_key"] for r in test_rows)
    split = {
        "clip_keys": held_keys, "n": len(held_keys), "heldout_cities": held, "train_cities": train,
        "seed": seed, "target_frac": target, "tolerance": tol,
        "rule": "uniform draw, with the seed, among all proper city sets whose held-out clip share is within the "
                "tolerance of the target and whose train side keeps every capture mode, keeping first the sets "
                "whose held-out side holds the most capture modes, then the most cover groups; a monument site "
                "goes with the city it stands in",
        "selection": {"cities": len(cities), "modes": modes, "cover_groups": cover_groups, **steps,
                      "test_share": round(len(test_rows) / len(rows), 4)},
        "groups": {c: group[c] for c in cities},
        "counts": {"test": side_counts(test_rows), "train": side_counts(train_rows),
                   "test_eval_subset": {"clips": len(eval_keys), "videos": len(by_video), "per_video": per_video}},
        "training_pool_1B10k": {
            "eval_subset": str(eval_subset), "action_labels": str(action_labels), "pool_clips": len(pool),
            "val_clips": len(val), "test_clips": len(lab_test),
            "cities": dict(sorted(pool_by_city.items(), key=lambda kv: -kv[1])),
            "pool_clips_in_heldout_cities": in_held,
            "val_clips_in_heldout_cities": sum(city_of[k] in held for k in val),
            "test_clips_in_heldout_cities": sum(city_of[k] in held for k in lab_test),
            "retrain_needed": in_held > 0},
    }
    test_eval = {"clip_keys": eval_keys, "n": len(eval_keys), "seed": seed, "per_video": per_video,
                 "heldout_cities": held,
                 "sampling": "city-disjoint: at most per_video clips from each source video of the held-out cities"}
    cells = defaultdict(list)
    for r in rows:
        cells[(r["city"], r["mode"])].append(r)
    table = [{"side": "test" if c in held else "train", "group": group[c], "city": c, "mode": m,
              "clips": len(rr), "videos": len({r["video"] for r in rr}),
              "hours": round(sum(r["dur"] for r in rr) / 3600, 2)}
             for (c, m), rr in sorted(cells.items())]
    return split, test_eval, table


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clips-csv", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True, help="configs/denseworld_release.yaml")
    p.add_argument("--target-frac", type=float, required=True, help="target share of clips in held-out cities")
    p.add_argument("--tolerance", type=float, required=True, help="allowed |share - target|")
    p.add_argument("--per-video", type=int, required=True, help="clip cap per held-out source video (eval test set)")
    p.add_argument("--eval-subset", type=Path, required=True, help="eval-subset the 1B 10k models trained from")
    p.add_argument("--action-labels", type=Path, required=True, help="its action_labels.json (val/test split)")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if not 0.0 < a.target_frac < 1.0 or a.tolerance <= 0.0:
        raise SystemExit(f"FATAL: --target-frac must be in (0, 1) and --tolerance > 0; got {a.target_frac}, "
                         f"{a.tolerance}")
    cfg = yaml.safe_load(a.config.read_text())
    seed = get_pipeline_config()["data_prep"]["default_seed"]
    split, test_eval, table = build(a.clips_csv, cfg, a.target_frac, a.tolerance, a.per_video, seed, a.eval_subset,
                                    a.action_labels)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "city_heldout_split.json").write_text(json.dumps(split, indent=1))
    (a.output_dir / "city_heldout_test.json").write_text(json.dumps(test_eval, indent=1))
    with open(a.output_dir / "city_heldout_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(json.dumps({k: v for k, v in split.items() if k != "clip_keys"}, indent=1))
    print(f"wrote {a.output_dir}: {split['n']} held-out-city clips, {test_eval['n']} eval test clips, "
          f"{len(table)} city x mode rows")


if __name__ == "__main__":
    main()
