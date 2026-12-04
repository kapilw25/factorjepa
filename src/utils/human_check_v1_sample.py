"""Clip sample of human check v1 (TODOs row H1): 300 rater items stratified by city, capture mode and crowd density,
written in the v0 kit's manifest_private item schema. CPU-only, no video or mask is read.

v0 (src/utils/human_label_kit.py, Sat Nov 28 2026) sampled 100 (clip, pair) items per (pair stratum, crowd density)
cell from the m10 masks and rendered them for the rating page. v1 keeps the item type and the pair strata (candidate,
near_negative, far_negative) with 3x the v0 quotas (configs/denseworld_release.yaml human_check_v1.quota) and draws
the clips HERE, once; the box render then draws the pair inside each clip, renders it and fills the fields that need
the masks (see "pending_on_box" in the output).

Eligible clip: in --pool and in --segments (has m10 masks), tags present, release timestamp basis "cumsum" (a
reliable YouTube offset, the v0 rule), not a v0 clip (and not a v0 source video when exclude_v0_source_videos), at
least min_agents_for_pair detected road users; a candidate slot also needs candidate_field >= 1 (a mined interaction).
Allocation (seed = configs/pipeline.yaml data_prep.default_seed):
  1. One slot per quota unit of each (pair stratum, density) cell, slots in seeded random order.
  2. Each slot takes the city with the fewest items so far among cities that still have an eligible clip for the cell
     from an unused source video (ties by a seeded city order), then that city's capture mode with the fewest items
     (ties by a seeded mode order), then a uniformly drawn clip of that sub-stratum; one item per source video.
  3. Reserves: up to reserves_per_item[stratum] replacement clips per item, in order: the same sub-stratum (pair
     stratum, density, city, mode) from source videos no item uses (one clip per video), then the item's own video,
     then the same pair stratum, density and city in another mode from unused videos. The box uses them in order when
     a clip has no pair of the planned type or is narrower than the render width, skipping a reserve whose video
     already carries a final item (two items may list the same reserve video), and recounts the sub-stratum items
     before it computes the weights.
  4. Ids h<first_item_number>.. in seeded random order, so v1 answers never collide with v0's ids on the rating page.
Design weight: clip_weight = eligible clips / items in the item's sub-stratum; the box multiplies it by the number of
pairs of the planned stratum in the clip to get the v0 field "weight" (human_label_check_yesno.py reads it).
The count bin (road-user count tertile, edges from the density_count result json) is recorded and counted, not used
as a stratum. The steps are module functions (eligible_info, allocate, draw_reserves, design_fields, summarize) so
the top-up of the drawn sample (utils/human_check_v1_topup.py) applies the same rules.

Outputs in --output-dir: sample_v1.json (items + reserves), clips_to_fetch_v1.json ({"clip_keys"}: items and reserves,
for utils/hf_shard_subset.py), strata_counts_v1.csv (per sub-stratum: items, eligible clips), strata_counts_v1.json
(marginal counts).

Pool: the full release (data/full_local), whose m10 masks cover every clip. The eval_10k masks the v0 kit read miss
703 clips, every Chennai drive and drone clip among them, so an eval_10k pool cannot fill those city x mode strata.

USAGE:
    python -u src/utils/human_check_v1_sample.py --pool data/full_local/full_local.json \\
        --segments data/full_local/m10_sam_segment/segments.json --tags data/full_local/tags.json \\
        --clips-csv src/hf_denseworld_115k/clips.csv --release-list overleaf/v6_ICML_2027/release/clip_timestamps.csv \\
        --release-config configs/denseworld_release.yaml \\
        --v0-manifest data/human_label_check/kit/manifest_private.json \\
        --density-count overleaf/v4_AAAI_workshop/common/results/density_count_1B10k_heldout.json \\
        --output-dir data/human_label_check/v1 2>&1 | tee logs/human_check_v1_sample_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.city_heldout_split import load_clips  # noqa: E402
from utils.config import get_pipeline_config  # noqa: E402
from utils.release_timestamps import BASIS_OK  # noqa: E402

INPUT_ARGS = ("pool", "segments", "tags", "clips_csv", "release_list", "v0_manifest", "density_count")


def load_count_bins(density_count: Path, measure: str) -> tuple:
    """(edges, bin names, the measure's json block) of the road-user count bins in a density_count result
    json. Shared with the box render of the drawn sample (utils/human_label_presampled.py), which bins the
    reserve clips the same way."""
    dc = json.loads(Path(density_count).read_text())["measures"][measure]
    edges = np.asarray(dc["edges"], dtype=float)
    bin_names = [b["bin"] for b in dc["bins"]]
    if len(bin_names) != len(edges) + 1:
        raise RuntimeError(f"{density_count}: {len(bin_names)} bins for {len(edges)} edges")
    return edges, bin_names, dc


def count_bin(edges: np.ndarray, bin_names: list, x: float) -> str:
    """Name of the count bin that holds x (left-closed edges, as np.searchsorted side='left')."""
    return bin_names[int(np.searchsorted(edges, x, side="left"))]


def load_offsets(release_list: Path, clip_of: dict) -> dict:
    """clip_key -> (start_sec, basis) from the release list csv, joined on (youtube_id, clip_index)."""
    out = {}
    with open(release_list, newline="") as f:
        for r in csv.DictReader(f):
            key = clip_of.get((r["youtube_id"], int(r["clip_index"])))
            if key is None:
                raise RuntimeError(f"{release_list}: ({r['youtube_id']}, {r['clip_index']}) is not in clips.csv")
            out[key] = (float(r["start_sec"]), r["basis"])
    return out


def eligible_info(a, cfg: dict) -> dict:
    """The seed-free part of the draw: per-clip records of every eligible clip ("info"), the eligible clips per
    (stratum, density, city, mode) sub-stratum ("elig") and per (stratum, density) cell ("cell_elig"), exclusion
    counts. `a` holds the INPUT_ARGS paths."""
    hc, sc = cfg["human_check_v1"], cfg["sections"]
    quota = hc["quota"]
    strata = tuple(quota)                     # pair strata in config order
    levels = set(quota[strata[0]])
    if any(set(quota[s]) != levels for s in strata):
        raise RuntimeError(f"human_check_v1.quota: strata list different density levels: {quota}")
    if hc["candidate_stratum"] not in quota:
        raise RuntimeError(f"human_check_v1.candidate_stratum {hc['candidate_stratum']!r} has no quota")
    rows, group = load_clips(a.clips_csv, sc["site_city"], sc["monument_mode"])
    meta = {r["clip_key"]: r for r in rows}
    clip_of = {}
    with open(a.clips_csv, newline="") as f:
        for r in csv.DictReader(f):
            clip_of[(r["base_video_id"], int(r["clip_index"]))] = r["clip_key"]
    offsets = load_offsets(a.release_list, clip_of)
    pool = json.loads(a.pool.read_text())["clip_keys"]
    seg = json.loads(a.segments.read_text())
    tags = {f"{t['section']}/{t['video_id']}/{t['source_file']}": t for t in json.loads(a.tags.read_text())}
    v0 = json.loads(a.v0_manifest.read_text())["items"]
    v0_clips = {x["clip_key"] for x in v0}
    v0_videos = {x["video_id"] for x in v0}
    v0_strata = {x["stratum"] for x in v0}
    if set(strata) != v0_strata:   # the scorer (human_label_check_yesno.py) reads v0's stratum names
        raise RuntimeError(f"human_check_v1.quota strata {sorted(strata)} != v0 strata {sorted(v0_strata)}")
    edges, bin_names, dc = load_count_bins(a.density_count, hc["count_measure"])

    unknown = [k for k in pool if k not in meta]
    if unknown:
        raise RuntimeError(f"{len(unknown)} pool clips are not in {a.clips_csv}, e.g. {unknown[:2]}")
    reasons = Counter()
    info = {}
    for k in pool:
        m = meta[k]
        if k not in seg:
            reasons["no_m10_masks"] += 1
            continue
        if k not in tags:
            reasons["no_tags"] += 1
            continue
        if offsets[k][1] != BASIS_OK:
            reasons["unverified_source_offset"] += 1
            continue
        if k in v0_clips:
            reasons["v0_clip"] += 1
            continue
        if hc["exclude_v0_source_videos"] and m["video"] in v0_videos:
            reasons["v0_source_video"] += 1
            continue
        s = seg[k]
        if s[hc["count_measure"]] < hc["min_agents_for_pair"]:
            reasons["too_few_road_users"] += 1
            continue
        t = tags[k]
        density = t[hc["density_field"]]
        if density not in levels:
            raise RuntimeError(f"{k}: {hc['density_field']}={density!r} is not a quota level")
        x = float(s[hc["count_measure"]])
        info[k] = {"clip_key": k, "video_id": m["video"], "city_unit": m["city"], "mode": m["mode"],
                   "group": group[m["city"]], "density": density, "scene": t[hc["scene_field"]], "city": t["city"],
                   "tour_type": t["tour_type"], hc["count_measure"]: s[hc["count_measure"]],
                   hc["candidate_field"]: s[hc["candidate_field"]],
                   "count_bin": count_bin(edges, bin_names, x),
                   "clip_offset_in_source_sec": round(offsets[k][0], 2)}

    # eligible clips per (stratum, density) cell and per (stratum, density, city, mode) sub-stratum
    elig = defaultdict(list)
    for k in sorted(info):
        it = info[k]
        for s in strata:
            if s == hc["candidate_stratum"] and it[hc["candidate_field"]] < 1:
                continue
            elig[(s, it["density"], it["city_unit"], it["mode"])].append(k)
    cell_elig = Counter()
    for (s, d, _c, _m), ks in elig.items():
        cell_elig[(s, d)] += len(ks)
    return {"hc": hc, "sc": sc, "quota": quota, "strata": strata, "group": group, "pool": pool, "info": info,
            "reasons": reasons, "elig": elig, "cell_elig": cell_elig, "v0_videos": v0_videos, "dc": dc}


def cities_and_ranks(info: dict, rng: random.Random) -> tuple:
    """(cities, modes, city_rank, mode_rank): the first two draws of the seeded generator order the tie-breaks."""
    cities = sorted({it["city_unit"] for it in info.values()})
    modes = sorted({it["mode"] for it in info.values()})
    city_rank = {c: i for i, c in enumerate(rng.sample(cities, len(cities)))}
    mode_rank = {m: i for i, m in enumerate(rng.sample(modes, len(modes)))}
    return cities, modes, city_rank, mode_rank


def free_clips(elig: dict, info: dict, h: tuple, used_videos: set, picked_keys: set, one_per_video: bool) -> list:
    """Eligible clips of sub-stratum h not yet picked (and, under one item per source video, from unused videos).
    .get: probing a (city, mode) pair the pool lacks must not add an empty sub-stratum."""
    return [k for k in elig.get(h, []) if not (one_per_video and info[k]["video_id"] in used_videos)
            and k not in picked_keys]


def allocate(s: str, d: str, cities: list, modes: list, free, n_city: Counter, n_city_mode: Counter,
             city_rank: dict, mode_rank: dict, rng: random.Random) -> tuple:
    """Allocation step 2 for one (stratum, density) slot -> (clip key, city, mode). free: h -> free clips."""
    opts = {}
    for c in cities:
        ms = [m for m in modes if free((s, d, c, m))]
        if ms:
            opts[c] = ms
    if not opts:
        raise RuntimeError(f"cell ({s}, {d}): no eligible clip from an unused source video is left")
    c = min(opts, key=lambda c: (n_city[c], city_rank[c]))
    m = min(opts[c], key=lambda m: (n_city_mode[(c, m)], mode_rank[m]))
    cand = free((s, d, c, m))
    return cand[rng.randrange(len(cand))], c, m


def design_fields(it: dict, n_sub: Counter, n_cell: Counter, elig: dict, cell_elig: Counter) -> dict:
    """The design-weight fields of one item given the item counts per sub-stratum and per cell."""
    s, d, c, m = it["substratum"].split("|")
    out = {"substratum_items": n_sub[it["substratum"]], "substratum_eligible_clips": len(elig[(s, d, c, m)])}
    out["clip_weight"] = out["substratum_eligible_clips"] / out["substratum_items"]
    out["cell_items"] = n_cell[(s, d)]
    out["cell_eligible_clips"] = cell_elig[(s, d)]
    return out


def reserve_record(k: str, level: str, info: dict, hc: dict) -> dict:
    return {"clip_key": k, "video_id": info[k]["video_id"], "level": level, "mode": info[k]["mode"],
            "clip_offset_in_source_sec": info[k]["clip_offset_in_source_sec"],
            "density": info[k]["density"], "scene": info[k]["scene"],
            hc["count_measure"]: info[k][hc["count_measure"]],
            hc["candidate_field"]: info[k][hc["candidate_field"]]}


def draw_reserves(it: dict, elig: dict, info: dict, modes: list, hc: dict, free, picked_keys: set,
                  rng: random.Random) -> list:
    """Allocation step 3 for one item -> reserve records in order. free: h -> free clips."""
    s, d, c, m = it["substratum"].split("|")
    want = int(hc["reserves_per_item"][s])
    chosen, seen_v = [], set()

    def take(keys, level, one_per_video):
        keys = list(keys)
        rng.shuffle(keys)
        for k in keys:
            if len(chosen) == want:
                return
            if one_per_video and info[k]["video_id"] in seen_v:
                continue
            chosen.append((k, level))
            seen_v.add(info[k]["video_id"])

    take(free((s, d, c, m)), "substratum_new_video", True)
    take([k for k in elig[(s, d, c, m)] if info[k]["video_id"] == it["video_id"] and k not in picked_keys],
         "same_video", False)
    take([k for m2 in modes if m2 != m for k in free((s, d, c, m2))], "city_other_mode_new_video", True)
    return [reserve_record(k, lv, info, hc) for k, lv in chosen]


def summarize(ctx: dict, items: list, reserves: dict, density_count: Path) -> tuple:
    """(population, per-sub-stratum table, marginal counts, clips to fetch) of a drawn sample."""
    hc, quota, strata, elig = ctx["hc"], ctx["quota"], ctx["strata"], ctx["elig"]
    n_sub = Counter(it["substratum"] for it in items)
    n_cell = Counter((it["stratum"], it["density"]) for it in items)
    # v0 layout cells[stratum][density] = {"pairs", "clips"}; pair counts need the masks, so the box adds "pairs"
    population = {"cells": {s: {d: {"clips": ctx["cell_elig"][(s, d)], "items": n_cell[(s, d)]}
                                for d in sorted(quota[s])} for s in strata},
                  "n_clips_scanned": len(ctx["pool"]), "n_clips_eligible": len(ctx["info"]),
                  "excluded": dict(ctx["reasons"])}
    table = []
    for (s, d, c, m), ks in sorted(elig.items()):
        table.append({"stratum": s, "density": d, "city": c, "group": ctx["group"][c], "mode": m,
                      "items": n_sub[f"{s}|{d}|{c}|{m}"], "eligible_clips": len(ks)})

    def marg(key):
        return dict(sorted(Counter(it[key] for it in items).items()))
    counts = {"n_items": len(items), "by_stratum": marg("stratum"), "by_density": marg("density"),
              "by_stratum_density": dict(sorted(Counter(f"{it['stratum']}|{it['density']}" for it in items).items())),
              "by_city": marg("city_unit"), "by_mode": marg("mode"), "by_group": marg("group"),
              "by_city_mode": dict(sorted(Counter(f"{it['city_unit']}|{it['mode']}" for it in items).items())),
              "by_count_bin": marg("count_bin"), "by_scene": marg("scene"),
              "count_bin_edges": {"measure": hc["count_measure"], "edges": ctx["dc"]["edges"],
                                  "source": str(density_count)},
              "source_videos": len({it["video_id"] for it in items}),
              "items_sharing_a_v0_source_video": sum(it["video_id"] in ctx["v0_videos"] for it in items),
              "reserves": dict(Counter(r["level"] for rs in reserves.values() for r in rs)),
              "items_with_fewer_reserves_than_asked": sum(
                  len(reserves[it["id"]]) < int(hc["reserves_per_item"][it["stratum"]]) for it in items),
              "items_without_reserve": sum(not rs for rs in reserves.values())}
    fetch = sorted({it["clip_key"] for it in items} | {r["clip_key"] for rs in reserves.values() for r in rs})
    return population, table, counts, {"clip_keys": fetch, "n": len(fetch)}


def write_outputs(output_dir: Path, sample: dict, fetch: dict, table: list, counts: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sample_v1.json").write_text(json.dumps(sample, indent=1))
    (output_dir / "clips_to_fetch_v1.json").write_text(json.dumps(fetch, indent=1))
    (output_dir / "strata_counts_v1.json").write_text(json.dumps(counts, indent=1))
    with open(output_dir / "strata_counts_v1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


def build(a, cfg: dict, seed: int) -> tuple:
    ctx = eligible_info(a, cfg)
    hc, quota, strata, info, elig = ctx["hc"], ctx["quota"], ctx["strata"], ctx["info"], ctx["elig"]
    rng = random.Random(seed)
    cities, modes, city_rank, mode_rank = cities_and_ranks(info, rng)
    slots = [(s, d) for s in strata for d in sorted(quota[s]) for _ in range(int(quota[s][d]))]
    rng.shuffle(slots)
    used_videos, picked_keys, n_city, n_city_mode, items = set(), set(), Counter(), Counter(), []

    def free(h):
        return free_clips(elig, info, h, used_videos, picked_keys, hc["one_item_per_source_video"])

    for s, d in slots:
        k, c, m = allocate(s, d, cities, modes, free, n_city, n_city_mode, city_rank, mode_rank, rng)
        items.append({**info[k], "stratum": s, "substratum": f"{s}|{d}|{c}|{m}"})
        picked_keys.add(k)
        used_videos.add(info[k]["video_id"])
        n_city[c] += 1
        n_city_mode[(c, m)] += 1

    n_sub = Counter(it["substratum"] for it in items)
    n_cell = Counter((it["stratum"], it["density"]) for it in items)
    for it in items:
        it.update(design_fields(it, n_sub, n_cell, elig, ctx["cell_elig"]))

    order = list(range(len(items)))
    rng.shuffle(order)
    first = int(hc["first_item_number"])
    for rank, i in enumerate(order):
        items[i]["id"] = f"h{first + rank:03d}"
    items.sort(key=lambda x: x["id"])
    for it in items:
        it["youtube_t_sec"] = int(it["clip_offset_in_source_sec"])

    # Reserve videos are not blocked for other items' reserves; the box skips a reserve whose source video already
    # carries a final item (see pending_on_box.reserve_rule), which keeps one item per source video.
    reserves = {it["id"]: draw_reserves(it, elig, info, modes, hc, free, picked_keys, rng) for it in items}

    population, table, counts, fetch = summarize(ctx, items, reserves, a.density_count)
    sample = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "seed": seed,
        "config": {"human_check_v1": hc, "sections": ctx["sc"]},
        "inputs": {k: str(getattr(a, k)) for k in INPUT_ARGS},
        "pending_on_box": {
            "pair": "drawn by the box render from the clip's masks, of the planned stratum",
            "render": "render facts of the rated clip (utils/human_label_kit.render_item)",
            "n_stratum_pairs_in_clip": "pairs of the planned stratum in the clip",
            "weight": "clip_weight x n_stratum_pairs_in_clip (the field human_label_check_yesno.py reads)",
            "youtube_t_sec": "here the clip start; the box adds render.clip_window_sec[0] as v0 did",
            "reserve_rule": "if a clip has no pair of the planned stratum or is narrower than the render width, "
                            "take the item's reserves in order, skipping any whose source video already carries a "
                            "final item; an item with no usable reserve is dropped and the drop is reported"},
        "population": population, "items": items, "reserves": reserves}
    return sample, fetch, table, counts


def add_input_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pool", type=Path, required=True, help="eval-subset json ({'clip_keys'}) to sample from")
    p.add_argument("--segments", type=Path, required=True, help="m10 segments.json of the pool")
    p.add_argument("--tags", type=Path, required=True, help="tags.json")
    p.add_argument("--clips-csv", type=Path, required=True)
    p.add_argument("--release-list", type=Path, required=True, help="utils/release_timestamps.py output csv")
    p.add_argument("--release-config", type=Path, required=True, help="configs/denseworld_release.yaml")
    p.add_argument("--v0-manifest", type=Path, required=True, help="v0 kit manifest_private.json")
    p.add_argument("--density-count", type=Path, required=True, help="density_count result json (count-bin edges)")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_input_args(p)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.release_config.read_text())
    seed = get_pipeline_config()["data_prep"]["default_seed"]
    sample, fetch, table, counts = build(a, cfg, seed)
    write_outputs(a.output_dir, sample, fetch, table, counts)
    print(json.dumps(sample["population"], indent=1))
    print(json.dumps(counts, indent=1))
    print(f"wrote {a.output_dir}: {len(sample['items'])} items, {fetch['n']} clips to fetch")


if __name__ == "__main__":
    main()
