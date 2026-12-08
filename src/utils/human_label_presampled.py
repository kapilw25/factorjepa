"""A pre-drawn human-check sample -> the rater kit items (human check v1, TODOs rows N20/H1). CPU only, no video decode.

utils/human_label_kit.py build-from-sample scans the masks of every sampled and reserve clip (scan_clip, the v0
scan), calls this module to choose the rated clip of each item, draw its pair and fill the v0 fields, then renders
the chosen clips with the v0 renderer and writes the v0 files (clips/, sheets/, items_public.json,
manifest_private.json).

Inputs: the sample of utils/human_check_v1_sample.py (items h101.., per-item reserves in order, its pending_on_box
contract), the v0 scan of each clip (co-visible detected pairs with their stratum candidate / near_negative /
far_negative, the m10 frame width), the m00d shard sidecars of the chosen clips (city, tour_type: the fields the
sampler read from tags.json, which copies them from the same sidecars), clips.csv through
utils.city_heldout_split.load_clips (city unit, capture mode, section group, as the sampler derived them), the
sampler's strata_counts csv (eligible clips per sub-stratum) and the density_count result json (count bins, through
the sampler's own load_count_bins / count_bin).

Rules (sample pending_on_box):
  select  A clip can serve an item when its m10 frame is at least the render width wide and it holds a co-visible
          pair of the item's planned stratum. Pass 1 keeps every planned clip that can. Pass 2 walks the items whose
          planned clip cannot, in id order, and takes the first reserve (in the sample's order) that can, skipping a
          reserve whose source video already carries a final item when one_item_per_source_video is set. An item
          with no usable reserve is dropped and reported. Two planned clips from one source video fail loud.
  pair    One pair drawn uniformly among the clip's pairs of the planned stratum (the v0 draw), by
          numpy default_rng([sample seed, item number, slot]) with slot 0 = planned clip and slot r = r-th reserve,
          so an item's draw never depends on which other items fell back.
  fields  As v0: pair (the scan record), n_stratum_pairs_in_clip (pairs of the planned stratum in the clip) and
          weight = clip_weight x n_stratum_pairs_in_clip, the field utils/human_label_check_yesno.py reads. The v1
          clip_weight = eligible clips / FINAL items of the item's sub-stratum (stratum, density, city, mode),
          recounted after replacements and drops (cell_items likewise). A reserve brings its own clip fields and
          sub-stratum (a reserve in another capture mode moves the item to that mode's sub-stratum). Every planned
          item's recorded city, mode, group, video, sidecar city and tour type, count bin and eligible counts are
          re-derived from the inputs and must match, so a wrong clips.csv, strata csv or count-bin json fails loud.
"""
import copy
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from utils.human_check_v1_sample import count_bin

PLANNED = "planned"
NARROW = "narrower_than_render_width"
NO_PAIR = "no_pair_of_planned_stratum"
NO_VIDEO = "no_mp4_or_json_in_corpus_shards"   # G7, Dec 7 2026: 3 sample clips have masks but no video on HF
VIDEO_TAKEN = "source_video_carries_a_final_item"


def item_number(item_id: str) -> int:
    """h101 -> 101 (the rating page id)."""
    if not (item_id[:1] == "h" and item_id[1:].isdigit()):
        raise RuntimeError(f"item id {item_id!r} is not h<number>")
    return int(item_id[1:])


def candidate_keys(sample: dict) -> list:
    """Every clip the box may render: planned clips and all reserves."""
    keys = {it["clip_key"] for it in sample["items"]}
    keys |= {r["clip_key"] for rs in sample["reserves"].values() for r in rs}
    return sorted(keys)


def clip_problem(scan: dict, stratum: str, min_width: int):
    """Why a clip cannot serve an item of `stratum`, or None when it can."""
    if scan["no_video"]:
        return NO_VIDEO
    if scan["width"] < min_width:
        return NARROW
    if not any(p["stratum"] == stratum for p in scan["pairs"]):
        return NO_PAIR
    return None


def select_final(items: list, reserves: dict, scans: dict, min_width: int, one_per_video: bool) -> tuple:
    """Apply the reserve rule. Returns (choice {id: {slot, level, clip_key, video_id, reserve}},
    rejected {id: [{slot, clip_key, reason}]}, dropped [ids])."""
    order = sorted(items, key=lambda it: item_number(it["id"]))
    choice, rejected, final_videos = {}, {it["id"]: [] for it in order}, set()
    for it in order:                                         # pass 1: planned clips
        why = clip_problem(scans[it["clip_key"]], it["stratum"], min_width)
        if why is not None:
            rejected[it["id"]].append({"slot": 0, "clip_key": it["clip_key"], "reason": why})
            continue
        if one_per_video and it["video_id"] in final_videos:
            raise RuntimeError(f"{it['id']}: planned clip shares source video {it['video_id']} with another item")
        choice[it["id"]] = {"slot": 0, "level": PLANNED, "clip_key": it["clip_key"], "video_id": it["video_id"],
                            "reserve": None}
        final_videos.add(it["video_id"])
    dropped = []
    for it in order:                                         # pass 2: reserves, id order
        if it["id"] in choice:
            continue
        for slot, r in enumerate(reserves[it["id"]], start=1):
            why = (VIDEO_TAKEN if one_per_video and r["video_id"] in final_videos
                   else clip_problem(scans[r["clip_key"]], it["stratum"], min_width))
            if why is None:
                choice[it["id"]] = {"slot": slot, "level": r["level"], "clip_key": r["clip_key"],
                                    "video_id": r["video_id"], "reserve": r}
                final_videos.add(r["video_id"])
                break
            rejected[it["id"]].append({"slot": slot, "clip_key": r["clip_key"], "reason": why})
        else:
            dropped.append(it["id"])
    return choice, rejected, dropped


def draw_pair(scan: dict, stratum: str, seed: int, number: int, slot: int) -> tuple:
    """(pair, n_stratum_pairs_in_clip): one pair of `stratum` drawn uniformly, seeded per (item, slot)."""
    cand = [p for p in scan["pairs"] if p["stratum"] == stratum]
    if not cand:
        raise RuntimeError(f"draw_pair: no {stratum} pair (the reserve rule should have skipped this clip)")
    rng = np.random.default_rng([seed, number, slot])
    return cand[int(rng.integers(len(cand)))], len(cand)


def load_substratum_eligible(strata_csv: Path) -> dict:
    """(stratum, density, city, mode) -> eligible clips, from the sampler's strata_counts csv."""
    out = {}
    with open(strata_csv, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["stratum"], r["density"], r["city"], r["mode"])
            if key in out:
                raise RuntimeError(f"{strata_csv}: sub-stratum {key} listed twice")
            out[key] = int(r["eligible_clips"])
    return out


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def final_items(sample: dict, choice: dict, rejected: dict, scans: dict, sidecars: dict, clip_rows: dict,
                group: dict, bins: tuple, eligible: dict) -> list:
    """Records of the final items, sorted by id, with every v0 field except the render facts.
    sidecars: clip_key -> m00d sidecar json; clip_rows: clip_key -> load_clips row; group: city -> section group;
    bins: (edges, bin names) of the count measure; eligible: load_substratum_eligible output."""
    hc = sample["config"]["human_check_v1"]
    measure, cand_field = hc["count_measure"], hc["candidate_field"]
    cells = sample["population"]["cells"]
    edges, names = bins
    recs = []
    for it in sorted(sample["items"], key=lambda x: item_number(x["id"])):
        ch = choice.get(it["id"])
        if ch is None:
            continue
        k = ch["clip_key"]
        row, side = clip_rows[k], sidecars[k]
        tag = f"{it['id']} ({k})"
        rec = {f: v for f, v in it.items() if f != "youtube_t_sec"}   # the box sets youtube_t_sec after render
        if ch["slot"] == 0:
            s, d, c, m = it["substratum"].split("|")
            for got, want, what in (
                    ((row["city"], row["mode"], row["video"]), (it["city_unit"], it["mode"], it["video_id"]),
                     "clips.csv city / mode / video"),
                    (group[row["city"]], it["group"], "section group"),
                    ((side["city"], side["tour_type"]), (it["city"], it["tour_type"]), "sidecar city / tour type"),
                    (count_bin(edges, names, float(it[measure])), it["count_bin"], "count bin"),
                    (eligible[(s, d, c, m)], it["substratum_eligible_clips"], "sub-stratum eligible clips"),
                    (cells[s][d]["clips"], it["cell_eligible_clips"], "cell eligible clips"),
                    ((s, d, c, m), (it["stratum"], it["density"], it["city_unit"], it["mode"]), "sub-stratum")):
                _check(got == want, f"{tag}: {what} re-derived as {got!r}, the sample has {want!r}")
        else:
            r = ch["reserve"]
            _check(row["city"] == it["city_unit"], f"{tag}: reserve city {row['city']!r} != item {it['city_unit']!r}")
            _check((row["mode"], row["video"]) == (r["mode"], r["video_id"]),
                   f"{tag}: clips.csv mode / video {(row['mode'], row['video'])} != reserve {(r['mode'], r['video_id'])}")
            _check(r["density"] == it["density"], f"{tag}: reserve density {r['density']!r} != {it['density']!r}")
            rec.update({
                "clip_key": k, "video_id": r["video_id"], "city_unit": row["city"], "mode": r["mode"],
                "group": group[row["city"]], "density": r["density"], "scene": r["scene"], "city": side["city"],
                "tour_type": side["tour_type"], measure: r[measure], cand_field: r[cand_field],
                "count_bin": count_bin(edges, names, float(r[measure])),
                "clip_offset_in_source_sec": r["clip_offset_in_source_sec"],
                "substratum": f"{it['stratum']}|{it['density']}|{row['city']}|{r['mode']}"})
        pair, n = draw_pair(scans[k], it["stratum"], sample["seed"], item_number(it["id"]), ch["slot"])
        rec["n_stratum_pairs_in_clip"] = n
        rec["pair"] = pair
        rec["selection"] = {"slot": ch["slot"], "level": ch["level"], "planned_clip_key": it["clip_key"],
                            "rejected": rejected[it["id"]]}
        recs.append(rec)
    n_sub = Counter(r["substratum"] for r in recs)
    n_cell = Counter((r["stratum"], r["density"]) for r in recs)
    for r in recs:
        key = tuple(r["substratum"].split("|"))
        if key not in eligible:
            raise RuntimeError(f"{r['id']}: sub-stratum {key} is not in the strata counts csv")
        r["substratum_items"] = n_sub[r["substratum"]]
        r["substratum_eligible_clips"] = eligible[key]
        r["clip_weight"] = r["substratum_eligible_clips"] / r["substratum_items"]
        r["cell_items"] = n_cell[(r["stratum"], r["density"])]
        r["weight"] = r["clip_weight"] * r["n_stratum_pairs_in_clip"]
    return recs


def population_after(sample: dict, recs: list, dropped: list) -> dict:
    """The sample's population block with final item counts per (stratum, density) cell and the cell's pair
    total estimated from the design weights (sum of weight; the v0 field "pairs" was an exact count over all
    masks, which the box does not scan)."""
    pop = copy.deepcopy(sample["population"])
    for s, by_d in pop["cells"].items():
        for d, cell in by_d.items():
            sel = [r for r in recs if r["stratum"] == s and r["density"] == d]
            cell["items_planned"] = cell["items"]
            cell["items"] = len(sel)
            cell["pairs_estimate_from_weights"] = float(sum(r["weight"] for r in sel))
    pop["items_dropped"] = list(dropped)
    return pop


def dry_run_report(sample: dict, scans: dict, choice: dict, rejected: dict, dropped: list, min_width: int) -> dict:
    """The reserve rule on real masks without sidecars or render: what the box would keep, and the per-clip pair
    facts (frame width, co-visible pairs per stratum) the top-up threshold is derived from."""
    by_id = {it["id"]: it for it in sample["items"]}
    strata = list(sample["config"]["human_check_v1"]["quota"])
    planned = Counter(f"{it['stratum']}|{it['density']}" for it in sample["items"])
    final = Counter(f"{by_id[i]['stratum']}|{by_id[i]['density']}" for i in choice)
    return {
        "sample_created": sample["created"], "min_width": min_width,
        "summary": {"items_planned": len(sample["items"]), "items_final": len(choice), "items_dropped": list(dropped),
                    "final_by_level": dict(sorted(Counter(c["level"] for c in choice.values()).items())),
                    "rejected_clips_by_reason": dict(sorted(Counter(x["reason"] for xs in rejected.values()
                                                                    for x in xs).items())),
                    "cells_short": {cell: {"planned": n, "final": final[cell]}
                                    for cell, n in sorted(planned.items()) if final[cell] != n}},
        "choice": {i: {"slot": c["slot"], "level": c["level"], "clip_key": c["clip_key"]}
                   for i, c in sorted(choice.items())},
        "rejected": {i: xs for i, xs in sorted(rejected.items()) if xs},
        "clips": {k: {"width": sc["width"], "n_mined_pairs": sc["n_mined_pairs"],
                      "n_pairs": {s: sum(p["stratum"] == s for p in sc["pairs"]) for s in strata}}
                  for k, sc in sorted(scans.items())}}


def selection_summary(sample: dict, recs: list, rejected: dict, dropped: list) -> dict:
    return {"items_planned": len(sample["items"]), "items_final": len(recs), "items_dropped": list(dropped),
            "final_by_level": dict(sorted(Counter(r["selection"]["level"] for r in recs).items())),
            "rejected_clips_by_reason": dict(sorted(Counter(x["reason"] for xs in rejected.values()
                                                            for x in xs).items()))}
