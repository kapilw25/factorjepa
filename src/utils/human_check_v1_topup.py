"""Top-up of the drawn human check v1 sample to 300 usable items (TODOs rows N20/H1; owner decision Thu Dec 3 2026
~8:30 PM PST: "Top up to 300 now"). CPU only, no video or mask is read.

The real-mask dry run of the drawn sample (utils/human_label_kit.py dry-run-sample) kept 294 of 300 items: 6 items had
no clip, planned or reserve, with a co-visible pair of the planned stratum (5 far pairs, 1 near-miss pair). Clips with
few detected road users rarely hold one. This module keeps every other item exactly as drawn and redraws only the items
the dry run drops, in their own (stratum, density) cell, under a tighter count rule:

  derive  From the dry run's per-clip pair facts (frame width, co-visible pairs per stratum, all planned and reserve
          clips) and the clips' road-user counts (the sample's count_measure), the share of clips at or above a
          count threshold t that hold a usable pair of each stratum (frame >= render width and >= 1 pair of the
          stratum; candidate clips also need a mined interaction, as the sampler requires). Per stratum the threshold
          is the smallest t whose share reaches human_check_v1.top_up.target_pair_rate with at least
          top_up.min_support_clips clips at or above t. Writes the table; the chosen thresholds go into
          configs/denseworld_release.yaml human_check_v1.top_up.min_agents_for_pair (top-up fails loud if they differ).
  top-up  Rebuilds the sampler's eligibility (utils/human_check_v1_sample.eligible_info, same inputs), keeps only
          clips at or above the stratum's threshold, removes every clip and (under one_item_per_source_video) every
          source video already in the drawn sample (items and reserves, so the box choice of the kept items cannot
          change), and redraws each dropped item in id order with the sampler's own allocation (fewest-items city,
          then mode, counted over the kept items; tie ranks from the config seed) and reserves (same levels, same
          tighter pool). New items keep their ids; their design fields use the original-rule eligible counts (the
          population the sub-stratum stands for). Writes sample_v1.json with a top_up block (date, owner decision,
          old and new rule, derivation, items redrawn), clips_to_fetch_v1.json and strata_counts_v1.{csv,json}
          (utils/human_check_v1_sample.summarize). Refuses a sample that was already topped up.

USAGE (devbox CPU, repo root; masks of the sample clips from utils/hf_mask_subset.py):
    python -u src/utils/human_label_kit.py dry-run-sample --sample data/human_label_check/v1/sample_v1_pre_top_up.json \\
        --config configs/human_label_check.yaml --mining-config configs/train/surgery_base.yaml \\
        --masks-dir data/human_check_v1_local/masks --out data/human_label_check/v1/dry_run_v1_pre_top_up.json \\
        --workers 8 2>&1 | tee logs/human_check_v1_dry_run_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/human_check_v1_topup.py derive --sample data/human_label_check/v1/sample_v1_pre_top_up.json \\
        --dry-run data/human_label_check/v1/dry_run_v1_pre_top_up.json --release-config configs/denseworld_release.yaml \\
        --out data/human_label_check/v1/pair_rate_by_count_v1.json \\
        2>&1 | tee logs/human_check_v1_derive_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/human_check_v1_topup.py top-up --pool data/full_local/full_local.json \\
        --segments data/full_local/m10_sam_segment/segments.json --tags data/full_local/tags.json \\
        --clips-csv src/hf_denseworld_115k/clips.csv --release-list overleaf/v6_ICML_2027/release/clip_timestamps.csv \\
        --release-config configs/denseworld_release.yaml \\
        --v0-manifest data/human_label_check/kit/manifest_private.json \\
        --density-count overleaf/v4_AAAI_workshop/common/results/density_count_1B10k_heldout.json \\
        --sample data/human_label_check/v1/sample_v1_pre_top_up.json \\
        --dry-run data/human_label_check/v1/dry_run_v1_pre_top_up.json \\
        --pair-rates data/human_label_check/v1/pair_rate_by_count_v1.json \\
        --decision "Top up to 300 now (owner, Thu Dec 3 2026 ~8:30 PM PST)" --output-dir data/human_label_check/v1 \\
        2>&1 | tee logs/human_check_v1_topup_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import get_pipeline_config  # noqa: E402
from utils.human_check_v1_sample import (  # noqa: E402
    INPUT_ARGS, add_input_args, allocate, cities_and_ranks, design_fields, draw_reserves, eligible_info, free_clips,
    summarize, write_outputs,
)
from utils.human_label_presampled import item_number  # noqa: E402


def clip_counts(sample: dict, hc: dict) -> dict:
    """clip_key -> (count measure, candidate field) for every planned and reserve clip of the sample."""
    out = {}
    for it in sample["items"]:
        out[it["clip_key"]] = (it[hc["count_measure"]], it[hc["candidate_field"]])
    for rs in sample["reserves"].values():
        for r in rs:
            out[r["clip_key"]] = (r[hc["count_measure"]], r[hc["candidate_field"]])
    return out


def pair_rate_table(sample: dict, dry_run: dict, hc: dict) -> dict:
    """Per stratum: [{t, n_clips, n_usable, rate}] over count thresholds t (each distinct count of the scanned
    clips), rate = share of scanned clips with count >= t that hold a usable pair of the stratum."""
    counts = clip_counts(sample, hc)
    clips = dry_run["clips"]
    if set(clips) != set(counts):
        raise RuntimeError(f"dry run clips != sample clips ({len(set(clips) ^ set(counts))} differ): wrong dry run")
    out = {}
    for s in hc["quota"]:
        rows = []
        for k, f in clips.items():
            n, n_int = counts[k]
            if s == hc["candidate_stratum"] and n_int < 1:
                continue
            rows.append((n, f["width"] >= dry_run["min_width"] and f["n_pairs"][s] >= 1))
        table = []
        for t in sorted({n for n, _ in rows}):
            sel = [ok for n, ok in rows if n >= t]
            table.append({"t": t, "n_clips": len(sel), "n_usable": int(sum(sel)), "rate": sum(sel) / len(sel)})
        out[s] = table
    return out


def pick_threshold(table: list, target: float, min_support: int) -> dict:
    for row in table:
        if row["rate"] >= target and row["n_clips"] >= min_support:
            return row
    raise RuntimeError(f"no count threshold reaches pair rate {target} with >= {min_support} clips")


def top_up(sample: dict, ctx: dict, redraw_ids: list, min_agents: dict, seed: int) -> tuple:
    """Redraw `redraw_ids` (see module doc). Returns (items, reserves, redrawn records, tight pool sizes)."""
    hc, info, elig = ctx["hc"], ctx["info"], ctx["elig"]
    one = hc["one_item_per_source_video"]
    measure = hc["count_measure"]
    by_id = {it["id"]: it for it in sample["items"]}
    unknown = [i for i in redraw_ids if i not in by_id]
    if unknown:
        raise RuntimeError(f"redraw ids not in the sample: {unknown}")
    sample_keys = {it["clip_key"] for it in sample["items"]} | {r["clip_key"] for rs in sample["reserves"].values()
                                                                 for r in rs}
    gone = sorted(k for k in sample_keys if k not in info)
    if gone:
        raise RuntimeError(f"{len(gone)} sample clips are no longer eligible (inputs changed?), e.g. {gone[:2]}")
    if set(min_agents) != set(ctx["strata"]):
        raise RuntimeError(f"top_up.min_agents_for_pair strata {sorted(min_agents)} != {sorted(ctx['strata'])}")
    tight = {h: [k for k in ks if info[k][measure] >= min_agents[h[0]]] for h, ks in elig.items()}
    rng = random.Random(seed)
    cities, modes, city_rank, mode_rank = cities_and_ranks(info, rng)
    kept = [it for it in sample["items"] if it["id"] not in redraw_ids]
    n_city = Counter(it["city_unit"] for it in kept)
    n_city_mode = Counter((it["city_unit"], it["mode"]) for it in kept)
    used_videos = {info[k]["video_id"] for k in sample_keys}
    picked = set(sample_keys)

    def free(h):
        return free_clips(tight, info, h, used_videos, picked, one)

    new = {}
    for iid in sorted(redraw_ids, key=item_number):
        old = by_id[iid]
        k, c, m = allocate(old["stratum"], old["density"], cities, modes, free, n_city, n_city_mode, city_rank,
                           mode_rank, rng)
        new[iid] = {**info[k], "stratum": old["stratum"], "substratum": f"{old['stratum']}|{old['density']}|{c}|{m}"}
        picked.add(k)
        used_videos.add(info[k]["video_id"])
        n_city[c] += 1
        n_city_mode[(c, m)] += 1
    items = [new.get(it["id"], it) for it in sample["items"]]
    n_sub = Counter(it["substratum"] for it in items)
    n_cell = Counter((it["stratum"], it["density"]) for it in items)
    for iid, it in new.items():
        it.update(design_fields(it, n_sub, n_cell, elig, ctx["cell_elig"]))
        it["id"] = iid
        it["youtube_t_sec"] = int(it["clip_offset_in_source_sec"])
        it["top_up"] = {"replaces_clip_key": by_id[iid]["clip_key"],
                        "rule": f"{measure} >= human_check_v1.top_up.min_agents_for_pair[{it['stratum']}] "
                                f"= {min_agents[it['stratum']]}"}
    reserves = dict(sample["reserves"])
    for iid in sorted(new, key=item_number):
        reserves[iid] = draw_reserves(new[iid], tight, info, modes, hc, free, picked, rng)
    redrawn = [{"id": iid, "stratum": it["stratum"], "density": it["density"],
                "old": {f: by_id[iid][f] for f in ("clip_key", "substratum", measure)},
                "new": {f: it[f] for f in ("clip_key", "substratum", measure)},
                "n_reserves": len(reserves[iid])} for iid, it in sorted(new.items(), key=lambda x: item_number(x[0]))]
    tight_sizes = {it["substratum"]: {"tight_rule_clips": len(tight[tuple(it["substratum"].split("|"))]),
                                      "original_rule_clips": it["substratum_eligible_clips"]} for it in new.values()}
    return items, reserves, redrawn, tight_sizes


def cmd_derive(a) -> None:
    cfg = yaml.safe_load(a.release_config.read_text())
    hc = cfg["human_check_v1"]
    tu = hc["top_up"]
    sample = json.loads(a.sample.read_text())
    dry = json.loads(a.dry_run.read_text())
    if dry["sample_created"] != sample["created"]:
        raise RuntimeError("the dry run was made on another sample")
    tables = pair_rate_table(sample, dry, hc)
    chosen = {s: pick_threshold(t, tu["target_pair_rate"], tu["min_support_clips"]) for s, t in tables.items()}
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sample": str(a.sample), "dry_run": str(a.dry_run),
           "count_measure": hc["count_measure"], "min_width": dry["min_width"],
           "target_pair_rate": tu["target_pair_rate"], "min_support_clips": tu["min_support_clips"],
           "n_clips_scanned": len(dry["clips"]),
           "threshold": {s: r["t"] for s, r in chosen.items()},
           "at_threshold": chosen, "at_original_rule": {s: t[0] for s, t in tables.items()}, "tables": tables}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for s, r in chosen.items():
        print(f"{s:14s} threshold {hc['count_measure']} >= {r['t']}: {r['n_usable']}/{r['n_clips']} usable "
              f"({r['rate']:.3f}); at the original rule {tables[s][0]['rate']:.3f} of {tables[s][0]['n_clips']}")
    print(f"wrote {a.out}")


def cmd_top_up(a) -> None:
    cfg = yaml.safe_load(a.release_config.read_text())
    hc = cfg["human_check_v1"]
    tu = hc["top_up"]
    seed = get_pipeline_config()["data_prep"]["default_seed"]
    sample = json.loads(a.sample.read_text())
    if "top_up" in sample:
        raise RuntimeError(f"{a.sample} was already topped up; start from the pre-top-up sample")
    if sample["seed"] != seed:
        raise RuntimeError(f"sample seed {sample['seed']} != configs/pipeline.yaml data_prep.default_seed {seed}")
    dry = json.loads(a.dry_run.read_text())
    rates = json.loads(a.pair_rates.read_text())
    if dry["sample_created"] != sample["created"]:
        raise RuntimeError("the dry run was made on another sample")
    if rates["threshold"] != tu["min_agents_for_pair"]:
        raise RuntimeError(f"configs top_up.min_agents_for_pair {tu['min_agents_for_pair']} != derived thresholds "
                           f"{rates['threshold']} in {a.pair_rates}: rerun derive or update the config")
    redraw = dry["summary"]["items_dropped"]
    ctx = eligible_info(a, cfg)
    for s in ctx["strata"]:   # the drawn sample's config must be the one the eligibility is rebuilt from
        if sample["config"]["human_check_v1"]["quota"][s] != hc["quota"][s]:
            raise RuntimeError(f"quota of {s} changed since the draw")
    items, reserves, redrawn, tight_sizes = top_up(sample, ctx, redraw, tu["min_agents_for_pair"], seed)
    population, table, counts, fetch = summarize(ctx, items, reserves, a.density_count)
    for s in ctx["strata"]:
        for d, cell in population["cells"][s].items():
            if cell["items"] != int(hc["quota"][s][d]):
                raise RuntimeError(f"cell ({s}, {d}) has {cell['items']} items, quota {hc['quota'][s][d]}")
    stale = [it["id"] for it in items if "top_up" not in it
             and it["substratum_items"] != Counter(x["substratum"] for x in items)[it["substratum"]]]
    out = {**sample, "population": population, "items": items, "reserves": reserves,
           "top_up": {
               "date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "owner_decision": a.decision,
               "why": {"dry_run": str(a.dry_run), **dry["summary"]},
               "old_rule": {"min_agents_for_pair": hc["min_agents_for_pair"],
                            "text": f"{hc['count_measure']} >= {hc['min_agents_for_pair']} for every stratum (plus a "
                                    f"mined interaction for {hc['candidate_stratum']})"},
               "new_rule": {"min_agents_for_pair": tu["min_agents_for_pair"],
                            "target_pair_rate": tu["target_pair_rate"], "min_support_clips": tu["min_support_clips"],
                            "derivation": {"file": str(a.pair_rates), "at_threshold": rates["at_threshold"],
                                           "at_original_rule": rates["at_original_rule"]},
                            "applies_to": "the redrawn items and their reserves only",
                            "text": f"{hc['count_measure']} >= min_agents_for_pair[stratum]: the smallest count at "
                                    f"which >= target_pair_rate of the dry run's scanned clips hold a usable pair of "
                                    f"the stratum"},
               "kept_items": len(items) - len(redrawn),
               "excluded_from_redraw": "every clip and source video of the drawn sample (items and reserves)",
               "items_redrawn": redrawn, "redrawn_substrata": tight_sizes,
               "kept_items_with_stale_substratum_items": stale,
               "inputs": {k: str(getattr(a, k)) for k in INPUT_ARGS}}}
    write_outputs(a.output_dir, out, fetch, table, counts)
    print(json.dumps(redrawn, indent=1))
    print(f"top-up: {len(redrawn)} items redrawn, {out['top_up']['kept_items']} kept; {fetch['n']} clips to fetch "
          f"-> {a.output_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("derive")
    d.add_argument("--sample", type=Path, required=True, help="the drawn (pre-top-up) sample_v1.json")
    d.add_argument("--dry-run", type=Path, required=True, help="human_label_kit.py dry-run-sample output")
    d.add_argument("--release-config", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("top-up")
    add_input_args(t)
    t.add_argument("--sample", type=Path, required=True, help="the drawn (pre-top-up) sample_v1.json")
    t.add_argument("--dry-run", type=Path, required=True, help="human_label_kit.py dry-run-sample output")
    t.add_argument("--pair-rates", type=Path, required=True, help="derive output")
    t.add_argument("--decision", required=True, help="the owner decision, recorded in the top_up block")
    t.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "derive":
        cmd_derive(a)
    else:
        cmd_top_up(a)


if __name__ == "__main__":
    main()
