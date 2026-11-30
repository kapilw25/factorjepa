"""Scene-controlled density split of saved per-clip paired differences (CPU only, no GPU recompute).

Reviewer ask (Cog2Soc Improvement 3, 2026-11-29): the FactorJEPA-minus-RAW gain on the mask-ratio slope
grows with crowd density (utils.density_split), but dense clips are mostly markets, so is the trend about
density or about scene type? This module crosses the density tag (e.g. crowd_density low/med/high) with a
stratum tag (e.g. scene_type) and, per paired difference B minus A:
  * per cell (stratum x density level): mean difference, n clips, n source videos, video-clustered interval;
  * per eligible stratum: high-minus-low difference of differences (DiD) inside that stratum;
  * pooled scene-adjusted DiD: the per-stratum DiDs averaged with fixed weights n_low + n_high (clip counts
    of that stratum's two end cells, taken from the full sample and held fixed in every resample);
  * the unadjusted DiD over the same eligible-stratum clips and over all clips, for comparison;
  * a within-video, within-stratum DiD: for every (video, stratum) with clips in both end levels, high mean
    minus low mean; averaged per video; BCa over videos (utils.bootstrap.paired_bca).
Contrasts: each --contrasts LO:HI gives its own DiD (HI minus LO) per stratum and pooled. Because dense
clips can be nearly all one scene (no stratum passes low:high), adjacent contrasts (low:med, med:high) are
pooled into one scene-adjusted per-level step over every eligible (stratum, adjacent contrast) unit.
Eligibility rule (fixed before results are read, recorded in the output): a stratum is eligible for LO:HI
when both its LO and HI cells have at least --min-clips-per-cell clips and --min-videos-per-cell videos.

Intervals: percentile intervals from a cluster bootstrap that resamples whole SOURCE VIDEOS jointly over all
cells (one video can have clips in several cells), same resampling unit as utils.paired_ladder.
video_clustered_ci. A resample that leaves a needed cell empty gives a non-finite statistic; such draws are
replaced by fresh draws and counted in the output ("redrawn"), and the run fails loud when the redrawn share
exceeds --max-redraw-frac. n_resamples / ci_level / seed come from configs/pipeline.yaml via utils.bootstrap.
Source-video id = utils.action_labels._extract_video_id (the same id utils.paired_ladder clusters on).

USAGE (1B 10k models on the video-disjoint set):
  source venv_walkindia/bin/activate && python -u src/utils/density_scene_split.py \\
      --root outputs/heldout_video --arm-prefix vjepa_2_1_vitg_ \\
      --arms pretrain_encoder surgery_raw_encoder surgical_3stage_DI_diheavy_encoder \\
      --arm-label pretrain_encoder=plain --arm-label surgery_raw_encoder=RAW \\
      --arm-label surgical_3stage_DI_diheavy_encoder=FactorJEPA \\
      --pairs surgery_raw_encoder:surgical_3stage_DI_diheavy_encoder pretrain_encoder:surgery_raw_encoder \\
      --metric maskratio=predictor_temporal/{arm}/per_clip_maskratio.npy:predictor_temporal/{arm}/clip_keys_maskratio.npy:lower \\
      --tags data/full_local/tags.json --taxonomy configs/tag_taxonomy.json \\
      --density-field crowd_density --stratum-field scene_type --extra-stratum-values unsure \\
      --contrasts low:high low:med med:high --min-clips-per-cell 30 --min-videos-per-cell 5 --max-redraw-frac 0.05 \\
      --out overleaf/v4_AAAI_workshop/common/results/density_scene_1B10k_heldout.json \\
      --run-tag "vJEPA2.1 (1B), 10k, held-out videos" \\
      2>&1 | tee logs/density_scene_split_$(date +%Y%m%d_%H%M%S).log
Delta is always B minus A for a pair A:B (same convention as utils.paired_ladder).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.density_split import _kv, load_tags  # noqa: E402
from utils.paired_ladder import load_metric, aligned_delta  # noqa: E402


def cell_sums(values: np.ndarray, keys: list, cell_idx: np.ndarray, n_cells: int) -> tuple:
    """Per-video, per-cell sums S and counts C (n_videos x n_cells)."""
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, inv = np.unique(vids, return_inverse=True)
    S = np.zeros((len(uniq), n_cells))
    C = np.zeros((len(uniq), n_cells))
    np.add.at(S, (inv, cell_idx), values)
    np.add.at(C, (inv, cell_idx), 1.0)
    return S, C


def cluster_percentile(S: np.ndarray, C: np.ndarray, stat, max_redraw_frac: float) -> dict:
    """Percentile interval of stat(sum S, sum C) when whole videos (rows) are resampled with replacement."""
    n_vid = S.shape[0]
    point = float(stat(S.sum(axis=0), C.sum(axis=0)))
    if not np.isfinite(point):
        raise RuntimeError("point statistic is non-finite (an empty cell in the full sample)")
    rng = np.random.default_rng(_DEFAULT_SEED)
    draws, redrawn, rows = [], 0, np.arange(N_BOOTSTRAP)[:, None]
    while sum(len(d) for d in draws) < N_BOOTSTRAP:
        W = np.zeros((N_BOOTSTRAP, n_vid))
        np.add.at(W, (np.broadcast_to(rows, (N_BOOTSTRAP, n_vid)), rng.integers(0, n_vid, (N_BOOTSTRAP, n_vid))), 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = stat(W @ S, W @ C)
        ok = np.isfinite(v)
        redrawn += int((~ok).sum())
        draws.append(v[ok])
        if redrawn > max_redraw_frac * N_BOOTSTRAP:
            raise RuntimeError(f"{redrawn} resamples left a needed cell empty (> {max_redraw_frac} of "
                               f"{N_BOOTSTRAP}); raise --min-videos-per-cell")
    dist = np.concatenate(draws)[:N_BOOTSTRAP]
    a = (1.0 - CI_LEVEL) / 2.0
    lo, hi = (float(q) for q in np.quantile(dist, [a, 1.0 - a]))
    return {"mean": round(point, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6),
            "ci_half": round((hi - lo) / 2, 6), "n_videos": int(n_vid), "redrawn": redrawn,
            "excludes_zero": bool(lo > 0 or hi < 0)}


def build_cells(d: np.ndarray, ks: list, tags: dict, dfield: str, sfield: str, levels: list, strata: list,
                min_clips: int, min_videos: int, max_redraw: float) -> tuple:
    """Per-video x (stratum, level) sums, plus the per-cell table (n, videos, rule, delta interval)."""
    lvl = {lv: i for i, lv in enumerate(levels)}
    strat = {s: i for i, s in enumerate(strata)}
    nl, ns = len(levels), len(strata)
    unknown = {tags[k][sfield] for k in ks} - set(strata) | {tags[k][dfield] for k in ks} - set(levels)
    if unknown:
        raise RuntimeError(f"tag values {unknown} are not in the taxonomy (or --extra-stratum-values)")
    cell = np.array([strat[tags[k][sfield]] * nl + lvl[tags[k][dfield]] for k in ks])
    S, C = cell_sums(d, ks, cell, ns * nl)
    cells = {}
    for s in strata:
        for lv in levels:
            c = strat[s] * nl + lvl[lv]
            n = int(C[:, c].sum())
            if n == 0:
                continue
            nv = int((C[:, c] > 0).sum())
            entry = {"n_clips": n, "n_videos": nv, "passes_rule": bool(n >= min_clips and nv >= min_videos)}
            if entry["passes_rule"]:
                rows = C[:, c] > 0
                entry["delta"] = cluster_percentile(S[rows][:, [c]], C[rows][:, [c]],
                                                    lambda s_, c_: s_[..., 0] / c_[..., 0], max_redraw)
            cells[f"{s}|{lv}"] = entry
    return S, C, cells


def analyse_contrast(S: np.ndarray, C: np.ndarray, cells: dict, d: np.ndarray, ks: list, tags: dict, dfield: str,
                     sfield: str, levels: list, strata: list, lo_name: str, hi_name: str, max_redraw: float) -> dict:
    """hi-minus-lo difference of differences inside every stratum whose two cells pass the rule, and pooled."""
    lvl = {lv: i for i, lv in enumerate(levels)}
    strat = {s: i for i, s in enumerate(strata)}
    nl = len(levels)
    lo_l, hi_l = lvl[lo_name], lvl[hi_name]
    eligible = [s for s in strata if cells.get(f"{s}|{lo_name}", {}).get("passes_rule")
                and cells.get(f"{s}|{hi_name}", {}).get("passes_rule")]
    if not eligible:
        return {"eligible_strata": [], "note": "no stratum has both cells passing the eligibility rule"}

    per_stratum = {}
    for s in eligible:
        cl, ch = strat[s] * nl + lo_l, strat[s] * nl + hi_l
        rows = (C[:, cl] > 0) | (C[:, ch] > 0)
        per_stratum[s] = cluster_percentile(S[rows][:, [cl, ch]], C[rows][:, [cl, ch]],
                                            lambda s_, c_: s_[..., 1] / c_[..., 1] - s_[..., 0] / c_[..., 0],
                                            max_redraw)
    lows = np.array([strat[s] * nl + lo_l for s in eligible])
    highs = np.array([strat[s] * nl + hi_l for s in eligible])
    w = C[:, lows].sum(axis=0) + C[:, highs].sum(axis=0)
    w = w / w.sum()

    def pooled(s_, c_):
        return ((s_[..., highs] / c_[..., highs] - s_[..., lows] / c_[..., lows]) * w).sum(axis=-1)

    def unadjusted(s_, c_):
        return (s_[..., highs].sum(axis=-1) / c_[..., highs].sum(axis=-1)
                - s_[..., lows].sum(axis=-1) / c_[..., lows].sum(axis=-1))

    lvl_idx = np.array([lvl[tags[k][dfield]] for k in ks])
    S_all, C_all = cell_sums(d, ks, lvl_idx, nl)

    # within video and within stratum: (video, stratum) units with clips in both end levels
    per_video = {}
    vids = [_extract_video_id(k) for k in ks]
    units = {}
    for v, k, x in zip(vids, ks, d):
        units.setdefault((v, tags[k][sfield]), {}).setdefault(tags[k][dfield], []).append(x)
    for (v, s), by in units.items():
        if s in eligible and levels[lo_l] in by and levels[hi_l] in by:
            per_video.setdefault(v, []).append(np.mean(by[levels[hi_l]]) - np.mean(by[levels[lo_l]]))
    wv = np.array([np.mean(x) for x in per_video.values()])
    if len(wv) >= 2:
        r = paired_bca(wv)
        wvw = {"mean": r["mean"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "ci_half": r["ci_half"],
               "n_videos": r["n"], "excludes_zero": bool(r["ci_lo"] > 0 or r["ci_hi"] < 0),
               "method": "BCa over videos (utils.bootstrap.paired_bca)"}
    else:
        wvw = {"n_videos": len(wv), "note": "fewer than two videos have clips in both levels of one eligible stratum"}
    return {
        "contrast": f"{hi_name} minus {lo_name}", "level_gap": hi_l - lo_l,
        "eligible_strata": eligible,
        "pooled_weights": {s: round(float(x), 4) for s, x in zip(eligible, w)},
        "per_stratum_did_high_minus_low": per_stratum,
        "pooled_scene_adjusted_did": cluster_percentile(S, C, pooled, max_redraw),
        "unadjusted_did_eligible_strata": cluster_percentile(S, C, unadjusted, max_redraw),
        "unadjusted_did_all_clips": cluster_percentile(
            S_all, C_all, lambda s_, c_: s_[..., hi_l] / c_[..., hi_l] - s_[..., lo_l] / c_[..., lo_l], max_redraw),
        "within_video_within_stratum_did": wvw,
    }


def pooled_steps(S: np.ndarray, C: np.ndarray, contrasts: dict, levels: list, strata: list,
                 max_redraw: float) -> dict:
    """Pooled per-level density step: every eligible (stratum, adjacent contrast) unit, weight n_lo + n_hi."""
    lvl = {lv: i for i, lv in enumerate(levels)}
    strat = {s: i for i, s in enumerate(strata)}
    nl = len(levels)
    lows, highs, units = [], [], []
    for name, r in contrasts.items():
        if r.get("level_gap") != 1:
            continue
        lo_name, hi_name = name.split(":")
        for s in r["eligible_strata"]:
            lows.append(strat[s] * nl + lvl[lo_name])
            highs.append(strat[s] * nl + lvl[hi_name])
            units.append(f"{s}|{hi_name} minus {lo_name}")
    if not units:
        return {"units": [], "note": "no adjacent-level contrast has an eligible stratum"}
    lows, highs = np.array(lows), np.array(highs)
    w = C[:, lows].sum(axis=0) + C[:, highs].sum(axis=0)
    w = w / w.sum()

    def stat(s_, c_):
        return ((s_[..., highs] / c_[..., highs] - s_[..., lows] / c_[..., lows]) * w).sum(axis=-1)

    return {"units": units, "weights": [round(float(x), 4) for x in w],
            "estimate": cluster_percentile(S, C, stat, max_redraw)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm-prefix", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--arm-label", action="append", required=True, help="ARM=display label")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B, delta = B - A")
    ap.add_argument("--metric", required=True, help="NAME=PERCLIP:KEYS:lower|higher (one metric)")
    ap.add_argument("--tags", required=True, type=Path)
    ap.add_argument("--taxonomy", required=True, type=Path)
    ap.add_argument("--density-field", required=True)
    ap.add_argument("--stratum-field", required=True)
    ap.add_argument("--extra-stratum-values", nargs="*", required=True,
                    help="stratum values the tagger emits outside the taxonomy (e.g. unsure); each is its own stratum")
    ap.add_argument("--contrasts", nargs="+", required=True, help="LO:HI density levels, DiD = HI minus LO")
    ap.add_argument("--min-clips-per-cell", required=True, type=int)
    ap.add_argument("--min-videos-per-cell", required=True, type=int)
    ap.add_argument("--max-redraw-frac", required=True, type=float)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--run-tag", required=True)
    args = ap.parse_args()

    labels = _kv(args.arm_label, "--arm-label")
    name, spec = next(iter(_kv([args.metric], "--metric").items()))
    direction = spec.split(":")[2]
    if direction not in ("lower", "higher"):
        raise ValueError(f"direction must be lower or higher, got {direction}")
    tax = json.loads(args.taxonomy.read_text())
    for f in (args.density_field, args.stratum_field):
        if tax[f]["type"] != "single":
            raise ValueError(f"{f} is not a single-valued tag field")
    data = {a: load_metric(args.root, spec, args.arm_prefix + a) for a in args.arms}
    keys = sorted(set.intersection(*[set(v) for v in data.values()]))
    tags = load_tags(args.tags, keys, [args.density_field])
    lacking = [k for k in keys if args.stratum_field not in tags[k]]
    if lacking:
        raise RuntimeError(f"{len(lacking)} tag records lack {args.stratum_field}, e.g. {lacking[:3]}")

    out = {
        "run_tag": args.run_tag, "root": str(args.root), "tags": str(args.tags), "taxonomy": str(args.taxonomy),
        "arms": {a: labels[a] for a in args.arms}, "metric": {"name": name, "spec": spec, "direction": direction},
        "density_field": args.density_field, "stratum_field": args.stratum_field, "n_clips": len(keys),
        "pairs_convention": "pair A:B -> delta = B minus A, per clip, matched by clip key",
        "eligibility_rule": {"rule": "a stratum is eligible when its lowest and highest density cells each have "
                                     "at least min_clips clips and min_videos source videos; fixed before results",
                             "min_clips": args.min_clips_per_cell, "min_videos": args.min_videos_per_cell},
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "seed": _DEFAULT_SEED,
                      "method": "percentile, whole source videos resampled jointly over all cells; draws with "
                                "an empty needed cell replaced and counted (redrawn)",
                      "max_redraw_frac": args.max_redraw_frac,
                      "cluster_id": "utils.action_labels._extract_video_id(clip_key)"},
        "pooled_estimator": "sum over eligible strata of w_s * (mean_high_s - mean_low_s), w_s proportional to "
                            "n_low_s + n_high_s from the full sample, held fixed in resamples",
        "pairs": {},
    }
    levels = tax[args.density_field]["values"]
    strata = tax[args.stratum_field]["values"] + list(args.extra_stratum_values)
    for c in args.contrasts:
        lo_name, hi_name = c.split(":")
        if lo_name not in levels or hi_name not in levels or levels.index(lo_name) >= levels.index(hi_name):
            raise ValueError(f"--contrasts {c}: need LO:HI with LO below HI among {levels}")
    out["contrasts"] = args.contrasts
    out["n_clips_extra_stratum"] = {v: sum(tags[k][args.stratum_field] == v for k in keys)
                                    for v in args.extra_stratum_values}

    def fmt(x):
        return f"{x['mean']:+.5f} [{x['ci_lo']:+.5f},{x['ci_hi']:+.5f}] videos={x['n_videos']}" if "mean" in x \
            else x["note"]

    for p in args.pairs:
        a, b = p.split(":")
        d, ks = aligned_delta(data[a], data[b])
        S, C, cells = build_cells(d, ks, tags, args.density_field, args.stratum_field, levels, strata,
                                  args.min_clips_per_cell, args.min_videos_per_cell, args.max_redraw_frac)
        contrasts = {c: analyse_contrast(S, C, cells, d, ks, tags, args.density_field, args.stratum_field, levels,
                                         strata, *c.split(":"), args.max_redraw_frac) for c in args.contrasts}
        steps = pooled_steps(S, C, contrasts, levels, strata, args.max_redraw_frac)
        out["pairs"][p] = {"label": f"{labels[b]} minus {labels[a]}", "cells": cells, "contrasts": contrasts,
                           "pooled_scene_adjusted_per_level_step": steps}
        print(f"\n== {labels[b]} minus {labels[a]} ({name})")
        for c, e in cells.items():
            x = e.get("delta")
            print(f"  {c:32s} n={e['n_clips']:5d} v={e['n_videos']:4d} {fmt(x) if x else '(below rule)'}")
        for c, r in contrasts.items():
            print(f" -- contrast {c}: eligible {r['eligible_strata']}")
            if not r["eligible_strata"]:
                continue
            for s, x in r["per_stratum_did_high_minus_low"].items():
                print(f"  DiD {s:28s} {fmt(x)}")
            for k_ in ("pooled_scene_adjusted_did", "unadjusted_did_eligible_strata", "unadjusted_did_all_clips",
                       "within_video_within_stratum_did"):
                print(f"  {k_:34s} {fmt(r[k_])}")
        print(f" -- pooled per-level step over {steps['units']}: "
              f"{fmt(steps['estimate']) if 'estimate' in steps else steps['note']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
