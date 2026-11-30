"""Road-user-count and agent-occupancy split of saved per-clip paired differences (CPU only, no GPU recompute).

Reviewer ask (Cog2Soc, 2026-11-30): "estimate the FactorJEPA-minus-RAW masking-slope difference by scene type,
road-user count and agent occupancy; the critical control is scene type". utils.density_split splits by the VLM
crowd-density tag; this module replaces the tag by two per-clip measures from m10_sam_segment segments.json
(keyed by clip path, same key as the eval clip keys):
  * n_agents          SAM 3 masks accepted at the anchor frames, summed over the clip's anchors (road-user count;
                      every eval clip must have the same frame count, checked, so the anchor count is constant)
  * agent_pixel_ratio share of the clip's T x H x W pixels inside the dilated agent-mask union (agent occupancy)
Bin rule (fixed before results are read, recorded in the output): --n-quantile-bins equal-probability quantile
bins of the measure over the eval clips (3 = tertiles); bin i holds edge_{i-1} < x <= edge_i, ties fall in the
lower bin, edges are np.quantile(x, i/n). Bin sizes, value ranges and the tag/scene mix per bin are recorded.

Per measure and per paired difference B minus A (same convention as utils.paired_ladder):
  * per-bin mean difference: BCa over the videos with clips in that bin (utils.density_split.bin_interval), plus
    the per-bin video-clustered percentile interval (utils.paired_ladder.video_clustered_ci);
  * top-minus-bottom difference of differences and the linear trend per bin step, BCa over all videos jointly
    (utils.density_split.cluster_bca), and the same as a percent of arm A's bin mean (density_split.relative_did);
  * within-video top-minus-bottom: videos with clips in both end bins (utils.density_split.within_video_did);
  * within scene type: utils.density_scene_split cells (stratum x bin) with its eligibility rule
    (--min-clips-per-cell, --min-videos-per-cell), the pooled scene-adjusted top-minus-bottom DiD and the pooled
    scene-adjusted per-bin step over the adjacent contrasts, percentile cluster bootstrap over source videos.
Agreement: Spearman rank correlation of each measure with each --agreement-fields VLM tag (ordinal levels from the
taxonomy) and between the two measures, 95% percentile interval from a source-video cluster bootstrap.
n_resamples / ci_level / seed come from configs/pipeline.yaml via utils.bootstrap.
Source-video id = utils.action_labels._extract_video_id (the same id utils.paired_ladder clusters on).

USAGE (1B 10k models on the video-disjoint set):
  source venv_walkindia/bin/activate && python -u src/utils/density_count_split.py \\
      --root outputs/heldout_video --arm-prefix vjepa_2_1_vitg_ \\
      --arms pretrain_encoder surgery_raw_encoder surgical_3stage_DI_diheavy_encoder \\
      --arm-label pretrain_encoder=plain --arm-label surgery_raw_encoder=RAW \\
      --arm-label surgical_3stage_DI_diheavy_encoder=FactorJEPA \\
      --pairs surgery_raw_encoder:surgical_3stage_DI_diheavy_encoder pretrain_encoder:surgery_raw_encoder \\
      --metric maskratio=predictor_temporal/{arm}/per_clip_maskratio.npy:predictor_temporal/{arm}/clip_keys_maskratio.npy:lower \\
      --segments data/full_local/m10_sam_segment/segments.json \\
      --measures n_agents agent_pixel_ratio \\
      --measure-label "n_agents=road-user count" --measure-label "agent_pixel_ratio=agent pixel occupancy" \\
      --n-quantile-bins 3 \\
      --tags data/full_local/tags.json --taxonomy configs/tag_taxonomy.json \\
      --agreement-fields crowd_density traffic_density \\
      --stratum-field scene_type --extra-stratum-values unsure \\
      --min-clips-per-cell 30 --min-videos-per-cell 5 --max-redraw-frac 0.05 \\
      --out overleaf/v4_AAAI_workshop/common/results/density_count_1B10k_heldout.json \\
      --run-tag "vJEPA2.1 (1B), 10k, held-out videos" \\
      2>&1 | tee logs/density_count_split_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.bootstrap import N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.density_split import (_kv, load_tags, cluster_sums, cluster_bca, bin_interval, did_stat,  # noqa: E402
                                 slope_stat, within_video_did, relative_did)
from utils.density_scene_split import build_cells, analyse_contrast, pooled_steps  # noqa: E402
from utils.paired_ladder import load_metric, aligned_delta, video_clustered_ci  # noqa: E402


def load_measures(seg_path: Path, keys: list, measures: list) -> tuple:
    """({measure: np.array over keys}, meta) from m10 segments.json; fail loud on a missing clip, field or frame mix."""
    seg = json.loads(seg_path.read_text())
    missing = [k for k in keys if k not in seg]
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(keys)} eval clips have no record in {seg_path}, e.g. {missing[:3]}")
    frames = Counter(seg[k]["n_frames"] for k in keys)
    if len(frames) != 1:
        raise RuntimeError(f"eval clips mix frame counts {dict(frames)}: n_agents is summed over anchors, not comparable")
    out = {}
    for m in measures:
        lacking = [k for k in keys if m not in seg[k]]
        if lacking:
            raise RuntimeError(f"{len(lacking)} segment records lack {m}, e.g. {lacking[:3]}")
        out[m] = np.array([float(seg[k][m]) for k in keys], dtype=np.float64)
    return out, {"n_frames": next(iter(frames))}


def quantile_bins(x: np.ndarray, n_bins: int) -> tuple:
    """Bin index per clip (edge_{i-1} < x <= edge_i, ties to the lower bin) and the n_bins-1 inner edges."""
    edges = np.quantile(x, np.arange(1, n_bins) / n_bins)
    if np.any(np.diff(edges) <= 0):
        raise RuntimeError(f"quantile edges {edges} are not strictly increasing (too many ties for {n_bins} bins)")
    idx = np.searchsorted(edges, x, side="left")
    counts = np.bincount(idx, minlength=n_bins)
    if np.any(counts == 0):
        raise RuntimeError(f"empty quantile bin: counts {counts}")
    return idx, edges


def spearman_clustered(x: np.ndarray, y: np.ndarray, keys: list) -> dict:
    """Spearman rho of x and y, percentile interval from resampling whole source videos."""
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, inv = np.unique(vids, return_inverse=True)
    members = [np.flatnonzero(inv == v) for v in range(len(uniq))]
    point = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(_DEFAULT_SEED)
    draws = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
        draws[b] = spearmanr(x[idx], y[idx])[0]
    if not (np.isfinite(point) and np.all(np.isfinite(draws))):
        raise RuntimeError("non-finite Spearman correlation (a constant variable in the sample or a resample)")
    a = (1.0 - CI_LEVEL) / 2.0
    lo, hi = (float(q) for q in np.quantile(draws, [a, 1.0 - a]))
    return {"rho": round(point, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "n_clips": len(keys),
            "n_videos": int(len(uniq)), "excludes_zero": bool(lo > 0 or hi < 0)}


def describe_bins(x: np.ndarray, idx: np.ndarray, labels: list, keys: list, tags: dict, fields: list,
                  sfield: str) -> list:
    out = []
    for b, name in enumerate(labels):
        sel = np.flatnonzero(idx == b)
        ks = [keys[i] for i in sel]
        scene = Counter(tags[k][sfield] for k in ks)
        out.append({
            "bin": name, "n_clips": len(ks), "n_videos": len({_extract_video_id(k) for k in ks}),
            "min": round(float(x[sel].min()), 6), "max": round(float(x[sel].max()), 6),
            "mean": round(float(x[sel].mean()), 6),
            "tag_share": {f: {lv: round(n / len(ks), 3) for lv, n in Counter(tags[k][f] for k in ks).most_common()}
                          for f in fields},
            f"{sfield}_share_top4": {s: round(n / len(ks), 3) for s, n in scene.most_common(4)},
        })
    return out


def fmt(x: dict) -> str:
    return f"{x['mean']:+.6f} [{x['ci_lo']:+.6f},{x['ci_hi']:+.6f}] v={x['n_videos']}" if "mean" in x else x["note"]


def analyse_measure(name: str, x_of: dict, keys: list, n_bins: int, data: dict, labels: dict, pairs: list,
                    tags: dict, sfield: str, strata: list, fields: list, min_clips: int, min_videos: int,
                    max_redraw: float) -> dict:
    x = np.array([x_of[k] for k in keys])
    idx, edges = quantile_bins(x, n_bins)
    bin_labels = [f"Q{i + 1}" for i in range(n_bins)]
    bin_of = dict(zip(keys, idx))
    bfield = f"{name}_bin"
    tags2 = {k: {sfield: tags[k][sfield], bfield: bin_labels[bin_of[k]]} for k in keys}
    res = {"edges": [round(float(e), 6) for e in edges],
           "bins": describe_bins(x, idx, bin_labels, keys, tags, fields, sfield), "means": {}, "pairs": {}}
    for arm, vals in data.items():
        ks = sorted(vals)
        v = np.array([vals[k] for k in ks])
        bi = np.array([bin_of[k] for k in ks])
        res["means"][arm] = {bin_labels[b]: bin_interval(v, ks, bi, n_bins, b) for b in range(n_bins)}
    contrasts_spec = [f"{bin_labels[0]}:{bin_labels[-1]}"] + \
        [f"{bin_labels[i]}:{bin_labels[i + 1]}" for i in range(n_bins - 1)]
    contrasts_spec = list(dict.fromkeys(contrasts_spec))
    for p in pairs:
        a, b_arm = p.split(":")
        d, ks = aligned_delta(data[a], data[b_arm])
        bi = np.array([bin_of[k] for k in ks])
        per_bin = {}
        for b in range(n_bins):
            m = bi == b
            kb = [k for k, mm in zip(ks, m) if mm]
            per_bin[bin_labels[b]] = {"cluster_bca": bin_interval(d, ks, bi, n_bins, b),
                                      "video_clustered_percentile": video_clustered_ci(
                                          d[m], kb, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED),
                                      "n_clips": int(m.sum())}
        S, C = cluster_sums(d, ks, bi, n_bins)
        steps = np.diff([per_bin[n]["cluster_bca"]["mean"] for n in bin_labels])
        rel = relative_did(d, np.array([data[a][k] for k in ks]), ks, bi, n_bins)
        S2, C2, cells = build_cells(d, ks, tags2, bfield, sfield, bin_labels, strata, min_clips, min_videos,
                                    max_redraw)
        contrasts = {c: analyse_contrast(S2, C2, cells, d, ks, tags2, bfield, sfield, bin_labels, strata,
                                         *c.split(":"), max_redraw) for c in contrasts_spec}
        r = {
            "label": f"{labels[b_arm]} minus {labels[a]}",
            "per_bin": per_bin,
            "did_top_minus_bottom": cluster_bca(S, C, did_stat(n_bins - 1, 0)),
            "trend_slope_per_bin_step": cluster_bca(S, C, slope_stat(n_bins)),
            "monotone_point_estimates": ("decreasing" if np.all(steps < 0) else
                                         "increasing" if np.all(steps > 0) else "not monotone"),
            "within_video_did_top_minus_bottom": within_video_did(d, ks, bi, n_bins),
            "relative_to_A": {"per_bin_pct_of_A": dict(zip(bin_labels, rel["per_bin_pct_of_A"])),
                              "did_top_minus_bottom_pct_points": rel["did_high_minus_low_pct_points"]},
            "within_scene": {"cells": cells, "contrasts": contrasts,
                             "pooled_scene_adjusted_per_bin_step": pooled_steps(S2, C2, contrasts, bin_labels,
                                                                                 strata, max_redraw)},
        }
        res["pairs"][p] = r
        print(f"\n== {name}: {r['label']}  edges={res['edges']}")
        for n in bin_labels:
            print(f"  {n} n={per_bin[n]['n_clips']:5d} {fmt(per_bin[n]['cluster_bca'])}")
        print(f"  top-bottom DiD       {fmt(r['did_top_minus_bottom'])}")
        print(f"  trend per bin step   {fmt(r['trend_slope_per_bin_step'])}")
        print(f"  within-video DiD     {fmt(r['within_video_did_top_minus_bottom'])}")
        for c, cr in contrasts.items():
            print(f"  -- scene contrast {c}: eligible {cr['eligible_strata']}")
            if cr["eligible_strata"]:
                print(f"     pooled scene-adjusted DiD  {fmt(cr['pooled_scene_adjusted_did'])}")
                print(f"     within-video within-scene  {fmt(cr['within_video_within_stratum_did'])}")
        st = r["within_scene"]["pooled_scene_adjusted_per_bin_step"]
        print(f"  pooled scene-adjusted per-bin step over {st['units']}: "
              f"{fmt(st['estimate']) if 'estimate' in st else st['note']}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm-prefix", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--arm-label", action="append", required=True, help="ARM=display label")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B, delta = B - A")
    ap.add_argument("--metric", required=True, help="NAME=PERCLIP:KEYS:lower|higher (one metric)")
    ap.add_argument("--segments", required=True, type=Path, help="m10_sam_segment segments.json")
    ap.add_argument("--measures", nargs="+", required=True, help="numeric per-clip fields of segments.json")
    ap.add_argument("--measure-label", action="append", required=True, help="MEASURE=display label")
    ap.add_argument("--n-quantile-bins", required=True, type=int)
    ap.add_argument("--tags", required=True, type=Path)
    ap.add_argument("--taxonomy", required=True, type=Path)
    ap.add_argument("--agreement-fields", nargs="+", required=True, help="ordinal VLM tag fields to correlate with")
    ap.add_argument("--stratum-field", required=True)
    ap.add_argument("--extra-stratum-values", nargs="*", required=True,
                    help="stratum values the tagger emits outside the taxonomy (e.g. unsure); each is its own stratum")
    ap.add_argument("--min-clips-per-cell", required=True, type=int)
    ap.add_argument("--min-videos-per-cell", required=True, type=int)
    ap.add_argument("--max-redraw-frac", required=True, type=float)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--run-tag", required=True)
    args = ap.parse_args()

    labels = _kv(args.arm_label, "--arm-label")
    mlabels = _kv(args.measure_label, "--measure-label")
    for a in args.arms:
        if a not in labels:
            raise ValueError(f"no --arm-label for {a}")
    for m in args.measures:
        if m not in mlabels:
            raise ValueError(f"no --measure-label for {m}")
    if args.n_quantile_bins < 2:
        raise ValueError("--n-quantile-bins must be at least 2")
    name, spec = next(iter(_kv([args.metric], "--metric").items()))
    direction = spec.split(":")[2]
    if direction not in ("lower", "higher"):
        raise ValueError(f"direction must be lower or higher, got {direction}")
    tax = json.loads(args.taxonomy.read_text())
    for f in args.agreement_fields + [args.stratum_field]:
        if tax[f]["type"] != "single":
            raise ValueError(f"{f} is not a single-valued tag field")

    data = {a: load_metric(args.root, spec, args.arm_prefix + a) for a in args.arms}
    keys = sorted(set.intersection(*[set(v) for v in data.values()]))
    union = set.union(*[set(v) for v in data.values()])
    if len(union) != len(keys):
        raise RuntimeError(f"arms disagree on the eval clips: {len(union)} in the union vs {len(keys)} shared")
    tags = load_tags(args.tags, keys, args.agreement_fields)
    lacking = [k for k in keys if args.stratum_field not in tags[k]]
    if lacking:
        raise RuntimeError(f"{len(lacking)} tag records lack {args.stratum_field}, e.g. {lacking[:3]}")
    measures, seg_meta = load_measures(args.segments, keys, args.measures)
    strata = tax[args.stratum_field]["values"] + list(args.extra_stratum_values)

    out = {
        "run_tag": args.run_tag, "root": str(args.root), "segments": str(args.segments), "tags": str(args.tags),
        "taxonomy": str(args.taxonomy), "arms": {a: labels[a] for a in args.arms},
        "metric": {"name": name, "spec": spec, "direction": direction},
        "n_clips": len(keys), "n_videos": len({_extract_video_id(k) for k in keys}), "segments_meta": seg_meta,
        "pairs_convention": "pair A:B -> delta = B minus A, per clip, matched by clip key",
        "bin_rule": {"rule": "equal-probability quantile bins of the measure over the eval clips; bin i holds "
                             "edge_{i-1} < x <= edge_i (ties to the lower bin), edges = np.quantile(x, i/n); "
                             "fixed before results were read", "n_bins": args.n_quantile_bins},
        "scene_rule": {"stratum_field": args.stratum_field, "rule": "a stratum is eligible for a contrast when both "
                       "its cells have at least min_clips clips and min_videos source videos (utils.density_scene_"
                       "split)", "min_clips": args.min_clips_per_cell, "min_videos": args.min_videos_per_cell},
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "seed": _DEFAULT_SEED,
                      "method": "whole source videos resampled; per-bin, DiD, trend and within-video intervals BCa "
                                "(utils.density_split), within-scene and Spearman intervals percentile",
                      "max_redraw_frac": args.max_redraw_frac,
                      "cluster_id": "utils.action_labels._extract_video_id(clip_key)"},
        "measures": {}, "agreement": {},
    }
    for m in args.measures:
        x_of = dict(zip(keys, measures[m]))
        r = analyse_measure(m, x_of, keys, args.n_quantile_bins, data, labels, args.pairs, tags, args.stratum_field,
                            strata, args.agreement_fields, args.min_clips_per_cell, args.min_videos_per_cell,
                            args.max_redraw_frac)
        r["label"] = mlabels[m]
        out["measures"][m] = r
    for m in args.measures:
        for f in args.agreement_fields:
            levels = tax[f]["values"]
            unknown = {tags[k][f] for k in keys} - set(levels)
            if unknown:
                raise RuntimeError(f"{f} values {unknown} are not in the taxonomy levels {levels}")
            ordinal = np.array([levels.index(tags[k][f]) for k in keys], dtype=np.float64)
            out["agreement"][f"{m}~{f}"] = spearman_clustered(measures[m], ordinal, keys)
            print(f"Spearman {m} ~ {f}: {out['agreement'][f'{m}~{f}']}")
    for i, m1 in enumerate(args.measures):
        for m2 in args.measures[i + 1:]:
            out["agreement"][f"{m1}~{m2}"] = spearman_clustered(measures[m1], measures[m2], keys)
            print(f"Spearman {m1} ~ {m2}: {out['agreement'][f'{m1}~{m2}']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
