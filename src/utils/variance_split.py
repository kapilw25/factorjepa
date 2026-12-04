"""M1 variance split: how much of a paired difference between two training recipes is seed noise, source-video noise
and clip noise, and how many seeds a claim about it needs. CPU-only; reads the per-clip arrays the eval modules save.

Built Thu Dec 3 2026 for FactorJEPA plan row N2 (overleaf/TODOs.md, ICML math gate M1). The question it answers:
seed 1's FactorJEPA minus RAW Mask-ratio interval (one trained pair, test clips resampled) excludes zero, while the
3-seed interval (trained pairs resampled) does not. A one-seed interval treats the trained models as fixed and only
resamples test clips or videos; the seed term below is the part it leaves out.

Model, per pair of families A:B with seeds paired by position (seed s of A with seed s of B; same data seed and code):
    delta[s, clip] = B[s, clip] - A[s, clip],  clips grouped by source video v
    m[s, v]        = mean delta of video v for seed s  (an S x V table)
Two-way random-effects ANOVA without replication on m (seeds and videos both random):
    E[MS_seed]  = s2_sv + V * s2_seed
    E[MS_video] = s2_sv + S * s2_video
    E[MS_resid] = s2_sv                      (seed x video interaction, plus clip noise inside each cell)
    Var(grand mean) = s2_seed/S + s2_video/V + s2_sv/(S*V) = (MS_seed + MS_video - MS_resid) / (S*V)
with a Satterthwaite df for the interval. Negative component estimates are set to 0 and listed under "truncated".
Seeds needed: the smallest n with t(n-1) * sqrt(s2_seed/n + s2_video/V + s2_sv/(n*V)) < |mean delta|.

The paper's own numbers use clip-weighted means; they are reproduced under "per_seed" (clip BCa and video-clustered
intervals, utils.paired_ladder) and "seed_level" (mean of the seed means, t interval over seeds). The components use
video means (each video weighted equally), so "anova_grand_mean" can differ a little from "seed_level.mean".

Usage (metric specs as in paired_ladder.py, {arm} is substituted; each --family lists its arms in seed order):
  python -u src/utils/variance_split.py --root <eval_dir> --arm-prefix vjepa_2_1_vitg_ \
      --family FactorJEPA=surgical_3stage_DI_diheavy_encoder,surgical_3stage_DI_diheavy_seed2_encoder,... \
      --family RAW=surgery_raw_encoder,surgery_raw_seed2_encoder,surgery_raw_seed3_encoder \
      --pairs RAW:FactorJEPA \
      --metric maskratio=predictor_temporal/{arm}/per_clip_maskratio.npy:predictor_temporal/{arm}/clip_keys_maskratio.npy:lower \
      --seed-counts 3 5 10 --max-seeds 50 --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.paired_ladder import load_metric, video_clustered_ci  # noqa: E402


def _r(x: float) -> float:
    return round(float(x), 7)


def _sig(x: float) -> float:
    """4 significant figures, for variance components that sit near 1e-6."""
    return float(f"{float(x):.4g}")


def shared_keys(tables: list) -> list:
    """Clip keys present in every arm's table (sorted, so runs repeat); fails loud when the sets differ a lot."""
    keys = set(tables[0])
    for t in tables[1:]:
        keys &= set(t)
    if not keys:
        raise RuntimeError("no clip key is shared by all arms")
    largest = max(len(t) for t in tables)
    if len(keys) < largest:
        print(f"  note: {largest - len(keys)} clips are missing from at least one arm; using {len(keys)} shared clips")
    return sorted(keys)


def cell_table(deltas: np.ndarray, vid_index: np.ndarray, n_videos: int) -> np.ndarray:
    """S x V table of per-video mean deltas (deltas is S x C, vid_index maps each clip to its video)."""
    counts = np.bincount(vid_index, minlength=n_videos).astype(np.float64)
    if np.any(counts == 0):
        raise RuntimeError("a video index has no clips")
    return np.stack([np.bincount(vid_index, weights=row, minlength=n_videos) / counts for row in deltas])


def anova_components(m: np.ndarray) -> dict:
    """Variance components of an S x V table (seeds x videos), both factors random, one value per cell."""
    s, v = m.shape
    if s < 2 or v < 2:
        raise RuntimeError(f"need at least 2 seeds and 2 videos, got {s} x {v}")
    gm = m.mean()
    row = m.mean(axis=1)
    col = m.mean(axis=0)
    ms_seed = v * np.sum((row - gm) ** 2) / (s - 1)
    ms_video = s * np.sum((col - gm) ** 2) / (v - 1)
    resid = m - row[:, None] - col[None, :] + gm
    df_resid = (s - 1) * (v - 1)
    ms_resid = np.sum(resid ** 2) / df_resid
    raw = {"seed": (ms_seed - ms_resid) / v, "video": (ms_video - ms_resid) / s, "seed_x_video": ms_resid}
    truncated = [k for k, x in raw.items() if x < 0]
    comp = {k: max(x, 0.0) for k, x in raw.items()}
    var_gm = (ms_seed + ms_video - ms_resid) / (s * v)
    if var_gm <= 0:
        raise RuntimeError(f"non-positive variance of the grand mean ({var_gm}); check the input arrays")
    # Satterthwaite df for the linear combination MS_seed + MS_video - MS_resid
    df = (ms_seed + ms_video - ms_resid) ** 2 / (ms_seed ** 2 / (s - 1) + ms_video ** 2 / (v - 1)
                                                 + ms_resid ** 2 / df_resid)
    terms = {"seed": comp["seed"] / s, "video": comp["video"] / v, "seed_x_video": comp["seed_x_video"] / (s * v)}
    tot = sum(terms.values())
    return {"n_seeds": s, "n_videos": v, "anova_grand_mean": gm,
            "mean_squares": {"seed": ms_seed, "video": ms_video, "resid": ms_resid},
            "components": comp, "truncated": truncated,
            "var_grand_mean": var_gm, "df_satterthwaite": df,
            "shares_of_var_grand_mean": {k: (float(x / tot) if tot > 0 else float("nan")) for k, x in terms.items()}}


def half_width(comp: dict, n_seeds: int, n_videos: int, level: float) -> float:
    """Interval half-width for the grand mean with n_seeds trained pairs on the same n_videos (df n_seeds - 1)."""
    var = comp["seed"] / n_seeds + comp["video"] / n_videos + comp["seed_x_video"] / (n_seeds * n_videos)
    return float(stats.t.ppf(1 - (1 - level) / 2, n_seeds - 1) * np.sqrt(var))


def seeds_needed(comp: dict, n_videos: int, effect: float, level: float, max_seeds: int):
    """Smallest seed count whose interval half-width is below |effect|; None when max_seeds is not enough."""
    for n in range(2, max_seeds + 1):
        if half_width(comp, n, n_videos, level) < abs(effect):
            return n
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm-prefix", required=True)
    ap.add_argument("--family", action="append", required=True, help="NAME=arm_seed1,arm_seed2,... (seed order)")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B family names, delta = B - A")
    ap.add_argument("--metric", action="append", required=True, help="NAME=PERCLIP:KEYS:lower|higher")
    ap.add_argument("--seed-counts", nargs="+", type=int, required=True, help="seed counts to report half-widths for")
    ap.add_argument("--max-seeds", type=int, required=True, help="search limit for seeds needed")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    fams = {}
    for f in a.family:
        name, arms = f.split("=", 1)
        fams[name] = arms.split(",")
    for p in a.pairs:
        x, y = p.split(":")
        if x not in fams or y not in fams:
            raise ValueError(f"pair {p} names a family that is not given with --family")
        if len(fams[x]) != len(fams[y]):
            raise ValueError(f"pair {p}: {len(fams[x])} vs {len(fams[y])} seeds; seeds are paired by position")

    out = {"root": str(a.root), "ci_level": CI_LEVEL, "n_resamples": N_BOOTSTRAP, "bootstrap_seed": _DEFAULT_SEED,
           "families": fams, "metrics": {}}
    for spec_arg in a.metric:
        mname, spec = spec_arg.split("=", 1)
        direction = spec.split(":")[2]
        if direction not in ("lower", "higher"):
            raise ValueError(f"{mname}: direction must be lower or higher, got {direction}")
        data = {arm: load_metric(a.root, spec, a.arm_prefix + arm) for arms in fams.values() for arm in arms}
        keys = shared_keys(list(data.values()))
        vids = np.array([_extract_video_id(k) for k in keys])
        uniq, vid_index = np.unique(vids, return_inverse=True)
        mo = {"direction": direction, "n_clips": len(keys), "n_videos": int(len(uniq)), "families": {}, "pairs": {}}

        for fname, arms in fams.items():
            vals = np.stack([[data[arm][k] for k in keys] for arm in arms])
            seed_means = vals.mean(axis=1)
            one_run_clip_se = float(np.mean(vals.std(axis=1, ddof=1)) / np.sqrt(len(keys)))
            mo["families"][fname] = {"seed_means": [_r(x) for x in seed_means], "mean": _r(seed_means.mean()),
                                     "seed_sd": _r(seed_means.std(ddof=1)) if len(arms) > 1 else None,
                                     "one_run_clip_se": _r(one_run_clip_se)}

        for p in a.pairs:
            fa, fb = p.split(":")
            d = np.stack([[data[b][k] - data[x][k] for k in keys] for x, b in zip(fams[fa], fams[fb])])
            per_seed = []
            for i, (x, b) in enumerate(zip(fams[fa], fams[fb])):
                clip = paired_bca(d[i])
                vid = video_clustered_ci(d[i], keys, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
                per_seed.append({"arm_a": x, "arm_b": b, "delta_mean": _r(d[i].mean()),
                                 "clip_bca": [_r(clip["ci_lo"]), _r(clip["ci_hi"])],
                                 "video_clustered": [vid["ci_lo"], vid["ci_hi"]]})
            sm = d.mean(axis=1)
            s = len(sm)
            sd = float(sm.std(ddof=1))
            tq = float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, s - 1))
            seed_level = {"mean": _r(sm.mean()), "sd": _r(sd), "df": s - 1,
                          "t_ci": [_r(sm.mean() - tq * sd / np.sqrt(s)), _r(sm.mean() + tq * sd / np.sqrt(s))]}
            # what one seed's interval leaves out: the seed variance next to that seed's own video-clustered variance
            vid_half = np.mean([(r["video_clustered"][1] - r["video_clustered"][0]) / 2 for r in per_seed])
            vid_se = vid_half / float(stats.norm.ppf(1 - (1 - CI_LEVEL) / 2))
            an = anova_components(cell_table(d, vid_index, len(uniq)))
            gm_half = float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, an["df_satterthwaite"]) * np.sqrt(an["var_grand_mean"]))
            comp = an["components"]
            v = an["n_videos"]
            mo["pairs"][p] = {
                "delta": f"{fb} minus {fa}", "per_seed": per_seed, "seed_level": seed_level,
                "one_seed_view": {"video_se_one_seed": _r(vid_se), "seed_sd_of_delta": _r(sd),
                                  "seed_sd_over_video_se": _r(sd / vid_se) if vid_se > 0 else None,
                                  "share_left_out_by_one_seed": _r(sd ** 2 / (sd ** 2 + vid_se ** 2))},
                "anova": {"anova_grand_mean": _r(an["anova_grand_mean"]),
                          "components": {k: _sig(x) for k, x in comp.items()}, "truncated": an["truncated"],
                          "var_grand_mean": _sig(an["var_grand_mean"]),
                          "df_satterthwaite": round(an["df_satterthwaite"], 2),
                          "ci_seeds_and_videos_random": [_r(an["anova_grand_mean"] - gm_half),
                                                         _r(an["anova_grand_mean"] + gm_half)],
                          "shares_of_var_grand_mean": {k: round(x, 4)
                                                       for k, x in an["shares_of_var_grand_mean"].items()}},
                "half_width_at_seeds": {str(n): _r(half_width(comp, n, v, CI_LEVEL)) for n in a.seed_counts},
                "seeds_needed_to_exclude_zero": seeds_needed(comp, v, seed_level["mean"], CI_LEVEL, a.max_seeds),
                "max_seeds_searched": a.max_seeds,
            }
            ps = mo["pairs"][p]
            print(f"{mname:10s} {p:22s} seeds {[r['delta_mean'] for r in per_seed]} mean {seed_level['mean']:+.5f} "
                  f"t[{seed_level['t_ci'][0]:+.5f},{seed_level['t_ci'][1]:+.5f}] "
                  f"shares seed/video/sxv {ps['anova']['shares_of_var_grand_mean']} "
                  f"seedSD/videoSE {ps['one_seed_view']['seed_sd_over_video_se']} "
                  f"need {ps['seeds_needed_to_exclude_zero']} seeds")
        out["metrics"][mname] = mo
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
