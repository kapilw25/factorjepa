"""Density-conditioned paired comparisons on saved per-clip eval arrays (CPU only, no GPU recompute).

Reviewer ask for the Cog2Soc workshop draft (2026-11-28): "if interactions carry the behaviour that sets
these streets apart, the interaction clips should help most on the densest clips". This module splits the
clips of an eval set by a VLM density tag (configs/tag_taxonomy.json ordered levels, e.g. crowd_density
low/med/high), and per bin reports each arm's mean and the paired differences B minus A, then tests whether
the primary paired difference changes with density: high-minus-low difference of differences and a linear
trend over the ordinal bins.

Bin rule (fixed BEFORE results are read, recorded in the output): the bins are the tag's own ordered levels.
A level with fewer than --min-clips-per-bin clips or fewer than --min-videos-per-bin source videos is merged
into its smaller adjacent bin, repeated until every bin passes (fail loud if fewer than two bins remain).

Intervals: every interval resamples whole SOURCE VIDEOS (cluster bootstrap), BCa via scipy.stats.bootstrap
on the video index array (the BCa jackknife then leaves one video out). Per-bin intervals resample the
videos that have clips in that bin; the difference of differences and the trend slope resample all videos
jointly, because one video can have clips in several bins. The per-bin percentile interval of
utils.paired_ladder.video_clustered_ci is reported next to it, for continuity with the paired table.
A within-video sensitivity (only videos with clips in both the high and the low bin, mean of per-video
high-minus-low differences, BCa over videos via utils.bootstrap.paired_bca) removes between-video confounds,
and a scale check expresses each per-bin difference as a percent of arm A's bin mean (the diagnostics
themselves can grow with density).
Source-video id = utils.action_labels._extract_video_id (the same id utils.paired_ladder clusters on).
n_resamples / ci_level / seed come from configs/pipeline.yaml via utils.bootstrap.

USAGE (1B 10k models on the video-disjoint set):
  source venv_walkindia/bin/activate && python -u src/utils/density_split.py \\
      --root outputs/heldout_video --arm-prefix vjepa_2_1_vitg_ \\
      --arms pretrain_encoder surgery_raw_encoder surgical_3stage_DI_diheavy_encoder peft_lora_encoder \\
      --arm-label pretrain_encoder=plain --arm-label surgery_raw_encoder=RAW \\
      --arm-label surgical_3stage_DI_diheavy_encoder=FactorJEPA --arm-label peft_lora_encoder=LoRA \\
      --pairs surgery_raw_encoder:surgical_3stage_DI_diheavy_encoder pretrain_encoder:surgery_raw_encoder \\
              peft_lora_encoder:surgical_3stage_DI_diheavy_encoder \\
      --metric maskratio=predictor_temporal/{arm}/per_clip_maskratio.npy:predictor_temporal/{arm}/clip_keys_maskratio.npy:lower \\
      --metric forward=predictor_temporal/{arm}/per_clip_causal.npy:predictor_temporal/{arm}/clip_keys_causal.npy:lower \\
      --metric future=probe_future_mse/{arm}/per_clip_mse.npy:probe_future_mse/{arm}/clip_keys.npy:lower \\
      --metric motion_cos=probe_motion_cos/{arm}/per_clip_motion_cos.npy:probe_motion_cos/{arm}/clip_keys_test.npy:higher \\
      --metric-label "maskratio=mask-ratio slope" --metric-label "forward=forward L1" \\
      --metric-label "future=future-frame L1" --metric-label "motion_cos=motion cosine" \\
      --tags data/full_local/tags.json --taxonomy configs/tag_taxonomy.json \\
      --fields crowd_density traffic_density --min-clips-per-bin 100 --min-videos-per-bin 10 \\
      --primary-metric maskratio --primary-pair surgery_raw_encoder:surgical_3stage_DI_diheavy_encoder \\
      --out overleaf/v4_AAAI_workshop/common/results/density_split_1B10k_heldout.json \\
      --plot-stem outputs/heldout_video/density_split/v1_density_split_maskratio_FactorJEPA_minus_RAW \\
      --run-tag "vJEPA2.1 (1B), 10k, held-out videos" \\
      2>&1 | tee logs/density_split_$(date +%Y%m%d_%H%M%S).log
Delta is always B minus A for a pair A:B (same convention as utils.paired_ladder).
"""
import argparse
import json
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import bootstrap as scipy_bootstrap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.paired_ladder import load_metric, aligned_delta, video_clustered_ci  # noqa: E402
from utils.plots import init_style, save_fig, DENSITY_FIELD_STYLE  # noqa: E402


def _kv(items: list, what: str) -> dict:
    out = {}
    for it in items:
        if "=" not in it:
            raise ValueError(f"{what}: expected NAME=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def load_tags(tags_path: Path, keys: list, fields: list) -> dict:
    """{clip_key: tag record} for the requested keys; key = section/video_id/source_file (gen_full_local_manifest)."""
    recs = json.loads(tags_path.read_text())
    by_key = {}
    for r in recs:
        k = f"{r['section']}/{r['video_id']}/{r['source_file']}"
        if k in by_key:
            raise RuntimeError(f"duplicate tag record for {k} in {tags_path}")
        by_key[k] = r
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise RuntimeError(f"{len(missing)} eval clips have no tag in {tags_path}, e.g. {missing[:3]}")
    out = {k: by_key[k] for k in keys}
    for f in fields:
        lacking = [k for k in keys if f not in out[k] or f"confidence_{f}" not in out[k]]
        if lacking:
            raise RuntimeError(f"{len(lacking)} tag records lack {f} or confidence_{f}, e.g. {lacking[:3]}")
    return out


def make_bins(levels: list, level_of: dict, keys: list, min_clips: int, min_videos: int) -> list:
    """Ordered list of bins, each a list of tag levels; sparse levels merged into the smaller neighbour."""
    unknown = {level_of[k] for k in keys} - set(levels)
    if unknown:
        raise RuntimeError(f"tag levels {unknown} are not in the taxonomy levels {levels}")
    bins = [[lv] for lv in levels]

    def counts(b):
        ks = [k for k in keys if level_of[k] in b]
        return len(ks), len({_extract_video_id(k) for k in ks})

    while True:
        stats = [counts(b) for b in bins]
        failing = [i for i, (nc, nv) in enumerate(stats) if nc < min_clips or nv < min_videos]
        if not failing:
            return bins
        if len(bins) <= 2:
            raise RuntimeError(f"bin rule leaves fewer than two bins: {bins} with counts {stats}")
        i = min(failing, key=lambda j: stats[j][0])
        nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(bins)]
        j = min(nbrs, key=lambda q: stats[q][0])
        lo, hi = sorted((i, j))
        bins = bins[:lo] + [bins[lo] + bins[hi]] + bins[hi + 1:]


def cluster_sums(values: np.ndarray, keys: list, bin_idx: np.ndarray, n_bins: int) -> tuple:
    """Per-video, per-bin sums S and counts C (n_videos x n_bins)."""
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, inv = np.unique(vids, return_inverse=True)
    S = np.zeros((len(uniq), n_bins))
    C = np.zeros((len(uniq), n_bins))
    np.add.at(S, (inv, bin_idx), values)
    np.add.at(C, (inv, bin_idx), 1.0)
    return S, C


def cluster_bca(S: np.ndarray, C: np.ndarray, stat) -> dict:
    """BCa interval of stat(sum S, sum C) when whole videos (rows) are resampled with replacement."""
    def statistic(idx, axis=-1):
        idx = np.asarray(idx, dtype=np.int64)
        return stat(S[idx].sum(axis=-2), C[idx].sum(axis=-2))

    point = float(stat(S.sum(axis=0), C.sum(axis=0)))
    res = scipy_bootstrap((np.arange(S.shape[0]),), statistic=statistic, vectorized=True,
                          n_resamples=N_BOOTSTRAP, confidence_level=CI_LEVEL, method="BCa",
                          random_state=np.random.default_rng(_DEFAULT_SEED))
    dist = np.asarray(res.bootstrap_distribution)
    lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    if not (np.all(np.isfinite(dist)) and np.isfinite(lo) and np.isfinite(hi)):
        raise RuntimeError("cluster bootstrap produced a non-finite draw or interval (a bin empty in a resample?)")
    return {"mean": round(point, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6),
            "ci_half": round((hi - lo) / 2, 6), "n_videos": int(S.shape[0]),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def bin_interval(values: np.ndarray, keys: list, bin_idx: np.ndarray, n_bins: int, b: int) -> dict:
    """Mean over the clips of bin b, BCa over the videos that have clips in that bin."""
    S, C = cluster_sums(values, keys, bin_idx, n_bins)
    rows = C[:, b] > 0
    return cluster_bca(S[rows][:, [b]], C[rows][:, [b]], lambda s, c: s[..., 0] / c[..., 0])


def did_stat(hi: int, lo: int):
    return lambda s, c: s[..., hi] / c[..., hi] - s[..., lo] / c[..., lo]


def slope_stat(n_bins: int):
    """OLS slope of the clip value on the ordinal bin score 0..n_bins-1, from per-bin sums."""
    x = np.arange(n_bins, dtype=np.float64)

    def f(s, c):
        n = c.sum(axis=-1)
        sx = (c * x).sum(axis=-1)
        sxx = (c * x * x).sum(axis=-1)
        sy = s.sum(axis=-1)
        sxy = (s * x).sum(axis=-1)
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)
    return f


def relative_did(d: np.ndarray, a_vals: np.ndarray, keys: list, bin_idx: np.ndarray, n_bins: int) -> dict:
    """Scale check: per-bin delta as a percent of arm A's bin mean, and high-minus-low of that percent.

    The columns of the stacked sums are [delta sums | A sums]; the clip counts cancel in the ratio.
    """
    S_d, C = cluster_sums(d, keys, bin_idx, n_bins)
    S_a, _ = cluster_sums(a_vals, keys, bin_idx, n_bins)
    S = np.concatenate([S_d, S_a], axis=1)
    CC = np.concatenate([C, C], axis=1)
    per_bin = []
    for b in range(n_bins):
        rows = C[:, b] > 0
        per_bin.append(cluster_bca(S[rows][:, [b, n_bins + b]], CC[rows][:, [b, n_bins + b]],
                                   lambda s, c: 100.0 * s[..., 0] / s[..., 1]))
    hi, lo = n_bins - 1, 0
    did = cluster_bca(S, CC, lambda s, c: 100.0 * (s[..., hi] / s[..., n_bins + hi] - s[..., lo] / s[..., n_bins + lo]))
    return {"per_bin_pct_of_A": per_bin, "did_high_minus_low_pct_points": did}


def within_video_did(values: np.ndarray, keys: list, bin_idx: np.ndarray, n_bins: int) -> dict:
    """Videos with clips in both end bins: mean of per-video (high mean - low mean), BCa over videos."""
    S, C = cluster_sums(values, keys, bin_idx, n_bins)
    rows = (C[:, 0] > 0) & (C[:, -1] > 0)
    w = S[rows, -1] / C[rows, -1] - S[rows, 0] / C[rows, 0]
    if len(w) < 2:
        raise RuntimeError(f"only {len(w)} videos have clips in both end bins")
    r = paired_bca(w)
    return {"mean": r["mean"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "ci_half": r["ci_half"],
            "n_videos": r["n"], "excludes_zero": bool(r["ci_lo"] > 0 or r["ci_hi"] < 0)}


def describe_bins(bins: list, bin_names: list, level_of: dict, tags: dict, keys: list, field: str) -> list:
    """n clips / videos per bin plus the scene and source mix and the mean tag confidence (confound check)."""
    out = []
    for name, b in zip(bin_names, bins):
        ks = [k for k in keys if level_of[k] in b]
        scene = Counter(tags[k]["scene_type"] for k in ks)
        tier = Counter(tags[k]["tier"] for k in ks)
        out.append({
            "bin": name, "levels": b, "n_clips": len(ks), "n_videos": len({_extract_video_id(k) for k in ks}),
            "mean_tag_confidence": round(float(np.mean([tags[k][f"confidence_{field}"] for k in ks])), 4),
            "scene_type_share_top4": {s: round(n / len(ks), 3) for s, n in scene.most_common(4)},
            "tier_share": {t: round(n / len(ks), 3) for t, n in tier.most_common()},
        })
    return out


def analyse_field(field: str, levels: list, tags: dict, data: dict, specs: dict, pairs: list,
                  min_clips: int, min_videos: int) -> dict:
    keys_all = sorted(set.intersection(*[set(d) for m in data.values() for d in m.values()]))
    level_of = {k: tags[k][field] for k in tags}
    bins = make_bins(levels, level_of, keys_all, min_clips, min_videos)
    bin_names = ["+".join(b) for b in bins]
    bin_of_level = {lv: i for i, b in enumerate(bins) for lv in b}
    nb = len(bins)
    res = {"levels": levels, "bins": describe_bins(bins, bin_names, level_of, tags, keys_all, field),
           "means": {}, "pairs": {}}
    for name, per_arm in data.items():
        direction = specs[name]
        res["means"][name] = {}
        for arm, vals in per_arm.items():
            ks = sorted(vals)
            v = np.array([vals[k] for k in ks])
            bi = np.array([bin_of_level[level_of[k]] for k in ks])
            res["means"][name][arm] = {bin_names[b]: bin_interval(v, ks, bi, nb, b) for b in range(nb)}
        res["pairs"][name] = {}
        for p in pairs:
            a, b_arm = p.split(":")
            d, ks = aligned_delta(per_arm[a], per_arm[b_arm])
            bi = np.array([bin_of_level[level_of[k]] for k in ks])
            per_bin = {}
            for b in range(nb):
                m = bi == b
                kb = [k for k, mm in zip(ks, m) if mm]
                per_bin[bin_names[b]] = {"cluster_bca": bin_interval(d, ks, bi, nb, b),
                                         "video_clustered_percentile": video_clustered_ci(
                                             d[m], kb, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED),
                                         "n_clips": int(m.sum())}
            S, C = cluster_sums(d, ks, bi, nb)
            pts = [per_bin[n]["cluster_bca"]["mean"] for n in bin_names]
            steps = np.diff(pts)
            res["pairs"][name][p] = {
                "direction": direction,
                "per_bin": per_bin,
                "did_high_minus_low": cluster_bca(S, C, did_stat(nb - 1, 0)),
                "trend_slope_per_level": cluster_bca(S, C, slope_stat(nb)),
                "monotone_point_estimates": ("decreasing" if np.all(steps < 0) else
                                             "increasing" if np.all(steps > 0) else "not monotone"),
                "within_video_did_high_minus_low": within_video_did(d, ks, bi, nb),
            }
            rel = relative_did(d, np.array([per_arm[a][k] for k in ks]), ks, bi, nb)
            res["pairs"][name][p]["relative_to_A"] = {
                "per_bin_pct_of_A": dict(zip(bin_names, rel["per_bin_pct_of_A"])),
                "did_high_minus_low_pct_points": rel["did_high_minus_low_pct_points"]}
            r = res["pairs"][name][p]
            print(f"{field:16s} {name:10s} {p:58s} " +
                  " ".join(f"{n}={per_bin[n]['cluster_bca']['mean']:+.5f}"
                           f"[{per_bin[n]['cluster_bca']['ci_lo']:+.5f},{per_bin[n]['cluster_bca']['ci_hi']:+.5f}]"
                           for n in bin_names) +
                  f" DiD={r['did_high_minus_low']['mean']:+.5f}"
                  f"[{r['did_high_minus_low']['ci_lo']:+.5f},{r['did_high_minus_low']['ci_hi']:+.5f}]")
    return res


def _num(v: float) -> str:
    """Two-decimal number with a true minus sign (U+2212)."""
    return f"{v:.2f}".replace("-", "−")


def plot_primary(out: dict, fields: list, metric: str, pair: str, labels: dict, metric_labels: dict,
                 run_tag: str, stem: Path) -> None:
    """One panel: primary paired difference per density bin, one dodged series per tag field."""
    init_style()
    fig, ax = plt.subplots(1, 1, figsize=(8.0, 6.6))
    a, b = pair.split(":")
    per_field = {}
    for field in fields:
        fr = out["fields"][field]
        names = [x["bin"] for x in fr["bins"]]
        pb = fr["pairs"][metric][pair]["per_bin"]
        per_field[field] = [np.array([pb[n]["cluster_bca"][k] for n in names]) for k in ("mean", "ci_lo", "ci_hi")]
    exp10 = int(np.floor(np.log10(max(np.max(np.abs(v)) for arrs in per_field.values() for v in arrs))))
    scale = 10.0 ** (-exp10)
    unit = f"×10$^{{{exp10}}}$"
    dodge = np.linspace(-0.14, 0.14, len(fields))
    tick_rows = []
    for off, field in zip(dodge, fields):
        fr = out["fields"][field]
        y, lo, hi = (v * scale for v in per_field[field])
        x = np.arange(len(y)) + off
        st = DENSITY_FIELD_STYLE[field]
        did = fr["pairs"][metric][pair]["did_high_minus_low"]
        role = "primary" if field == fields[0] else "sensitivity"
        lab = (f"{field.replace('_', ' ')} ({role}): high − low = {_num(did['mean'] * scale)}, "
               f"95% CI [{_num(did['ci_lo'] * scale)}, {_num(did['ci_hi'] * scale)}] {unit}")
        # connectors lowest, whiskers above every connector, markers on top (no series hides another's CI)
        ax.plot(x, y, color=st["color"], linewidth=2.0, zorder=2)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=st["color"], elinewidth=2.5,
                    capsize=7, capthick=2.5, zorder=4)
        ax.plot(x, y, color=st["color"], marker=st["marker"], markersize=10, linewidth=2.0, label=lab,
                markeredgecolor="white", markeredgewidth=1.2, linestyle="none", zorder=5)
        tick_rows.append((field.split("_")[0][0].upper(), [(x_["n_clips"], x_["n_videos"]) for x_ in fr["bins"]]))
    names0 = [x["bin"] for x in out["fields"][fields[0]]["bins"]]
    ticks = []
    for i, n in enumerate(names0):
        rows = [n] + [f"{tag} {cnt[i][0]}/{cnt[i][1]}" for tag, cnt in tick_rows]
        ticks.append("\n".join(rows))
    ax.set_xticks(np.arange(len(names0)))
    ax.set_xticklabels(ticks)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.4, zorder=1, label="dashed line: no difference")
    ax.set_xlabel("VLM density tag level (C = crowd, T = traffic: clips/videos)")
    better = "lower" if out["fields"][fields[0]]["pairs"][metric][pair]["direction"] == "lower" else "higher"
    ax.set_ylabel(f"{labels[b]} − {labels[a]}\n{metric_labels[metric]} ({unit})")
    title = (f"{run_tag}: {labels[b]} minus {labels[a]} on {metric_labels[metric]} per density bin, "
             f"{better} = {labels[b]} better; 95% BCa intervals, source videos resampled")
    ax.set_title("\n".join(textwrap.wrap(title, width=56)), fontsize=14)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}".replace("-", "−")))
    handles, leg_labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    pos = ax.get_position()
    fig.legend(handles, leg_labels, loc="lower center", ncol=1, fontsize=11,
               bbox_to_anchor=((pos.x0 + pos.x1) / 2, 0.0))
    save_fig(fig, str(stem))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm-prefix", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--arm-label", action="append", required=True, help="ARM=display label")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B, delta = B - A")
    ap.add_argument("--metric", action="append", required=True, help="NAME=PERCLIP:KEYS:lower|higher")
    ap.add_argument("--metric-label", action="append", required=True, help="NAME=display label")
    ap.add_argument("--tags", required=True, type=Path)
    ap.add_argument("--taxonomy", required=True, type=Path)
    ap.add_argument("--fields", nargs="+", required=True, help="tag fields; the first is the primary one")
    ap.add_argument("--min-clips-per-bin", required=True, type=int)
    ap.add_argument("--min-videos-per-bin", required=True, type=int)
    ap.add_argument("--primary-metric", required=True)
    ap.add_argument("--primary-pair", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--plot-stem", required=True, type=Path)
    ap.add_argument("--run-tag", required=True, help="model / training set / eval set named in the plot title")
    args = ap.parse_args()

    labels = _kv(args.arm_label, "--arm-label")
    metric_labels = _kv(args.metric_label, "--metric-label")
    metrics = _kv(args.metric, "--metric")
    for a in args.arms:
        if a not in labels:
            raise ValueError(f"no --arm-label for {a}")
    for m in metrics:
        if m not in metric_labels:
            raise ValueError(f"no --metric-label for {m}")
    if args.primary_metric not in metrics or args.primary_pair not in args.pairs:
        raise ValueError("--primary-metric / --primary-pair must be among --metric / --pairs")
    taxonomy = json.loads(args.taxonomy.read_text())
    for f in args.fields:
        if taxonomy[f]["type"] != "single":
            raise ValueError(f"{f} is not a single-valued tag field")
        if f not in DENSITY_FIELD_STYLE:
            raise ValueError(f"{f} has no DENSITY_FIELD_STYLE entry in utils/plots.py")

    specs, data = {}, {}
    for name, spec in metrics.items():
        direction = spec.split(":")[2]
        if direction not in ("lower", "higher"):
            raise ValueError(f"{name}: direction must be lower or higher, got {direction}")
        specs[name] = direction
        data[name] = {a: load_metric(args.root, spec, args.arm_prefix + a) for a in args.arms}
    all_keys = sorted(set.union(*[set(d) for m in data.values() for d in m.values()]))
    tags = load_tags(args.tags, all_keys, args.fields)

    out = {
        "root": str(args.root), "tags": str(args.tags), "taxonomy": str(args.taxonomy),
        "arms": {a: labels[a] for a in args.arms},
        "metrics": {m: {"label": metric_labels[m], "direction": specs[m]} for m in metrics},
        "pairs_convention": "pair A:B -> delta = B minus A, per clip, matched by clip key",
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "seed": _DEFAULT_SEED,
                      "method": "BCa, whole source videos resampled (scipy.stats.bootstrap on the video "
                                "index array); per-bin intervals resample the videos present in that bin, "
                                "the difference of differences and the trend slope resample all videos jointly",
                      "cluster_id": "utils.action_labels._extract_video_id(clip_key) (same as utils.paired_ladder)"},
        "bin_rule": {"rule": "bins are the tag's own ordered levels; a level with fewer than min_clips clips or "
                             "fewer than min_videos source videos is merged into its smaller adjacent bin, "
                             "repeated until every bin passes; fixed before results were read",
                     "min_clips": args.min_clips_per_bin, "min_videos": args.min_videos_per_bin},
        "primary": {"field": args.fields[0], "metric": args.primary_metric, "pair": args.primary_pair},
        "fields": {},
    }
    for f in args.fields:
        out["fields"][f] = analyse_field(f, taxonomy[f]["values"], tags, data, specs, args.pairs,
                                         args.min_clips_per_bin, args.min_videos_per_bin)
    cross = Counter((tags[k][args.fields[0]], tags[k][args.fields[1]]) for k in all_keys) if len(args.fields) > 1 \
        else Counter()
    out["field_crosstab"] = {f"{a}|{b}": n for (a, b), n in sorted(cross.items())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    plot_primary(out, args.fields, args.primary_metric, args.primary_pair, labels, metric_labels, args.run_tag,
                 args.plot_stem)


if __name__ == "__main__":
    main()
