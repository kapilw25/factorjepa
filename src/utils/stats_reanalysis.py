"""N36 statistics re-analysis of the ICML draft's comparisons, on saved per-clip eval arrays (CPU only).

Built Wed Dec 23 2026 for plan row N36 (overleaf/TODOs.md; ChatGPT N2, N3, N15 and Claude NEW3). Six parts, one json:
  1. diagnosis: the 13-diagnostic table (tab:diagnosis, the judges' "Table 3") recounted on paired intervals. Per
     scale (2B 10k, 1B 10k, 1B 115k) and diagnostic: Ours minus the printed rival (best other method by mean, the
     table's rule) per clip, its 95% interval with whole source videos resampled, a two-sided bootstrap p value and
     whether the interval excludes zero; the same against the fixed references (frozen backbone, plain continued
     pretraining) and RAW. Motion cosine comes from the encoder-only json (owner rule N32). Plus the new column,
     1B on unseen videos (every method on the 651-clip G6/G9 subset, seed 1; plain, LoRA, RAW and Ours also on
     all 1,702 clips over seeds, with seed x video crossed intervals), and the G15 pass-rule baseline (gap of RAW,
     and of RAW plus the fix, to the frozen backbone on the coherence rows that were scored).
  2. per-seed video intervals of each seed's FactorJEPA minus RAW gap (Mask-ratio slope and the other rows).
  3. seeds needed to exclude zero with a range: chi-square interval (df = seeds - 1) on the seed mean square,
     propagated through the variance components (utils.variance_split.seeds_needed).
  4. the estimator, weighting and uncertainty of the variance components of utils.variance_split.
  5. all scene bins of utils.scene_breakdown with clip and video denominators, seed-1 video-bootstrap p values,
     t tests over seeds, and Benjamini-Hochberg q values over the bins with enough source videos.
  6. the 2B and 115k seed-term projections (utils.one_seed_effects): which 1B 10k contrast supplies each seed SD,
     and how the projected interval moves with the 5-seed SD and the chi-square range of the SD.
Every setting (arms, roots, metric files, FDR level, seed-search limit) comes from --config; bootstrap resamples,
interval level and seed from configs/pipeline.yaml via utils.bootstrap. Paths arrive on the command line.

USAGE (devbox, CPU; run from the repo root):
  # 1) fetch the 10k-test and 115k per-clip arrays (about 120 MB) from the HF outputs repo
  /workspace/.venv_tools/bin/python -u src/utils/stats_reanalysis.py fetch \\
      --config configs/stats_reanalysis_n36.yaml --dest <hf_dir>
  # 2) the analysis
  /workspace/.venv_tools/bin/python -u src/utils/stats_reanalysis.py run \\
      --config configs/stats_reanalysis_n36.yaml --base repo=. --base hf=<hf_dir> \\
      --diag13-json overleaf/v7_ICWM_2027/draft/data/diag13_eval_metrics.json \\
      --motion-json knowledge-base/results/motion_cos_encoder_only.json \\
      --printed-numbers knowledge-base/tables/numbers_icml.tex --results-dir knowledge-base/results \\
      --scene-json knowledge-base/results/scene_breakdown_1B10k_heldout.json \\
      --tags <data>/full_local/tags.json --segments <data>/full_local/m10_sam_segment/segments.json \\
      --clip-axes <data>/full_local/density_axes/clip_axes.npz --clips-csv src/hf_denseworld_115k/clips.csv \\
      --density-split-json knowledge-base/results/density_split_1B10k_heldout.json \\
      --density-count-json knowledge-base/results/density_count_1B10k_heldout.json \\
      --out knowledge-base/results/stats_reanalysis_1B10k_heldout.json \\
      --tab-ladder knowledge-base/tables/tab_ladder_n36.tex --tab-scene knowledge-base/tables/tab_scene43_fdr.tex \\
      2>&1 | tee logs/stats_reanalysis_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from huggingface_hub import snapshot_download
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.bootstrap import N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.config import get_pipeline_config  # noqa: E402
from utils.paired_ladder import video_clustered_ci  # noqa: E402
from utils.scene_breakdown import split_labels, bin_order  # noqa: E402
from utils.variance_split import cell_table, anova_components, half_width  # noqa: E402
from utils.video_ids import _extract_video_id  # noqa: E402

Z = float(stats.norm.ppf(1 - (1 - CI_LEVEL) / 2))


def _r(x, nd=7):
    return None if x is None else round(float(x), nd)


def _sig(x):
    return float(f"{float(x):.4g}")


# ----------------------------------------------------------------------------------------------------- loading
def load_values(base: Path, root: str, mcfg: dict, arm: str, tol: float) -> dict:
    """{clip_key: value} of one arm for one metric spec of the config (kinds plain, repeated_keys, flags);
    tol: largest allowed gap between the flags' mean and the probe's own test_metrics.json top1_acc."""
    vpath = base / root / mcfg["values"].format(arm=arm)
    kpath = base / root / mcfg["keys"].format(arm=arm)
    vals = np.load(vpath, allow_pickle=False).astype(np.float64)
    keys = [str(k) for k in np.load(kpath, allow_pickle=True)]   # object arrays written by our eval modules
    if mcfg["kind"] == "repeated_keys":
        if len(keys) % len(vals):
            raise RuntimeError(f"{kpath}: {len(keys)} keys is not a multiple of {len(vals)} per-clip values")
        k = len(keys) // len(vals)
        rows = np.array(keys, dtype=object).reshape(-1, k)
        if not all(len(set(r)) == 1 for r in rows):
            raise RuntimeError(f"{kpath}: the {k} copies of a clip key are not consecutive; per-clip order unknown")
        keys = [r[0] for r in rows]
    elif mcfg["kind"] == "flags":
        if not np.all(np.isin(vals, (0.0, 1.0))):
            raise RuntimeError(f"{vpath}: expected 0/1 correctness flags")
        chk = base / root / mcfg["check"].format(arm=arm)
        if chk.exists():
            acc = json.loads(chk.read_text())["top1_acc"]
            if abs(vals.mean() - acc) > tol:
                raise RuntimeError(f"{vpath}: mean {vals.mean()} differs from {chk} top1_acc {acc}")
    elif mcfg["kind"] != "plain":
        raise ValueError(f"unknown metric kind {mcfg['kind']}")
    if len(vals) != len(keys):
        raise RuntimeError(f"{vpath}: {len(vals)} values vs {len(keys)} keys")
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"{kpath}: duplicate clip keys")
    return dict(zip(keys, vals.tolist()))


def video_boot(deltas: np.ndarray, keys: list) -> dict:
    """Mean, percentile interval and two-sided p value of a per-clip delta with whole source videos resampled.
    Same draws as utils.paired_ladder.video_clustered_ci (same seed and shapes); its interval is checked equal."""
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, inv = np.unique(vids, return_inverse=True)
    sums = np.bincount(inv, weights=deltas, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(_DEFAULT_SEED)
    draws = rng.integers(0, len(uniq), size=(N_BOOTSTRAP, len(uniq)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(boot, [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2])
    ref = video_clustered_ci(deltas, keys, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
    if (round(float(lo), 6), round(float(hi), 6)) != (ref["ci_lo"], ref["ci_hi"]):
        raise RuntimeError("video bootstrap draws differ from utils.paired_ladder.video_clustered_ci")
    p = min(1.0, 2 * min((1 + np.sum(boot <= 0)) / (N_BOOTSTRAP + 1), (1 + np.sum(boot >= 0)) / (N_BOOTSTRAP + 1)))
    return {"mean": _r(deltas.mean()), "ci": [_r(lo), _r(hi)], "p_video_bootstrap": _sig(p),
            "n_clips": int(len(keys)), "n_videos": int(len(uniq)), "excludes_zero": bool(lo > 0 or hi < 0)}


def winner(ci: list, direction: str, b_name: str, a_name: str) -> str:
    """Which side a B minus A interval favours; 'not separated' when it includes zero."""
    if ci[0] > 0:
        return b_name if direction == "higher" else a_name
    if ci[1] < 0:
        return a_name if direction == "higher" else b_name
    return "not separated"


def paired(a: dict, b: dict, direction: str, a_name: str, b_name: str) -> dict:
    keys = sorted(set(a) & set(b))
    if not keys:
        raise RuntimeError(f"{a_name} and {b_name} share no clip")
    d = np.array([b[k] - a[k] for k in keys])
    res = video_boot(d, keys)
    res["delta"] = f"{b_name} minus {a_name}"
    res["better"] = winner(res["ci"], direction, b_name, a_name)
    return res


def bh(p: list) -> list:
    """Benjamini-Hochberg step-up q values, in input order."""
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


# --------------------------------------------------------------------------------------- seeds and components
def seed_matrix(fam_a: list, fam_b: list, data: dict, n_seeds: int) -> tuple:
    """S x C deltas (B minus A) on the shared clips; a one-arm family is held fixed against every seed of the other."""
    arms_a = fam_a if len(fam_a) > 1 else fam_a * n_seeds
    arms_b = fam_b if len(fam_b) > 1 else fam_b * n_seeds
    arms_a, arms_b = arms_a[:n_seeds], arms_b[:n_seeds]
    if len(arms_a) < n_seeds or len(arms_b) < n_seeds:
        raise RuntimeError(f"asked for {n_seeds} seeds, have {len(fam_a)} and {len(fam_b)}")
    keys = sorted(set.intersection(*[set(data[x]) for x in arms_a + arms_b]))
    d = np.stack([[data[y][k] - data[x][k] for k in keys] for x, y in zip(arms_a, arms_b)])
    return d, keys, list(zip(arms_a, arms_b))


def seed_analysis(d: np.ndarray, keys: list, arm_pairs: list, max_seeds: int, sd_level: float) -> dict:
    """Per-seed video intervals, t interval over seeds, two-way random-effects components with chi-square ranges,
    seeds needed with a range, and the weighting facts (clips per video, clip- vs video-weighted mean)."""
    s, _ = d.shape
    per_seed = []
    for i, (x, y) in enumerate(arm_pairs):
        vb = video_boot(d[i], keys)
        per_seed.append({"arm_a": x, "arm_b": y, "delta_mean": vb["mean"], "video_clustered": vb["ci"],
                         "p_video_bootstrap": vb["p_video_bootstrap"], "excludes_zero": vb["excludes_zero"]})
    sm = d.mean(axis=1)
    sd = float(sm.std(ddof=1))
    tq = float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, s - 1))
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, vidx = np.unique(vids, return_inverse=True)
    v = len(uniq)
    counts = np.bincount(vidx, minlength=v)
    m = cell_table(d, vidx, v)
    an = anova_components(m)
    ms = an["mean_squares"]
    a2 = 1 - sd_level
    df_s, df_v, df_r = s - 1, v - 1, (s - 1) * (v - 1)
    q_s = stats.chi2.ppf([a2 / 2, 1 - a2 / 2], df_s)
    q_v = stats.chi2.ppf([a2 / 2, 1 - a2 / 2], df_v)
    q_r = stats.chi2.ppf([a2 / 2, 1 - a2 / 2], df_r)
    ms_seed_rng = [ms["seed"] * df_s / q_s[1], ms["seed"] * df_s / q_s[0]]
    comp = an["components"]
    seed_rng = [max((x - ms["resid"]) / v, 0.0) for x in ms_seed_rng]
    video_rng = [max((ms["video"] * df_v / q - ms["resid"]) / s, 0.0) for q in (q_v[1], q_v[0])]
    resid_rng = [ms["resid"] * df_r / q_r[1], ms["resid"] * df_r / q_r[0]]
    gm = float(an["anova_grand_mean"])
    gm_half = float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, an["df_satterthwaite"]) * np.sqrt(an["var_grand_mean"]))

    def share(seed_c):
        terms = [seed_c / s, comp["video"] / v, comp["seed_x_video"] / (s * v)]
        return terms[0] / sum(terms) if sum(terms) > 0 else float("nan")

    # effect = |clip-weighted mean of the seed means|, as utils.variance_split.seeds_needed (the printed count)
    effect = abs(float(sm.mean()))

    def need(seed_c):
        c = dict(comp, seed=seed_c)
        floor = Z * np.sqrt(c["video"] / v)   # half-width with infinitely many seeds on these videos
        if floor >= effect:
            return {"n": None, "why": "not reachable on these test videos: the video term alone exceeds the gap"}
        for n in range(2, max_seeds + 1):
            if half_width(c, n, v, CI_LEVEL) < effect:
                return {"n": n}
        return {"n": None, "why": f"above the search limit of {max_seeds} seeds"}

    sd_chi = [sd * np.sqrt(df_s / q_s[1]), sd * np.sqrt(df_s / q_s[0])]
    return {
        "n_seeds": s, "n_clips": int(d.shape[1]), "n_videos": v, "per_seed": per_seed,
        "seed_level": {"mean_clip_weighted": _r(sm.mean()), "seed_sd": _r(sd), "df": s - 1,
                       "seed_sd_chi2_interval": [_r(x) for x in sd_chi],
                       "t_ci": [_r(sm.mean() - tq * sd / np.sqrt(s)), _r(sm.mean() + tq * sd / np.sqrt(s))],
                       "sign_agreement": int(np.sum(np.sign(sm) == np.sign(sm.mean()))),
                       "t_test_p": _sig(2 * stats.t.sf(abs(sm.mean()) / (sd / np.sqrt(s)), s - 1)) if sd > 0 else None},
        "weighting": {"clips_per_video": {"min": int(counts.min()), "median": float(np.median(counts)),
                                          "max": int(counts.max())},
                      "video_weighted_mean": _r(gm), "clip_weighted_mean": _r(sm.mean()),
                      "balanced": "every seed scored on the same clips, so the seed x video table is complete"},
        "components": {"seed": _sig(comp["seed"]), "video": _sig(comp["video"]),
                       "seed_x_video": _sig(comp["seed_x_video"]), "truncated": an["truncated"],
                       "mean_squares": {k: _sig(x) for k, x in ms.items()},
                       "df": {"seed": df_s, "video": df_v, "resid": df_r},
                       f"chi2_{int(sd_level * 100)}_ranges": {
                           "seed": [_sig(x) for x in seed_rng], "video": [_sig(x) for x in video_rng],
                           "seed_x_video": [_sig(x) for x in resid_rng]},
                       "shares_of_var_grand_mean": {k: round(x, 4) for k, x in an["shares_of_var_grand_mean"].items()},
                       "seed_share_range": [round(share(x), 4) for x in seed_rng],
                       "df_satterthwaite": round(an["df_satterthwaite"], 2),
                       "ci_seeds_and_videos_random": [_r(gm - gm_half), _r(gm + gm_half)],
                       "ci_excludes_zero": bool(gm - gm_half > 0 or gm + gm_half < 0)},
        "seeds_needed": {"point": need(comp["seed"]),
                         "range_from_seed_variance": [need(seed_rng[0]), need(seed_rng[1])],
                         "rule": "smallest n with t(n-1) sqrt(s2_seed/n + s2_video/V + s2_sv/(nV)) below the gap held "
                                 "at its point value (utils.variance_split.half_width); the range swaps s2_seed for "
                                 "the ends of its chi-square interval",
                         "effect": _r(effect)},
    }


# ------------------------------------------------------------------------------------------------ part 1
def diag_regime(name: str, rc: dict, cfg: dict, bases: dict, diag13: dict, motion: dict) -> dict:
    base = bases[rc["base"]]
    arms = [rc["ours"]] + rc["rivals"] + ([rc["raw"]] if rc["raw"] else [])
    rows = {}
    tol = cfg["check_tol_exact"]
    for row in cfg["diagnosis_rows"]:
        if row == cfg["motion_row"]:
            rv = motion["rivals"][rc["motion_set"]]["new"]
            omb = rv["ours_minus_best"]
            ci = omb["video_clustered"]
            direction = cfg["metrics"][cfg["motion_metric"]]["direction"]
            rows[row] = {"source": f"motion_cos_encoder_only.json rivals.{rc['motion_set']}.new (encoder features only)",
                         "ours_mean": _r(rv["ours_mean"]), "rival": rv["best_rival"],
                         "rival_mean": _r(rv["best_rival_mean"]), "direction": direction,
                         "ours_minus_rival": {"mean": _r(omb["delta_mean"]), "ci": ci, "n_clips": omb["n_clips"],
                                              "n_videos": omb["n_videos"], "excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
                                              "better": winner(ci, direction, "Ours", "rival")}}
            continue
        mc = cfg["metrics"][row]
        data = {a: load_values(base, rc["root"], mc, rc["arm_prefix"] + a, tol) for a in arms}
        means = {a: float(np.mean(list(data[a].values()))) for a in arms}
        printed = diag13["values"][rc["diag13_key"]]
        for a in [rc["ours"]] + rc["rivals"]:
            if a in printed and abs(printed[a][row] - means[a]) > cfg["check_tol_printed_mean"]:
                raise RuntimeError(f"{name} {row} {a}: per-clip mean {means[a]} vs diag13 {printed[a][row]}")
        low = mc["direction"] == "lower"
        cand = {a: means[a] for a in rc["rivals"]}
        rival = (min if low else max)(cand, key=cand.get)
        res = {"ours_mean": _r(means[rc["ours"]]), "rival": rival, "rival_mean": _r(means[rival]),
               "direction": mc["direction"], "n_clips_ours": len(data[rc["ours"]])}
        res["ours_minus_rival"] = paired(data[rival], data[rc["ours"]], mc["direction"], "rival", "Ours")
        refs = {}
        for ref in cfg["fixed_references"] + ([rc["raw"]] if rc["raw"] else []):
            if ref not in data:
                if not (base / rc["root"] / mc["values"].format(arm=rc["arm_prefix"] + ref)).exists():
                    refs[ref] = {"status": "not scored at this scale"}
                    continue
                data[ref] = load_values(base, rc["root"], mc, rc["arm_prefix"] + ref, tol)
                means[ref] = float(np.mean(list(data[ref].values())))
            refs[ref] = paired(data[ref], data[rc["ours"]], mc["direction"], ref, "Ours")
            refs[ref]["ref_mean"] = _r(means[ref])
        res["ours_minus_reference"] = refs
        rows[row] = res
        print(f"  {name:5s} {row:12s} Ours {means[rc['ours']]:.4f} rival {rival} {means[rival]:.4f} "
              f"d {res['ours_minus_rival']['mean']:+.5f} {res['ours_minus_rival']['ci']} -> {res['ours_minus_rival']['better']}")
    return {"label": rc["label"], "root": rc["root"], "rows": rows}


def recount(regimes: dict, cfg: dict) -> dict:
    """Counts of separated cells, prediction rows and coherence rows (config coherence_rows)."""
    pred_rows = [r for r in cfg["diagnosis_rows"] if r not in cfg["coherence_rows"]]
    out = {}
    for grp, rows in (("prediction", pred_rows), ("coherence", cfg["coherence_rows"])):
        c = {"cells": 0, "ours_better_separated": 0, "rival_better_separated": 0, "not_separated": 0,
             "rival_better_separated_frozen_or_plain": 0, "cells_by_regime": {}}
        for rn, reg in regimes.items():
            for row in rows:
                cell = reg["rows"][row]
                b = cell["ours_minus_rival"]["better"]
                c["cells"] += 1
                if b == "Ours":
                    c["ours_better_separated"] += 1
                elif b == "rival":
                    c["rival_better_separated"] += 1
                    c["rival_better_separated_frozen_or_plain"] += cell["rival"] in cfg["fixed_references"]
                else:
                    c["not_separated"] += 1
                c["cells_by_regime"].setdefault(rn, {})[row] = b
        out[grp] = c
    return out


def unseen_part(cfg: dict, bases: dict) -> dict:
    uc = cfg["unseen"]
    base = bases[uc["base"]]
    pre = uc["arm_prefix"]
    fams = uc["families"]
    tol = cfg["check_tol_exact"]
    out = {"label": uc["label"], "seed1_subset": {}, "seed_contrasts": {}, "g15_baseline": {}}
    # seed 1, every method its root holds (config seed1_rows)
    for row, root in uc["seed1_rows"].items():
        mc = cfg["metrics"][row]
        data = {}
        for a in uc["ladder_order"]:
            if (base / root / mc["values"].format(arm=pre + a)).exists():
                data[a] = load_values(base, root, mc, pre + a, tol)
        ours = uc["ours"]
        if ours not in data:
            raise RuntimeError(f"unseen {row}: Ours not scored under {root}")
        means = {a: _r(np.mean(list(v.values()))) for a, v in data.items()}
        cand = {a: means[a] for a in uc["rivals"] if a in data}
        low = mc["direction"] == "lower"
        rival = (min if low else max)(cand, key=cand.get)
        vs = {a: paired(data[a], data[ours], mc["direction"], a, "Ours") for a in data if a != ours}
        out["seed1_subset"][row] = {"root": root, "direction": mc["direction"], "means": means,
                                    "not_scored": [a for a in uc["ladder_order"] if a not in data],
                                    "rival": rival, "ours_minus_method": vs}
        print(f"  unseen {row:12s} n={vs[rival]['n_clips']} rival {rival}: d {vs[rival]['mean']:+.5f} "
              f"{vs[rival]['ci']} -> {vs[rival]['better']}")
    # over seeds (config seed_rows)
    loaded = {}
    for row, root in uc["seed_rows"].items():
        mc = cfg["metrics"][row]
        data = {}
        for fam in fams.values():
            for a in fam:
                if (base / root / mc["values"].format(arm=pre + a)).exists():
                    data[a] = load_values(base, root, mc, pre + a, tol)
        loaded[row] = (root, data)

    def contrast(item: dict, row: str) -> dict:
        root, data = loaded[row]
        fa, fb = item["pair"].split(":")
        missing = [x for x in fams[fa][:item["seeds"]] + fams[fb][:item["seeds"]] if x not in data]
        if missing:
            return {"status": "not scored", "missing": missing, "root": root}
        d, keys, ap = seed_matrix(fams[fa], fams[fb], data, item["seeds"])
        res = seed_analysis(d, keys, ap, cfg["max_seeds_searched"], cfg["sd_interval_level"])
        res["root"] = root
        res["delta"] = f"{fb} minus {fa}"
        return res

    for item in uc["seed_contrasts"]:
        out["seed_contrasts"][contrast_key(item)] = {row: contrast(item, row) for row in uc["seed_rows"]}
    for item in uc["g15_contrasts"]:
        out["g15_baseline"][contrast_key(item)] = {row: contrast(item, row) for row in uc["g15_rows"]}
    return out


def contrast_key(item: dict) -> str:
    return f"{item['pair']} ({item['seeds']} seeds)"


def g15_ten_k(cfg: dict, bases: dict) -> dict:
    """RAW minus the frozen backbone (seed 1) on the coherence rows of the 10k test clips: the gaps the fix of G15 is
    meant to shrink (pass rule ii), each with its video-clustered interval."""
    out = {}
    ref = cfg["g15_reference"]
    tol = cfg["check_tol_exact"]
    for rn in cfg["g15_regimes"]:
        rc = cfg["regimes"][rn]
        base = bases[rc["base"]]
        rows = {}
        for row in cfg["coherence_rows"]:
            mc = cfg["metrics"][row]
            fz = load_values(base, rc["root"], mc, rc["arm_prefix"] + ref, tol)
            raw = load_values(base, rc["root"], mc, rc["arm_prefix"] + rc["raw"], tol)
            rows[row] = paired(fz, raw, mc["direction"], ref, "RAW")
        out[rn] = {"label": rc["label"], "rows": rows,
                   "rows_reference_better_separated": sum(r["better"] == ref for r in rows.values()),
                   "rows_raw_better_separated": sum(r["better"] == "RAW" for r in rows.values()),
                   "rows_not_separated": sum(r["better"] == "not separated" for r in rows.values())}
    return out


# ------------------------------------------------------------------------------------------------ part 5
def scene_part(cfg: dict, bases: dict, a) -> dict:
    uc, sc = cfg["unseen"], cfg["scene"]
    base = bases[uc["base"]]
    pre = uc["arm_prefix"]
    fa, fb = sc["pair"].split(":")
    fam_a, fam_b = uc["families"][fa][:sc["seeds"]], uc["families"][fb][:sc["seeds"]]
    data = {}
    for row in sc["rows"]:
        root = uc["seed_rows"][row]
        data[row] = {x: load_values(base, root, cfg["metrics"][row], pre + x, cfg["check_tol_exact"])
                     for x in fam_a + fam_b}
    key_sets = [set(t) for per in data.values() for t in per.values()]
    keys = sorted(set.intersection(*key_sets))
    if len(set.union(*key_sets)) != len(keys):
        raise RuntimeError("arms or metrics disagree on the unseen-video clips")
    tags = {f"{r['section']}/{r['video_id']}/{r['source_file']}": r for r in json.loads(a.tags.read_text())}
    seg = json.loads(a.segments.read_text())
    if any(k not in tags or k not in seg for k in keys):
        raise RuntimeError("some unseen-video clips lack a tag or segment record")
    z = np.load(a.clip_axes, allow_pickle=False)
    pos = {str(k): i for i, k in enumerate(z["keys"])}
    axes = {"occluded_share": {k: float(z["occluded_share"][pos[k]]) for k in keys},
            "dominant_group": {k: str(z["dominant_group"][pos[k]]) for k in keys}}
    with open(a.clips_csv, newline="") as f:
        manifest = {r["clip_key"]: r for r in csv.DictReader(f)}
    if any(k not in manifest or manifest[k]["base_video_id"] != _extract_video_id(k) for k in keys):
        raise RuntimeError("an unseen-video clip is missing from the release manifest or its video id differs")
    labels, rules = split_labels(keys, tags, seg, axes, json.loads(a.density_split_json.read_text()),
                                 json.loads(a.density_count_json.read_text()), cfg["occlusion_quantile_bins"])
    published = json.loads(a.scene_json.read_text())["splits"]
    vids = np.array([_extract_video_id(k) for k in keys])
    bins = []
    for split in sc["splits"]:
        order = bin_order(split, labels[split], rules)
        lab = np.array(labels[split], dtype=object)
        for b in order:
            m = lab == b
            nv = int(len(np.unique(vids[m])))
            pub = published[split]["bins"][b]
            if (pub["n_clips"], pub["n_videos"]) != (int(m.sum()), nv):
                raise RuntimeError(f"{split}/{b}: {int(m.sum())} clips, {nv} videos vs published {pub}")
            bins.append((split, b, m, nv))
    deltas = {row: np.stack([[data[row][y][k] - data[row][x][k] for k in keys] for x, y in zip(fam_a, fam_b)])
              for row in sc["rows"]}
    out = {"pair": f"{fb} minus {fa}", "seeds": sc["seeds"], "arms_a": fam_a, "arms_b": fam_b, "n_clips": len(keys),
           "n_videos": int(len(np.unique(vids))), "min_videos_per_bin": cfg["min_videos_per_bin"],
           "fdr_q": cfg["fdr_q"], "bins": []}
    tq = {}
    for split, b, m, nv in bins:
        kb = [k for k, mm in zip(keys, m) if mm]
        rec = {"split": split, "bin": b, "n_clips": int(m.sum()), "n_videos": nv,
               "tested": nv >= cfg["min_videos_per_bin"], "rows": {}}
        for row in sc["rows"]:
            d = deltas[row][:, m]
            sm = d.mean(axis=1)
            s = len(sm)
            tq.setdefault(s, float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, s - 1)))
            sd = float(sm.std(ddof=1))
            r = {"per_seed_means": [_r(x) for x in sm], "mean": _r(sm.mean()), "seed_sd": _r(sd),
                 "t_interval": [_r(sm.mean() - tq[s] * sd / np.sqrt(s)), _r(sm.mean() + tq[s] * sd / np.sqrt(s))],
                 "t_test_p": _sig(2 * stats.t.sf(abs(sm.mean()) / (sd / np.sqrt(s)), s - 1)),
                 "sign_agreement": int(np.sum(np.sign(sm) == np.sign(sm.mean())))}
            if rec["tested"]:
                vb = video_boot(d[0], kb)
                r["seed1"] = {"mean": vb["mean"], "video_clustered": vb["ci"], "p": vb["p_video_bootstrap"]}
            rec["rows"][row] = r
        out["bins"].append(rec)
    tested = [i for i, r in enumerate(out["bins"]) if r["tested"]]
    out["n_bins"] = len(out["bins"])
    out["n_tested_bins"] = len(tested)
    summary = {}
    all_t, all_v = [], []
    for row in sc["rows"]:
        pt = [out["bins"][i]["rows"][row]["t_test_p"] for i in tested]
        pv = [out["bins"][i]["rows"][row]["seed1"]["p"] for i in tested]
        qt, qv = bh(pt), bh(pv)
        for j, i in enumerate(tested):
            out["bins"][i]["rows"][row]["q_bh_seeds"] = _sig(qt[j])
            out["bins"][i]["rows"][row]["seed1"]["q_bh"] = _sig(qv[j])
        means = [out["bins"][i]["rows"][row]["mean"] for i in tested]
        summary[row] = {"bins_positive_mean": int(np.sum(np.array(means) > 0)),
                        "bins_negative_mean": int(np.sum(np.array(means) < 0)),
                        "bins_all_seeds_same_sign": int(sum(out["bins"][i]["rows"][row]["sign_agreement"] == sc["seeds"]
                                                            for i in tested)),
                        "bins_q_below_fdr_seeds": int(np.sum(np.array(qt) < cfg["fdr_q"])),
                        "bins_q_below_fdr_seed1_video": int(np.sum(np.array(qv) < cfg["fdr_q"]))}
        all_t += pt
        all_v += pv
    out["summary_over_tested_bins"] = summary
    out["all_rows_jointly"] = {"tests": len(all_t), "q_below_fdr_seeds": int(np.sum(np.array(bh(all_t)) < cfg["fdr_q"])),
                               "q_below_fdr_seed1_video": int(np.sum(np.array(bh(all_v)) < cfg["fdr_q"]))}
    out["bin_rules"] = rules
    out["caveats"] = ["bins of different splits overlap (every clip sits in one bin of each split), so the tests are "
                      "not independent; Benjamini-Hochberg holds under positive dependence",
                      "exploratory: the splits were fixed before the results were read, the bins were not "
                      "preregistered as tests", "the seed-1 video interval is a statement about one trained pair"]
    return out


# ------------------------------------------------------------------------------------------------ part 6
def projections_part(cfg: dict, results: Path) -> dict:
    pc = cfg["projections"]
    m13 = json.loads((results / pc["m1_three_seed"]).read_text())
    m15 = json.loads((results / pc["m1_five_seed"]).read_text())
    out = {}
    for label, fname in pc["files"].items():
        j = json.loads((results / fname).read_text())
        rec = {"file": fname, "seed_reference": j["seed_reference"], "rows": {}}
        for row in pc["rows"]:
            for pair, p in j["metrics"][row]["pairs"].items():
                ref = p.get("seed_reference_1B10k") if isinstance(p, dict) else None
                if not ref or "seed_sd_of_delta" not in ref:
                    continue
                src = m13["metrics"][row]["pairs"][pair]
                if abs(src["seed_level"]["sd"] - ref["seed_sd_of_delta"]) > cfg["check_tol_exact"]:
                    raise RuntimeError(f"{label} {row} {pair}: borrowed SD {ref['seed_sd_of_delta']} is not the "
                                       f"3-seed M1 value {src['seed_level']['sd']}")
                vid = p.get("video_clustered_source_id", {}).get("ci") or p["video_clustered"]
                vid_se = (vid[1] - vid[0]) / 2 / Z
                dm = p["delta_mean"]
                df = src["seed_level"]["df"]
                sd = src["seed_level"]["sd"]
                q = stats.chi2.ppf([(1 - cfg["sd_interval_level"]) / 2, 1 - (1 - cfg["sd_interval_level"]) / 2], df)
                variants = {"printed (3-seed SD)": sd, "3-seed SD, chi-square low": sd * np.sqrt(df / q[1]),
                            "3-seed SD, chi-square high": sd * np.sqrt(df / q[0])}
                if pair in m15["metrics"][row]["pairs"] and m15["metrics"][row]["pairs"][pair]["seed_level"]["df"] > df:
                    variants["5-seed SD"] = m15["metrics"][row]["pairs"][pair]["seed_level"]["sd"]
                sens = {}
                for name, s_ in variants.items():
                    half = Z * np.sqrt(vid_se ** 2 + s_ ** 2)
                    lo, hi = dm - half, dm + half
                    sens[name] = {"seed_sd": _r(s_), "interval": [_r(lo), _r(hi)],
                                  "excludes_zero": bool(lo > 0 or hi < 0)}
                rec["rows"][f"{row} {pair}"] = {
                    "contrast_at_scale": p["delta"], "seed_term_from": f"1B 10k unseen videos, {pair} "
                    f"({src['delta']}), {df + 1} seeds, {pc['m1_three_seed']}",
                    "same_contrast": True, "delta_mean": dm, "video_interval": vid,
                    "n_videos": p.get("video_clustered_source_id", {}).get("n_videos") or p["n_videos"],
                    "printed_projection": ref["projected_interval_with_seed_term"], "sensitivity": sens,
                    "verdict_stable": len({v["excludes_zero"] for v in sens.values()}) == 1}
        out[label] = rec
    out["label"] = ("sensitivity check: the seed term is not measured at 2B or 115k (one seed per method); it is "
                    "borrowed from the same contrast at 1B 10k on unseen videos and assumed to carry over")
    return out


# ------------------------------------------------------------------------------------------------ tables
def _f(x, nd):
    s = f"{x:.{nd}f}"
    return s.replace("-", "$-$")


def _ci3(ci):
    lo, hi = (1000 * ci[0], 1000 * ci[1])
    sgn = (lambda v: ("+" if v >= 0 else "$-$") + f"{abs(v):.2f}")
    return f"[{sgn(lo)}, {sgn(hi)}]"


def write_ladder_tex(path: Path, res: dict, cfg: dict) -> None:
    uc = cfg["unseen"]
    u = res["part1_unseen"]
    s1 = u["seed1_subset"]
    cols = [(c["row"], c["header"], c["decimals"]) for c in uc["table_columns"]]
    ours = uc["ours"]

    def best_set(vals: dict, direction: str, nd: int) -> set:
        printed = {a: round(v, nd) for a, v in vals.items() if v is not None}
        tgt = (min if direction == "lower" else max)(printed.values())
        return {a for a, v in printed.items() if v == tgt}

    # every method takes two lines: its mean, then (full size, no \scriptsize) the interval of Ours minus it
    lines = []
    bold = {c: best_set({a: s1[c]["means"].get(a) for a in uc["ladder_order"]}, s1[c]["direction"], nd)
            for c, _, nd in cols}
    for a in uc["ladder_order"]:
        cells, ivs = [], []
        for c, _, nd in cols:
            if a not in s1[c]["means"]:
                cells.append("$\\cdot$")
                ivs.append("")
                continue
            v = _f(s1[c]["means"][a], nd)
            cells.append(f"\\textbf{{{v}}}" if a in bold[c] else v)
            if a != ours:
                pr = s1[c]["ours_minus_method"][a]
                ivs.append(_ci3(pr["ci"]) + ("" if pr["excludes_zero"] else "$^{\\circ}$"))
            else:
                ivs.append("")
        lines.append(f"{uc['names'][a]} & " + " & ".join(cells) + " \\\\")
        if any(ivs):
            lines.append(" & " + " & ".join(ivs) + " \\\\[1pt]")
    # over seeds: family means (clip-weighted) and the seeds-and-videos-random interval of Ours minus the family
    sc = u["seed_contrasts"]
    fm = res["_family_means"]
    fam_rows = [(it["family"], contrast_key(it["contrast"]) if it["contrast"] else None)
                for it in uc["ladder_lower_block"]]
    fbold = {c: best_set({f: fm[c].get(f) for f, _ in fam_rows}, s1[c]["direction"], nd)
             for c, _, nd in cols if fm[c]}
    seed_lines = []
    for fam, key in fam_rows:
        cells, ivs = [], []
        for c, _, nd in cols:
            if fam not in fm[c]:
                cells.append("$\\cdot$")
                ivs.append("")
                continue
            v = _f(fm[c][fam], nd)
            cells.append(f"\\textbf{{{v}}}" if fam in fbold[c] else v)
            if key is not None:
                comp = sc[key][c]["components"]
                ivs.append(_ci3(comp["ci_seeds_and_videos_random"]) + ("" if comp["ci_excludes_zero"] else "$^{\\circ}$"))
            else:
                ivs.append("")
        seed_lines.append(f"{fam}, mean & " + " & ".join(cells) + " \\\\")
        if any(ivs):
            seed_lines.append(" & " + " & ".join(ivs) + " \\\\[1pt]")
    rc = res["part1_recount"]
    coh, pre = rc["coherence"], rc["prediction"]
    # the printed counts stay in the results JSON as a cross-check; the caption, which a reader of the paper sees,
    # gives the recount only (owner Mon Dec 28 2026: no draft notes in the arXiv copy)
    un = res["part1_unseen_counts"]
    # clip and video counts per column, from the results (upper block: Ours against its rival; lower block: the
    # first contrast of the lower block)
    n_up = {c: s1[c]["ours_minus_method"][s1[c]["rival"]] for c, _, _ in cols}
    first = next(k for _, k in fam_rows if k)
    n_lo = {c: sc[first][c] for c, _, _ in cols}
    # no semicolons or double hyphens in captions: the paper style gate (ai_signature_gate) refuses both
    up_txt = ", ".join(f"{h} ({n_up[c]['n_clips']:,} clips, {n_up[c]['n_videos']} videos)" for c, h, _ in cols)
    lo_txt = ", ".join(f"{h} ({n_lo[c]['n_clips']:,} clips)" for c, h, _ in cols)
    fam_txt = ", ".join(f"{it['family']} {it['seeds']}" for it in uc["ladder_lower_block"])
    pair_txt = ", ".join(f"{it['family']} against Ours seeds 1 to {it['contrast']['seeds']}"
                         for it in uc["ladder_lower_block"] if it["contrast"])
    cap = (f"1B models on unseen videos, every method scored the same way. Upper block: seed 1, {up_txt}. "
           f"Motion cosine on encoder features only. $\\cdot$: not scored. Lower block: means over seeds ({fam_txt}), "
           f"with intervals that pair {pair_txt}, a one-run family held fixed against each seed, {lo_txt}. "
           f"Second line of each method: 95\\% interval of Ours minus that method in units "
           f"of $10^{{-3}}$, source videos resampled (upper block) or seeds and videos both random, two-way "
           f"random-effects model with Satterthwaite df (lower block). $^{{\\circ}}$: interval includes "
           f"zero. Recount of the diagnosis table on the same kind of paired interval: in the "
           f"{coh['cells']} temporal coherence and semantics cells the rival is better with an interval that excludes "
           f"zero in {coh['rival_better_separated']}, "
           f"{coh['rival_better_separated_frozen_or_plain']} of them the frozen backbone or plain continued "
           f"pretraining, and {coh['not_separated']} are not separated. In the "
           f"{pre['cells']} prediction cells Ours is better in {pre['ours_better_separated']}, the rival in "
           f"{pre['rival_better_separated']}. On unseen videos Ours is separated from its strongest rival in "
           f"{un['separated']} of {un['cells']} scored diagnostics (Ours better in {un['ours_better']}, the rival in "
           f"{un['rival_better']}). The other {len(cfg['diagnosis_rows']) - un['cells']} diagnostics of the "
           f"diagnosis table are not scored on unseen videos. Bold: best of each block in each column.")
    tex = ["% tab_ladder_n36.tex: GENERATED by src/utils/stats_reanalysis.py (plan row N36); do not edit by hand.",
           f"% Values: {path.parent.parent.name}/results/stats_reanalysis_1B10k_heldout.json (part1_unseen, part1_recount).",
           "\\begin{table*}[t]", f"\\caption{{{cap}}}", "\\label{tab:laddernthirtysix}",
           "\\centering\\small\\setlength{\\tabcolsep}{4pt}",
           "% bold: the best mean of each block in each column (lowest for a down arrow, highest for an up arrow)",
           "\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
           "Method & " + " & ".join(h for _, h, _ in cols) + " \\\\", "\\midrule"]
    tex += lines + ["\\midrule"] + seed_lines
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(tex))


def write_scene_tex(path: Path, sp: dict, cfg: dict) -> None:
    sc = cfg["scene"]
    cols = [(r, sc["table_headers"][r], cfg["metrics"][r]["direction"]) for r in sc["rows"]]
    tested = [b for b in sp["bins"] if b["tested"]]
    best = {}
    for c, _, d in cols:
        vals = [round(1000 * b["rows"][c]["mean"], 2) for b in tested]
        best[c] = (min if d == "lower" else max)(vals)
        best[c + "_q"] = min(round(b["rows"][c]["q_bh_seeds"], 3) for b in tested)
    best["clips"] = max(b["n_clips"] for b in tested)
    best["vid"] = max(b["n_videos"] for b in tested)
    lines, prev = [], None
    for b in tested:
        grp = sc["split_names"][b["split"]] if b["split"] != prev else ""
        if b["split"] != prev and prev is not None:
            lines.append("\\addlinespace[1pt]")
        prev = b["split"]
        name = b["bin"].replace("_", " ").replace("+", ", ")
        name = name[:1].upper() + name[1:]
        cells = [grp, name,
                 (f"\\textbf{{{b['n_clips']:,}}}" if b["n_clips"] == best["clips"] else f"{b['n_clips']:,}"),
                 (f"\\textbf{{{b['n_videos']}}}" if b["n_videos"] == best["vid"] else f"{b['n_videos']}")]
        for c, _, d in cols:
            r = b["rows"][c]
            v = round(1000 * r["mean"], 2)
            s = ("+" if v >= 0 else "$-$") + f"{abs(v):.2f}"
            cells.append(f"\\textbf{{{s}}}" if v == best[c] else s)
            qv = round(r["q_bh_seeds"], 3)
            qs = f"{qv:.3f}"
            cells.append(f"\\textbf{{{qs}}}" if qv == best[c + "_q"] else qs)
        lines.append(" & ".join(cells) + " \\\\")
    sm = sp["summary_over_tested_bins"]
    cap = (f"FactorJEPA minus RAW on unseen videos by scene, all {sp['n_tested_bins']} bins with at least "
           f"{sp['min_videos_per_bin']} source videos (of {sp['n_bins']}, 1B, 10k, {sp['n_clips']:,} clips from "
           f"{sp['n_videos']} videos). Clips and Vid.: the bin's denominators. Gap: mean over {sp['seeds']} seed "
           f"pairs, units of $10^{{-3}}$. q: Benjamini-Hochberg adjusted p value of a t test over the {sp['seeds']} "
           f"seed pairs (df {sp['seeds'] - 1}) across the {sp['n_tested_bins']} bins of each column. Bins of "
           f"different splits share clips, so the tests are not independent and the bins are not replications. "
           f"Bins with q below {sp['fdr_q']}: " +
           ", ".join(f"{cfg['metrics'][c]['label']} {sm[c]['bins_q_below_fdr_seeds']}" for c, _, _ in cols) +
           ". Bold: the largest denominators, the gap most in FactorJEPA's favour and the smallest q in each column.")
    head = ("Split & Bin & Clips$\\uparrow$ & Vid.$\\uparrow$ & " +
            " & ".join(f"{h} & q$\\downarrow$" for _, h, _ in cols) + " \\\\")
    tex = ["% tab_scene43_fdr.tex: GENERATED by src/utils/stats_reanalysis.py (plan row N36); do not edit by hand.",
           f"% Values: {path.parent.parent.name}/results/stats_reanalysis_1B10k_heldout.json (part5_scene).",
           "\\begin{table*}[!ht]", f"\\caption{{{cap}}}", "\\label{tab:scenefdr}",
           "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
           "% bold: per column, the largest denominators, the gap most in FactorJEPA's favour and the smallest q",
           "\\begin{tabular}{ll" + "r" * (2 + 2 * len(cols)) + "}", "\\toprule",
           head, "\\midrule"] + lines + ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(tex))


# ------------------------------------------------------------------------------------------------ main
def printed_counts(path: Path) -> dict:
    """The diagnosis table's printed coherence counts, read from the generated numbers file."""
    txt = path.read_text()
    out = {}
    for name, macro in (("cells", "nIcCohCells"), ("rival", "nIcCohRival"), ("frozen_plain", "nIcCohFrozenPlain")):
        m = re.search(r"\\newcommand\{\\" + macro + r"\}\{(\d+)\}", txt)
        if not m:
            raise RuntimeError(f"{macro} not found in {path}")
        out[name] = int(m.group(1))
    return out


def cmd_fetch(a) -> None:
    cfg = yaml.safe_load(a.config.read_text())
    repo = get_pipeline_config()["hf_repos"][cfg["hf_repo_key"]]
    pats, required = [], set()
    for rc in cfg["regimes"].values():
        if rc["base"] != "hf":
            continue
        need = [rc["ours"]] + rc["rivals"] + ([rc["raw"]] if rc["raw"] else [])
        arms = sorted(set(need + cfg["fixed_references"]))
        for mname in cfg["diagnosis_rows"]:
            if mname == cfg["motion_row"]:
                continue
            mc = cfg["metrics"][mname]
            for arm in arms:
                for fld in ("values", "keys") + (("check",) if "check" in mc else ()):
                    p = f"{rc['root']}/{mc[fld].format(arm=rc['arm_prefix'] + arm)}"
                    pats.append(p)
                    if arm in need:
                        required.add(p)
    print(f"fetch: {len(set(pats))} files from {repo} into {a.dest}")
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(a.dest), allow_patterns=sorted(set(pats)))
    missing = sorted(p for p in required if not (a.dest / p).exists())
    if missing:
        raise RuntimeError(f"{len(missing)} required files (Ours, rivals, RAW) did not arrive, e.g. {missing[:3]}")
    absent = sorted(p for p in set(pats) - required if not (a.dest / p).exists())
    print(f"fetch: every required file present; {len(absent)} optional reference files are not on HF "
          f"(a fixed reference not scored at that scale), e.g. {absent[:2]}")


def cmd_run(a) -> None:
    t0 = time.time()
    cfg = yaml.safe_load(a.config.read_text())
    bases = {}
    for b in a.base:
        k, v = b.split("=", 1)
        bases[k] = Path(v)
    diag13 = json.loads(a.diag13_json.read_text())
    motion = json.loads(a.motion_json.read_text())
    res = {"what": "N36 statistics re-analysis (src/utils/stats_reanalysis.py)",
           "built": time.strftime("%a %b %d %Y %H:%M %Z"),
           "config": str(a.config), "bases": {k: str(v) for k, v in bases.items()},
           "bootstrap": {"n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "seed": _DEFAULT_SEED,
                         "video": "whole source videos resampled, percentile interval (utils.paired_ladder draws); "
                                  "p = 2 min(P*(boot<=0), P*(boot>=0)) with the +1 correction"}}
    print("part 1: diagnosis table recount")
    regimes = {n: diag_regime(n, rc, cfg, bases, diag13, motion) for n, rc in cfg["regimes"].items()}
    res["part1_diagnosis"] = regimes
    res["part1_recount"] = recount(regimes, cfg)
    res["part1_printed_counts"] = printed_counts(a.printed_numbers)
    print("part 1: unseen-video column")
    res["part1_unseen"] = unseen_part(cfg, bases)
    s1 = res["part1_unseen"]["seed1_subset"]
    res["part1_unseen_counts"] = {"cells": len(s1), "separated": sum(
        s1[r]["ours_minus_method"][s1[r]["rival"]]["excludes_zero"] for r in s1),
        "ours_better": sum(s1[r]["ours_minus_method"][s1[r]["rival"]]["better"] == "Ours" for r in s1),
        "rival_better": sum(s1[r]["ours_minus_method"][s1[r]["rival"]]["better"] not in ("Ours", "not separated")
                            for r in s1)}
    # family means over seeds per column (for the ladder table's lower block)
    uc = cfg["unseen"]
    sc = res["part1_unseen"]["seed_contrasts"]
    base = bases[uc["base"]]
    fm = {c: {} for c in uc["seed_rows"]}
    for c, root in uc["seed_rows"].items():
        keyset = None
        for it in uc["ladder_lower_block"]:
            arms = uc["families"][it["family"]][:it["seeds"]]
            if len(arms) != it["seeds"]:
                raise RuntimeError(f"family {it['family']} has {len(arms)} runs, the lower block asks for {it['seeds']}")
            vals = [load_values(base, root, cfg["metrics"][c], uc["arm_prefix"] + x, cfg["check_tol_exact"])
                    for x in arms]
            ks = sorted(set.intersection(*[set(v) for v in vals]))
            keyset = ks if keyset is None else keyset
            if ks != keyset:
                raise RuntimeError(f"{c}: family {it['family']} covers different clips")
            fm[c][it["family"]] = float(np.mean([np.mean([v[k] for k in ks]) for v in vals]))
    res["_family_means"] = fm
    res["part1_family_means_over_seeds"] = {c: {k: _r(v) for k, v in d.items()} for c, d in fm.items()}
    print("part 1: G15 pass-rule baseline on the 10k test clips")
    res["part1_g15_baseline_10k"] = g15_ten_k(cfg, bases)
    print("parts 2 to 4: seeds, components, seeds needed")
    m1 = {}
    for item in cfg["m1"]["contrasts"]:
        ck = contrast_key(item)
        if ck not in sc:
            raise RuntimeError(f"m1 contrast {ck} is not among unseen.seed_contrasts")
        m1[ck + (", as printed" if item["printed"] else "")] = {r: sc[ck][r] for r in cfg["m1"]["rows"]}
    res["part2_to_4_m1"] = m1
    res["part4_estimator"] = {
        "estimator": "ANOVA (method of moments) estimator of a two-way random-effects model without replication, "
                     "seeds x source videos, both random; one value per cell = the mean gap of that video's clips "
                     "for that seed (utils.variance_split.cell_table, anova_components)",
        "weighting": "every source video weighs the same in the components and in the anova grand mean; the printed "
                     "gap and seed SD weigh every clip the same (seed mean over clips); videos hold unequal clip "
                     "counts (see weighting.clips_per_video), so the two means differ slightly",
        "clip_noise": "clip noise inside a cell is not separated: it sits in the seed x video term, divided by the "
                      "video's clip count, so that term is heteroscedastic across videos",
        "truncation": "a negative component estimate is set to zero and listed under components.truncated",
        "uncertainty": "Satterthwaite df for the interval of the grand mean; for each component a chi-square "
                       "interval on its mean square (df seeds-1, videos-1, (seeds-1)(videos-1)) minus the residual "
                       "mean square, divided by the other factor's count (a Tukey-Williams type interval; approximate "
                       "because cells are means of unequal clip counts); the seed share range follows from the seed "
                       "component's range with the other two fixed",
        "balance": "complete and balanced in seeds x videos: every seed is scored on the same clips"}
    print("part 5: scene bins with FDR")
    res["part5_scene"] = scene_part(cfg, bases, a)
    print("part 6: projections")
    res["part6_projections"] = projections_part(cfg, a.results_dir)
    res["seconds"] = round(time.time() - t0, 1)
    write_ladder_tex(a.tab_ladder, res, cfg)
    write_scene_tex(a.tab_scene, res["part5_scene"], cfg)
    res.pop("_family_means")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {a.out}, {a.tab_ladder}, {a.tab_scene} ({res['seconds']} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the 10k-test and 115k per-clip arrays named by the config")
    f.add_argument("--config", required=True, type=Path)
    f.add_argument("--dest", required=True, type=Path)
    r = sub.add_parser("run", help="the analysis")
    r.add_argument("--config", required=True, type=Path)
    r.add_argument("--base", action="append", required=True, help="NAME=DIR for each base the config names")
    r.add_argument("--diag13-json", required=True, type=Path)
    r.add_argument("--motion-json", required=True, type=Path)
    r.add_argument("--printed-numbers", required=True, type=Path)
    r.add_argument("--results-dir", required=True, type=Path)
    r.add_argument("--scene-json", required=True, type=Path)
    r.add_argument("--tags", required=True, type=Path)
    r.add_argument("--segments", required=True, type=Path)
    r.add_argument("--clip-axes", required=True, type=Path)
    r.add_argument("--clips-csv", required=True, type=Path)
    r.add_argument("--density-split-json", required=True, type=Path)
    r.add_argument("--density-count-json", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--tab-ladder", required=True, type=Path)
    r.add_argument("--tab-scene", required=True, type=Path)
    a = ap.parse_args()
    cmd_fetch(a) if a.cmd == "fetch" else cmd_run(a)


if __name__ == "__main__":
    main()
