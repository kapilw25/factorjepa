"""N3 scene breakdown: paired differences between training recipes split by city, capture mode, density, occlusion
and road-user type, on saved per-clip eval arrays (CPU only, no GPU recompute).

Built Thu Dec 3 2026 for plan row N3 (overleaf/TODOs.md; reviewer concerns 3 and 4: density on 2 of 5 axes, no failure
analysis by scene type). For each pair A:B of recipe families (delta = B minus A, per clip, matched by clip key; same
convention as utils.paired_ladder) and each metric, the held-out clips are split by:
  city, tier, capture_mode, scene_type       tags.json fields city, tier, tour_type, scene_type (VLM scene tag)
  crowd_density, traffic_density             VLM tag levels with the bin rule of utils.density_split, using the
                                             min_clips / min_videos recorded in --density-split-json; the bins must
                                             come out identical to the ones recorded there (checked)
  n_agents, agent_pixel_ratio                equal-probability quantile bins of utils.density_count_split
                                             (quantile_bins on segments.json), n_bins and edges checked against
                                             --density-count-json
  occlusion                                  occluded_share of utils.density_axes (--clip-axes): clips with no agent,
                                             clips with no occluded agent, then --occlusion-quantile-bins
                                             equal-probability bins of the positive values
  road_user_type                             dominant shared road-user group of utils.density_axes (--clip-axes)
All bin rules are fixed before results are read and recorded in the output.

Per bin: n clips, n source videos, and the seed-1 mean difference with its clip-level BCa interval
(utils.bootstrap.paired_bca) and video-clustered percentile interval (utils.paired_ladder.video_clustered_ci; whole
source videos resampled, the honest interval because clips of one video are correlated). A bin with fewer than
--min-videos-per-bin source videos is marked too_small and gets no verdict. When both families of a pair have the same
number (>1) of seeds, seeds paired by position: per-seed bin means, their mean (the 3-seed mean difference), a
t interval over seeds (df = seeds - 1, models resampled), and the video-clustered interval of the seed-averaged
per-clip difference (models fixed).
Heterogeneity across the eligible bins of a split: Wald chi-square test that all bin means are equal, with the
covariance of the bin means from a joint source-video bootstrap (bins may share videos); Holm adjustment over every
test in the file. n_resamples / ci_level / seed come from configs/pipeline.yaml via utils.bootstrap.
Source-video id = utils.action_labels._extract_video_id.

USAGE (1B 10k models on the video-disjoint held-out set):
  python -u src/utils/scene_breakdown.py \\
      --root outputs/heldout_video --arm-prefix vjepa_2_1_vitg_ \\
      --family FactorJEPA=surgical_3stage_DI_diheavy_encoder,surgical_3stage_DI_diheavy_seed2_encoder,surgical_3stage_DI_diheavy_seed3_encoder \\
      --family RAW=surgery_raw_encoder,surgery_raw_seed2_encoder,surgery_raw_seed3_encoder \\
      --family LoRA=peft_lora_encoder,peft_lora_seed2_encoder,peft_lora_seed3_encoder \\
      --family plain=pretrain_encoder \\
      --pairs RAW:FactorJEPA LoRA:FactorJEPA plain:FactorJEPA \\
      --metric future=probe_future_mse/{arm}/per_clip_mse.npy:probe_future_mse/{arm}/clip_keys.npy:lower \\
      --metric forward=predictor_temporal/{arm}/per_clip_causal.npy:predictor_temporal/{arm}/clip_keys_causal.npy:lower \\
      --metric maskratio=predictor_temporal/{arm}/per_clip_maskratio.npy:predictor_temporal/{arm}/clip_keys_maskratio.npy:lower \\
      --metric motion_cos=probe_motion_cos/{arm}/per_clip_motion_cos.npy:probe_motion_cos/{arm}/clip_keys_test.npy:higher \\
      --tags data/full_local/tags.json --taxonomy configs/tag_taxonomy.json \\
      --segments data/full_local/m10_sam_segment/segments.json --clips-csv src/hf_denseworld_115k/clips.csv \\
      --density-split-json overleaf/v4_AAAI_workshop/common/results/density_split_1B10k_heldout.json \\
      --density-count-json overleaf/v4_AAAI_workshop/common/results/density_count_1B10k_heldout.json \\
      --clip-axes data/full_local/density_axes/clip_axes.npz --occlusion-quantile-bins 2 \\
      --min-videos-per-bin 10 \\
      --out overleaf/v4_AAAI_workshop/common/results/scene_breakdown_1B10k_heldout.json \\
      --run-tag "vJEPA2.1 (1B), 10k, held-out videos" \\
      2>&1 | tee logs/scene_breakdown_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.density_count_split import quantile_bins  # noqa: E402
from utils.density_split import _kv, make_bins  # noqa: E402
from utils.paired_ladder import load_metric, video_clustered_ci  # noqa: E402


def _r(x) -> float:
    return round(float(x), 6)


def split_labels(keys: list, tags: dict, seg: dict, axes: dict, dsplit: dict, dcount: dict, occ_q: int) -> tuple:
    """{split: list of bin label per key} and {split: rule record}; every rule fixed before results are read."""
    labels, rules = {"all": ["all"] * len(keys)}, {"all": {"rule": "every held-out clip (reference row)"}}
    for split, field in (("city", "city"), ("tier", "tier"), ("capture_mode", "tour_type"),
                         ("scene_type", "scene_type")):
        labels[split] = [tags[k][field] for k in keys]
        rules[split] = {"rule": f"tags.json field {field}"}
    br = dsplit["bin_rule"]
    for field, fr in dsplit["fields"].items():
        level_of = {k: tags[k][field] for k in keys}
        bins = make_bins(fr["levels"], level_of, keys, br["min_clips"], br["min_videos"])
        recorded = [b["levels"] for b in fr["bins"]]
        if bins != recorded:
            raise RuntimeError(f"{field}: bins {bins} differ from the recorded density split bins {recorded}")
        name_of = {lv: "+".join(b) for b in bins for lv in b}
        labels[field] = [name_of[level_of[k]] for k in keys]
        rules[field] = {"rule": "utils.density_split.make_bins on the VLM tag levels (" + br["rule"] + ")",
                        "min_clips": br["min_clips"], "min_videos": br["min_videos"], "bins": bins}
    n_bins = dcount["bin_rule"]["n_bins"]
    for m, mr in dcount["measures"].items():
        x = np.array([float(seg[k][m]) for k in keys])
        idx, edges = quantile_bins(x, n_bins)
        if not np.allclose(np.round(edges, 6), mr["edges"], atol=1e-6):
            raise RuntimeError(f"{m}: recomputed edges {edges} differ from the recorded {mr['edges']}")
        labels[m] = [f"Q{i + 1}" for i in idx]
        rules[m] = {"rule": "utils.density_count_split.quantile_bins of segments.json " + m + " (" +
                    dcount["bin_rule"]["rule"] + ")", "n_bins": n_bins, "edges": [_r(e) for e in edges]}
    occ = np.array([axes["occluded_share"][k] for k in keys])
    lab = np.array(["no_agents"] * len(keys), dtype=object)
    lab[occ == 0] = "none_occluded"
    pos = np.isfinite(occ) & (occ > 0)
    q_idx, q_edges = quantile_bins(occ[pos], occ_q)
    lab[pos] = [f"occluded_Q{i + 1}" for i in q_idx]
    labels["occlusion"] = list(lab)
    rules["occlusion"] = {"rule": "utils.density_axes occluded_share: no_agents (undefined), none_occluded (exactly 0), "
                                  "then equal-probability quantile bins of the positive values (utils.density_count_"
                                  "split.quantile_bins)", "n_positive_bins": occ_q,
                          "positive_edges": [_r(e) for e in q_edges]}
    labels["road_user_type"] = [axes["dominant_group"][k] for k in keys]
    rules["road_user_type"] = {"rule": "utils.density_axes dominant_group: the shared road-user group with the most "
                                       "agents over the clip's anchor frames (ties: group order), none = no agent"}
    return labels, rules


def bin_order(split: str, labs: list, rules: dict) -> list:
    present = set(labs)
    if split in ("crowd_density", "traffic_density"):
        return ["+".join(b) for b in rules[split]["bins"]]
    if split in ("n_agents", "agent_pixel_ratio"):
        return [f"Q{i + 1}" for i in range(rules[split]["n_bins"])]
    if split == "occlusion":
        return [b for b in ["no_agents", "none_occluded"] +
                [f"occluded_Q{i + 1}" for i in range(rules[split]["n_positive_bins"])] if b in present]
    return sorted(present)


def wald_equal_means(d: np.ndarray, vid_idx: np.ndarray, n_vid: int, bin_idx: np.ndarray, elig: list,
                     W: np.ndarray) -> dict:
    """Wald test that the eligible bins' mean differences are equal; covariance from a joint video bootstrap."""
    k = len(elig)
    if k < 2:
        return {"eligible_bins": k, "note": "fewer than two eligible bins"}
    S = np.zeros((n_vid, k))
    C = np.zeros((n_vid, k))
    for j, b in enumerate(elig):
        m = bin_idx == b
        S[:, j] = np.bincount(vid_idx[m], weights=d[m], minlength=n_vid)
        C[:, j] = np.bincount(vid_idx[m], minlength=n_vid)
    point = S.sum(0) / C.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (W @ S) / (W @ C)
    ok = np.all(np.isfinite(draws), axis=1)
    cov = np.cov(draws[ok], rowvar=False)
    L = np.hstack([np.eye(k - 1), -np.ones((k - 1, 1))])
    diff = L @ point
    wald = float(diff @ np.linalg.solve(L @ cov @ L.T, diff))
    a = (1.0 - CI_LEVEL) / 2.0
    hi_j, lo_j = int(np.argmax(point)), int(np.argmin(point))
    rng_draws = draws[ok][:, hi_j] - draws[ok][:, lo_j]
    return {"eligible_bins": k, "wald_chi2": round(wald, 4), "df": k - 1,
            "p_value": float(f"{stats.chi2.sf(wald, k - 1):.4g}"), "n_valid_resamples": int(ok.sum()),
            "highest_bin_minus_lowest_bin": {"bins": [hi_j, lo_j], "value": _r(point[hi_j] - point[lo_j]),
                                             "ci_lo": _r(np.quantile(rng_draws, a)),
                                             "ci_hi": _r(np.quantile(rng_draws, 1 - a)),
                                             "note": "bins chosen after looking at the point estimates: descriptive"}}


def verdict(lo: float, hi: float, direction: str) -> str:
    if lo > 0:
        return "B worse" if direction == "lower" else "B better"
    if hi < 0:
        return "B better" if direction == "lower" else "B worse"
    return "not separable"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm-prefix", required=True)
    ap.add_argument("--family", action="append", required=True, help="NAME=arm_seed1,arm_seed2,... (seed order)")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B family names, delta = B - A")
    ap.add_argument("--metric", action="append", required=True, help="NAME=PERCLIP:KEYS:lower|higher")
    ap.add_argument("--tags", required=True, type=Path)
    ap.add_argument("--taxonomy", required=True, type=Path)
    ap.add_argument("--segments", required=True, type=Path)
    ap.add_argument("--clips-csv", required=True, type=Path, help="release manifest (checks the video clusters)")
    ap.add_argument("--density-split-json", required=True, type=Path)
    ap.add_argument("--density-count-json", required=True, type=Path)
    ap.add_argument("--clip-axes", required=True, type=Path, help="utils.density_axes per-clip table (.npz)")
    ap.add_argument("--occlusion-quantile-bins", required=True, type=int)
    ap.add_argument("--min-videos-per-bin", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--run-tag", required=True)
    a = ap.parse_args()

    fams = {}
    for f in a.family:
        name, arms = f.split("=", 1)
        fams[name] = arms.split(",")
    for p in a.pairs:
        x, y = p.split(":")
        if x not in fams or y not in fams:
            raise ValueError(f"pair {p} names a family not given with --family")
    metrics = _kv(a.metric, "--metric")
    for nm, spec in metrics.items():
        if spec.split(":")[2] not in ("lower", "higher"):
            raise ValueError(f"{nm}: direction must be lower or higher")
    tax = json.loads(a.taxonomy.read_text())
    if tax["scene_type"]["type"] != "single":
        raise ValueError("scene_type is not a single-valued tag field")

    data = {nm: {arm: load_metric(a.root, spec, a.arm_prefix + arm) for arms in fams.values() for arm in arms}
            for nm, spec in metrics.items()}
    key_sets = [set(t) for per in data.values() for t in per.values()]
    keys = sorted(set.intersection(*key_sets))
    if len(set.union(*key_sets)) != len(keys):
        raise RuntimeError(f"arms or metrics disagree on the clips: {len(set.union(*key_sets))} vs {len(keys)} shared")
    tags = {f"{r['section']}/{r['video_id']}/{r['source_file']}": r for r in json.loads(a.tags.read_text())}
    seg = json.loads(a.segments.read_text())
    lacking = [k for k in keys if k not in tags or k not in seg]
    if lacking:
        raise RuntimeError(f"{len(lacking)} eval clips lack a tag or segment record, e.g. {lacking[:3]}")
    z = np.load(a.clip_axes, allow_pickle=False)
    ax_keys = [str(k) for k in z["keys"]]
    pos = {k: i for i, k in enumerate(ax_keys)}
    if any(k not in pos for k in keys):
        raise RuntimeError("some eval clips are missing from --clip-axes")
    axes = {"occluded_share": {k: float(z["occluded_share"][pos[k]]) for k in keys},
            "dominant_group": {k: str(z["dominant_group"][pos[k]]) for k in keys}}
    dsplit = json.loads(a.density_split_json.read_text())
    dcount = json.loads(a.density_count_json.read_text())
    labels, rules = split_labels(keys, tags, seg, axes, dsplit, dcount, a.occlusion_quantile_bins)

    with open(a.clips_csv, newline="") as f:
        manifest = {r["clip_key"]: r for r in csv.DictReader(f)}
    split_ids = [k for k in keys if k not in manifest or manifest[k]["base_video_id"] != _extract_video_id(k)]
    if split_ids:
        raise RuntimeError(f"{len(split_ids)} eval clips are missing from {a.clips_csv} or belong to a chunked source "
                           f"video that _extract_video_id splits into per-clip ids, e.g. {split_ids[:3]}")
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, vid_idx = np.unique(vids, return_inverse=True)
    n_vid = len(uniq)
    rng = np.random.default_rng(_DEFAULT_SEED)
    W = np.zeros((N_BOOTSTRAP, n_vid))
    np.add.at(W, (np.broadcast_to(np.arange(N_BOOTSTRAP)[:, None], (N_BOOTSTRAP, n_vid)),
                  rng.integers(0, n_vid, (N_BOOTSTRAP, n_vid))), 1.0)
    tq = {}

    out = {"run_tag": a.run_tag, "root": str(a.root), "families": fams, "pairs_convention":
           "pair A:B -> delta = B minus A per clip; 'B better' means lower for lower-is-better metrics",
           "metrics": {nm: spec for nm, spec in metrics.items()}, "n_clips": len(keys), "n_videos": n_vid,
           "min_videos_per_bin": a.min_videos_per_bin,
           "bootstrap": {"n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "seed": _DEFAULT_SEED,
                         "clip": "utils.bootstrap.paired_bca (clips resampled, BCa)",
                         "video": "utils.paired_ladder.video_clustered_ci (source videos resampled, percentile)",
                         "seeds": "t interval over the per-seed bin means, df = seeds - 1"},
           "verdict_rule": "verdict from the seed-1 video-clustered interval; none for too_small bins",
           "bin_rules": rules, "splits": {}}
    tests = []
    for split, labs in labels.items():
        order = bin_order(split, labs, rules)
        bin_idx = np.array([order.index(x) for x in labs])
        sres = {"bins": {}, "pairs": {}}
        elig = []
        for j, b in enumerate(order):
            m = bin_idx == j
            nv = int(len(np.unique(vid_idx[m])))
            sres["bins"][b] = {"n_clips": int(m.sum()), "n_videos": nv, "too_small": nv < a.min_videos_per_bin}
            if nv >= a.min_videos_per_bin:
                elig.append(j)
        for p in a.pairs:
            fa, fb = p.split(":")
            sres["pairs"][p] = {}
            for nm in metrics:
                direction = metrics[nm].split(":")[2]
                per = data[nm]
                d1 = np.array([per[fams[fb][0]][k] - per[fams[fa][0]][k] for k in keys])
                multi = len(fams[fa]) == len(fams[fb]) and len(fams[fa]) > 1
                if multi:
                    ds = np.stack([[per[y][k] - per[x][k] for k in keys] for x, y in zip(fams[fa], fams[fb])])
                rows = {}
                for j, b in enumerate(order):
                    m = bin_idx == j
                    kb = [k for k, mm in zip(keys, m) if mm]
                    clip = paired_bca(d1[m])
                    vid = video_clustered_ci(d1[m], kb, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
                    small = sres["bins"][b]["too_small"]
                    row = {"seed1": {"mean": clip["mean"], "clip_bca": [clip["ci_lo"], clip["ci_hi"]],
                                     "video_clustered": [vid["ci_lo"], vid["ci_hi"]],
                                     "verdict": None if small else verdict(vid["ci_lo"], vid["ci_hi"], direction)}}
                    if multi:
                        sm = ds[:, m].mean(axis=1)
                        s = len(sm)
                        if s not in tq:
                            tq[s] = float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, s - 1))
                        half = tq[s] * sm.std(ddof=1) / np.sqrt(s)
                        vavg = video_clustered_ci(ds[:, m].mean(axis=0), kb, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
                        row["seeds"] = {"n_seeds": s, "per_seed_means": [_r(x) for x in sm], "mean": _r(sm.mean()),
                                        "t_interval_over_seeds": [_r(sm.mean() - half), _r(sm.mean() + half)],
                                        "video_clustered_seed_avg": [vavg["ci_lo"], vavg["ci_hi"]],
                                        "sign_agreement": int(np.sum(np.sign(sm) == np.sign(sm.mean())))}
                    rows[b] = row
                het = wald_equal_means(d1, vid_idx, n_vid, bin_idx, elig, W)
                if "highest_bin_minus_lowest_bin" in het:
                    hb = het["highest_bin_minus_lowest_bin"]
                    hb["bins"] = [order[elig[i]] for i in hb["bins"]]
                    tests.append((split, p, nm, het["p_value"]))
                sres["pairs"][p][nm] = {"direction": direction, "label": f"{fb} minus {fa}", "per_bin": rows,
                                        "heterogeneity_seed1": het}
                line = " ".join(
                    f"{b}={rows[b]['seed1']['mean']:+.5f}[{rows[b]['seed1']['video_clustered'][0]:+.5f},"
                    f"{rows[b]['seed1']['video_clustered'][1]:+.5f}]" for j, b in enumerate(order) if j in elig)
                print(f"{split:17s} {p:16s} {nm:10s} p_het={het.get('p_value', 'NA')} {line}")
        out["splits"][split] = sres
    # Holm adjustment over every heterogeneity test in the file
    order_t = sorted(range(len(tests)), key=lambda i: tests[i][3])
    m_t = len(tests)
    running = 0.0
    for rank, i in enumerate(order_t):
        running = max(running, min(1.0, (m_t - rank) * tests[i][3]))
        split, p, nm, _ = tests[i]
        out["splits"][split]["pairs"][p][nm]["heterogeneity_seed1"]["p_holm_all_tests"] = float(f"{running:.4g}")
    out["n_heterogeneity_tests"] = m_t
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
