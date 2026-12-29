"""N39, M1 as a general finding: the seed / source-video / clip variance split on every method pair that shares
training seeds x every diagnostic with per-clip, per-seed values, and how often a one-seed result misleads. CPU-only.

Built Wed Dec 23 2026 for FactorJEPA plan row N39 (overleaf/TODOs.md). The first M1 (src/utils/variance_split.py,
row N2) covered one pair. This script runs the same per-comparison statistics on the whole grid that the saved
outputs allow and adds the grid-level answers. Everything it reads (families, seeds, pairs, metric files, the FDR
level, parity targets, figure style) comes from --config (configs/eval/m1_general.yaml).

Per comparison (metric m, pair A:B, seeds both families have, paired by seed number; delta = B minus A per clip):
  per seed   the mean gap and its one-seed video-clustered 95% interval (utils.paired_ladder.video_clustered_ci, the
             interval the paper's one-seed tables use: the trained models are fixed, whole source videos resampled)
  seeds      the mean over seeds of the per-seed gaps, its t interval (S - 1 df) and the two-sided one-sample t p-value
  split      a crossed-nested random-effects ANOVA on the S x C table of clip gaps, clips nested in source videos:
               d[s,c] = mu + a_s + b_v + g_c + (ab)_sv + e_sc
             seed a, video b, clip g, seed x video ab, seed x clip e (the residual). Method-of-moments estimates for
             unequal clips per video (n_v, C clips, V videos, k = (C - sum n_v^2 / C) / (V - 1)):
               E[MS_resid] = s2_e                E[MS_clip]  = s2_e + S s2_g
               E[MS_sv]    = s2_e + k s2_ab      E[MS_video] = s2_e + S s2_g + k s2_ab + S k s2_b
               E[MS_seed]  = s2_e + (sum n_v^2 / C) s2_ab + C s2_a
             Variance of the clip-weighted mean gap (the number the paper prints):
               s2_a/S + (sum n_v^2/C^2)(s2_b + s2_ab/S) + s2_g/C + s2_e/(S C)
             Shares of that variance, three groups: seed = s2_a/S (the part a one-seed interval cannot see);
             video = (sum n_v^2/C^2)(s2_b + s2_ab/S) (between-video spread, its seed-specific part included);
             clip = s2_g/C + s2_e/(S C) (within-video spread). Negative estimates are set to 0 and listed.
             The two-way split of the first M1 (seed / video / seed x video on per-video means,
             utils.variance_split.anova_components) and its seeds-needed count are kept next to it for continuity.
Grid answers (denominators are printed with every rate):
  (a) one-seed flip: some seed's one-seed interval excludes zero while the seed-level t interval does not
  (b) sign change: the per-seed mean gaps do not all have the same sign
  (c) opposite claims: one seed's interval is above zero and another seed's is below zero
  per run: of all one-seed intervals, how many exclude zero, and how many exclude it on the side opposite to the
      seed-level mean
  FDR: Benjamini-Hochberg across the whole grid on the seed-level t p-values, at config fdr_q
Parity: before writing, the grid must reproduce the published M1, G10, G11 and G15 numbers it shares with them
(config parity.checks); a mismatch stops the run. Not scored: the config lists the paper's other diagnostics; the run
stops if any seed-2-or-later arm has such a per-clip file under the config roots (or, with --hf-listing, anywhere in
the HF outputs repo listing).

Writes the result JSON (--out), one summary figure (--fig-stem: .png at pipeline.yaml plots.dpi and .pdf, panels
stacked vertically, one column wide) and a proposed appendix table (--tex) whose numbers all come from this run.

USAGE (repo root; any interpreter with numpy, scipy, matplotlib and PyYAML; the MultiBERTs files of
config published are downloaded first into <published_root>, see the config comment for the URLs):
  set -o pipefail; python -u src/utils/m1_general.py --config configs/eval/m1_general.yaml \\
      --out knowledge-base/results/m1_general_1B10k_heldout.json \\
      --fig-stem knowledge-base/figures/m1_general --tex knowledge-base/tables/tab_m1_general.tex \\
      --published-root <published_root> [--hf-listing <hf_outputs_file_list.txt>] \\
      2>&1 | tee logs/m1_general_$(date +%Y%m%d_%H%M%S).log
  python -u src/utils/m1_general.py --config configs/eval/m1_general.yaml --selftest   # estimator + BH checks only
"""
import argparse
import datetime
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image  # noqa: E402  (imread of the saved PNG: width check)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.bootstrap import N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.config import get_pipeline_config  # noqa: E402
from utils.video_ids import _extract_video_id  # noqa: E402
from utils.paired_ladder import load_metric, video_clustered_ci  # noqa: E402
from utils.variance_split import anova_components, cell_table, seeds_needed, shared_keys, _r, _sig  # noqa: E402

GROUPS = ("seed", "video", "clip")


# ---------------------------------------------------------------------------------------------------------- statistics
def nested_components(d: np.ndarray, vid_index: np.ndarray, n_videos: int, rtol: float) -> dict:
    """Crossed-nested random-effects split of an S x C table of clip gaps (clips nested in videos, seeds crossed)."""
    s, c = d.shape
    if s < 2:
        raise RuntimeError(f"need at least 2 seeds, got {s}")
    counts = np.bincount(vid_index, minlength=n_videos).astype(np.float64)
    if np.any(counts == 0):
        raise RuntimeError("a video index has no clips")
    if c <= n_videos:
        raise RuntimeError(f"{c} clips over {n_videos} videos: no within-video degrees of freedom")
    gm = d.mean()
    seed_m = d.mean(axis=1)
    clip_m = d.mean(axis=0)
    vid_m = np.bincount(vid_index, weights=clip_m, minlength=n_videos) / counts
    cell = cell_table(d, vid_index, n_videos)                       # S x V per-video means per seed
    ss = {"seed": c * np.sum((seed_m - gm) ** 2),
          "video": s * np.sum(counts * (vid_m - gm) ** 2),
          "clip": s * np.sum((clip_m - vid_m[vid_index]) ** 2),
          "seed_x_video": np.sum(counts[None, :] * (cell - seed_m[:, None] - vid_m[None, :] + gm) ** 2),
          "seed_x_clip": np.sum((d - cell[:, vid_index] - clip_m[None, :] + vid_m[vid_index][None, :]) ** 2)}
    ss_total = np.sum((d - gm) ** 2)
    if abs(sum(ss.values()) - ss_total) > rtol * max(ss_total, np.finfo(float).tiny):
        raise RuntimeError(f"sums of squares do not add up: {sum(ss.values())} vs total {ss_total}")
    df = {"seed": s - 1, "video": n_videos - 1, "clip": c - n_videos, "seed_x_video": (s - 1) * (n_videos - 1),
          "seed_x_clip": (s - 1) * (c - n_videos)}
    ms = {k: ss[k] / df[k] for k in ss}
    sum_n2_c = float(np.sum(counts ** 2) / c)
    k_ = (c - sum_n2_c) / (n_videos - 1)
    raw = {"seed_x_clip": ms["seed_x_clip"],
           "clip": (ms["clip"] - ms["seed_x_clip"]) / s,
           "seed_x_video": (ms["seed_x_video"] - ms["seed_x_clip"]) / k_,
           "video": (ms["video"] - ms["clip"] - ms["seed_x_video"] + ms["seed_x_clip"]) / (s * k_),
           "seed": (ms["seed"] - ms["seed_x_clip"] - sum_n2_c * (ms["seed_x_video"] - ms["seed_x_clip"]) / k_) / c}
    truncated = sorted(k for k, x in raw.items() if x < 0)
    comp = {k: max(float(x), 0.0) for k, x in raw.items()}
    w = sum_n2_c / c                                                # sum n_v^2 / C^2
    terms = {"seed": comp["seed"] / s,
             "video": w * (comp["video"] + comp["seed_x_video"] / s),
             "clip": comp["clip"] / c + comp["seed_x_clip"] / (s * c)}
    tot = sum(terms.values())
    if tot <= 0:
        raise RuntimeError("every variance component is zero; check the input arrays")
    return {"components": comp, "raw_components": {k: float(x) for k, x in raw.items()}, "truncated": truncated,
            "mean_squares": ms, "df": df, "var_mean_gap": tot, "terms": terms,
            "shares": {g: terms[g] / tot for g in GROUPS}}


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), same order as p."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise RuntimeError(f"BH needs a non-empty vector of p-values in [0, 1], got {p}")
    m = p.size
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    q = np.empty(m)
    q[order] = q_sorted
    return q


def cluster_ci(deltas: np.ndarray, cluster_index: np.ndarray, n_boot: int, ci: float, seed: int) -> list:
    """Percentile interval of the mean gap when whole clusters are resampled (the recipe of
    utils.paired_ladder.video_clustered_ci, for data whose clusters are not source videos)."""
    n_cl = int(cluster_index.max()) + 1
    sums = np.bincount(cluster_index, weights=deltas, minlength=n_cl)
    counts = np.bincount(cluster_index, minlength=n_cl).astype(np.float64)
    if np.any(counts == 0):
        raise RuntimeError("a cluster index has no items")
    draws = np.random.default_rng(seed).integers(0, n_cl, size=(n_boot, n_cl))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return [round(float(lo), 6), round(float(hi), 6)]


def one_seed_row(seed, gap: float, interval: list) -> dict:
    lo, hi = interval
    return {"seed": seed, "delta_mean": _r(gap), "video_clustered": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0),
            "side": 1 if lo > 0 else (-1 if hi < 0 else 0)}


def seed_level_and_flags(sm: np.ndarray, per_seed: list) -> tuple:
    """Seed-level t interval and test of the per-seed mean gaps, and the one-seed-vs-seeds flags."""
    n = len(sm)
    if n < 2:
        raise RuntimeError(f"need at least 2 seeds, got {n}")
    sd = float(sm.std(ddof=1))
    if sd == 0:
        raise RuntimeError("the per-seed gaps are identical; a seed-level t interval is undefined")
    tq = float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, n - 1))
    mean = float(sm.mean())
    t_ci = [mean - tq * sd / np.sqrt(n), mean + tq * sd / np.sqrt(n)]
    p = float(stats.ttest_1samp(sm, 0.0).pvalue)
    seed_excl = bool(t_ci[0] > 0 or t_ci[1] < 0)
    mean_side = int(np.sign(mean))
    one_excl = [r["excludes_zero"] for r in per_seed]
    signs = {int(np.sign(x)) for x in sm}
    seed_level = {"mean": _r(mean), "sd": _r(sd), "df": n - 1, "t_ci": [_r(t_ci[0]), _r(t_ci[1])],
                  "p_value": float(f"{p:.6g}"), "excludes_zero": seed_excl}
    flags = {
        "one_seed_flip": bool((not seed_excl) and any(one_excl)),
        "sign_change": len(signs) > 1 or 0 in signs,
        "opposite_claims": any(r["side"] == 1 for r in per_seed) and any(r["side"] == -1 for r in per_seed),
        "one_seed_intervals_excluding_zero": int(sum(one_excl)),
        "one_seed_intervals_opposite_to_seed_mean": int(sum(r["side"] == -mean_side for r in per_seed
                                                            if r["side"] != 0)),
    }
    return seed_level, flags


def compare(d: np.ndarray, keys: list, vid_index: np.ndarray, n_videos: int, seeds: list, cfg: dict) -> dict:
    """All per-comparison statistics of one S x C table of clip gaps."""
    per_seed = []
    for i, s in enumerate(seeds):
        vid = video_clustered_ci(d[i], keys, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
        per_seed.append(one_seed_row(s, d[i].mean(), [vid["ci_lo"], vid["ci_hi"]]))
    sm = d.mean(axis=1)
    seed_level, flags = seed_level_and_flags(sm, per_seed)
    nest = nested_components(d, vid_index, n_videos, cfg["nested_ss_rtol"])
    two = anova_components(cell_table(d, vid_index, n_videos))
    return {
        "per_seed": per_seed,
        "seed_level": seed_level,
        "shares_seed_video_clip": {g: round(float(nest["shares"][g]), 4) for g in GROUPS},
        "nested_split": {"components": {k: _sig(x) for k, x in nest["components"].items()},
                         "truncated": nest["truncated"], "var_mean_gap": _sig(nest["var_mean_gap"]),
                         "df": nest["df"]},
        "two_way_split": {"shares_of_var_grand_mean": {k: round(x, 4) for k, x in two["shares_of_var_grand_mean"].items()},
                          "components": {k: _sig(x) for k, x in two["components"].items()},
                          "truncated": two["truncated"]},
        "seeds_needed_to_exclude_zero": seeds_needed(two["components"], two["n_videos"], float(sm.mean()), CI_LEVEL,
                                                     cfg["max_seeds_searched"]),
        "flags": flags,
    }


# ------------------------------------------------------------------------------------------------------------ loading
def load_cfg(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"missing config {path}")
    cfg = yaml.safe_load(path.read_text())
    fams = cfg["families"]
    for p in cfg["pairs"]:
        a, b = p.split(":")
        if a not in fams or b not in fams:
            raise ValueError(f"pair {p} names a family not in families ({sorted(fams)})")
    if len(set(cfg["pairs"])) != len(cfg["pairs"]):
        raise ValueError("a pair is listed twice")
    for name in fams:
        if name not in cfg["family_labels"]:
            raise ValueError(f"family {name} has no family_labels entry")
    return cfg


def load_grid_inputs(cfg: dict) -> dict:
    """Per metric: shared clip keys, video index, per-arm value arrays, and the families with files for every seed."""
    pre = cfg["arm_prefix"]
    out = {}
    for mname, m in cfg["metrics"].items():
        if m["direction"] not in ("lower", "higher"):
            raise ValueError(f"{mname}: direction must be lower or higher, got {m['direction']}")
        root = Path(m["root"])
        spec = f"{m['per_clip']}:{m['keys']}:{m['direction']}"
        have, missing = {}, {}
        for fam, seeds in cfg["families"].items():
            present = {s: (root / m["per_clip"].format(arm=pre + arm)).is_file() for s, arm in seeds.items()}
            if all(present.values()):
                have[fam] = seeds
            elif not any(present.values()):
                missing[fam] = f"no per-clip file under {root} for any seed"
            else:
                raise RuntimeError(f"{mname}/{fam}: per-clip files for seeds {[s for s, x in present.items() if x]} "
                                   f"but not {[s for s, x in present.items() if not x]}; fix the outputs or the config")
        tables = {arm: load_metric(root, spec, pre + arm) for seeds in have.values() for arm in seeds.values()}
        keys = shared_keys(list(tables.values()))
        vids = np.array([_extract_video_id(k) for k in keys])
        uniq, vid_index = np.unique(vids, return_inverse=True)
        vals = {arm: np.array([t[k] for k in keys], dtype=np.float64) for arm, t in tables.items()}
        out[mname] = {"keys": keys, "vid_index": vid_index, "n_videos": int(len(uniq)), "vals": vals,
                      "families": have, "missing": missing, "spec": spec, "root": str(root)}
        print(f"  {mname:20s} {len(keys)} clips, {len(uniq)} videos, families {sorted(have)}"
              + (f", not scored: {sorted(missing)}" if missing else ""))
    return out


def check_not_scored(cfg: dict, hf_listing: Path) -> list:
    """Each listed diagnostic must have no per-clip file for any seed-2-or-later arm; returns the documented list."""
    pre = cfg["arm_prefix"]
    later = [pre + arm for seeds in cfg["families"].values() for s, arm in seeds.items()
             if int(s) >= cfg["not_scored"]["min_seed"]]
    listing = None
    if hf_listing is not None:
        if not hf_listing.is_file():
            raise FileNotFoundError(f"missing HF listing {hf_listing}")
        listing = hf_listing.read_text().splitlines()
    out = []
    for dg in cfg["not_scored"]["diagnostics"]:
        found = [str(Path(r) / dg["file"].format(arm=a)) for r in cfg["not_scored"]["roots"] for a in later
                 if (Path(r) / dg["file"].format(arm=a)).exists()]
        if listing is not None:
            for a in later:
                tail = "/" + dg["file"].format(arm=a)
                found += [f for f in listing if f.endswith(tail)]
        if found:
            raise RuntimeError(f"{dg['label']} is listed as not scored but has seed files, e.g. {found[:3]}; "
                               "add it to metrics in the config")
        out.append({"label": dg["label"], "why": dg["why"], "file_checked": dg["file"],
                    "seed_arms_checked": len(later), "roots_checked": cfg["not_scored"]["roots"],
                    "hf_listing_checked": str(hf_listing) if hf_listing is not None else None})
    return out


# -------------------------------------------------------------------------------------------------------------- parity
def run_parity(cfg: dict, grid: dict) -> list:
    """Compare the grid against the published per-pair numbers it shares; stop on any mismatch."""
    tv, ts = cfg["parity"]["tol_value"], cfg["parity"]["tol_share"]
    res = []
    for chk in cfg["parity"]["checks"]:
        pub = json.loads(Path(chk["file"]).read_text())
        mets = chk["metrics"] if isinstance(chk["metrics"], dict) else {m: m for m in chk["metrics"]}
        for pm, mm in mets.items():
            for pp, mp in chk["pairs"].items():
                P = pub["metrics"][pm]["pairs"][pp]
                G = grid[(mm, mp)]
                bad = []
                if len(P["per_seed"]) != len(G["per_seed"]):
                    bad.append(f"{len(P['per_seed'])} vs {len(G['per_seed'])} seeds")
                for a, b in zip(P["per_seed"], G["per_seed"]):
                    if (a["arm_a"], a["arm_b"]) != (b["arm_a"], b["arm_b"]):
                        bad.append(f"arms {a['arm_a']},{a['arm_b']} vs {b['arm_a']},{b['arm_b']}")
                    if abs(a["delta_mean"] - b["delta_mean"]) > tv:
                        bad.append(f"seed gap {a['delta_mean']} vs {b['delta_mean']}")
                    if max(abs(x - y) for x, y in zip(a["video_clustered"], b["video_clustered"])) > tv:
                        bad.append(f"video interval {a['video_clustered']} vs {b['video_clustered']}")
                if max(abs(x - y) for x, y in zip(P["seed_level"]["t_ci"], G["seed_level"]["t_ci"])) > tv:
                    bad.append(f"t interval {P['seed_level']['t_ci']} vs {G['seed_level']['t_ci']}")
                ps, gs = P["anova"]["shares_of_var_grand_mean"], G["two_way_split"]["shares_of_var_grand_mean"]
                if max(abs(ps[k] - gs[k]) for k in ps) > ts:
                    bad.append(f"two-way shares {ps} vs {gs}")
                if bad:
                    raise RuntimeError(f"parity {chk['file']} {pm} {pp}: " + "; ".join(bad))
                res.append({"file": chk["file"], "metric": pm, "pair": pp, "grid": f"{mm} {mp}", "match": True,
                            "n_seeds": len(G["per_seed"])})
    print(f"  parity: {len(res)} published comparisons reproduced")
    return res


# ------------------------------------------------------------------------------------------- published comparisons
def _read_tsv(path: Path) -> list:
    if not path.is_file():
        raise FileNotFoundError(f"missing published file {path}")
    lines = path.read_text().splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:] if ln.strip()]


def multiberts_coref(root: Path, c: dict) -> tuple:
    """(seeds, S x items correctness gap B minus A averaged over fine-tuning seeds, item cluster index, levels)."""
    mats = {}
    run_ref = None
    for side in ("a", "b"):
        d = root / c["dir"] / c[side]
        runs = _read_tsv(d / "run_info.tsv")
        labels = _read_tsv(d / "label_info.tsv")
        preds = np.loadtxt(d / "preds.tsv", delimiter="\t", ndmin=2)
        if preds.shape != (len(runs), len(labels)):
            raise RuntimeError(f"{d}: preds {preds.shape} vs {len(runs)} runs x {len(labels)} items")
        key = [(r[c["seed_field"]], r[c["inner_seed_field"]]) for r in runs]
        if run_ref is None:
            run_ref, label_ref = key, labels
        elif key != run_ref or labels != label_ref:
            raise RuntimeError(f"{c['a']} and {c['b']} list different runs or items; seeds cannot be paired")
        answer = np.array([int(x[c["answer_field"]]) for x in labels])
        mats[side] = (preds == answer[None, :]).astype(np.float64)
    seeds = sorted({int(s) for s, _ in run_ref})
    sid = np.array([int(s) for s, _ in run_ref])
    per = {side: np.stack([m[sid == s].mean(axis=0) for s in seeds]) for side, m in mats.items()}
    _, cl = np.unique([x[c["cluster_field"]] for x in label_ref], return_inverse=True)
    return seeds, per["b"] - per["a"], cl, {k: float(v.mean()) for k, v in per.items()}


def multiberts_glue(root: Path, c: dict) -> tuple:
    """Same tuple for a GLUE task: accuracy of argmax predictions, pretraining seeds both step counts have."""
    rows = [r for r in _read_tsv(root / c["dir"] / "index.tsv") if r["task"] == c["task"] and r["lr"] == c["lr"]]
    gold = np.loadtxt(root / c["dir"] / f"{c['task']}_dev_labels")
    acc = {}
    for r in rows:
        if r["n_steps"] not in (c["a"], c["b"]):
            continue
        pr = np.loadtxt(root / c["dir"] / c["task"] / Path(r["file"]).name, delimiter="\t", ndmin=2)
        if pr.shape[0] != gold.shape[0]:
            raise RuntimeError(f"{r['file']}: {pr.shape[0]} rows vs {gold.shape[0]} labels")
        acc[(r["n_steps"], int(r["pretrain_id"]), int(r["ft_seed"]))] = (pr.argmax(axis=1) == gold).astype(np.float64)
    seeds = sorted({s for (n, s, _) in acc if n == c["a"]} & {s for (n, s, _) in acc if n == c["b"]})
    per = {}
    for side in ("a", "b"):
        mats = []
        for s in seeds:
            fts = sorted(f for (n, p, f) in acc if n == c[side] and p == s)
            other = sorted(f for (n, p, f) in acc if n == c["b" if side == "a" else "a"] and p == s)
            if fts != other or not fts:
                raise RuntimeError(f"{c['task']} seed {s}: fine-tuning seeds {fts} vs {other}")
            mats.append(np.mean([acc[(c[side], s, f)] for f in fts], axis=0))
        per[side] = np.stack(mats)
    return seeds, per["b"] - per["a"], np.arange(gold.shape[0]), {k: float(v.mean()) for k, v in per.items()}


def published_check(cfg: dict, root: Path) -> dict:
    """The one-seed vs seed-level check on public per-seed, per-item results (config published.comparisons)."""
    pub = cfg["published"]
    loaders = {"multiberts_coref": multiberts_coref, "multiberts_glue": multiberts_glue}
    out = []
    for c in pub["comparisons"]:
        seeds, d, cl, levels = loaders[c["kind"]](root, c)
        per_seed = [one_seed_row(s, d[i].mean(), cluster_ci(d[i], cl, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED))
                    for i, s in enumerate(seeds)]
        seed_level, flags = seed_level_and_flags(d.mean(axis=1), per_seed)
        if abs(seed_level["mean"] - c["paper_gap"]) > pub["paper_gap_tol"]:
            raise RuntimeError(f"{c['name']}: gap {seed_level['mean']} does not reproduce the paper's {c['paper_gap']}")
        out.append({"name": c["name"], "source": c["source"], "url": c["url"], "seed_unit": c["seed_unit"],
                    "cluster_unit": c["cluster_unit"], "n_items": int(d.shape[1]), "n_clusters": int(cl.max()) + 1,
                    "levels": {"a": round(levels["a"], 4), "b": round(levels["b"], 4)},
                    "paper_gap": c["paper_gap"], "seeds": seeds, "per_seed": per_seed, "seed_level": seed_level,
                    "flags": flags})
        print(f"  published {c['name']}: S={len(seeds)} gap {seed_level['mean']:+.4f} t[{seed_level['t_ci'][0]:+.4f},"
              f"{seed_level['t_ci'][1]:+.4f}] one-seed excl {flags['one_seed_intervals_excluding_zero']}/{len(seeds)} "
              f"flip {flags['one_seed_flip']} sign {flags['sign_change']} opposite {flags['opposite_claims']}")
    return {"searched": pub["searched"], "verdict": pub["verdict"], "comparisons": out,
            "summary": {"a_one_seed_flip": rate(sum(x["flags"]["one_seed_flip"] for x in out), len(out)),
                        "b_sign_change": rate(sum(x["flags"]["sign_change"] for x in out), len(out)),
                        "c_opposite_claims": rate(sum(x["flags"]["opposite_claims"] for x in out), len(out))}}


# ------------------------------------------------------------------------------------------------------------- summary
def rate(k: int, n: int) -> dict:
    return {"count": int(k), "of": int(n), "share": round(k / n, 4) if n else None}


def summarize(rows: list, fdr_q: float, majority: float) -> dict:
    def block(rs):
        n = len(rs)
        incl = [r for r in rs if not r["seed_level"]["excludes_zero"]]
        runs = [x for r in rs for x in r["per_seed"]]
        flip_runs = [x for r in incl for x in r["per_seed"]]
        shares = np.array([r["shares_seed_video_clip"]["seed"] for r in rs])
        return {
            "comparisons": n,
            "seed_interval_excludes_zero": rate(sum(r["seed_level"]["excludes_zero"] for r in rs), n),
            "survive_bh_fdr": rate(sum(r["seed_level"]["survives_fdr"] for r in rs), n),
            "a_one_seed_flip": rate(sum(r["flags"]["one_seed_flip"] for r in rs), n),
            "a_one_seed_flip_among_seed_interval_including_zero": rate(sum(r["flags"]["one_seed_flip"] for r in incl),
                                                                       len(incl)),
            "b_sign_change": rate(sum(r["flags"]["sign_change"] for r in rs), n),
            "c_opposite_claims": rate(sum(r["flags"]["opposite_claims"] for r in rs), n),
            "runs_one_seed_interval_excludes_zero": rate(sum(x["excludes_zero"] for x in runs), len(runs)),
            "runs_excluding_zero_where_seed_interval_includes_zero": rate(sum(x["excludes_zero"] for x in flip_runs),
                                                                          len(flip_runs)),
            "runs_excluding_zero_opposite_to_seed_mean": rate(
                sum(r["flags"]["one_seed_intervals_opposite_to_seed_mean"] for r in rs), len(runs)),
            "seed_share_median": round(float(np.median(shares)), 4),
            "seed_share_above_majority": rate(int(np.sum(shares > majority)), n),
        }
    out = {"fdr_q": fdr_q, "all": block(rows), "by_metric": {}}
    for m in dict.fromkeys(r["metric"] for r in rows):
        out["by_metric"][m] = block([r for r in rows if r["metric"] == m])
    out["survivors"] = [f"{r['metric']} {r['pair']}" for r in rows if r["seed_level"]["survives_fdr"]]
    return out


# -------------------------------------------------------------------------------------------------------------- figure
def category(r: dict) -> str:
    if r["seed_level"]["excludes_zero"]:
        return "seed_sig"
    return "one_seed_only" if r["flags"]["one_seed_flip"] else "neither"


def plot(rows: list, summary: dict, cfg: dict, metric_labels: dict, stem: Path):
    st = cfg["figure"]
    fs = st["font_pt"]
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": fs,
                         "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                         "xtick.labelsize": fs, "ytick.labelsize": fs, "legend.fontsize": fs, "axes.linewidth": 0.9})
    cats = ["seed_sig", "one_seed_only", "neither"]
    col = st["colors"]
    metrics = list(summary["by_metric"])
    rows1 = metrics + ["all"]
    lab1 = [metric_labels[m] for m in metrics] + [st["all_label"]]
    lab2 = [metric_labels[m] for m in metrics]
    titles = [textwrap.fill(t, st["title_wrap_chars"]) for t in st["panel_titles"]]
    blocks1 = [summary["by_metric"][k] for k in metrics] + [summary["all"]]
    side1 = [st["side_note"].format(flip=b["b_sign_change"]["count"], n=b["comparisons"]) for b in blocks1]
    side2 = [st["side_note_share"].format(med=f"{100 * summary['by_metric'][k]['seed_share_median']:.{st['median_decimals']}f}")
             for k in metrics]
    heads = st["side_headers"]
    present = {category(r) for r in rows}                           # an empty category gets no legend entry
    line_in = fs * st["line_spacing"] / 72
    leg_lines = sum(lbl.count("\n") + 1 for c, lbl in zip(cats, st["legend"]) if c in present)
    leg_h = leg_lines * line_in + st["legend_pad_in"]
    m = st["margins_in"]
    h1, h2 = len(rows1) * st["row_pitch_in"], len(lab2) * st["swarm"]["row_pitch_in"]
    t1 = titles[0].count("\n") + 1
    t2 = titles[1].count("\n") + 1
    tp = st["title_pad_in"]
    height = m["top"] + leg_h + t1 * line_in + tp + h1 + m["gap"] + t2 * line_in + tp + h2 + m["bottom"]
    W = st["width_in"]
    fig = plt.figure(figsize=(W, height))
    # margins from the measured text: y labels on the left, side notes in the right margin
    rend = fig.canvas.get_renderer()

    def width_in(s):
        t = fig.text(0, 0, s, fontsize=fs, fontweight="bold")
        wd = t.get_window_extent(rend).width / fig.dpi
        t.remove()
        return wd
    side_off_pt = st["side_offset_pt"]
    left_in = max(width_in(s) for s in lab1 + lab2) + (st["tick_length_pt"] + st["ytick_pad_pt"]) / 72 + m["left_pad"]
    right_in = max(width_in(s) for s in side1 + side2 + [ln for h in heads for ln in h.split("\n")]) \
        + side_off_pt / 72 + m["right_pad"]
    if left_in + right_in >= W:
        raise RuntimeError(f"labels need {left_in + right_in:.2f} in of a {W} in figure; shorten the labels")
    x0, w = left_in / W, (W - left_in - right_in) / W
    y_ax1 = height - m["top"] - leg_h - t1 * line_in - tp - h1
    ax1 = fig.add_axes([x0, y_ax1 / height, w, h1 / height])
    y_ax2 = y_ax1 - m["gap"] - t2 * line_in - tp - h2
    ax2 = fig.add_axes([x0, y_ax2 / height, w, h2 / height])

    # panel 1: share of comparisons per category, counts printed in the segments
    for i, key in enumerate(rows1):
        rs = rows if key == "all" else [r for r in rows if r["metric"] == key]
        n = len(rs)
        left = 0.0
        for c in cats:
            k = sum(category(r) == c for r in rs)
            wd = 100.0 * k / n
            if k:
                ax1.barh(i, wd, left=left, height=st["bar_height_rows"], color=col[c], edgecolor="white",
                         linewidth=1.0)
                seg_in = wd / 100 * w * W
                if width_in(str(k)) > seg_in:
                    raise RuntimeError(f"count {k} does not fit its {seg_in:.2f} in bar segment; widen the figure")
                ax1.text(left + wd / 2, i, str(k), ha="center", va="center", color="black", fontweight="bold")
            left += wd
        ax1.annotate(side1[i], xy=(1.0, i), xycoords=("axes fraction", "data"), xytext=(side_off_pt, 0),
                     textcoords="offset points", ha="left", va="center", fontweight="bold", color="black")
    ax1.set_yticks(range(len(rows1)), lab1)
    ax1.set_ylim(len(rows1) - 0.5, -0.5)
    ax1.axhline(len(rows1) - 1.5, color="black", linewidth=0.8)
    ax1.set_xlim(*st["x_range"])
    ax1.set_xticks(st["x_ticks"])
    ax1.set_xlabel(st["xlabels"][0])

    # panel 2: one dot per comparison (its seed share, coloured as in panel 1), laid out as a beeswarm so every dot
    # shows; the row median is a thin black bar behind the dots that sticks out above and below them
    sw = st["swarm"]
    x_lo, x_hi = st["x_range"]
    x_in_per_pct = w * W / (x_hi - x_lo)
    dot_in = np.sqrt(sw["dot_size"]) / 72                           # marker diameter (scatter s is in pt^2)
    min_sep_in = sw["min_sep_dots"] * dot_in
    step_rows = sw["step_dots"] * dot_in / sw["row_pitch_in"]
    for i, key in enumerate(metrics):
        rs = sorted([r for r in rows if r["metric"] == key], key=lambda r: r["shares_seed_video_clip"]["seed"])
        v = np.array([100 * r["shares_seed_video_clip"]["seed"] for r in rs])
        med = float(np.median(v))
        if abs(med - 100 * summary["by_metric"][key]["seed_share_median"]) > sw["median_tol_pct"]:
            raise RuntimeError(f"{key}: plotted median {med} differs from the summary median")
        placed = []                                                 # (x_in, y_off_rows)
        cand = [0.0] + [s * k * step_rows for k in range(1, sw["max_steps"] + 1) for s in (1, -1)]
        for x, r in zip(v, rs):
            for off in cand:
                if all(np.hypot((x - px) * x_in_per_pct, (off - po) * sw["row_pitch_in"]) >= min_sep_in
                       for px, po in placed):
                    break
            else:
                raise RuntimeError(f"{key}: {len(rs)} dots do not fit the row; raise swarm.row_pitch_in or max_steps")
            if abs(off) > sw["max_offset_rows"]:
                raise RuntimeError(f"{key}: a dot needs offset {off:.2f} rows > swarm.max_offset_rows")
            placed.append((x, off))
        # draw order: the commoner category first, so the rarer one sits on top; then check what stays visible
        cats_row = [category(r) for r in rs]
        order = sorted(range(len(rs)), key=lambda j: (-cats_row.count(cats_row[j]), j))
        for rank, j in enumerate(order):
            ax2.scatter(placed[j][0], i + placed[j][1], s=sw["dot_size"], color=col[cats_row[j]], edgecolor="black",
                        linewidth=0.5, zorder=3 + rank / len(order))
        rad = dot_in / 2
        k = np.arange(sw["area_samples"])                           # evenly spread disc samples (sunflower layout)
        ang = k * np.pi * (3 - np.sqrt(5))                          # golden angle
        rr = rad * np.sqrt((k + 0.5) / sw["area_samples"])
        disc = np.stack([rr * np.cos(ang), rr * np.sin(ang)], axis=1)
        pos = np.array([[placed[j][0] * x_in_per_pct, placed[j][1] * sw["row_pitch_in"]] for j in order])
        for rank in range(len(order)):
            pts = pos[rank] + disc
            hidden = np.zeros(len(pts), dtype=bool)
            for later in pos[rank + 1:]:
                hidden |= np.hypot(*(pts - later).T) < rad
            vis = 1 - hidden.mean()
            if vis < sw["min_visible_area"]:
                raise RuntimeError(f"{key}: a dot keeps only {vis:.0%} of its area visible; "
                                   "raise swarm.row_pitch_in, lower swarm.dot_size or raise swarm.min_sep_dots")
        # the median bar sits behind the dots and must stick out above and below the dot column by a visible end
        hm = st["median_tick_half_rows"]
        reach_in = max(abs(p[1]) for p in placed) * sw["row_pitch_in"] + rad
        if hm * sw["row_pitch_in"] - reach_in < sw["median_min_end_in"]:
            raise RuntimeError(f"{key}: the median bar ends {hm * sw['row_pitch_in'] - reach_in:.3f} in past the "
                               "dots; raise median_tick_half_rows or swarm.row_pitch_in")
        ax2.plot([med, med], [i - hm, i + hm], color="black", linewidth=sw["median_line_width"], zorder=2,
                 solid_capstyle="butt")
    ax2.set_yticks(range(len(lab2)), lab2)
    ax2.set_ylim(len(lab2) - 0.5, -0.5)
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_xticks(st["x_ticks"])
    ax2.set_xlabel(st["xlabels"][1])
    for ax, y_ax, h, title, head, side in ((ax1, y_ax1, h1, titles[0], heads[0], side1),
                                          (ax2, y_ax2, h2, titles[1], heads[1], side2)):
        y_title = (y_ax + h + st["title_pad_in"]) / height             # panel title (left) and side header (right)
        fig.text(m["left_pad"] / W, y_title, title, ha="left", va="bottom", fontweight="bold", color="black")
        fig.text(x0 + w + side_off_pt / 72 / W, y_title, head, ha="left", va="bottom", fontweight="bold",
                 color="black")
        if ax is ax2:
            for i, s in enumerate(side):
                ax2.annotate(s, xy=(1.0, i), xycoords=("axes fraction", "data"), xytext=(side_off_pt, 0),
                             textcoords="offset points", ha="left", va="center", fontweight="bold", color="black")
    for ax in (ax1, ax2):
        ax.tick_params(axis="both", length=st["tick_length_pt"])
        ax.tick_params(axis="y", pad=st["ytick_pad_pt"])
        ax.grid(axis="x", color=st["grid_color"], linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for tl in ax.get_xticklabels() + ax.get_yticklabels():
            tl.set_fontweight("bold")
            tl.set_color("black")
    handles = [Patch(facecolor=col[c], edgecolor="black", linewidth=0.5, label=lbl)
               for c, lbl in zip(cats, st["legend"]) if c in present]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(m["left_pad"] / W, 1 - m["top"] / height), ncol=1,
               frameon=False, handlelength=1.2, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25)
    # stop if any text runs off the figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(rend)
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            raise RuntimeError(f"text {t.get_text()!r} runs off the figure; widen the margins in the config")
        boxes.append((t.get_text(), bb))
    for i in range(len(boxes)):                                     # no two texts may overlap
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                raise RuntimeError(f"texts {boxes[i][0]!r} and {boxes[j][0]!r} overlap; adjust the figure config")
    # saved at the authored print size (no tight bbox, which would re-pad and shrink the text at column width)
    dpi = get_pipeline_config()["plots"]["dpi"]
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, facecolor="white")
    plt.close(fig)
    px = matplotlib.image.imread(stem.with_suffix(".png")).shape[1]
    if abs(px - W * dpi) > 1:
        raise RuntimeError(f"saved PNG is {px} px wide, expected {W} in x {dpi} dpi")
    print(f"  Saved: {stem}.png ({px} px = {px / dpi:.2f} in) + .pdf")


# --------------------------------------------------------------------------------------------------------------- table
def fmt_num(x: float, nd: int, sign: bool) -> str:
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$")


def write_tex(rows: list, summary: dict, cfg: dict, metrics_info: dict, out_json: Path,
              path: Path):
    """The proposed appendix table: one float per config table.parts entry, every number from this run."""
    fl = cfg["family_labels"]
    tab = cfg["table"]
    part_metrics, scale, scale_tex = tab["parts"], float(tab["gap_scale"]), tab["gap_scale_tex"]
    nd, nq = tab["gap_decimals"], tab["q_decimals"]
    listed = [m for p in part_metrics for m in p]
    if sorted(listed) != sorted(metrics_info):
        raise RuntimeError(f"table.parts lists {listed}, the run scored {sorted(metrics_info)}")
    n_all = summary["all"]["comparisons"]
    parts = []
    for pi, mets in enumerate(part_metrics):
        body = []
        for mname in mets:
            arrow = r"$\downarrow$" if cfg["metrics"][mname]["direction"] == "lower" else r"$\uparrow$"
            body.append(r"\midrule" if body else "")
            diag = f"{cfg['metrics'][mname]['label_tex']} ({arrow})"            # first row of the block only
            for r in [x for x in rows if x["metric"] == mname]:
                a, b = r["pair"].split(":")
                sh = r["shares_seed_video_clip"]
                pct = {g: 100 * sh[g] for g in GROUPS}
                top = max(GROUPS, key=lambda g: sh[g])
                cells = [rf"\textbf{{{pct[g]:.0f}}}" if g == top else f"{pct[g]:.0f}" for g in GROUPS]
                sl = r["seed_level"]
                body.append(" & ".join([
                    diag, f"{fl[b]} $-$ {fl[a]}", str(len(r["per_seed"])), fmt_num(sl["mean"] * scale, nd, True),
                    f"[{fmt_num(sl['t_ci'][0] * scale, nd, False)}, {fmt_num(sl['t_ci'][1] * scale, nd, False)}]",
                    *cells, f"{r['flags']['one_seed_intervals_excluding_zero']}/{len(r['per_seed'])}",
                    "Yes" if r["flags"]["sign_change"] else "No", f"{sl['q_bh']:.{nq}f}"]) + r" \\")
                diag = ""
        # data notes from the run itself: a metric on fewer clips, a family without files for a metric
        n_max = max(info["n_clips"] for info in metrics_info.values())
        notes = [cfg["metrics"][m]["table_note"] for m in mets if cfg["metrics"][m]["table_note"]]
        for mname in mets:
            info = metrics_info[mname]
            lab_m = cfg["metrics"][mname]["label_tex"]
            if info["n_clips"] < n_max:
                notes.append(f"{lab_m} on {info['n_clips']} of the {n_max} test clips")
            for fam in info["families_not_scored"]:
                notes.append(f"{lab_m} was not scored for {fl[fam]}")  # caption words, not file talk (Dec 28 2026)
        lab = "tab:monegen" + ("" if pi == 0 else chr(ord("a") + pi))
        cap = (rf"M1 on every method pair that shares training seeds, {tab['scope_text']}, part {pi + 1} of "
               rf"{len(part_metrics)}. Gap: B $-$ A, mean over the shared seeds ({scale_tex}), with its 95\% interval "
               r"over seeds ($t$, $S-1$ df). Seed, video, clip: share (\%) of the variance of the mean gap (crossed seed "
               r"$\times$ nested clip-in-video random effects). One seed: how many of the $S$ one-seed "
               r"video-clustered 95\% intervals exclude zero. Flip: the per-seed gaps change sign. $q$: "
               rf"Benjamini-Hochberg adjusted $p$ of the seed-level $t$ test over all {n_all} comparisons. "
               + " ".join(n + "." for n in notes)
               + r" Bold: the largest of the three variance shares in each row.")
        parts.append("\n".join([
            r"\begin{table*}[!ht]", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
            "% direction: none",
            "% why: a variance split and its flip counts describe where a gap's spread comes from; no value is better",
            r"\begin{tabular}{@{}llrrrrrrrlr@{}}", r"\toprule",
            r"Diagnostic & Pair (B $-$ A) & $S$ & Gap & 95\% (seeds) & Seed & Video & Clip & One seed & Flip & $q$ \\",
            *[x for x in body if x], r"\bottomrule", r"\end{tabular}",
            rf"\caption{{{cap}}}", rf"\label{{{lab}}}", r"\end{table*}"]))
    head = (f"% {path.name}: GENERATED by src/utils/m1_general.py from {out_json.name}; do not edit by hand.\n"
            "% Proposed appendix table for N39 (M1 as a general finding); the main session places it.\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + "\n\n".join(parts) + "\n")
    print(f"  wrote {path}")


# ------------------------------------------------------------------------------------------------------------ selftest
def selftest(cfg: dict):
    t = cfg["selftest"]
    rng = np.random.default_rng(t["rng_seed"])
    n_per = rng.integers(t["clips_per_video"][0], t["clips_per_video"][1] + 1, size=t["n_videos"])
    vid_index = np.repeat(np.arange(t["n_videos"]), n_per)
    c = vid_index.size
    true = t["components"]
    est = {k: [] for k in true}
    for _ in range(t["reps"]):
        a = rng.normal(0, np.sqrt(true["seed"]), t["n_seeds"])[:, None]
        b = rng.normal(0, np.sqrt(true["video"]), t["n_videos"])[vid_index][None, :]
        g = rng.normal(0, np.sqrt(true["clip"]), c)[None, :]
        ab = rng.normal(0, np.sqrt(true["seed_x_video"]), (t["n_seeds"], t["n_videos"]))[:, vid_index]
        e = rng.normal(0, np.sqrt(true["seed_x_clip"]), (t["n_seeds"], c))
        nest = nested_components(a + b + g + ab + e, vid_index, t["n_videos"], cfg["nested_ss_rtol"])
        for k in true:
            est[k].append(nest["raw_components"][k])
    for k, v in true.items():
        m = float(np.mean(est[k]))
        se = float(np.std(est[k], ddof=1) / np.sqrt(len(est[k])))
        ok = abs(m - v) <= t["z_tol"] * se
        print(f"  selftest {k:13s} true {v:.4g} mean estimate {m:.4g} (se {se:.2g}) {'ok' if ok else 'FAIL'}")
        if not ok:
            raise RuntimeError(f"nested estimator is biased for {k}: {m} vs {v} (> {t['z_tol']} SE)")
    p = rng.uniform(0, 1, t["bh_n"]) ** t["bh_skew_power"]
    q_ref = stats.false_discovery_control(p, method="bh")
    if np.max(np.abs(bh_qvalues(p) - q_ref)) > t["bh_tol"]:
        raise RuntimeError("bh_qvalues disagrees with scipy.stats.false_discovery_control")
    print("  selftest BH q-values match scipy.stats.false_discovery_control")


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fig-stem", type=Path)
    ap.add_argument("--tex", type=Path)
    ap.add_argument("--hf-listing", type=Path, default=None,
                    help="optional text file of HF outputs repo paths, one per line (not-scored check)")
    ap.add_argument("--published-root", type=Path,
                    help="folder holding the downloaded public per-seed files (config published.comparisons)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.selftest:
        selftest(cfg)
        return
    for flag in ("out", "fig_stem", "tex", "published_root"):
        if getattr(a, flag) is None:
            raise SystemExit(f"--{flag.replace('_', '-')} is required unless --selftest")

    not_scored = check_not_scored(cfg, a.hf_listing)
    inputs = load_grid_inputs(cfg)
    rows, grid = [], {}
    for mname, M in inputs.items():
        for pair in cfg["pairs"]:
            fa, fb = pair.split(":")
            if fa not in M["families"] or fb not in M["families"]:
                continue
            A, B = M["families"][fa], M["families"][fb]
            seeds = sorted(set(A) & set(B))
            if len(seeds) < 2:
                raise RuntimeError(f"{mname} {pair}: {len(seeds)} shared seeds; a seed-level interval needs 2")
            d = np.stack([M["vals"][B[s]] - M["vals"][A[s]] for s in seeds])
            r = compare(d, M["keys"], M["vid_index"], M["n_videos"], seeds, cfg)
            for x, s in zip(r["per_seed"], seeds):
                x["arm_a"], x["arm_b"] = A[s], B[s]
            row = {"metric": mname, "pair": pair, "delta": f"{fb} minus {fa}", "seeds": seeds, **r}
            rows.append(row)
            grid[(mname, pair)] = row
    q = bh_qvalues(np.array([r["seed_level"]["p_value"] for r in rows]))
    for r, qq in zip(rows, q):
        r["seed_level"]["q_bh"] = round(float(qq), 6)
        r["seed_level"]["survives_fdr"] = bool(qq <= cfg["fdr_q"])
    parity = run_parity(cfg, grid)
    summary = summarize(rows, cfg["fdr_q"], cfg["seed_share_majority"])
    published = published_check(cfg, a.published_root)
    for r in rows:
        f, sl = r["flags"], r["seed_level"]
        print(f"  {r['metric']:20s} {r['pair']:22s} S={len(r['seeds'])} gap {sl['mean']:+.5f} "
              f"t[{sl['t_ci'][0]:+.5f},{sl['t_ci'][1]:+.5f}] q {sl['q_bh']:.3f} "
              f"seed/video/clip {r['shares_seed_video_clip']} one-seed excl {f['one_seed_intervals_excluding_zero']}"
              f"/{len(r['seeds'])} flip {f['one_seed_flip']} sign {f['sign_change']}")
    s = summary["all"]
    print(f"  grid: {s['comparisons']} comparisons; (a) {s['a_one_seed_flip']}; (b) {s['b_sign_change']}; "
          f"(c) {s['c_opposite_claims']}; seed interval excludes 0 {s['seed_interval_excludes_zero']}; "
          f"BH survivors {s['survive_bh_fdr']}")

    labels = {k: v["label"] for k, v in cfg["metrics"].items()}
    out = {
        "what": "N39: M1 variance split and one-seed flip rates on every seeded method pair x diagnostic, "
                "1B 10k unseen-video test",
        "built": datetime.datetime.now().astimezone().strftime("%a %b %d %Y %H:%M %Z"),
        "command": "python -u src/utils/m1_general.py " + " ".join(sys.argv[1:]),
        "config": str(a.config), "ci_level": CI_LEVEL, "n_resamples": N_BOOTSTRAP, "bootstrap_seed": _DEFAULT_SEED,
        "fdr_q": cfg["fdr_q"], "arm_prefix": cfg["arm_prefix"],
        "definitions": {
            "delta": "per clip, B minus A, seeds paired by seed number (same data.seed)",
            "one_seed_interval": "video-clustered percentile bootstrap of one seed's mean gap "
                                 "(utils.paired_ladder.video_clustered_ci)",
            "seed_level": "mean of the per-seed mean gaps, t interval and one-sample t test over seeds (S - 1 df)",
            "shares_seed_video_clip": "shares of the variance of the clip-weighted mean gap: seed = s2_seed/S; "
                                      "video = (sum n_v^2/C^2)(s2_video + s2_seed_x_video/S); "
                                      "clip = s2_clip/C + s2_seed_x_clip/(S C); crossed seed x nested "
                                      "clip-in-video random effects, method of moments, negatives set to 0",
            "two_way_split": "the first M1 split (utils.variance_split.anova_components on per-video means)",
            "a_one_seed_flip": "some one-seed interval excludes zero while the seed-level t interval does not",
            "b_sign_change": "the per-seed mean gaps do not all share one sign",
            "c_opposite_claims": "one seed's interval lies above zero and another seed's below zero",
            "survives_fdr": "Benjamini-Hochberg q <= fdr_q across every comparison in the grid",
        },
        "families": {k: {str(s): arm for s, arm in v.items()} for k, v in cfg["families"].items()},
        "metrics": {m: {"label": labels[m], "root": M["root"], "spec": M["spec"], "n_clips": len(M["keys"]),
                        "n_videos": M["n_videos"], "families_scored": sorted(M["families"]),
                        "families_not_scored": M["missing"]} for m, M in inputs.items()},
        "not_scored": not_scored,
        "grid_size": {"pairs": len(cfg["pairs"]), "metrics": len(inputs), "comparisons": len(rows)},
        "summary": summary,
        "parity": parity,
        "published_check": published,
        "comparisons": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"  wrote {a.out}")
    plot(rows, summary, cfg, labels, a.fig_stem)
    write_tex(rows, summary, cfg, out["metrics"], a.out, a.tex)


if __name__ == "__main__":
    main()
