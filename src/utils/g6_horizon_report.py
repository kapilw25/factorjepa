"""G6 report: horizon curves, skill vs token median and M2 spreads from the N27 eval outputs. CPU-only.

Built Mon Dec 7 2026 for plan row G6 (overleaf/TODOs.md; runbook overleaf/runbook_gpu.md "G6: horizon curve and M2
outputs"). Reads, per arm, the files the G6 eval pass writes (HELDOUT_EVAL_PLAN=g6, scripts/heldout_video_eval.sh):
  <root>/<m2-dir>/<prefix><arm>/per_clip_m2_stats.npz       (m12d, pipeline.yaml artifacts.per_clip_m2_stats)
      clip_keys (N,) str, l1, sq_err, pred_spread, target_spread, median_l1 (N,) float32, definitions (JSON str)
  <root>/<steps-dir>/<prefix><arm>/per_clip_steps_<m>.npz   (m12e, artifacts.per_clip_steps_fmt), m = every metric of
      pipeline.yaml probe.heldout_eval_plans.<plan>.m12e_metrics: steps (N, K) float32, clip_keys (N,) str,
      axes (JSON [{name, values}], one axis of K values) and reduction (str)
Nothing is recomputed on a GPU; every array is checked for its fields, shapes, finite values, unique clip keys and
identical step axes across arms (any mismatch stops the run).

Outputs one JSON (--out):
  horizon.<m>            per step of each metric: per arm mean, per method (seeds pooled) mean, and the paired
                         differences of --pairs (B minus A), each with a 95% interval
  skill_vs_token_median  1 - sum(L1) / sum(token-median L1) on the same masks (per_clip_m2_stats l1 and median_l1),
                         a cheap proxy for G9's common-target score; per arm, per method and per pair
  m2_spread              target spread, prediction spread and contraction = sum(prediction spread) / sum(target
                         spread), per arm, per method and per pair

Interval recipe (one recipe for every number): a crossed seed x source-video bootstrap, BCa via scipy.stats.bootstrap
(paired=False, so seeds and videos are drawn independently). Each resample draws the family's seeds (when it has
several) and the source videos with replacement; the statistic is the mean over the drawn seeds of the clip-weighted
mean over the drawn videos' clips (for ratios: the per-seed ratio of the summed numerator and denominator). In a pair
A:B the seeds are paired by position (seed s of A with seed s of B, as in utils.variance_split); a one-seed family is
held fixed and each seed of the other family is compared with it. With one seed (plain, every single arm) only videos
are drawn and the seed term is not estimable (recorded as such). Video id per clip = utils.action_labels.
_extract_video_id, the id utils.paired_ladder clusters on; per-video sums come from utils.variance_split.cell_table.
Methods with 2+ seeds also carry seed_t_ci, the t interval over the per-seed values (df = seeds - 1), the M1
seed-level check: with 3 seeds the bootstrap's seed term is coarse, so read both. n_resamples, ci_level and the RNG
seed come from configs/pipeline.yaml (bootstrap.n_iterations, bootstrap.ci_level, data_prep.default_seed) via
utils.bootstrap; BCa switches to percentile above eval.bca_max_n videos, as in utils.bootstrap.paired_bca.

USAGE (devbox, repo root, after outputs/heldout_video_g6 is downloaded):
  set -o pipefail; /workspace/cita_ecliptica/venv_CITA/bin/python -I -u src/utils/g6_horizon_report.py \\
      --root outputs/heldout_video_g6 --m2-dir probe_future_mse --steps-dir predictor_temporal --eval-plan g6 \\
      --arm-prefix vjepa_2_1_vitg_ \\
      --family plain=pretrain_encoder \\
      --family RAW=surgery_raw_encoder,surgery_raw_seed2_encoder,surgery_raw_seed3_encoder \\
      --family FactorJEPA=surgical_3stage_DI_diheavy_encoder,surgical_3stage_DI_diheavy_seed2_encoder,surgical_3stage_DI_diheavy_seed3_encoder \\
      --family LoRA=peft_lora_encoder,peft_lora_seed2_encoder,peft_lora_seed3_encoder \\
      --pairs plain:FactorJEPA plain:RAW plain:LoRA RAW:FactorJEPA --max-missing-frac 0 \\
      --out knowledge-base/results/g6_horizon_1B10k_heldout.json \\
      2>&1 | tee logs/g6_horizon_report_$(date +%Y%m%d_%H%M%S).log
A frozen line is added with --family frozen=frozen when <root> holds the frozen arm's files.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import bootstrap as scipy_bootstrap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.bootstrap import CI_LEVEL, N_BOOTSTRAP, _BCA_MAX_N, _DEFAULT_SEED  # noqa: E402
from utils.config import get_pipeline_config  # noqa: E402
from utils.data_paths import artifact  # noqa: E402
from utils.variance_split import _r, cell_table  # noqa: E402

# Field names of the N27 npz formats (written by m12d run_forward_stage and m12e save_steps_npz).
STEP_FIELDS = ("steps", "clip_keys", "axes", "reduction")
M2_FIELDS = ("clip_keys", "definitions")
M2_L1, M2_MEDIAN, M2_TARGET, M2_PRED = "l1", "median_l1", "target_spread", "pred_spread"


# ── loading and checks ────────────────────────────────────────────────

def load_npz(path: Path, fields: tuple) -> dict:
    """All arrays of one npz (allow_pickle=False, as the writers document); fails on a missing file or field."""
    if not path.is_file():
        raise FileNotFoundError(f"missing input {path}")
    with np.load(path, allow_pickle=False) as z:
        missing = [f for f in fields if f not in z.files]
        if missing:
            raise RuntimeError(f"{path}: fields {missing} absent (has {z.files})")
        return {f: z[f] for f in z.files}


def key_rows(keys: np.ndarray, path: Path) -> dict:
    """{clip_key: row} of a 1-D key array; fails on duplicates."""
    if keys.ndim != 1:
        raise RuntimeError(f"{path}: clip_keys has shape {keys.shape}, expected (N,)")
    rows = {str(k): i for i, k in enumerate(keys)}
    if len(rows) != len(keys):
        raise RuntimeError(f"{path}: {len(keys) - len(rows)} duplicate clip keys")
    return rows


def check_values(arr: np.ndarray, shape: tuple, path: Path, name: str) -> None:
    if arr.shape != shape:
        raise RuntimeError(f"{path}: {name} has shape {arr.shape}, expected {shape}")
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"{path}: {name} has {int(np.sum(~np.isfinite(arr)))} non-finite values")


def load_steps(path: Path) -> dict:
    """One per_clip_steps_<m>.npz: {rows, steps (N, K), axis {name, values}, reduction}."""
    z = load_npz(path, STEP_FIELDS)
    rows = key_rows(z["clip_keys"], path)
    axes = json.loads(str(z["axes"]))
    if len(axes) != 1:
        raise RuntimeError(f"{path}: {len(axes)} step axes; this report handles metrics with exactly one")
    k = len(axes[0]["values"])
    check_values(z["steps"], (len(rows), k), path, "steps")
    return {"rows": rows, "steps": z["steps"].astype(np.float64), "axis": axes[0], "reduction": str(z["reduction"])}


def load_m2(path: Path) -> dict:
    """One per_clip_m2_stats.npz: {rows, definitions, <stat>: (N,)} for every stat its definitions name."""
    z = load_npz(path, M2_FIELDS)
    rows = key_rows(z["clip_keys"], path)
    defs = json.loads(str(z["definitions"]))
    need = [n for n in (M2_L1, M2_MEDIAN, M2_TARGET, M2_PRED) if n not in defs]
    if need:
        raise RuntimeError(f"{path}: definitions lack {need} (has {sorted(defs)})")
    absent = [n for n in defs if n not in z]
    if absent:
        raise RuntimeError(f"{path}: arrays {absent} named in definitions are absent")
    out = {"rows": rows, "definitions": defs}
    for n in defs:
        check_values(z[n], (len(rows),), path, n)
        out[n] = z[n].astype(np.float64)
    return out


def aligned(table: dict, keys: list, field: str) -> np.ndarray:
    """Rows of table[field] in the order of keys."""
    idx = np.array([table["rows"][k] for k in keys])
    return table[field][idx]


# ── interval recipe ───────────────────────────────────────────────────

def mean_fn(sums: np.ndarray, counts: np.ndarray):
    """Per-seed clip-weighted mean over a video draw: sums (S, V), counts (V,) -> fn(vi (B, V')) -> (S, B)."""
    return lambda vi: sums[:, vi].sum(axis=-1) / counts[vi].sum(axis=-1)


def ratio_fn(num: np.ndarray, den: np.ndarray, one_minus: bool):
    """Per-seed ratio of summed num and den (S, V) over a video draw; one_minus gives 1 - ratio (a skill score)."""
    def f(vi):
        r = num[:, vi].sum(axis=-1) / den[:, vi].sum(axis=-1)
        return 1.0 - r if one_minus else r
    return f


def seed_video_interval(per_seed, n_seeds: int, n_videos: int) -> dict:
    """Point value and crossed seed x video BCa interval of mean_s per_seed(videos)[s] (module docstring)."""
    full = per_seed(np.arange(n_videos)[None, :])[:, 0]
    if full.shape != (n_seeds,):
        raise RuntimeError(f"per-seed values have shape {full.shape}, expected ({n_seeds},)")
    point = float(full.mean())
    method = "BCa" if n_videos <= _BCA_MAX_N else "percentile"
    if n_seeds > 1:
        def stat(si, vi, axis=-1):
            si, vi = np.asarray(si, dtype=np.intp), np.asarray(vi, dtype=np.intp)
            lead = np.broadcast_shapes(si.shape[:-1], vi.shape[:-1])
            si = np.broadcast_to(si, lead + si.shape[-1:]).reshape(-1, si.shape[-1])
            vi = np.broadcast_to(vi, lead + vi.shape[-1:]).reshape(-1, vi.shape[-1])
            vals = per_seed(vi)                                   # (S, B)
            return np.take_along_axis(vals.T, si, axis=1).mean(axis=1).reshape(lead)
        data = (np.arange(n_seeds), np.arange(n_videos))
    else:
        def stat(vi, axis=-1):
            vi = np.asarray(vi, dtype=np.intp)
            lead = vi.shape[:-1]
            return per_seed(vi.reshape(-1, vi.shape[-1]))[0].reshape(lead)
        data = (np.arange(n_videos),)
    res = scipy_bootstrap(data, stat, paired=False, vectorized=True, method=method, n_resamples=N_BOOTSTRAP,
                          confidence_level=CI_LEVEL, rng=np.random.default_rng(_DEFAULT_SEED))
    lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise RuntimeError(f"{method} interval is not finite ({lo}, {hi}); degenerate bootstrap distribution")
    out = {"n_seeds": n_seeds, "interval_method": method, "mean": _r(point), "ci": [_r(lo), _r(hi)]}
    if n_seeds == 1:
        out["seed_term"] = "not estimable (one seed): the interval resamples source videos only"
    else:
        sd = float(full.std(ddof=1))
        half = float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, n_seeds - 1)) * sd / np.sqrt(n_seeds)
        out.update({"seed_values": [_r(x) for x in full], "seed_sd": _r(sd),
                    "seed_t_ci": [_r(point - half), _r(point + half)]})
    return out


def verdict(ci: list) -> str:
    if ci[0] > 0:
        return "B higher"
    if ci[1] < 0:
        return "B lower"
    return "not separable"


def quantity(build, families: dict, pairs: list, n_videos: int) -> dict:
    """Per arm, per method and per pair intervals of one quantity; build(arms) -> per-seed fn over those arms."""
    out = {"arms": {}, "methods": {}, "pairs": {}}
    for fam, arms in families.items():
        for arm in arms:
            out["arms"][arm] = seed_video_interval(build([arm]), 1, n_videos)
        out["methods"][fam] = {"arms": arms, **seed_video_interval(build(arms), len(arms), n_videos)}
    for p in pairs:
        fa, fb = p.split(":")
        sa, sb = len(families[fa]), len(families[fb])
        f_a, f_b = build(families[fa]), build(families[fb])
        res = seed_video_interval(lambda vi: f_b(vi) - f_a(vi), max(sa, sb), n_videos)
        res["delta"] = f"{fb} minus {fa}"
        res["seed_pairing"] = ("by position (seed s of A with seed s of B)" if sa == sb and sa > 1 else
                               "one arm each" if sa == sb else
                               f"{fa if sa == 1 else fb} has one seed, held fixed against each seed of "
                               f"{fb if sa == 1 else fa}")
        res["verdict"] = verdict(res["ci"])
        if "seed_t_ci" in res:
            res["verdict_seed_t"] = verdict(res["seed_t_ci"])
        out["pairs"][p] = res
    return out


def stack_steps(per_step: list) -> dict:
    """[quantity() per step] -> one quantity() whose numbers are lists over steps."""
    fixed = ("n_seeds", "interval_method", "arms", "delta", "seed_pairing", "seed_term")
    out = {}
    for group in ("arms", "methods", "pairs"):
        out[group] = {}
        for name in per_step[0][group]:
            entries = [s[group][name] for s in per_step]
            merged = {}
            for key in entries[0]:
                vals = [e[key] for e in entries]
                if key in fixed:
                    if any(v != vals[0] for v in vals):
                        raise RuntimeError(f"{group}/{name}/{key} differs across steps: {vals}")
                    merged[key] = vals[0]
                else:
                    merged[key] = vals
            out[group][name] = merged
    return out


# ── main ──────────────────────────────────────────────────────────────

def parse_families(items: list) -> dict:
    fams = {}
    for f in items:
        if "=" not in f:
            raise ValueError(f"--family {f!r}: expected NAME=arm[,arm...]")
        name, arms = f.split("=", 1)
        if name in fams:
            raise ValueError(f"--family {name} given twice")
        fams[name] = [a for a in arms.split(",") if a]
        if not fams[name]:
            raise ValueError(f"--family {name}: no arms")
    every = [a for arms in fams.values() for a in arms]
    if len(set(every)) != len(every):
        raise ValueError(f"an arm sits in two families: {every}")
    return fams


def check_pairs(pairs: list, fams: dict) -> None:
    for p in pairs:
        if p.count(":") != 1:
            raise ValueError(f"pair {p!r}: expected A:B")
        a, b = p.split(":")
        if a not in fams or b not in fams:
            raise ValueError(f"pair {p} names a family not given with --family ({sorted(fams)})")
        sa, sb = len(fams[a]), len(fams[b])
        if sa != sb and 1 not in (sa, sb):
            raise ValueError(f"pair {p}: {sa} vs {sb} seeds; seeds pair by position or one side has one seed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="eval root, e.g. outputs/heldout_video_g6")
    ap.add_argument("--m2-dir", required=True, help="m12d output dir under --root (holds <variant>/)")
    ap.add_argument("--steps-dir", required=True, help="m12e output dir under --root (holds <variant>/)")
    ap.add_argument("--eval-plan", required=True, help="pipeline.yaml probe.heldout_eval_plans key (step metrics)")
    ap.add_argument("--arm-prefix", required=True, help="variant = prefix + arm")
    ap.add_argument("--family", action="append", required=True, help="NAME=arm_seed1,arm_seed2,... (seed order)")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B family names, delta = B minus A")
    ap.add_argument("--max-missing-frac", required=True, type=float,
                    help="largest share of a file's clips allowed to fall outside the clips every file shares")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    t0 = time.time()
    fams = parse_families(a.family)
    check_pairs(a.pairs, fams)
    plans = get_pipeline_config()["probe"]["heldout_eval_plans"]
    if a.eval_plan not in plans:
        raise ValueError(f"--eval-plan {a.eval_plan!r} not in pipeline.yaml probe.heldout_eval_plans ({sorted(plans)})")
    metrics = plans[a.eval_plan]["m12e_metrics"].split()
    arms = [x for v in fams.values() for x in v]
    print(f"[g6] {len(arms)} arms in {len(fams)} families {list(fams)}; step metrics {metrics} "
          f"(plan {a.eval_plan}); n_resamples {N_BOOTSTRAP}, ci_level {CI_LEVEL}, seed {_DEFAULT_SEED}")

    m2 = {arm: load_m2(a.root / a.m2_dir / (a.arm_prefix + arm) / artifact("per_clip_m2_stats")) for arm in arms}
    steps = {m: {arm: load_steps(a.root / a.steps_dir / (a.arm_prefix + arm) / artifact("per_clip_steps_fmt").format(m))
                 for arm in arms} for m in metrics}

    defs0 = m2[arms[0]]["definitions"]
    for arm in arms[1:]:
        if m2[arm]["definitions"] != defs0:
            raise RuntimeError(f"{arm}: per_clip_m2_stats definitions differ from {arms[0]}'s")
    for m in metrics:
        ax0, red0 = steps[m][arms[0]]["axis"], steps[m][arms[0]]["reduction"]
        for arm in arms[1:]:
            if steps[m][arm]["axis"] != ax0 or steps[m][arm]["reduction"] != red0:
                raise RuntimeError(f"{m}: {arm}'s step axis or reduction differs from {arms[0]}'s "
                                   f"({steps[m][arm]['axis']} vs {ax0})")

    tables = [("m2", arm, m2[arm]) for arm in arms] + [(m, arm, steps[m][arm]) for m in metrics for arm in arms]
    shared = set(tables[0][2]["rows"])
    for _, _, t in tables[1:]:
        shared &= set(t["rows"])
    if not shared:
        raise RuntimeError("no clip key is shared by every input file")
    keys = sorted(shared)
    worst = max(1 - len(keys) / len(t["rows"]) for _, _, t in tables)
    if worst > a.max_missing_frac:
        bad = [(src, arm, len(t["rows"])) for src, arm, t in tables if 1 - len(keys) / len(t["rows"]) > a.max_missing_frac]
        raise RuntimeError(f"{len(keys)} shared clips; files with more than --max-missing-frac {a.max_missing_frac} "
                           f"of their clips outside the shared set: {bad[:6]}")
    vids = np.array([_extract_video_id(k) for k in keys])
    uniq, vid_index = np.unique(vids, return_inverse=True)
    n_videos = len(uniq)
    counts = np.bincount(vid_index, minlength=n_videos).astype(np.float64)
    print(f"[g6] {len(keys)} shared clips from {n_videos} source videos (largest share outside: {worst:.4f})")

    def sums(values_by_arm: dict, sel: list) -> np.ndarray:
        """(S, V) per-video sums for the arms in sel (cell_table gives per-video means)."""
        return cell_table(np.stack([values_by_arm[x] for x in sel]), vid_index, n_videos) * counts[None, :]

    out = {"what": "G6 horizon curves, skill vs token median and M2 spreads (module docstring of "
                   "src/utils/g6_horizon_report.py has the definitions and the interval recipe)",
           "root": str(a.root), "m2_dir": a.m2_dir, "steps_dir": a.steps_dir, "eval_plan": a.eval_plan,
           "arm_prefix": a.arm_prefix, "families": fams, "pairs": a.pairs,
           "n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "bootstrap_seed": _DEFAULT_SEED,
           "interval_recipe": "crossed seed x source-video bootstrap, BCa via scipy.stats.bootstrap; seeds paired by "
                              "position in pairs; one-seed families held fixed (seed term not estimable); "
                              "seed_t_ci = t interval over per-seed values, df = seeds - 1",
           "clips": {"n_shared": len(keys), "n_videos": int(n_videos),
                     "per_file": {f"{src}:{arm}": len(t["rows"]) for src, arm, t in tables}},
           "horizon": {}, "skill_vs_token_median": {}, "m2_spread": {}}

    for m in metrics:
        t1 = time.time()
        ax = steps[m][arms[0]]["axis"]
        per_arm = {arm: aligned(steps[m][arm], keys, "steps") for arm in arms}       # (C, K)
        per_step = []
        for k in range(len(ax["values"])):
            col = {arm: per_arm[arm][:, k] for arm in arms}
            per_step.append(quantity(lambda sel, col=col: mean_fn(sums(col, sel), counts), fams, a.pairs, n_videos))
        out["horizon"][m] = {"axis": ax, "reduction": steps[m][arms[0]]["reduction"], **stack_steps(per_step)}
        print(f"[g6] horizon {m}: {len(ax['values'])} steps {ax['name']}={ax['values']} in {time.time() - t1:.1f}s")
        for fam, r in out["horizon"][m]["methods"].items():
            print(f"       {fam:12s} mean {[round(x, 4) for x in r['mean']]}")
        for p, r in out["horizon"][m]["pairs"].items():
            print(f"       {r['delta']:28s} {[round(x, 5) for x in r['mean']]} {r['verdict']}")

    t1 = time.time()
    col = {f: {arm: aligned(m2[arm], keys, f) for arm in arms} for f in (M2_L1, M2_MEDIAN, M2_TARGET, M2_PRED)}
    out["skill_vs_token_median"] = {
        "definition": "1 - sum over clips of L1 / sum over clips of token-median L1, per seed, on the same masks "
                      "(per_clip_m2_stats l1 and median_l1); higher = further below the clip's own constant "
                      "token-median prediction. A cheap proxy for G9's common-target score",
        "m2_definitions": defs0,
        **quantity(lambda sel: ratio_fn(sums(col[M2_L1], sel), sums(col[M2_MEDIAN], sel), True), fams, a.pairs,
                   n_videos)}
    out["m2_spread"] = {
        "definitions": {M2_TARGET: defs0[M2_TARGET], M2_PRED: defs0[M2_PRED],
                        "contraction": "sum over clips of pred_spread / sum over clips of target_spread, per seed "
                                       "(below 1 = predictions spread less than their targets)"},
        M2_TARGET: quantity(lambda sel: mean_fn(sums(col[M2_TARGET], sel), counts), fams, a.pairs, n_videos),
        M2_PRED: quantity(lambda sel: mean_fn(sums(col[M2_PRED], sel), counts), fams, a.pairs, n_videos),
        "contraction": quantity(lambda sel: ratio_fn(sums(col[M2_PRED], sel), sums(col[M2_TARGET], sel), False),
                                fams, a.pairs, n_videos)}
    print(f"[g6] skill vs token median and M2 spreads in {time.time() - t1:.1f}s")
    for name, q in (("skill", out["skill_vs_token_median"]), ("contraction", out["m2_spread"]["contraction"])):
        for fam, r in q["methods"].items():
            print(f"       {name:11s} {fam:12s} {r['mean']:+.5f} [{r['ci'][0]:+.5f}, {r['ci'][1]:+.5f}]")
        for p, r in q["pairs"].items():
            print(f"       {name:11s} {r['delta']:28s} {r['mean']:+.5f} [{r['ci'][0]:+.5f}, {r['ci'][1]:+.5f}] "
                  f"{r['verdict']}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(a.out)
    print(f"[g6] wrote {a.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
