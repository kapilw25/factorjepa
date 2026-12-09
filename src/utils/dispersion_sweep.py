"""G15 lambda sweep: the lambda list for the run loop, and the report that picks lambda on VALIDATION data only.

Each sweep run is a short POC run of surgery_raw_dispersion_encoder (src/m09g_dispersion_encoder.py) started by
scripts/run_train.sh with DISPERSION_SWEEP_LAMBDA=<lambda>: dispersion.sweep.max_epochs epochs, written to
<train root>/m09g_dispersion_sweep/lam_<lambda>. Its training_summary.json carries
  best_ckpt.probe_record   the trainer's best checkpoint (lowest validation Future-frame L1, its own rule) with
                           future_l1 and val_dispersion, both on the validation probe clips, with 95% CI half-widths;
  dispersion               lambda, D_start (training batches) and d_val_start (the starting encoder's D on the same
                           validation clips).
The report reads nothing else: no test clip enters the choice. Rule (dispersion.sweep.select in the train yaml):
keep the lambdas whose validation Future-frame L1 is at most max_future_l1_increase above the reference lambda's
run (RAW's L1 gain kept), then take the one whose validation D is closest to the starting encoder's validation D
(coherence recovered); a tie goes to the smaller lambda. The chosen value is then written by hand into
dispersion.lambda (null until then, so the three seed runs cannot start before the sweep).

USAGE (repo root; CPU only):
  python -u src/utils/dispersion_sweep.py lambdas --train-config configs/train/surgery_raw_dispersion_encoder.yaml
  python -u src/utils/dispersion_sweep.py report --train-config configs/train/surgery_raw_dispersion_encoder.yaml \
      --sweep-root outputs/poc/vjepa_2_1_vitg_1B/train/m09g_dispersion_sweep \
      --out outputs/poc/vjepa_2_1_vitg_1B/train/m09g_dispersion_sweep/lambda_choice.json \
      2>&1 | tee logs/g15_lambda_report_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import json
import math
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import load_train_config_with_extends  # noqa: E402
from utils.data_paths import artifact  # noqa: E402


def lambda_token(lam: float) -> str:
    """The text one lambda has in the run loop, in DISPERSION_SWEEP_LAMBDA and in the run folder lam_<token>."""
    return repr(float(lam))


def sweep_cfg(train_config: str) -> dict:
    """dispersion.sweep of the train yaml (extends chain resolved), validated: a non-empty list of distinct finite
    lambdas >= 0, positive integer max_epochs, the reference lambda in the list, a finite tolerance >= 0."""
    sw = load_train_config_with_extends(train_config)["dispersion"]["sweep"]
    lams = [float(x) for x in sw["lambdas"]]
    if not lams or len(set(lams)) != len(lams) or not all(math.isfinite(x) and x >= 0.0 for x in lams):
        raise ValueError(f"dispersion.sweep.lambdas must be distinct finite numbers >= 0, got {sw['lambdas']!r}")
    if not (isinstance(sw["max_epochs"], int) and sw["max_epochs"] >= 1):
        raise ValueError(f"dispersion.sweep.max_epochs must be an integer >= 1, got {sw['max_epochs']!r}")
    sel = sw["select"]
    if float(sel["reference_lambda"]) not in lams:
        raise ValueError(f"dispersion.sweep.select.reference_lambda={sel['reference_lambda']} is not in the "
                         f"sweep lambdas {lams}")
    tol = float(sel["max_future_l1_increase"])
    if not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError(f"dispersion.sweep.select.max_future_l1_increase must be finite and >= 0, got {tol}")
    return {"lambdas": lams, "max_epochs": sw["max_epochs"],
            "reference_lambda": float(sel["reference_lambda"]), "max_future_l1_increase": tol}


def read_run(run_dir: Path, lam: float, max_epochs: int) -> dict:
    """One sweep run's validation numbers at its best checkpoint. FATAL (RuntimeError) on a missing or
    unfinished run, a run of another lambda or epoch budget, or a best checkpoint without the validation D."""
    path = run_dir / artifact("training_summary")
    if not path.is_file():
        raise RuntimeError(f"lambda {lam}: {path} missing (run not finished, or not run)")
    s = json.loads(path.read_text())
    d = s["dispersion"]
    if float(d["lambda"]) != lam or d["max_epochs"] != max_epochs:
        raise RuntimeError(f"{run_dir}: run has lambda={d['lambda']} max_epochs={d['max_epochs']}, the sweep "
                           f"expects lambda={lam} max_epochs={max_epochs}")
    best = s["best_ckpt"]
    if best is None or best["probe_record"] is None:
        raise RuntimeError(f"{run_dir}: no best checkpoint (probe off?), so no validation scores")
    pr = best["probe_record"]
    for k in ("future_l1", "future_l1_ci_half", "val_dispersion", "val_dispersion_ci_half", "val_dispersion_n_clips"):
        if pr[k] is None or (isinstance(pr[k], float) and not math.isfinite(pr[k])):
            raise RuntimeError(f"{run_dir}: best probe record has {k}={pr[k]!r}")
    if d["d_val_start"] is None:
        raise RuntimeError(f"{run_dir}: dispersion.d_val_start is null (probe off?)")
    return {"lambda": lam, "run_dir": str(run_dir), "best_step": best["global_step"], "steps": s["steps"],
            "future_l1": pr["future_l1"], "future_l1_ci_half": pr["future_l1_ci_half"],
            "val_dispersion": pr["val_dispersion"], "val_dispersion_ci_half": pr["val_dispersion_ci_half"],
            "d_val_start": d["d_val_start"], "d_val_start_ci_half": d["d_val_start_ci_half"],
            "val_dispersion_change": pr["val_dispersion"] - d["d_val_start"],
            "n_val_clips": pr["val_dispersion_n_clips"], "d_start": d["d_start"]}


def select(rows: list, reference_lambda: float, max_future_l1_increase: float) -> dict:
    """The rule of the module docstring. rows: read_run outputs. Returns {chosen, reference, eligible}."""
    ref = next(r for r in rows if r["lambda"] == reference_lambda)
    cap = ref["future_l1"] + max_future_l1_increase
    eligible = [r for r in rows if r["future_l1"] <= cap]          # the reference itself always qualifies
    chosen = min(eligible, key=lambda r: (abs(r["val_dispersion_change"]), r["lambda"]))
    return {"chosen_lambda": chosen["lambda"], "reference_lambda": reference_lambda,
            "future_l1_cap": cap, "eligible_lambdas": [r["lambda"] for r in eligible]}


def report(train_config: str, sweep_root: Path, out: Path) -> dict:
    sw = sweep_cfg(train_config)
    rows = [read_run(sweep_root / f"lam_{lambda_token(lam)}", lam, sw["max_epochs"])
            for lam in tqdm(sw["lambdas"], desc="sweep runs", unit="run")]
    n_val = {r["n_val_clips"] for r in rows}
    if len(n_val) != 1:
        raise RuntimeError(f"sweep runs scored on different validation clip counts {sorted(n_val)}")
    choice = select(rows, sw["reference_lambda"], sw["max_future_l1_increase"])
    result = {"train_config": train_config, "sweep_root": str(sweep_root), "split": "validation",
              "n_val_clips": n_val.pop(), "rule": {k: sw[k] for k in ("reference_lambda", "max_future_l1_increase")},
              "runs": rows, **choice,
              "yaml_line": f"dispersion.lambda: {choice['chosen_lambda']}   # in {train_config}"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"G15 lambda sweep on {result['n_val_clips']} validation clips "
          f"(best checkpoint = lowest validation Future-frame L1)")
    print("| lambda | Future-frame L1 (95% CI) | validation D (95% CI) | D change from start | eligible |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['lambda']} | {r['future_l1']:.4f} ± {r['future_l1_ci_half']:.4f} | "
              f"{r['val_dispersion']:.4f} ± {r['val_dispersion_ci_half']:.4f} | {r['val_dispersion_change']:+.4f} | "
              f"{'yes' if r['lambda'] in choice['eligible_lambdas'] else 'no'} |")
    print(f"starting encoder validation D = {rows[0]['d_val_start']:.4f}; Future-frame L1 cap = "
          f"{choice['future_l1_cap']:.4f} (lambda {sw['reference_lambda']} + {sw['max_future_l1_increase']})")
    print(f"chosen: {result['yaml_line']}")
    print(f"wrote {out}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_l = sub.add_parser("lambdas", help="print the sweep lambdas, space separated (for the run loop)")
    p_l.add_argument("--train-config", required=True)
    p_r = sub.add_parser("report", help="score every sweep run on validation data and pick lambda")
    p_r.add_argument("--train-config", required=True)
    p_r.add_argument("--sweep-root", required=True, type=Path)
    p_r.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.cmd == "lambdas":
        print(" ".join(lambda_token(x) for x in sweep_cfg(a.train_config)["lambdas"]))
    else:
        report(a.train_config, a.sweep_root, a.out)


if __name__ == "__main__":
    main()
