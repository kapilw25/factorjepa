"""Motion cosine on encoder features only. CPU only; reads the arrays the eval modules saved, recomputes nothing on a GPU.

Why: the saved pooled test features of every adapted arm are [encoder dims | motion-aux head outputs, zero padded]
(m12b_motion_cos appends the head each arm trained with cross-entropy on the motion classes), while the frozen backbone
has no head, so the saved Motion cosine scores the models on different features. This module rescores every arm on its
first model.embed_dim columns, so all arms are scored on the same features. Built Thu Dec 3 2026 for FactorJEPA plan
row N32 (owner decision "Encoder-only, fix text").

Per eval set (--eval-set) and per arm folder under ROOT/MOTION_DIR (every folder there is scored):
  1. width check: the pooled width must be model.embed_dim (no head) or embed_dim + --head-width, else stop;
  2. parity: the score function of the m12b cosine stage (_per_clip_motion_score, loaded from --metric-source, because
     importing that module needs the GPU video stack) on the full saved features must reproduce the saved per-clip
     Motion cosine within --recompute-tol, else stop;
  3. the same function on columns [:embed_dim] gives the encoder-only score (head-only score kept as context); per-arm
     95% interval via utils.bootstrap.bootstrap_ci, as m12b computes it for the saved score;
  4. the encoder-only per-clip array and its clip keys are written under --perclip-out/<set>/<MOTION_DIR>/<arm>/ with
     the pipeline.yaml artifact names, so utils.paired_ladder and utils.density_split read them as they read the saved.
Comparisons, old = saved per-clip score, new = encoder-only; delta B minus A on the shared clip keys (utils.paired_ladder
convention); clip BCa via utils.bootstrap.paired_bca, video-clustered via utils.paired_ladder.video_clustered_ci:
  --pair SET:A:B                     one paired comparison
  --seed-family NAME=SET:a1,a2,...   mean and sample SD of the arm means over seeds
  --seed-pairs NAME=SET:FAMA:FAMB    the two families' seeds paired by position: per-pair deltas, their mean, signs and
                                     a seed-level t interval
  --rival NAME=SET:OURS:r1,r2,...    the rival with the highest mean and OURS minus that rival (Table 1 rows)
  --rank-corr NAME=SETA:SETB         Spearman rho of arm means over the arms both sets share (m13 scale_replication)
  --forest NAME=SET:o1,o2:c1,c2      m13 plot_forest mode ci: (best OURS mean - best competitor mean) / sqrt(h_o^2 + h_c^2),
                                     h = per-arm interval half widths (old: m12b's saved score_ci; new: bootstrap_ci)
n_resamples, ci_level, seed and the BCa size switch come from configs/pipeline.yaml through utils.bootstrap.

Usage (run from the folder that holds the downloaded outputs/ tree, so roots stay repo-relative; R = repo checkout):
  python -u $R/src/utils/motion_cos_encoder_only.py --metric-source $R/src/m12b_motion_cos.py \\
      --eval-set 2B10k=outputs/poc/vjepa_2_1_vitG_2B/eval/eval_10k:probe_motion_cos:probe_action:vjepa_2_1_:$R/configs/model/vjepa2_1.yaml \\
      --eval-set 1B10k=outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k:probe_motion_cos:probe_action:vjepa_2_1_vitg_:$R/configs/model/vjepa2_1_vitg.yaml \\
      --eval-set 1B115k=outputs/full/vjepa_2_1_vitg_1B/eval/full:probe_motion_cos:probe_action:vjepa_2_1_vitg_:$R/configs/model/vjepa2_1_vitg.yaml \\
      --eval-set heldout=outputs/heldout_video:probe_motion_cos:probe_action:vjepa_2_1_vitg_:$R/configs/model/vjepa2_1_vitg.yaml \\
      --eval-set western=outputs/western_ref:probe_motion_cos:probe_action:vjepa_2_1_vitg_:$R/configs/model/vjepa2_1_vitg.yaml \\
      --head-width 48 --recompute-tol 1e-5 \\
      --pair 2B10k:pretrain_encoder:surgery_raw_encoder --pair 2B10k:surgery_raw_encoder:surgical_3stage_DI_diheavy_encoder \\
      --seed-family RAW=heldout:surgery_raw_encoder,surgery_raw_seed2_encoder,surgery_raw_seed3_encoder \\
      --seed-family Ours=heldout:surgical_3stage_DI_diheavy_encoder,surgical_3stage_DI_diheavy_seed2_encoder,surgical_3stage_DI_diheavy_seed3_encoder \\
      --seed-pairs Ours_minus_RAW=heldout:RAW:Ours \\
      --rival 2B10k=2B10k:surgical_3stage_DI_diheavy_encoder:frozen,full_ft_encoder,lpft_encoder,pretrain_encoder,peft_lora_encoder,peft_dora_encoder,surgical_autorgn_encoder \\
      --rank-corr 2B_vs_1B=2B10k:1B10k \\
      --forest 1B115k=1B115k:surgical_3stage_DI_diheavy_encoder:frozen,peft_lora_encoder \\
      --perclip-out <scratch>/motion_cos_encoder_only_perclip \\
      --out $R/overleaf/v4_AAAI_workshop/common/results/motion_cos_encoder_only.json \\
      2>&1 | tee $R/logs/motion_cos_encoder_only_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.action_labels import load_action_labels  # noqa: E402
from utils.bootstrap import paired_bca, bootstrap_ci, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED, _BCA_MAX_N  # noqa: E402
from utils.data_paths import artifact  # noqa: E402
from utils.paired_ladder import aligned_delta, video_clustered_ci  # noqa: E402
from utils.variance_split import _r  # noqa: E402

_SCORE_FN = "_per_clip_motion_score"   # the m12b cosine-stage function (src/m12b_motion_cos.py run_cosine_stage)
_REPO = Path(__file__).resolve().parents[2]
_MIN_SEEDS_FOR_SD = 2


def _rel(p) -> str:
    """Repo-relative string when the path sits inside the repo, else the path as given."""
    rp = Path(p).resolve()
    return str(rp.relative_to(_REPO)) if rp.is_relative_to(_REPO) else str(p)


def load_m12b_score_fn(source: Path):
    """Return m12b_motion_cos._per_clip_motion_score, compiled from the module's own source text together with the
    module-level constants it reads. Importing the module itself would need the GPU video stack (PyAV)."""
    tree = ast.parse(source.read_text())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == _SCORE_FN]
    if len(fn) != 1:
        raise RuntimeError(f"{source}: expected exactly one def {_SCORE_FN}, found {len(fn)}")
    used = {n.id for n in ast.walk(fn[0]) if isinstance(n, ast.Name)}
    consts = [n for n in tree.body if isinstance(n, ast.Assign)
              and all(isinstance(t, ast.Name) and t.id in used for t in n.targets)]
    ns = {"np": np}
    exec(compile(ast.Module(body=consts + fn, type_ignores=[]), str(source), "exec"), ns)  # noqa: S102
    return ns[_SCORE_FN]


def parse_eval_set(spec: str) -> tuple:
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    if len(parts) != 5:
        raise ValueError(f"--eval-set {spec}: want NAME=ROOT:MOTION_DIR:ACTION_DIR:ARM_PREFIX:MODEL_CONFIG")
    root, motion_dir, action_dir, prefix, model_cfg = parts
    return name, {"root": Path(root), "motion_dir": motion_dir, "action_dir": action_dir, "prefix": prefix,
                  "model_config": Path(model_cfg)}


def score_set(name: str, es: dict, fn, head_width: int, tol: float, perclip_out: Path) -> dict:
    """Score every arm folder of one eval set; returns per-arm summaries and the per-clip tables (old and new)."""
    embed_dim = int(yaml.safe_load(es["model_config"].read_text())["model"]["embed_dim"])
    labels = load_action_labels(es["root"] / es["action_dir"] / artifact("action_labels"))
    mdir = es["root"] / es["motion_dir"]
    arm_dirs = sorted(d for d in mdir.iterdir() if d.is_dir())
    if not arm_dirs:
        raise RuntimeError(f"{name}: no arm folders under {mdir}")
    arms, old, new = {}, {}, {}
    for d in arm_dirs:
        if not d.name.startswith(es["prefix"]):
            raise RuntimeError(f"{name}: arm folder {d.name} lacks the prefix {es['prefix']}")
        arm = d.name[len(es["prefix"]):]
        feats = np.load(d / artifact("pooled_features_test")).astype(np.float32)   # as m12b run_cosine_stage
        keys = [str(k) for k in np.load(d / artifact("clip_keys_test"), allow_pickle=True)]  # object str array
        saved = np.load(d / artifact("per_clip_motion_cos"))
        summary = json.loads((d / artifact("intra_inter_ratio")).read_text())
        if not (len(feats) == len(keys) == len(saved)):
            raise RuntimeError(f"{name}/{arm}: {len(feats)} pooled rows, {len(keys)} keys, {len(saved)} saved scores")
        width = feats.shape[1]
        if width not in (embed_dim, embed_dim + head_width):
            raise RuntimeError(f"{name}/{arm}: pooled width {width} is neither embed_dim {embed_dim} nor "
                               f"embed_dim + head width {embed_dim + head_width}")
        y = np.array([labels[k]["class_id"] for k in keys], dtype=np.int64)
        full, _, _ = fn(feats, y)
        diff = float(np.max(np.abs(full.astype(np.float64) - saved.astype(np.float64))))
        if diff > tol:
            raise RuntimeError(f"{name}/{arm}: recomputed Motion cosine differs from the saved one by {diff:.3g}")
        enc, enc_pos, enc_neg = fn(feats[:, :embed_dim], y)
        head = fn(feats[:, embed_dim:], y)[0] if width > embed_dim else None
        enc_ci = bootstrap_ci(enc.astype(np.float64))
        out_dir = perclip_out / name / es["motion_dir"] / d.name
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / artifact("per_clip_motion_cos"), enc)
        np.save(out_dir / artifact("clip_keys_test"), np.array(keys, dtype=object))
        arms[arm] = {
            "pooled_width": width, "head_width": width - embed_dim,
            "head_zero_columns": int(np.sum(np.all(feats[:, embed_dim:] == 0, axis=0))) if width > embed_dim else 0,
            "saved": {"mean": _r(saved.astype(np.float64).mean()), "summary_score_mean": summary["score_mean"],
                      "summary_score_ci": summary["score_ci"]},
            "recomputed_full": {"mean": _r(full.astype(np.float64).mean()), "max_abs_diff_vs_saved": float(f"{diff:.3g}")},
            "encoder_only": {"mean": _r(enc.astype(np.float64).mean()), "ci_lo": enc_ci["ci_lo"], "ci_hi": enc_ci["ci_hi"],
                             "ci_half": enc_ci["ci_half"], "pos_mean": _r(enc_pos.mean()), "neg_mean": _r(enc_neg.mean())},
            "head_only_mean": _r(head.astype(np.float64).mean()) if head is not None else None,
        }
        old[arm] = dict(zip(keys, saved.astype(np.float64)))
        new[arm] = dict(zip(keys, enc.astype(np.float64)))
        print(f"  {name:8s} {arm:52s} width {width} parity {diff:.1e} saved {arms[arm]['saved']['mean']:.5f} "
              f"encoder-only {arms[arm]['encoder_only']['mean']:.5f} [{enc_ci['ci_lo']:.5f}, {enc_ci['ci_hi']:.5f}]",
              flush=True)
    return {"summary": {"root": str(es["root"]), "motion_dir": es["motion_dir"], "arm_prefix": es["prefix"],
                        "model_config": _rel(es["model_config"]), "embed_dim": embed_dim,
                        "n_clips": len(next(iter(new.values()))),
                        "n_classes": int(len({labels[k]["class_id"] for k in next(iter(new.values()))})),
                        "arms": arms},
            "old": old, "new": new}


def _verdict(ci: list) -> str:
    return "B better" if ci[0] > 0 else ("B worse" if ci[1] < 0 else "not separable")


def compare(a: dict, b: dict) -> dict:
    """B minus A per clip on the shared keys: mean, clip BCa, video-clustered percentile (Motion cosine: higher better)."""
    d, keys = aligned_delta(a, b)
    clip = paired_bca(d)
    vid = video_clustered_ci(d, keys, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
    a_mean = float(np.mean([a[k] for k in keys]))
    c, v = [clip["ci_lo"], clip["ci_hi"]], [vid["ci_lo"], vid["ci_hi"]]
    return {"delta_mean": clip["mean"], "relative_pct": round(100 * clip["mean"] / a_mean, 3), "clip_bca": c,
            "p_value_clip": clip["p_value_vs_zero"], "video_clustered": v, "n_clips": clip["n"],
            "n_videos": vid["n_videos"], "verdict_clip": _verdict(c), "verdict_video": _verdict(v)}


def compare_old_new(tabs: dict, s: str, a: str, b: str) -> dict:
    for arm in (a, b):
        if arm not in tabs[s]["new"]:
            raise KeyError(f"{s}: arm {arm} not found (have {sorted(tabs[s]['new'])})")
    old = compare(tabs[s]["old"][a], tabs[s]["old"][b])
    new = compare(tabs[s]["new"][a], tabs[s]["new"][b])
    return {"set": s, "a": a, "b": b, "delta": "B minus A", "old": old, "new": new,
            "sign_changed": bool(np.sign(old["delta_mean"]) != np.sign(new["delta_mean"])),
            "video_verdict_changed": old["verdict_video"] != new["verdict_video"]}


def arm_mean(tabs: dict, s: str, arm: str, which: str) -> float:
    return float(np.mean(list(tabs[s][which][arm].values())))


def seed_t_interval(x: list) -> list:
    """Seed-level t interval of the mean of x (seeds as the sample, n - 1 df)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < _MIN_SEEDS_FOR_SD:
        return None
    h = float(student_t.ppf(1 - (1 - CI_LEVEL) / 2, len(x) - 1)) * x.std(ddof=1) / np.sqrt(len(x))
    return [_r(x.mean() - h), _r(x.mean() + h)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric-source", required=True, type=Path, help="src/m12b_motion_cos.py (its cosine stage)")
    ap.add_argument("--eval-set", action="append", required=True,
                    help="NAME=ROOT:MOTION_DIR:ACTION_DIR:ARM_PREFIX:MODEL_CONFIG")
    ap.add_argument("--head-width", required=True, type=int, help="motion-aux head columns appended after embed_dim")
    ap.add_argument("--recompute-tol", required=True, type=float, help="max |recomputed - saved| per-clip score")
    ap.add_argument("--pair", action="append", required=True, help="SET:A:B, delta = B - A")
    ap.add_argument("--seed-family", action="append", required=True, help="NAME=SET:arm_seed1,arm_seed2,...")
    ap.add_argument("--seed-pairs", action="append", required=True, help="NAME=SET:FAMILY_A:FAMILY_B, delta = B - A")
    ap.add_argument("--rival", action="append", required=True, help="NAME=SET:OURS:rival1,rival2,...")
    ap.add_argument("--rank-corr", action="append", required=True, help="NAME=SET_A:SET_B")
    ap.add_argument("--forest", action="append", required=True, help="NAME=SET:ours1,ours2:comp1,comp2")
    ap.add_argument("--perclip-out", required=True, type=Path, help="root for the encoder-only per-clip arrays")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    t0 = time.time()

    fn = load_m12b_score_fn(a.metric_source)
    sets = dict(parse_eval_set(s) for s in a.eval_set)
    tabs = {}
    for name, es in sets.items():
        tabs[name] = score_set(name, es, fn, a.head_width, a.recompute_tol, a.perclip_out)

    out = {"metric": f"{_rel(a.metric_source)}::{_SCORE_FN} (m12b cosine stage), pos mean cosine to the other clips "
                     "of the clip's motion class minus mean cosine to clips of other classes",
           "encoder_only": "columns [:model.embed_dim] of the saved pooled test features; the motion-aux head columns "
                           "(head_width, zero padded) are dropped",
           "built": time.strftime("%a %b %d %Y %H:%M %Z"),
           "bootstrap": {"n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "seed": _DEFAULT_SEED, "bca_max_n": _BCA_MAX_N,
                         "per_arm": "utils.bootstrap.bootstrap_ci over clips (as m12b's saved score_ci)",
                         "paired": "clip: utils.bootstrap.paired_bca; video_clustered: utils.paired_ladder."
                                   "video_clustered_ci (whole source videos resampled, percentile)"},
           "inputs": {"eval_sets": {n: {"root": str(es["root"]), "motion_dir": es["motion_dir"],
                                        "action_dir": es["action_dir"], "arm_prefix": es["prefix"],
                                        "model_config": _rel(es["model_config"])} for n, es in sets.items()},
                      "head_width": a.head_width, "recompute_tol": a.recompute_tol,
                      "pairs": a.pair, "seed_families": a.seed_family, "seed_pairs": a.seed_pairs, "rivals": a.rival,
                      "rank_corr": a.rank_corr, "forest": a.forest, "perclip_out": str(a.perclip_out)},
           "head_zero_columns_note": "all-zero columns of the head slice (the alignment pad); they sit at the end of "
                                     "the vector and shrink as the class count grows, so the head is the tail block",
           "sets": {n: t["summary"] for n, t in tabs.items()}}

    out["pairs"] = []
    for p in a.pair:
        s, x, y = p.split(":")
        r = compare_old_new(tabs, s, x, y)
        out["pairs"].append(r)
        print(f"pair {s:8s} {y} - {x}: old {r['old']['delta_mean']:+.5f} video {r['old']['video_clustered']} | "
              f"new {r['new']['delta_mean']:+.5f} video {r['new']['video_clustered']} {r['new']['verdict_video']}")

    fams = {}
    out["seed_families"] = {}
    for f in a.seed_family:
        name, rest = f.split("=", 1)
        s, arms = rest.split(":")
        fams[name] = (s, arms.split(","))
        row = {"set": s, "arms": arms.split(",")}
        for which in ("old", "new"):
            means = [arm_mean(tabs, s, x, which) for x in arms.split(",")]
            row[which] = {"per_seed": [_r(m) for m in means], "mean": _r(np.mean(means)),
                          "sd": _r(np.std(means, ddof=1)) if len(means) >= _MIN_SEEDS_FOR_SD else None}
        out["seed_families"][name] = row
        print(f"family {name:8s} old {row['old']['mean']:.5f} (sd {row['old']['sd']}) new {row['new']['mean']:.5f} "
              f"(sd {row['new']['sd']})")

    out["seed_pairs"] = {}
    for f in a.seed_pairs:
        name, rest = f.split("=", 1)
        s, fa, fb = rest.split(":")
        if fams[fa][0] != s or fams[fb][0] != s or len(fams[fa][1]) != len(fams[fb][1]):
            raise ValueError(f"--seed-pairs {f}: families must share the set and the seed count")
        rows = [compare_old_new(tabs, s, xa, xb) for xa, xb in zip(fams[fa][1], fams[fb][1])]
        row = {"set": s, "delta": f"{fb} minus {fa}", "per_pair": rows}
        for which in ("old", "new"):
            d = [r[which]["delta_mean"] for r in rows]
            row[which] = {"per_pair_delta": d, "mean": _r(np.mean(d)), "seed_t_interval": seed_t_interval(d),
                          "all_same_sign": bool(len({np.sign(x) for x in d}) == 1)}
        out["seed_pairs"][name] = row
        print(f"seed pairs {name}: old {row['old']['per_pair_delta']} mean {row['old']['mean']:+.5f} | "
              f"new {row['new']['per_pair_delta']} mean {row['new']['mean']:+.5f}")

    out["rivals"] = {}
    for f in a.rival:
        name, rest = f.split("=", 1)
        s, ours, rivals = rest.split(":")
        rivals = rivals.split(",")
        row = {"set": s, "ours": ours, "rivals": rivals}
        for which in ("old", "new"):
            means = {x: _r(arm_mean(tabs, s, x, which)) for x in rivals}
            best = max(means, key=means.get)
            row[which] = {"ours_mean": _r(arm_mean(tabs, s, ours, which)), "rival_means": means, "best_rival": best,
                          "best_rival_mean": means[best],
                          "ours_minus_best": compare(tabs[s][which][best], tabs[s][which][ours])}
        row["best_rival_changed"] = row["old"]["best_rival"] != row["new"]["best_rival"]
        row["leader_changed"] = (row["old"]["ours_mean"] > row["old"]["best_rival_mean"]) != \
                                (row["new"]["ours_mean"] > row["new"]["best_rival_mean"])
        out["rivals"][name] = row
        print(f"rival {name:8s} old ours {row['old']['ours_mean']:.4f} vs {row['old']['best_rival']} "
              f"{row['old']['best_rival_mean']:.4f} | new ours {row['new']['ours_mean']:.4f} vs "
              f"{row['new']['best_rival']} {row['new']['best_rival_mean']:.4f}")

    out["rank_corr"] = {}
    for f in a.rank_corr:
        name, rest = f.split("=", 1)
        sa, sb = rest.split(":")
        shared = sorted(set(tabs[sa]["new"]) & set(tabs[sb]["new"]))
        row = {"sets": [sa, sb], "arms": shared}
        for which in ("old", "new"):
            xa = [arm_mean(tabs, sa, x, which) for x in shared]
            xb = [arm_mean(tabs, sb, x, which) for x in shared]
            row[which] = {"spearman_rho": _r(spearmanr(xa, xb).correlation)}
        out["rank_corr"][name] = row
        print(f"rank {name}: {len(shared)} arms, rho old {row['old']['spearman_rho']:.4f} new {row['new']['spearman_rho']:.4f}")

    out["forest"] = {}
    for f in a.forest:
        name, rest = f.split("=", 1)
        s, ours, comps = rest.split(":")
        arms = tabs[s]["summary"]["arms"]
        row = {"set": s, "ours": ours.split(","), "competitors": comps.split(","),
               "rule": "m13 plot_forest mode ci: (best OURS mean - best competitor mean) / sqrt(h_o^2 + h_c^2)"}
        for which in ("old", "new"):
            mean = {x: arm_mean(tabs, s, x, which) for x in ours.split(",") + comps.split(",")}
            half = {x: (arms[x]["saved"]["summary_score_ci"]["ci_half"] if which == "old"
                        else arms[x]["encoder_only"]["ci_half"]) for x in mean}
            bo = max(ours.split(","), key=mean.get)
            bc = max(comps.split(","), key=mean.get)
            sep = (mean[bo] - mean[bc]) / np.sqrt(half[bo] ** 2 + half[bc] ** 2)
            row[which] = {"best_ours": bo, "best_competitor": bc, "ours_mean": _r(mean[bo]), "ours_ci_half": half[bo],
                          "competitor_mean": _r(mean[bc]), "competitor_ci_half": half[bc], "separation": round(float(sep), 2)}
        out["forest"][name] = row
        print(f"forest {name}: old {row['old']['separation']} new {row['new']['separation']} "
              f"(best competitor {row['new']['best_competitor']})")

    out["seconds"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out} in {out['seconds']} s")


if __name__ == "__main__":
    main()
