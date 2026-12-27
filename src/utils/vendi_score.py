"""Vendi score of the M2 encoder features, and claim C1 retested with it as a second spread score. CPU-only.

Built Sun Dec 27 2026 for plan task L12b (overleaf/TODOs.md, owner approval the same day). The paper's M2 section
tests C1 (an update of the encoder lowers the dispersion D, utils.contraction_tests) in four core pairs on the
Western clips, the city-disjoint clips and seeds 4 and 5; reviewers of a close paper asked for a second spread score,
since an average cosine distance alone does not show spread. This module repeats C1 with the Vendi score.

Vendi score (Friedman and Dieng 2023, "The Vendi Score: A Diversity Evaluation Metric for Machine Learning", TMLR,
arXiv:2210.02410; reference code github.com/vertaix/Vendi-Score): for n samples with a similarity kernel K, k(x,x) = 1,
VS = exp(-sum_j lam_j log lam_j), lam_j the eigenvalues of K/n (eigenvalues <= 0 dropped, as the reference code does).
Here K is the cosine-similarity kernel of the L2-normalised mean-pooled encoder features, the features D reads.
VS runs from 1 (every clip on one direction) to n (orthogonal features): an effective number of distinct clips.

Per-clip split, so C1 keeps the D test's paired intervals. With U the normalised features (rows u_i) and
C = U^T U / n (the same non-zero eigenvalues as K/n, eigenvectors w_j):
    log VS = -sum_j lam_j log lam_j = mean_i h_i,    h_i = -u_i^T log(C) u_i = -sum_j (u_i . w_j)^2 log lam_j,
because sum_i (u_i . w_j)^2 = n lam_j. Every h_i >= 0 (each lam_j <= trace C = 1). h_i is clip i's share of the
entropy, as the squared distance to the centroid is clip i's share of D. From the thin SVD U = P S W^T:
(u_i . w_j)^2 = (P_ij S_j)^2 and lam_j = S_j^2 / n; terms with lam_j = 0 are dropped (0 log 0 = 0).

C1 with the Vendi score, per pair A:B (delta = B minus A) and seed pairing (utils.shrinkage_tests.pair_arms): the
mean per-clip delta of h, which equals log(VS_B / VS_A), predicted < 0; intervals are the D test's (clip BCa,
utils.bootstrap.paired_bca; video-clustered, utils.paired_ladder.video_clustered_ci; both through
utils.shrinkage_tests.run_unit), each arm's log C held fixed as the D test holds each arm's centroid fixed. Verdicts:
utils.shrinkage_tests.verdict / family_verdict per pair, utils.contraction_tests.claim_verdict per data set.

Shared derivation: the data root, arm prefix, families, pairs, L1 and pooled-feature files and the pass-rule counts
are read from the D test's result json (--d-test); the clip set is rebuilt the way contraction_tests builds it (clips
shared by every arm's L1 tables and pooled features) and must match the D json's n_clips and n_videos. D is recomputed
from the same features and must equal the D json's arm means (config d_check_abs_tol), which pins the features to the
D test's. The Vendi score is computed twice (SVD per-clip route, eigvalsh of the smaller Gram matrix) and the two must
agree (vendi_check_rel_tol). The prediction and pass rule are written before the data in --prereg (copied to --out).

Usage (repo root, CPU; the D test's roots are repo-relative, so --base is the repo root; 9 to 22 s per data set on
the devbox, Sun Dec 27 2026):
  python -u src/utils/vendi_score.py c1 --base . \
      --d-test knowledge-base/results/m2v2_western.json --config configs/eval/m2_vendi.yaml \
      --prereg knowledge-base/results/m2v2_vendi_preregistration.json \
      --out knowledge-base/results/m2v2_vendi_western.json \
      2>&1 | tee logs/l12b_vendi_western_$(date +%Y%m%d_%H%M%S).log
  (the same with m2v2_city_heldout.json, m2v2_heldout_seeds4_5.json and, as context, m2v2_heldout_seeds1_3.json)
  python -u src/utils/vendi_score.py score --features <pooled.npy> --embed-dim 1408     # one feature file
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import shrinkage_tests as st  # noqa: E402
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.bootstrap import N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED, _BCA_MAX_N  # noqa: E402
from utils.contraction_tests import claim_verdict, per_clip_dispersion  # noqa: E402
from utils.paired_ladder import load_metric  # noqa: E402
from utils.variance_split import shared_keys, _r  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]


# ── the score ─────────────────────────────────────────────────────────

def normalized_rows(feats: np.ndarray) -> np.ndarray:
    """(n, d) features -> float64 rows of unit length; fails loud on anything a cosine kernel cannot take."""
    x = np.asarray(feats, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"features must be a non-empty (n, d) array, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{int(np.sum(~np.isfinite(x)))} non-finite feature values")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError(f"{int(np.sum(norms == 0))} zero-norm feature vectors: the cosine kernel is undefined")
    return x / norms


def per_clip_log_vendi(feats: np.ndarray) -> tuple:
    """Per-clip h_i with mean_i h_i = log VS, and the non-zero eigenvalues lam_j of K/n (module docstring)."""
    u = normalized_rows(feats)
    n = u.shape[0]
    p, s, _ = np.linalg.svd(u, full_matrices=False)
    lam = s ** 2 / n
    keep = lam > 0
    h = -((p[:, keep] * s[keep]) ** 2) @ np.log(lam[keep])
    return h, lam[keep]


def vendi_score(feats: np.ndarray) -> float:
    """Vendi score of n feature rows with the cosine-similarity kernel: exp of the mean per-clip h."""
    h, _ = per_clip_log_vendi(feats)
    return float(np.exp(h.mean()))


def vendi_from_eigvalsh(feats: np.ndarray) -> float:
    """The same score by the reference recipe (eigvalsh, eigenvalues <= 0 dropped), on the smaller of K/n (n x n) and
    C = U^T U / n (d x d), which share their non-zero eigenvalues. The independent check of vendi_score."""
    u = normalized_rows(feats)
    n, d = u.shape
    gram = (u @ u.T) / n if n <= d else (u.T @ u) / n
    w = np.linalg.eigvalsh(gram)
    w = w[w > 0]
    return float(np.exp(-np.sum(w * np.log(w))))


# ── C1 with the Vendi score on a D test's data set ────────────────────

def _repo_path(p: str) -> Path:
    """A path the D json stores repo-relative (utils.shrinkage_tests._rel) or absolute."""
    q = Path(p)
    return q if q.is_absolute() else _REPO / q


def run_c1(a) -> dict:
    t0 = time.time()
    cfg = yaml.safe_load(a.config.read_text())
    d_tol, tr_tol, v_tol = cfg["d_check_abs_tol"], cfg["trace_check_abs_tol"], cfg["vendi_check_rel_tol"]
    dj = json.loads(a.d_test.read_text())
    inp = dj["inputs"]
    root = a.base / dj["root"]
    prefix = dj["arm_prefix"]
    fams = inp["families"]
    core, c1_only = list(inp["core_pairs"]), list(inp["c1_only_pairs"])
    all_pairs = core + c1_only
    pairings = {p: st.pair_arms(fams, p) for p in all_pairs}
    all_arms = sorted({x for arms in fams.values() for x in arms})
    embed_dim = int(yaml.safe_load(_repo_path(inp["model_config"]).read_text())["model"]["embed_dim"])
    if embed_dim != int(inp["embed_dim"]):
        raise RuntimeError(f"{inp['model_config']} embed_dim {embed_dim} != the D test's {inp['embed_dim']}")

    # the D test's clip set: clips shared by every arm's L1 tables and pooled features (contraction_tests.main)
    tables = [load_metric(root, spec.split("=", 1)[1], prefix + arm) for spec in inp["l1_metrics"] for arm in all_arms]
    pooled_t, pkeys_t = inp["pooled"].split(":")
    enc_by_key = {}
    for arm in all_arms:
        feats = np.load(root / pooled_t.format(arm=prefix + arm))
        pk = [str(k) for k in np.load(root / pkeys_t.format(arm=prefix + arm), allow_pickle=True)]
        if len(pk) != len(feats) or feats.shape[1] < embed_dim:
            raise RuntimeError(f"{arm}: pooled {feats.shape} vs {len(pk)} keys, embed_dim {embed_dim}")
        enc_by_key[arm] = dict(zip(pk, feats[:, :embed_dim].astype(np.float64)))
    keys = shared_keys(tables + [enc_by_key[arm] for arm in all_arms])
    n_videos = len({_extract_video_id(k) for k in keys})
    if len(keys) != dj["n_clips"] or n_videos != dj["n_videos"]:
        raise RuntimeError(f"clip set {len(keys)} clips / {n_videos} videos != the D test's "
                           f"{dj['n_clips']} / {dj['n_videos']}")

    arr, arm_values = {}, {}
    for arm in all_arms:
        x = np.stack([enc_by_key[arm][k] for k in keys])
        disp = float(per_clip_dispersion(x).mean())
        d_saved = dj["arm_means"][arm]["dispersion"]
        if abs(disp - d_saved) > d_tol:
            raise RuntimeError(f"{arm}: recomputed D {disp:.7f} != the D test's {d_saved} (features differ)")
        h, lam = per_clip_log_vendi(x)
        if abs(lam.sum() - 1.0) > tr_tol:
            raise RuntimeError(f"{arm}: eigenvalues of K/n sum to {lam.sum():.12f}, not 1")
        vs, vs_check = float(np.exp(h.mean())), vendi_from_eigvalsh(x)
        if abs(vs - vs_check) > v_tol * vs_check:
            raise RuntimeError(f"{arm}: Vendi {vs} (per-clip route) != {vs_check} (eigvalsh route)")
        if np.any(h < -tr_tol):
            raise RuntimeError(f"{arm}: negative per-clip entropy share {h.min()}")
        arr[f"h|{arm}"] = h
        arm_values[arm] = {"vendi": _r(vs), "log_vendi": _r(h.mean()), "vendi_eigvalsh_check": _r(vs_check),
                           "dispersion": _r(disp), "dispersion_d_test": d_saved,
                           "top_eigenvalue": _r(lam.max()), "n_nonzero_eigenvalues": int(len(lam))}
        print(f"  {arm}: Vendi {vs:.3f} (log {h.mean():.5f}), D {disp:.6f}, top eigenvalue {lam.max():.4f}")
    st._G.update({"arr": arr, "keys": keys, "boot_batch": None})   # boot_batch: rank statistics only, none here

    d_stat = {(s["pair"], s["seed"]): s for s in dj["statistics"] if s["test"] == "C1"}
    d_fam = {s["pair"]: s["verdict"] for s in dj["summary"] if s["test"] == "C1"}
    results = []
    for p in all_pairs:
        for s, (xa, xb) in enumerate(pairings[p]):
            u = {"pair": p, "seed": s + 1, "arm_a": xa, "arm_b": xb, "test": "C1_vendi",
                 "metric": "encoder features, Vendi score", "stat": "mean delta B-A of h = log(VS_B / VS_A)",
                 "kind": "mean", "x": ("diff", f"h|{xb}", f"h|{xa}"), "sign": -1}
            r = st.run_unit(u)
            ds = d_stat[(p, s + 1)]
            if (ds["arm_a"], ds["arm_b"]) != (xa, xb):
                raise RuntimeError(f"{p} seed {s + 1}: arms {xa}:{xb} != the D test's {ds['arm_a']}:{ds['arm_b']}")
            r["vendi_ratio_b_over_a"] = _r(np.exp(r["value"]))
            r["vendi_ratio_clip_bca"] = [_r(np.exp(v)) for v in r["clip_bca"]]
            r["vendi_ratio_video_clustered"] = [_r(np.exp(v)) for v in r["video_clustered"]]
            r["d_test_value"], r["d_test_verdict"] = ds["value"], ds["verdict"]
            results.append(r)
            print(f"  {p:22s} seed {s + 1}: log ratio {r['value']:+.5f} clip {r['clip_bca']} "
                  f"video {r['video_clustered']} {r['verdict']} (D: {ds['verdict']})")

    summary, fam_v = [], {}
    for p in all_pairs:
        rs = sorted([r for r in results if r["pair"] == p], key=lambda r: r["seed"])
        v = st.family_verdict([r["verdict"] for r in rs])
        fam_v[p] = v
        summary.append({"pair": p, "core": p in core, "predicted": "< 0", "verdict": v, "d_test_verdict": d_fam[p],
                        "agrees_with_d_test": v == d_fam[p],
                        "per_seed_log_ratio": [r["value"] for r in rs],
                        "per_seed_vendi_ratio": [r["vendi_ratio_b_over_a"] for r in rs],
                        "per_seed_clip_bca": [r["clip_bca"] for r in rs],
                        "per_seed_video_clustered": [r["video_clustered"] for r in rs]})
    per_core = {p: fam_v[p] for p in core}
    claim = {"core_pairs": per_core,
             "verdict": claim_verdict(per_core, inp["survive_min_held"], inp["fail_below_held"]),
             "d_test_verdict": dj["claim"]["C1"]["verdict"]}
    print(f"C1 with the Vendi score: {claim['verdict']} | D test C1: {claim['d_test_verdict']}")
    return {"what": "claim C1 of M2 retested with the Vendi score (plan task L12b)",
            "scale": dj["scale"], "d_test": st._rel(a.d_test), "root": dj["root"], "arm_prefix": prefix,
            "ci_level": CI_LEVEL, "n_resamples": N_BOOTSTRAP, "bootstrap_seed": _DEFAULT_SEED, "bca_max_n": _BCA_MAX_N,
            "config": {"path": st._rel(a.config), **cfg},
            "preregistered": json.loads(a.prereg.read_text()),
            "inputs": {"families": fams, "core_pairs": core, "c1_only_pairs": c1_only, "pooled": inp["pooled"],
                       "l1_metrics_for_the_clip_set": inp["l1_metrics"], "embed_dim": embed_dim,
                       "survive_min_held": inp["survive_min_held"], "fail_below_held": inp["fail_below_held"]},
            "n_clips": len(keys), "n_videos": n_videos, "arm_values": arm_values,
            "statistics": results, "summary": summary, "claim": claim,
            "interval_note": "each arm's log C is held fixed under resampling, as the D test holds each arm's "
                             "centroid fixed; the ratio intervals are exp of the log-ratio intervals",
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("c1", help="C1 with the Vendi score on the data set of one D test result json")
    c.add_argument("--base", required=True, type=Path, help="folder the D json's root is relative to (repo root)")
    c.add_argument("--d-test", required=True, type=Path, help="a contraction_tests.py result json (m2v2_*.json)")
    c.add_argument("--config", required=True, type=Path, help="configs/eval/m2_vendi.yaml")
    c.add_argument("--prereg", required=True, type=Path, help="prediction and pass rule, written before the data")
    c.add_argument("--out", required=True, type=Path)
    s = sub.add_parser("score", help="the Vendi score of one pooled-feature file")
    s.add_argument("--features", required=True, type=Path, help=".npy of shape (n, >= embed_dim)")
    s.add_argument("--embed-dim", required=True, type=int, help="encoder columns to keep (model.embed_dim)")
    a = ap.parse_args()
    if a.cmd == "score":
        x = np.load(a.features)
        if x.ndim != 2 or x.shape[1] < a.embed_dim:
            raise ValueError(f"{a.features}: shape {x.shape} has fewer than {a.embed_dim} columns")
        x = x[:, :a.embed_dim]
        print(json.dumps({"features": str(a.features), "n": int(x.shape[0]), "embed_dim": a.embed_dim,
                          "vendi": vendi_score(x), "vendi_eigvalsh_check": vendi_from_eigvalsh(x)}))
        return
    out = run_c1(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
