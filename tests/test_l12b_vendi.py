"""CPU tests for plan task L12b: the Vendi score as M2's second spread score (src/utils/vendi_score.py).

What runs (synthetic arrays only, no GPU, no real feature file):
  unit         n identical vectors score 1; n orthogonal unit vectors score n (also after scaling the rows: the kernel
               is the cosine one); the score and the per-clip split are invariant to a permutation of the rows; the
               score equals a brute-force reference (scipy.linalg.eigvalsh of K/n, eigenvalues <= 0 dropped, the
               recipe of the reference code github.com/vertaix/Vendi-Score) on random, wide, square, low-rank and
               crowded data; the per-clip shares are >= 0 and average to log VS; the eigvalsh check route agrees;
               bad input (zero row, NaN, 1-D) stops loud.
  integration  the CLI `c1` on a tiny synthetic data set laid out like a D test's (pooled features with motion-head
               columns, L1 tables with clips missing from one arm, a D-test json): it rebuilds the clip set, checks D,
               writes the per-pair statistics with the D test's intervals and verdicts, and stops loud when the D json's
               arm mean does not match the features; the CLI `score` on one feature file.

Runs without pytest (same collector as tests/test_g15_dispersion.py).
USAGE (repo root, any venv with numpy + scipy + yaml):
    set -o pipefail; python -u tests/test_l12b_vendi.py 2>&1 | tee logs/test_l12b_vendi_$(date +%Y%m%d_%H%M%S).log
"""
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import scipy.linalg
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import utils.contraction_tests as ct  # noqa: E402
import utils.vendi_score as vs  # noqa: E402
from utils.action_labels import _extract_video_id  # noqa: E402

CLI = REPO / "src" / "utils" / "vendi_score.py"
CONFIG = REPO / "configs" / "eval" / "m2_vendi.yaml"
PREREG = REPO / "knowledge-base" / "results" / "m2v2_vendi_preregistration.json"
RTOL = 1e-9


def brute_force_vendi(x: np.ndarray) -> float:
    """Reference recipe written apart from the module: K/n of the cosine kernel, scipy eigvalsh, p > 0 kept."""
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    w = scipy.linalg.eigvalsh(xn @ xn.T / len(xn))
    p = w[w > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def test_identical_vectors_score_one():
    v = np.random.default_rng(0).normal(size=16)
    x = np.tile(v, (50, 1))
    assert abs(vs.vendi_score(x) - 1.0) < 1e-9, vs.vendi_score(x)
    h, lam = vs.per_clip_log_vendi(x)
    assert np.all(np.abs(h) < 1e-9) and abs(lam.max() - 1.0) < 1e-12
    assert abs(vs.vendi_from_eigvalsh(x) - 1.0) < 1e-9


def test_orthogonal_unit_vectors_score_n():
    rng = np.random.default_rng(1)
    for n, d in [(10, 32), (16, 16), (1, 5)]:
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        x = q[:n]                                              # n orthonormal rows
        assert abs(vs.vendi_score(x) - n) < 1e-9 * n, (n, d, vs.vendi_score(x))
        scaled = x * rng.uniform(0.1, 10.0, size=(n, 1))       # cosine kernel: row lengths do not matter
        assert abs(vs.vendi_score(scaled) - n) < 1e-9 * n
        assert abs(vs.vendi_from_eigvalsh(scaled) - n) < 1e-9 * n


def test_permutation_invariance():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 12)) + 2.0
    perm = rng.permutation(len(x))
    assert abs(vs.vendi_score(x[perm]) - vs.vendi_score(x)) < RTOL * vs.vendi_score(x)
    h, _ = vs.per_clip_log_vendi(x)
    hp, _ = vs.per_clip_log_vendi(x[perm])
    assert np.allclose(hp, h[perm], rtol=1e-9, atol=1e-12), "per-clip shares must follow their clips"


def test_matches_brute_force_eigenvalues():
    rng = np.random.default_rng(3)
    cases = {
        "tall n > d": rng.normal(size=(80, 10)),
        "wide n < d": rng.normal(size=(12, 40)),
        "square": rng.normal(size=(30, 30)),
        "low rank": rng.normal(size=(60, 3)) @ rng.normal(size=(3, 20)),
        "crowded around a mean": rng.normal(size=(70, 16)) * 0.1 + rng.normal(size=16),
        "float32 input": rng.normal(size=(50, 24)).astype(np.float32),
    }
    for name, x in cases.items():
        ref = brute_force_vendi(x.astype(np.float64))
        got = vs.vendi_score(x)
        assert abs(got - ref) < RTOL * ref, (name, got, ref)
        assert abs(vs.vendi_from_eigvalsh(x) - ref) < RTOL * ref, name
        assert 1.0 - 1e-9 <= got <= len(x) + 1e-9, (name, got)


def test_per_clip_shares_are_nonnegative_and_average_to_log_vendi():
    rng = np.random.default_rng(4)
    for x in (rng.normal(size=(90, 14)), rng.normal(size=(9, 30)) + 1.0):
        h, lam = vs.per_clip_log_vendi(x)
        assert h.shape == (len(x),)
        assert np.all(h >= -1e-12), h.min()
        assert abs(lam.sum() - 1.0) < 1e-12
        assert abs(np.exp(h.mean()) - brute_force_vendi(x)) < RTOL * brute_force_vendi(x)


def test_contraction_lowers_the_score():
    rng = np.random.default_rng(5)
    z, m = rng.normal(size=(200, 16)), rng.normal(size=16) * 2.0
    assert vs.vendi_score(m + 0.5 * z) < vs.vendi_score(m + 1.0 * z)


def test_bad_input_fails_loud():
    rng = np.random.default_rng(6)
    bad = {"zero row": np.vstack([rng.normal(size=(4, 3)), np.zeros((1, 3))]),
           "nan": np.array([[1.0, np.nan], [0.0, 1.0]]), "1-D": np.ones(5), "empty": np.zeros((0, 4))}
    for name, x in bad.items():
        try:
            vs.vendi_score(x)
        except ValueError:
            continue
        raise AssertionError(f"{name}: no ValueError")


# ── the CLI on a synthetic D-test data set ─────────────────────────────

FAMS = {"plain": ["pretrain_encoder"], "RAW": ["raw_s1", "raw_s2"], "FactorJEPA": ["fj_s1", "fj_s2"],
        "LoRA": ["lora_s1", "lora_s2"]}
SPREAD = {"pretrain_encoder": 1.0, "raw_s1": 0.7, "raw_s2": 0.72, "fj_s1": 0.45, "fj_s2": 0.47,
          "lora_s1": 0.6, "lora_s2": 0.62}
CORE = ["plain:RAW", "plain:FactorJEPA", "RAW:FactorJEPA", "LoRA:FactorJEPA"]
C1_ONLY = ["plain:LoRA"]
EMBED, HEAD = 12, 3


def _make_dataset(base: Path) -> tuple:
    """Pooled features [encoder | head] per arm, one L1 table per arm (two clips missing from one), a model yaml and a
    D-test json computed the contraction_tests way. Returns (d json path, {arm: encoder features on the clip set})."""
    rng = np.random.default_rng(7)
    root_rel = "outputs/synth"
    root = base / root_rel
    keys = [f"tier1/city{v % 3}/drive/vid{v:02d}/vid{v:02d}-{c:03d}.mp4" for v in range(30) for c in range(8)]
    z, m = rng.normal(size=(len(keys), EMBED)), rng.normal(size=EMBED) * 1.5
    feats = {}
    for arm, t in SPREAD.items():
        enc = m + t * z + 0.05 * rng.normal(size=z.shape)
        full = np.hstack([enc, rng.normal(size=(len(keys), HEAD))]).astype(np.float32)
        order = rng.permutation(len(keys))                    # files list clips in their own order
        d = root / "probe_motion_cos" / f"synth_{arm}"
        d.mkdir(parents=True)
        np.save(d / "pooled_features_test.npy", full[order])
        np.save(d / "clip_keys_test.npy", np.array(keys, dtype=object)[order], allow_pickle=True)
        l1_keys = keys[2:] if arm == "raw_s2" else keys     # two clips this arm's L1 table lacks
        d = root / "probe_future_mse" / f"synth_{arm}"
        d.mkdir(parents=True)
        np.save(d / "per_clip_mse.npy", rng.uniform(0.4, 0.7, size=len(l1_keys)))
        np.save(d / "clip_keys.npy", np.array(l1_keys, dtype=object), allow_pickle=True)
        feats[arm] = dict(zip(keys, full[:, :EMBED].astype(np.float64)))
    shared = sorted(keys[2:])
    on_set = {arm: np.stack([feats[arm][k] for k in shared]) for arm in feats}
    model_cfg = base / "model.yaml"
    model_cfg.write_text(yaml.safe_dump({"model": {"embed_dim": EMBED}}))
    stats, summary = [], []
    for p in CORE + C1_ONLY:
        for s, (xa, xb) in enumerate(ct.st.pair_arms(FAMS, p)):
            dd = ct.per_clip_dispersion(on_set[xb]) - ct.per_clip_dispersion(on_set[xa])
            stats.append({"pair": p, "seed": s + 1, "test": "C1", "arm_a": xa, "arm_b": xb,
                          "value": float(dd.mean()), "verdict": "held"})
        summary.append({"pair": p, "test": "C1", "verdict": "held"})
    dj = {"scale": "synthetic", "root": root_rel, "arm_prefix": "synth_",
          "inputs": {"families": FAMS, "core_pairs": CORE, "c1_only_pairs": C1_ONLY,
                     "l1_metrics": ["future=probe_future_mse/{arm}/per_clip_mse.npy:"
                                    "probe_future_mse/{arm}/clip_keys.npy:lower"],
                     "pooled": "probe_motion_cos/{arm}/pooled_features_test.npy:probe_motion_cos/{arm}/clip_keys_test.npy",
                     "model_config": str(model_cfg), "embed_dim": EMBED, "survive_min_held": 3, "fail_below_held": 2},
          "n_clips": len(shared), "n_videos": len({_extract_video_id(k) for k in shared}),
          "arm_means": {arm: {"dispersion": round(float(ct.per_clip_dispersion(x).mean()), 7)}
                        for arm, x in on_set.items()},
          "statistics": stats, "summary": summary, "claim": {"C1": {"verdict": "survives (held in 4/4 core pairs)"}}}
    path = base / "m2v2_synth.json"
    path.write_text(json.dumps(dj))
    return path, on_set


def _run_c1(base: Path, d_json: Path, out: Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(CLI), "c1", "--base", str(base), "--d-test", str(d_json), "--config", str(CONFIG),
           "--prereg", str(PREREG), "--out", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)


def test_cli_c1_on_a_synthetic_d_test_data_set():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        d_json, on_set = _make_dataset(base)
        out = base / "vendi.json"
        res = _run_c1(base, d_json, out)
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
        o = json.loads(out.read_text())
        assert o["n_clips"] == len(next(iter(on_set.values()))) == 238 and o["n_videos"] == 30
        for arm, x in on_set.items():
            assert abs(o["arm_values"][arm]["vendi"] - vs.vendi_score(x)) < 1e-6, arm
            assert abs(o["arm_values"][arm]["vendi"] - brute_force_vendi(x)) < 1e-6, arm
        assert o["arm_values"]["fj_s1"]["vendi"] < o["arm_values"]["raw_s1"]["vendi"] < \
            o["arm_values"]["pretrain_encoder"]["vendi"]
        n_units = sum(len(ct.st.pair_arms(FAMS, p)) for p in CORE + C1_ONLY)
        assert len(o["statistics"]) == n_units == 10, len(o["statistics"])   # 5 pairs x 2 seed pairings
        for r in o["statistics"]:
            h_a = vs.per_clip_log_vendi(on_set[r["arm_a"]])[0]
            h_b = vs.per_clip_log_vendi(on_set[r["arm_b"]])[0]
            assert abs(r["value"] - (h_b - h_a).mean()) < 1e-6
            assert abs(r["vendi_ratio_b_over_a"] - np.exp(r["value"])) < 1e-6
            assert r["clip_bca"][0] <= r["value"] <= r["clip_bca"][1]
            assert r["verdict"] == "held", r
        assert [s["pair"] for s in o["summary"]] == CORE + C1_ONLY
        assert all(s["agrees_with_d_test"] for s in o["summary"])
        assert o["claim"]["verdict"].startswith("survives"), o["claim"]
        assert o["preregistered"]["prediction"]["test"].startswith("mean per-clip delta of h")
        assert o["n_resamples"] == 10000 and o["ci_level"] == 0.95


def test_cli_c1_stops_when_the_features_are_not_the_d_tests():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        d_json, _ = _make_dataset(base)
        dj = json.loads(d_json.read_text())
        dj["arm_means"]["fj_s2"]["dispersion"] += 0.01
        d_json.write_text(json.dumps(dj))
        res = _run_c1(base, d_json, base / "vendi.json")
        assert res.returncode != 0 and "recomputed D" in res.stderr, res.stderr[-2000:]
        assert not (base / "vendi.json").exists()
        dj["arm_means"]["fj_s2"]["dispersion"] -= 0.01
        dj["n_clips"] += 1
        d_json.write_text(json.dumps(dj))
        res = _run_c1(base, d_json, base / "vendi.json")
        assert res.returncode != 0 and "clip set" in res.stderr, res.stderr[-2000:]


def test_cli_score_on_one_feature_file():
    with tempfile.TemporaryDirectory() as tmp:
        x = np.random.default_rng(8).normal(size=(25, EMBED + HEAD)).astype(np.float32)
        f = Path(tmp) / "pooled.npy"
        np.save(f, x)
        res = subprocess.run([sys.executable, str(CLI), "score", "--features", str(f), "--embed-dim", str(EMBED)],
                             capture_output=True, text=True, cwd=REPO)
        assert res.returncode == 0, res.stderr[-2000:]
        o = json.loads(res.stdout.strip().splitlines()[-1])
        ref = brute_force_vendi(x[:, :EMBED].astype(np.float64))
        assert o["n"] == 25 and abs(o["vendi"] - ref) < RTOL * ref and abs(o["vendi_eigvalsh_check"] - ref) < RTOL * ref


def _collect():
    return [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]


if __name__ == "__main__":
    results = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    for name, fn in _collect():
        try:
            fn()
            results["PASS"] += 1
            print(f"PASS  {name}")
        except AssertionError:
            results["FAIL"] += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
        except Exception:
            results["ERROR"] += 1
            print(f"ERROR {name}")
            traceback.print_exc()
    total = sum(results.values())
    print(f"\n{results['PASS']}/{total} passed · {results['FAIL']} failed · {results['ERROR']} errors")
    sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)
