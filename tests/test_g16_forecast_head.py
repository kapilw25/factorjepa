"""Self-contained CPU tests for plan row G16 (src/m12i_forecast_head.py, the forecasting head on cached features):

  1. head shapes: ForecastHead mlp / transformer / label-only give (B, n_out) and start at zero output (so the
     untrained occupancy head is persistence and the untrained entry head is the base rate); bad set-ups fail loud.
  2. learning: on tiny synthetic tasks where the future is a learnable function of the features, train_head lowers
     the validation score well below the untrained head for the occupancy grid (mlp and transformer) and for entry.
  3. persistence: m12i's per-clip persistence L1 equals m12h's (utils.road_user_forecast summary: |occ_last -
     occ_future| averaged over cells) bit for bit, and an all-zero head output scores exactly persistence.
  4. targets: clip_targets' new occ_h is the grid h s after the last observed frame (linear interpolation between
     the sampled frames), NaN when the clip ends sooner; the Table 14 targets are unchanged.
  5. intervals: the video-clustered paired interval gives the known answer on a two-video case, the paired AUROC
     difference of a score with itself is exactly 0, mismatched clip sets fail loud, family rows carry the seed term.
  6. integration: the real CLIs end to end in a temp dir (road_user_forecast.py labels on synthetic masks and shard
     sidecars for train, val and test; m12i train for three arms on synthetic cached features; m12i summary; the
     --cache-policy 1 keep path), and m12i arms on the real head config.
  7. m10 step (runner step 0, scripts/lib/m10_fill.sh, shared with scripts/road_user_forecast_eval.sh): m10-todo
     lists nothing when every clip has a mask and exactly the missing clips otherwise (--clip-keys and
     --action-labels, POC and --sanity-labels); the shell function returns 0 without reading the tags when nothing
     is missing, and with missing clips writes the same to-do list and stops before any worker when the tags file
     is not on disk.
  8. clips listed without a video (Wed Dec 9 2026 G16 SANITY failure, exit 4: 9 of the 60 sanity train clips were
     among the 703 train_pool.json keys missing from the 9,297-clip 10k download, m10-todo sent them to m10, its tar
     readers emitted 0 clips and the quality gate failed): m10-todo and labels leave such clips out (counted), the
     shell step then has no m10 work, a clip set with no local video at all fails loud, and the G16 runner reads
     the VLM tags from <local_10k> (never data/full_local) and refuses the old 20-argument call.

What only the GPU box can check: m12h --stage features on real clips (decode, encoder, pooling), real m10 masks,
the HF checkpoint lease, wall time and memory. PyAV and OpenCV are not needed: when missing (CPU devbox) import-only
stubs are registered (in-process) or put on PYTHONPATH (subprocesses); no video is decoded.

USAGE (repo root):
    set -o pipefail; /workspace/cita_ecliptica/venv_CITA/bin/python -u tests/test_g16_forecast_head.py \\
        2>&1 | tee logs/test_g16_forecast_head_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import contextlib
import copy
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import traceback
import types
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
STUBS = [m for m in ("av", "cv2") if importlib.util.find_spec(m) is None]
for _m in STUBS:
    sys.modules[_m] = types.ModuleType(_m)

import m12i_forecast_head as m12i  # noqa: E402
import utils.road_user_forecast as rf  # noqa: E402

torch.set_num_threads(1)   # in-process tests use tiny tensors: threads only add spin-wait on a shared devbox
PY = sys.executable
FCFG_PATH = REPO / "configs/eval/road_user_forecast.yaml"
HCFG_PATH = REPO / "configs/eval/forecast_head.yaml"
MCFG_PATH = REPO / "configs/model/vjepa2_1_vitg.yaml"
FCFG = rf.load_config(FCFG_PATH)
SMALL_HEAD = {"types": ["mlp", "transformer"], "label_inputs": True, "proj_dim": 8, "hidden": 64, "dropout": 0.0,
              "transformer": {"n_layers": 1, "n_heads": 2, "ff_mult": 2, "cell_emb_init_std": 0.02}}
SMALL_TRAIN = {"lrs": [3.0e-3], "weight_decays": [0.0], "batch_size": 64, "max_epochs": 60, "patience": 15, "seed": 0}


def _raises(exc, fn, *args) -> bool:
    """True when fn(*args) raises exc (the fail-loud checks below)."""
    try:
        fn(*args)
    except exc:
        return True
    return False


# ── synthetic in-memory labels ────────────────────────────────────────────────────────────────────────────────────

def synth_labs(n: int, rng: np.random.Generator, tokens: np.ndarray, learnable: bool) -> dict:
    """A labels dict with the fields m12i reads. learnable: the change from the last grid and the entry events are
    functions of the tokens (N, C, D); else random."""
    g, n_h = 16, 2
    last = rng.uniform(0.1, 0.9, size=(n, g))
    flat = tokens.reshape(n, -1)
    if learnable:                                         # the change is a smooth function of 4 token features
        w = np.random.default_rng(7).normal(size=(4, 3 * g)) / 2.0
        delta = 0.3 * np.tanh(flat[:, :4] @ w).reshape(n, 3, g)
        s = flat[:, 0] + 0.5 * flat[:, 1]
        entry = np.stack([(s > 0.3), (s > 0.0)], axis=1).astype(np.float64)
    else:
        delta = rng.normal(0, 0.1, size=(n, 3, g))
        entry = (rng.uniform(size=(n, n_h)) < 0.3).astype(np.float64)
    y = np.clip(last[:, None, :] + delta, 0.0, 1.0)
    entry[rng.uniform(size=(n, n_h)) < 0.2] = np.nan     # not eligible
    occ_h = y[:, :2].copy()
    occ_h[rng.uniform(size=n) < 0.1, 1] = np.nan          # 2 s out of reach for short clips
    vids = np.array([f"vid{i % 23:03d}" for i in range(n)])
    keys = np.array([f"tier1/x/walking/{v}/{v}-{i:03d}.mp4" for i, v in enumerate(vids)])
    return {"clip_keys": keys, "video_ids": vids, "occ_last": last, "occ_future": y[:, 2], "occ_h": occ_h,
            "occupancy_horizons_s": np.array([1.0, 2.0]), "horizons_s": np.array([1.0, 2.0]), "entry": entry,
            "path_occ": rng.uniform(0, 0.04, size=(n, 16)), "meta": {"config": FCFG}}


def synth_data(learnable: bool, label_inputs: bool):
    rng = np.random.default_rng(0)
    sizes = {"train": 600, "val": 200, "test": 150}
    feats = {s: rng.normal(size=(n, 8, 16)).astype(np.float32) for s, n in sizes.items()}
    labs = {s: synth_labs(sizes[s], rng, feats[s], learnable) for s in m12i.SPLITS}
    return labs, feats, m12i.make_inputs(labs, feats, label_inputs, "cpu")


# ── 1. shapes ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_head_output_shapes():
    tok, lab = torch.randn(5, 32, 24), torch.randn(5, 17)
    for kind in ("mlp", "transformer"):
        for n_label, la in ((17, lab), (0, None)):
            h = m12i.ForecastHead(kind, 32, 24, n_label, 48, SMALL_HEAD)
            out = h(tok, la)
            assert out.shape == (5, 48), (kind, n_label, out.shape)
            assert torch.equal(out, torch.zeros(5, 48)), "the untrained head must output zeros (persistence)"
    h = m12i.ForecastHead("mlp", 0, 0, 17, 2, SMALL_HEAD)       # label inputs only (grid-alone MLP)
    assert h(None, lab).shape == (5, 2)
    for bad in (("transformer", 0, 0, 17), ("mlp", 0, 0, 0), ("gru", 32, 24, 17)):
        assert _raises(ValueError, m12i.ForecastHead, *bad, 2, SMALL_HEAD), f"ForecastHead{bad} should fail loud"


def test_make_inputs_shapes_and_train_scaling():
    labs, _feats, data = synth_data(learnable=False, label_inputs=True)
    tr = data["train"]
    assert tr["tok"].shape == (600, 8, 16) and tr["lab"].shape == (600, 17)
    assert tr["y"].shape == (600, 3, 16) and tr["e"].shape == (600, 2)
    assert torch.allclose(tr["tok"].mean(dim=0), torch.zeros(8, 16), atol=1e-4), "tokens z-scored on train"
    assert torch.equal(tr["ym"][:, 1, 0].bool(), torch.from_numpy(np.isfinite(labs["train"]["occ_h"][:, 1, 0])))
    assert not torch.isnan(tr["y"]).any() and not torch.isnan(tr["e"]).any(), "NaN targets must be masked to 0"
    no_tok = m12i.make_inputs(labs, None, True, "cpu")
    assert no_tok["test"]["tok"] is None and no_tok["test"]["lab"].shape == (150, 17)


# ── 2. learning ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_occupancy_head_learns_learnable_future():
    _labs, _feats, data = synth_data(learnable=True, label_inputs=False)
    for kind in ("mlp", "transformer"):
        r = m12i.train_head("occupancy", kind, 3e-3, 0.0, data["train"], data["val"], SMALL_HEAD, SMALL_TRAIN, "cpu")
        assert r["best_epoch"] > 0, f"{kind}: never improved on the untrained head"
        assert r["val_score"] < 0.6 * r["val_init_score"], (kind, r["val_score"], r["val_init_score"])
        assert r["history"][0] == round(r["val_init_score"], 7)


def test_entry_head_learns_learnable_future():
    _labs, _feats, data = synth_data(learnable=True, label_inputs=False)
    r = m12i.train_head("entry", "mlp", 3e-3, 0.0, data["train"], data["val"], SMALL_HEAD, SMALL_TRAIN, "cpu")
    assert r["best_epoch"] > 0
    assert r["val_score"] < 0.7 * r["val_init_score"], (r["val_score"], r["val_init_score"])


def test_select_and_test_picks_best_validation_and_predicts_test():
    _labs, _feats, data = synth_data(learnable=True, label_inputs=True)
    tcfg = {**SMALL_TRAIN, "lrs": [3e-3, 1e-5], "max_epochs": 20}
    res = m12i.select_and_test("occupancy", ["mlp"], data, SMALL_HEAD, tcfg, "cpu")
    scores = [t["val_score"] for t in res["trace"]]
    assert res["chosen"]["val_score"] == min(scores) and len(scores) == 2
    assert res["raw_test"].shape == (150, 48)


# ── 3. persistence ────────────────────────────────────────────────────────────────────────────────────────────────

def test_persistence_matches_m12h_exactly():
    labs, _feats, _data = synth_data(learnable=False, label_inputs=True)
    lab = labs["test"]
    pers = m12i.persistence_by_target(lab)
    m12h_formula = np.abs(lab["occ_last"] - lab["occ_future"]).mean(axis=1)   # road_user_forecast summary, Table 14
    assert np.array_equal(pers[-1], m12h_formula)
    assert np.array_equal(pers[-1], rf.persistence_l1(lab["occ_last"], lab["occ_future"]))
    for k in range(2):
        ok = np.isfinite(lab["occ_h"][:, k, 0])
        assert np.array_equal(np.isfinite(pers[k]), ok)
        assert np.array_equal(pers[k][ok], np.abs(lab["occ_last"][ok] - lab["occ_h"][ok, k]).mean(axis=1))
    zero = m12i.test_outputs(labs, np.zeros((150, 48), np.float32), np.zeros((150, 2), np.float32))
    assert np.array_equal(zero["test_occ_l1"], pers, equal_nan=True), "an all-zero head must score as persistence"
    assert np.array_equal(np.isfinite(zero["test_entry_prob"]), np.isfinite(lab["entry"].T))


# ── 4. targets ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_clip_targets_occupancy_horizons():
    T, obs = FCFG["num_frames"], FCFG["obs_frames"]
    alpha = np.stack([np.full((24, 32), f / (T - 1), dtype=np.float32) for f in range(T)])   # whole frame = f/15
    for dur, want in ((7.5, [9 / 15, 11 / 15]), (10.0, [8.5 / 15, 10 / 15]), (3.0, [12 / 15, np.nan])):
        t = rf.clip_targets(alpha, dur, FCFG, 384, 16)
        assert t["occ_h"].shape == (2, 16)
        for h, w in enumerate(want):
            if np.isnan(w):
                assert np.isnan(t["occ_h"][h]).all(), (dur, h)
            else:
                assert np.allclose(t["occ_h"][h], w, atol=1e-6), (dur, h, t["occ_h"][h][:3], w)
        assert np.allclose(t["occ_last"], (obs - 1) / (T - 1), atol=1e-6)
        assert np.allclose(t["occ_future"], np.mean(np.arange(obs, T) / (T - 1)), atol=1e-6)


# ── 5. intervals ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_video_clustered_paired_interval_known_answer():
    # two source videos, 10 clips each; head minus reference = 1 on every clip of video A and 3 on video B. Resampling
    # the 2 videos gives means 1, 2, 3 with probability 1/4, 1/2, 1/4, so the 95% interval is exactly [1, 3].
    keys = np.array([f"tier1/x/walking/{v}/{v}-{i:03d}.mp4" for v in ("vidA", "vidB") for i in range(10)])
    ref = np.linspace(0.1, 0.5, 20)
    head = ref + np.r_[np.full(10, 1.0), np.full(10, 3.0)]
    r = m12i.paired_interval(head, ref, keys)
    assert abs(r["mean"] - 2.0) < 1e-9, r
    assert r["video_clustered"]["ci_lo"] == 1.0 and r["video_clustered"]["ci_hi"] == 3.0, r["video_clustered"]
    assert r["video_clustered"]["n_videos"] == 2 and r["n"] == 20
    assert m12i.verdict(r, lower_better=True) == "head worse"
    assert m12i.verdict(r, lower_better=False) == "head better"
    assert _raises(RuntimeError, m12i.paired_interval, np.r_[head[:-1], np.nan], ref, keys), \
        "different clip coverage must fail loud"


def test_untrained_head_gives_exact_zero_difference_to_persistence():
    # a head selected at epoch 0 IS persistence: every difference is 0, so both intervals are exactly [0, 0]
    labs, _feats, _data = synth_data(learnable=False, label_inputs=True)
    lab = labs["test"]
    zero = m12i.test_outputs(labs, np.zeros((150, 48), np.float32), np.zeros((150, 2), np.float32))
    pers = m12i.persistence_by_target(lab)
    r = m12i.paired_interval(zero["test_occ_l1"][1], pers[1], lab["clip_keys"])
    assert r["mean"] == 0.0 and "degenerate" in r and r["n"] == int(np.isfinite(pers[1]).sum())
    assert r["clip_bca"]["ci_lo"] == r["clip_bca"]["ci_hi"] == 0.0
    assert r["video_clustered"]["ci_lo"] == r["video_clustered"]["ci_hi"] == 0.0
    assert m12i.verdict(r, lower_better=True) == "not separable"
    fam = m12i.family_interval(np.zeros((3, 150)), lab["video_ids"])
    assert fam["ci"] == [0.0, 0.0] and fam["n_seeds"] == 3


def test_paired_auroc_of_identical_scores_is_zero():
    rng = np.random.default_rng(3)
    y = (rng.uniform(size=200) < 0.3).astype(np.float64)
    s = rng.uniform(size=200) + y
    vids = np.array([f"v{i % 20}" for i in range(200)])
    r = rf.auc_interval(y, [s, s.copy()], vids)
    assert r["value"] == 0.0 and r["ci_lo"] == 0.0 and r["ci_hi"] == 0.0, r
    perfect = rf.auc_interval(y, [y + 0.0], vids)
    assert perfect["value"] == 1.0


def test_family_interval_seed_term():
    rng = np.random.default_rng(5)
    vids = np.array([f"v{i % 12}" for i in range(120)])
    one = m12i.family_interval(rng.normal(0.5, 0.2, size=(1, 120)), vids)
    assert one["n_seeds"] == 1 and "not estimable" in one["seed_term"] and one["ci"][0] < one["mean"] < one["ci"][1]
    d = rng.normal(0.5, 0.2, size=(3, 120)) + np.array([[0.0], [0.1], [-0.1]])
    three = m12i.family_interval(d, vids)
    assert three["n_seeds"] == 3 and len(three["seed_values"]) == 3 and "seed_t_ci" in three
    assert abs(three["mean"] - d.mean()) < 1e-6, (three["mean"], d.mean())   # equal clips per video
    d[1, 0] = np.nan
    assert _raises(RuntimeError, m12i.family_interval, d, vids), "seeds on different clips must fail loud"


# ── 6. integration (real CLIs, temp dir) ──────────────────────────────────────────────────────────────────────────

def _env(tmp: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "CACHE_POLICY_ALL"}
    paths = [str(REPO / "src")]
    if STUBS:
        stub = tmp / "stubs"
        for m in STUBS:
            (stub / m).mkdir(parents=True, exist_ok=True)
            (stub / m / "__init__.py").write_text("")
        paths.insert(0, str(stub))
    env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["WANDB_MODE"] = "disabled"
    return env


def _run(cmd: list, env: dict) -> str:
    p = subprocess.run([PY, "-u"] + [str(c) for c in cmd], cwd=REPO, env=env, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise AssertionError(f"{' '.join(map(str, cmd[:3]))} exited {p.returncode}\n{p.stdout[-3000:]}\n"
                             f"{p.stderr[-3000:]}")
    return p.stdout


def _write_split(local: Path, clips: list, with_masks: bool = True) -> None:
    """Shard json sidecars and (with_masks) synthetic m10 masks (a road user moving sideways along the lower half)."""
    masks = local / "m10_sam_segment" / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    shard = local / "m00d_download_subset"
    shard.mkdir(parents=True, exist_ok=True)
    tar_path = shard / f"subset-{len(list(shard.glob('subset-*.tar'))):05d}.tar"
    with tarfile.open(tar_path, "w") as tf:
        for i, (section, vid, src, dur, x0, v) in enumerate(clips):
            m = np.zeros((16, 24, 32), dtype=bool)
            for f in range(16):
                a = int(round(x0 + v * f))
                m[f, 14:22, max(a, 0):max(min(a + 6, 32), 0)] = True
            key = f"{section}/{vid}/{src}"
            if with_masks:
                np.savez_compressed(rf.mask_path(masks, key), agent_mask=m)
            raw = json.dumps({"section": section, "video_id": vid, "source_file": src, "duration_sec": dur}).encode()
            info = tarfile.TarInfo(f"{i:06d}.json")
            info.size = len(raw)
            tf.addfile(info, fileobj=io.BytesIO(raw))


def _clips(n_videos: int, per_video: int, vid0: int, rng: np.random.Generator) -> list:
    out = []
    for j in range(vid0, vid0 + n_videos):
        vid = f"vid{j:03d}"
        for i in range(per_video):
            dur = 3.0 if rng.uniform() < 0.08 else float(rng.uniform(4.0, 12.0))
            out.append(("tier1/testcity/walking", vid, f"{vid}-{i:03d}.mp4", dur,
                        float(rng.uniform(-4, 18)), float(rng.uniform(0.0, 1.6))))
    return out


def _features(lab: dict, metas: dict, noise: float, rng: np.random.Generator) -> np.ndarray:
    """(N, 32, 24) fp16 tokens that encode each clip's start and speed (+ noise)."""
    w = np.random.default_rng(11).normal(size=(32, 24, 3))
    z = np.array([[metas[str(k)][4] / 32.0, metas[str(k)][5], 1.0] for k in lab["clip_keys"]])
    tok = np.einsum("cdk,nk->ncd", w, z)
    return (tok + noise * rng.normal(size=tok.shape)).astype(np.float16)


def test_cli_end_to_end_on_synthetic_cache():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        env = _env(tmp)
        out = tmp / "forecast_head"
        l10k, ltest = tmp / "eval_10k_local", tmp / "heldout_video_local"
        tr, va, te = _clips(24, 9, 0, rng), _clips(12, 8, 100, rng), _clips(16, 10, 200, rng)
        _write_split(l10k, tr + va)
        _write_split(ltest, te)
        metas = {f"{c[0]}/{c[1]}/{c[2]}": c for c in tr + va + te}
        (tmp / "train_pool.json").write_text(json.dumps({"clip_keys": [f"{c[0]}/{c[1]}/{c[2]}" for c in tr]}))
        (tmp / "val_split.json").write_text(json.dumps({"clip_keys": [f"{c[0]}/{c[1]}/{c[2]}" for c in va]}))
        (tmp / "action_labels.json").write_text(json.dumps({f"{c[0]}/{c[1]}/{c[2]}": {"split": "test"} for c in te}))
        src = {"train": ("--clip-keys", tmp / "train_pool.json", l10k),
               "val": ("--clip-keys", tmp / "val_split.json", l10k),
               "test": ("--action-labels", tmp / "action_labels.json", ltest)}
        for s, (flag, path, local) in src.items():
            _run(["src/utils/road_user_forecast.py", "labels", "--config", FCFG_PATH, "--model-config", MCFG_PATH,
                  flag, path, "--masks-dir", local / "m10_sam_segment" / "masks", "--local-data", local,
                  "--out", out / f"labels_{s}.npz"], env)
        labs = {s: rf.load_labels(out / f"labels_{s}.npz") for s in m12i.SPLITS}
        assert labs["test"]["occ_h"].shape == (160, 2, 16) and np.isnan(labs["test"]["occ_h"][:, 1]).any()
        assert labs["train"]["meta"]["clip_source"].startswith("clip keys of")

        hcfg = copy.deepcopy(yaml.safe_load(HCFG_PATH.read_text()))
        hcfg["families"] = {"frozen": ["frozen"], "RAW": ["surgery_raw_encoder", "surgery_raw_seed2_encoder"]}
        hcfg["head"].update({"proj_dim": 8, "hidden": 32})
        hcfg["head"]["transformer"].update({"n_layers": 1, "n_heads": 2})
        hcfg["train"].update({"lrs": [3.0e-3], "weight_decays": [1.0e-4], "max_epochs": 12, "patience": 4,
                              "batch_size": 64})
        hpath = tmp / "forecast_head.yaml"
        hpath.write_text(yaml.safe_dump(hcfg))
        variants = [hcfg["arm_prefix"] + t for fam in hcfg["families"].values() for t in fam]
        for i, v in enumerate(variants):
            for s in m12i.SPLITS:
                d = out / f"features_{s}" / v
                d.mkdir(parents=True)
                np.save(d / "features.npy", _features(labs[s], metas, 0.3 + 0.3 * i, rng))
                np.save(d / "feature_keys.npy", labs[s]["clip_keys"])
        common = ["--SANITY", "--device", "cpu", "--config", hpath, "--forecast-config", FCFG_PATH,
                  "--labels-train", out / "labels_train.npz", "--labels-val", out / "labels_val.npz",
                  "--labels-test", out / "labels_test.npz", "--cache-policy", "1"]
        feats = ["--features-train", out / "features_train", "--features-val", out / "features_val",
                 "--features-test", out / "features_test", "--output-root", out / "heads", "--no-wandb"]
        for v in variants:
            log = _run(["src/m12i_forecast_head.py", "train", *common, "--variant", v, *feats], env)
            assert "test occupancy L1" in log, log[-2000:]
            sel = json.loads((out / "heads" / v / "selection.json").read_text())
            assert set(sel["tasks"]) == {"occupancy", "entry"} and len(sel["tasks"]["entry"]["trace"]) == 2
            assert np.load(out / "heads" / v / "test_occ_l1.npy").shape == (3, 160)
        kept = _run(["src/m12i_forecast_head.py", "train", *common, "--variant", variants[0], *feats], env)
        assert "[keep]" in kept, kept[-1000:]
        _run(["src/m12i_forecast_head.py", "summary", *common, "--heads-root", out / "heads",
              "--out", out / "summary.json"], env)
        summ = json.loads((out / "summary.json").read_text())
        names = ["occ_1s", "occ_2s", "occ_second_half"]
        assert summ["occupancy_targets"] == names and set(summ["arms"]) == set(variants)
        assert set(summ["families"]) == {"frozen", "RAW"}
        assert summ["families"]["RAW"]["occupancy"]["occ_1s"]["minus_persistence"]["n_seeds"] == 2
        pers = rf.persistence_l1(labs["test"]["occ_last"], labs["test"]["occ_future"]).mean()
        assert abs(summ["reference"]["occupancy"]["occ_second_half"]["persistence"]["mean"] - round(pers, 6)) < 1e-9
        for v in variants:
            row = summ["arms"][v]
            for n in names:
                for ref in ("persistence", "grid_alone_linear", "grid_alone_mlp"):
                    cell = row["occupancy"][n][f"minus_{ref}"]
                    assert {"mean", "clip_bca", "video_clustered", "verdict"} <= set(cell), cell
                    assert cell["video_clustered"]["n_videos"] == 16
            assert len(row["entry"]) == 2
            for e in row["entry"]:
                for ref in ("grid_alone_linear", "grid_alone_mlp", "table14_grid_alone"):
                    a = e[f"auroc_minus_{ref}"]
                    assert a["ci_lo"] <= a["value"] <= a["ci_hi"], a
        ref_e = summ["reference"]["entry"][0]
        assert {"grid_alone_linear_auroc", "grid_alone_mlp_auroc", "table14_grid_alone_auroc"} <= set(ref_e)


def test_arms_cli_on_real_head_config():
    with tempfile.TemporaryDirectory() as td:
        lines = _run(["src/m12i_forecast_head.py", "arms", "--config", HCFG_PATH], _env(Path(td))).strip().splitlines()
    hcfg = yaml.safe_load(HCFG_PATH.read_text())
    n_arms = sum(len(v) for v in hcfg["families"].values())
    assert len(lines) == n_arms, lines
    assert lines[0] == f"{hcfg['arm_prefix']}frozen|", lines[0]
    assert all(line.split("|")[1] for line in lines[1:]), "every trained arm needs its registry dir"


# ── 7. m10 step (masks for clips that lack one) ───────────────────────────────────────────────────────────────────

def _key(c: tuple) -> str:
    return f"{c[0]}/{c[1]}/{c[2]}"


def _mask_fixture(tmp: Path) -> tuple:
    """One local dir: 96 clips with a video and a mask (24 videos), 36 with a video but no mask (12 other videos),
    and 30 more listed clips with neither (10 other videos, not in the tar set: like the 703 train_pool.json keys the
    10k download never got). Returns (local dir, masks dir, keys with a video, missing keys, keys without a video)."""
    rng = np.random.default_rng(4)
    have, miss, absent = _clips(24, 4, 0, rng), _clips(12, 3, 300, rng), _clips(10, 3, 500, rng)
    local = tmp / "local"
    _write_split(local, have)
    _write_split(local, miss, with_masks=False)
    keys = sorted(_key(c) for c in have + miss)
    return (local, local / "m10_sam_segment" / "masks", keys, sorted(_key(c) for c in miss),
            sorted(_key(c) for c in absent))


def _todo_listed(todo_dir: Path) -> tuple:
    shards = sorted(todo_dir.glob("forecast_w*.json"))
    return shards, [k for s in shards for k in json.loads(s.read_text())["clip_keys"]]


def _todo_args(tmp: Path, local: Path, masks: Path, name: str, sanity_labels: bool = False, clip_keys=None,
               action_labels=None) -> argparse.Namespace:
    return argparse.Namespace(config=FCFG_PATH, action_labels=action_labels, clip_keys=clip_keys, local_data=local,
                              masks_dir=masks, todo_dir=tmp / name, sanity=False, sanity_labels=sanity_labels)


def _bash_env(tmp: Path) -> dict:
    env = _env(tmp)
    env["PATH"] = str(Path(PY).parent) + os.pathsep + env["PATH"]      # `python` = this venv, as on the box
    env.pop("EVAL_FRAME_CACHE_DIR", None)
    return env


def test_m10_todo_lists_exactly_the_missing_clips():
    n_shards, n_sanity = FCFG["m10"]["n_shards"], FCFG["sanity"]["n_clips"]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        local, masks, keys, missing, absent = _mask_fixture(tmp)
        have = sorted(set(keys) - set(missing))
        (tmp / "have.json").write_text(json.dumps({"clip_keys": have}))
        (tmp / "all.json").write_text(json.dumps({"clip_keys": keys + absent}))
        split = {k: {"split": "test"} for k in keys + absent}
        split["tier1/testcity/walking/vid999/vid999-000.mp4"] = {"split": "val"}
        (tmp / "action_labels.json").write_text(json.dumps(split))

        def run(name, **kw):
            rf.cmd_m10_todo(_todo_args(tmp, local, masks, name, **kw))
            return _todo_listed(tmp / name)

        shards, listed = run("none", clip_keys=tmp / "have.json")
        assert shards == [] and listed == [], "every clip has a mask: the to-do list must be empty"
        shards, listed = run("poc", clip_keys=tmp / "all.json")
        assert sorted(listed) == missing and len(listed) == len(set(listed)), \
            "exactly the missing clips that have a video, once each"
        assert 1 <= len(shards) <= n_shards
        _shards, listed = run("poc_al", action_labels=tmp / "action_labels.json")
        assert sorted(listed) == missing, "the action-labels test split gives the same list (val clip ignored)"
        _shards, listed = run("sanity", sanity_labels=True, clip_keys=tmp / "all.json")
        target = rf.round_robin_by_video(keys, n_sanity)        # drawn from the clips with a video only
        assert sorted(listed) == sorted(set(target) & set(missing)) and listed, (len(listed), len(target))
        _shards, listed = run("sanity_none", sanity_labels=True, clip_keys=tmp / "have.json")
        assert listed == [], "sanity selection inside a fully masked set needs no m10"


# ── 8. clips listed without a video (the Wed Dec 9 2026 G16 SANITY failure) ──────────────────────────────────────

def test_m10_todo_never_lists_clips_without_a_video():
    """The box case: every clip with a video already has a mask and the only unmasked listed clips are not in the
    tar set. Before the fix m10-todo listed them, the m10 workers emitted 0 clips and the quality gate failed."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        local, masks, keys, missing, absent = _mask_fixture(tmp)
        have = sorted(set(keys) - set(missing))
        (tmp / "pool.json").write_text(json.dumps({"clip_keys": have + absent}))     # train_pool.json shape
        for name, sanity_labels in (("poc", False), ("sanity", True)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rf.cmd_m10_todo(_todo_args(tmp, local, masks, name, sanity_labels=sanity_labels,
                                           clip_keys=tmp / "pool.json"))
            shards, listed = _todo_listed(tmp / name)
            assert shards == [] and listed == [], f"{name}: clips without a video sent to m10: {listed[:3]}"
            assert f"{len(absent)} of {len(have) + len(absent)} clips" in buf.getvalue(), buf.getvalue()
        (tmp / "absent.json").write_text(json.dumps({"clip_keys": absent}))
        wrong = _todo_args(tmp, local, masks, "wrong", clip_keys=tmp / "absent.json")
        assert _raises(RuntimeError, rf.cmd_m10_todo, wrong), \
            "a clip set with no video in the local dir (wrong --local-data) must fail loud, not list nothing"


def test_labels_leave_out_clips_without_a_video():
    """labels on the same clip set: before the fix it stopped with 'have no m10 mask' on the clips without a video."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        env = _env(tmp)
        local, masks, keys, missing, absent = _mask_fixture(tmp)
        have = sorted(set(keys) - set(missing))
        (tmp / "pool.json").write_text(json.dumps({"clip_keys": have + absent}))
        base = ["src/utils/road_user_forecast.py", "labels", "--config", FCFG_PATH, "--model-config", MCFG_PATH,
                "--masks-dir", masks, "--local-data", local]
        for name, extra, n_expect in (("poc", [], len(have)),
                                      ("sanity", ["--sanity"], min(FCFG["sanity"]["n_clips"], len(have)))):
            out = tmp / f"labels_{name}.npz"
            _run(base + ["--clip-keys", tmp / "pool.json", "--out", out, *extra], env)
            lab = rf.load_labels(out)
            got = {str(k) for k in lab["clip_keys"]}
            assert not got & set(absent) and got <= set(have), name
            stats = lab["meta"]["stats"]
            assert stats["n_listed_without_video"] == len(absent) and stats["n_clips"] == n_expect, stats
            assert f"{len(absent)} clips without a video" in lab["meta"]["clip_source"], lab["meta"]["clip_source"]
        (tmp / "absent.json").write_text(json.dumps({"clip_keys": absent}))
        p = subprocess.run([PY, "-u"] + [str(c) for c in base + ["--clip-keys", tmp / "absent.json", "--out",
                                                                 tmp / "labels_absent.npz"]],
                           cwd=REPO, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert p.returncode != 0 and "has a video in" in p.stderr, p.stderr[-1500:]
        assert not (tmp / "labels_absent.npz").exists()


def test_m10_fill_masks_shared_shell_step():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        local, _masks, keys, missing, absent = _mask_fixture(tmp)
        have = sorted(set(keys) - set(missing))
        for name, ks in (("have", have), ("all", keys + absent), ("pool", have + absent), ("absent", absent)):
            (tmp / f"{name}.json").write_text(json.dumps({"clip_keys": ks}))
        env = _bash_env(tmp)
        tags = local / "tags.json"      # never written: no step below may read it; the one with work stops on it
        call = ('source scripts/lib/m10_fill.sh; m10_fill_masks g16test "$1" "$2" "$3" 11 "$4" '
                'configs/train/surgery_3stage_DI_diheavy_encoder.yaml 20261209 --clip-keys "$5"; '
                'echo "RC=$? SHARDS=$M10_SHARDS"')

        def run(name, clip_keys):
            p = subprocess.run(["bash", "-c", call, "bash", FCFG_PATH, local, tmp / name, tags, clip_keys],
                               cwd=REPO, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            return p.stdout + p.stderr

        out = run("todo_none", tmp / "have.json")
        assert "RC=0 SHARDS=0" in out and "already has a mask" in out, out[-1500:]
        out = run("todo_no_video", tmp / "pool.json")                     # the Dec 9 box case: nothing for m10
        assert "RC=0 SHARDS=0" in out and f"{len(absent)} of {len(have) + len(absent)} clips" in out, out[-1500:]
        out = run("todo_some", tmp / "all.json")
        assert "RC=3 SHARDS=0" in out and f"VLM tags file {tags} not found" in out, out[-1500:]
        _shards, listed = _todo_listed(tmp / "todo_some")
        assert sorted(listed) == missing, "only the unmasked clips that have a video"
        out = run("todo_wrong_dir", tmp / "absent.json")
        assert "RC=4 SHARDS=0" in out and "has a video in" in out, out[-1500:]
        assert not list(local.glob("m10_sam_segment_g16test_*")), "no m10 worker may start in any of these cases"


def test_g16_runner_reads_tags_from_local_10k_and_refuses_old_call():
    """scripts/forecast_head_eval.sh SANITY FEATURES up to step 0 on CPU: the old 20-argument call (with the
    data/full_local/tags.json argument) is refused; the 19-argument call leaves the train clips without a video out
    of the m10 to-do, and its m10 step looks for the VLM tags in <local_10k> (absent here, so it stops with exit 3
    before any m10 worker, GPU or HF call)."""
    rng = np.random.default_rng(9)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        env = _bash_env(tmp)
        l10k, ltest = tmp / "eval_10k_local", tmp / "heldout_video_local"
        tr_have, tr_miss, tr_absent = _clips(8, 3, 0, rng), _clips(1, 2, 50, rng), _clips(3, 3, 60, rng)
        va, te = _clips(6, 3, 100, rng), _clips(6, 3, 200, rng)
        _write_split(l10k, tr_have + va)
        _write_split(l10k, tr_miss, with_masks=False)
        _write_split(ltest, te)
        pool = [_key(c) for c in tr_have + tr_miss + tr_absent]
        (tmp / "train_pool.json").write_text(json.dumps({"clip_keys": pool}))
        (tmp / "val_split.json").write_text(json.dumps({"clip_keys": [_key(c) for c in va]}))
        (tmp / "action_labels.json").write_text(json.dumps({_key(c): {"split": "test"} for c in te}))
        out = tmp / "forecast_head_sanity"
        args = ["SANITY", "FEATURES", 22, 11, "cuda", "not/a-repo", "outputs/poc/vjepa_2_1_vitg_1B/train",
                tmp / "lease", tmp / "frozen.pt", l10k, tmp / "train_pool.json", tmp / "val_split.json", ltest,
                tmp / "action_labels.json", out, MCFG_PATH, FCFG_PATH, HCFG_PATH,
                "configs/train/surgery_3stage_DI_diheavy_encoder.yaml"]

        def run(extra):
            p = subprocess.run(["bash", "scripts/forecast_head_eval.sh"] + [str(a) for a in args + extra], cwd=REPO,
                               env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            return p.returncode, p.stdout + p.stderr

        rc, log = run(["data/full_local/tags.json"])
        assert rc == 2 and "FATAL: usage" in log, log[-1500:]
        rc, log = run([])
        assert rc == 3 and f"VLM tags file {l10k}/tags.json not found" in log, log[-2500:]
        assert "full_local" not in log, "G16 must not read the 115k folder"
        assert f"{len(tr_absent)} of {len(tr_have) + len(tr_miss) + len(tr_absent)} clips" in log, log[-2500:]
        todo = sorted(out.glob("m10_todo_train_*"))
        assert len(todo) == 1, todo
        _shards, listed = _todo_listed(todo[0])
        assert sorted(listed) == sorted(_key(c) for c in tr_miss), listed
        assert not list(l10k.glob("m10_sam_segment_forecast_head_*")), "no m10 worker may start"


# ── collector ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _collect():
    return [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]


if __name__ == "__main__":
    results = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    for name, fn in _collect():
        try:
            fn()
            results["PASS"] += 1
            print(f"PASS  {name}", flush=True)
        except AssertionError:
            results["FAIL"] += 1
            print(f"FAIL  {name}", flush=True)
            traceback.print_exc()
        except Exception:
            results["ERROR"] += 1
            print(f"ERROR {name}", flush=True)
            traceback.print_exc()
    total = sum(results.values())
    print(f"\n{results['PASS']}/{total} passed · {results['FAIL']} failed · {results['ERROR']} errors")
    sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)
