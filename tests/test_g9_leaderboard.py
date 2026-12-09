"""CPU tests for plan row G9 part 2 (frozen-encoder leaderboard): src/utils/frozen_leaderboard.py and
src/m12j_frozen_leaderboard.py.

  1. configs/eval/frozen_leaderboard.yaml: every row has the full schema, the reference row is enabled, 6+ rows are
     enabled with a real loader, disabled rows say why, checkpoint ids are unique, and every enabled width splits
     into the probe's heads; a broken row and a disabled row are refused.
  2. Loader interface with tiny random torch modules standing in for the encoders (a video kind with tubelets, a
     time-mixing step and a CLS token; a per-frame image kind with a CLS token): token grid shapes, prefix tokens
     dropped, a wrong prefix count or crop refused, fixed_frames resampling (8 -> 16 repeats each frame), the first
     half encoded ALONE for video encoders and reused for per-frame encoders, the pooled / probe-token / cell heads
     equal their definitions, and the per-encoder pixel normalisation.
  3. Scoring path: Motion cosine equals the m12b N x N formula, D equals the contraction-test definition, the
     token-median L1 equals a torch lower-median version, the skill probe beats the token median when the second
     half is a linear map of the first (and not on noise), the paired skill interval of a row against itself is 0,
     and the attentive probe learns a separable task.
  4. Integration: the m12j CLI (features, score, leaderboard; in-process, --device cpu) on synthetic clips written
     as TAR shards in a temp dir (two encoders + one disabled row), checking the per-clip output format, the
     resume path, the reference row's parity gate (fail, missing, pass), the leaderboard intervals, and the
     refusal of a probe-training clip inside the test set and of a labels file built with another config.

What only the GPU box can check: the real checkpoints and transformers 5.5.4 loaders (VJEPA2Model, the VideoMAE v2
remote code, AutoModel for DINOv2/DINOv3, SiglipVisionModel), PyAV decoding, bf16 numerics, the AdaptiveBatchSizer
VRAM trajectory and wall time. PyAV, cv2 and Meta's AttentiveClassifier (deps/vjepa2) are absent on the devbox:
import-only stubs stand in for av and cv2, the clip decode is replaced by an npy reader, and a tiny attention-pool
classifier with Meta's constructor signature stands in for AttentiveClassifier when deps/vjepa2 is missing.

USAGE (repo root, any venv with torch + numpy + scipy + sklearn + yaml):
    set -o pipefail; /workspace/cita_ecliptica/venv_CITA/bin/python -u tests/test_g9_leaderboard.py \\
        2>&1 | tee logs/test_g9_leaderboard_$(date +%Y%m%d_%H%M%S).log
"""
import importlib.machinery
import io
import json
import sys
import tarfile
import tempfile
import traceback
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
for _m in ("av", "cv2"):
    try:
        __import__(_m)
    except ImportError:
        sys.modules[_m] = types.ModuleType(_m)
        sys.modules[_m].__spec__ = importlib.machinery.ModuleSpec(_m, None)   # transformers calls find_spec on it

import utils.frozen_leaderboard as fl  # noqa: E402
import utils.vjepa2_imports as vi  # noqa: E402
from utils.frozen_features import IMAGENET_MEAN, IMAGENET_STD, _pool_tokens, resize_and_normalize  # noqa: E402
from utils.road_user_forecast import load_config, video_folds  # noqa: E402
import m12j_frozen_leaderboard as m12j  # noqa: E402

D = 32            # tiny width, divisible by the probe's 16 heads
CROP, PATCH = 32, 8
NF, OBS = 16, 8
CELLS = (2, 4, 4)
ROAD_CFG = REPO / "configs/eval/road_user_forecast.yaml"
LB_CFG = REPO / "configs/eval/frozen_leaderboard.yaml"


def raises(exc, fn, *args):
    """Return the exception fn(*args) raises; AssertionError when it raises nothing."""
    try:
        fn(*args)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


# ── stand-ins ─────────────────────────────────────────────────────────

class TinyAttentiveClassifier(nn.Module):
    """Meta AttentiveClassifier's constructor signature; one learned query attending over the tokens + a linear."""

    def __init__(self, embed_dim, num_classes, depth, num_heads, mlp_ratio, complete_block, use_activation_checkpointing):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        o, _ = self.attn(self.query.expand(len(x), -1, -1), x, x)
        return self.head(o[:, 0])


def install_attentive_stub() -> str:
    if (vi.VJEPA2_ROOT / "src" / "models" / "attentive_pooler.py").exists():
        return "Meta AttentiveClassifier (deps/vjepa2)"
    mod = types.ModuleType("src.models.attentive_pooler")
    mod.AttentiveClassifier = TinyAttentiveClassifier
    sys.modules["src.models.attentive_pooler"] = mod
    vi._loaded_base = True
    return "tiny stand-in (deps/vjepa2 absent)"


class TinyVideo(nn.Module):
    """Tubelet Conv3d, one time-mixing step (every token gets a map of the clip mean) and prefix tokens."""

    def __init__(self, spec):
        super().__init__()
        p, t = spec["patch"], spec["tubelet"]
        self.proj = nn.Conv3d(3, spec["embed_dim"], (t, p, p), (t, p, p))
        self.mix = nn.Linear(spec["embed_dim"], spec["embed_dim"])
        self.prefix = nn.Parameter(torch.randn(1, spec["prefix_tokens"], spec["embed_dim"]))

    def forward(self, x):                                  # (B, T, 3, C, C)
        h = self.proj(x.permute(0, 2, 1, 3, 4)).flatten(2).transpose(1, 2)
        h = h + self.mix(h.mean(1, keepdim=True))
        return torch.cat([self.prefix.expand(len(h), -1, -1), h], 1)


class TinyImage(nn.Module):
    """Per-frame patch Conv2d and prefix tokens (an image encoder run frame by frame)."""

    def __init__(self, spec):
        super().__init__()
        p = spec["patch"]
        self.proj = nn.Conv2d(3, spec["embed_dim"], p, p)
        self.prefix = nn.Parameter(torch.randn(1, spec["prefix_tokens"], spec["embed_dim"]))

    def forward(self, x):                                  # (N, 3, C, C)
        h = self.proj(x).flatten(2).transpose(1, 2)
        return torch.cat([self.prefix.expand(len(h), -1, -1), h], 1)


def _tiny_loader(cls):
    def load(name, spec, device, ckpt):
        torch.manual_seed(0)                                # same weights on every load (resume must match)
        return cls(spec).to(device).eval()
    return load


fl.LOADERS["tiny_video"] = _tiny_loader(TinyVideo)
fl.LOADERS["tiny_image"] = _tiny_loader(TinyImage)
PROBE_IMPL = install_attentive_stub()


def spec(kind, **kw):
    s = {"enabled": True, "disabled_reason": None, "kind": kind, "checkpoint_id": f"test/{kind}", "revision": None,
         "licence": "test", "package": "torch", "crop": CROP, "patch": PATCH, "tubelet": 2, "fixed_frames": None,
         "per_frame": False, "prefix_tokens": 1, "embed_dim": D, "pixel_mean": list(IMAGENET_MEAN),
         "pixel_std": list(IMAGENET_STD), "dtype": "float32", "batch_tier": "video"}
    if kind == "tiny_image":
        s.update(tubelet=1, per_frame=True, batch_tier="image")
    s.update(kw)
    return s


def enc_of(s, name="tiny"):
    return fl.load_frozen_encoder(name, s, "cpu", None)


def clip_batch(b=3, t=NF, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, t, 3, CROP, CROP, generator=g)


# ── 1. config ─────────────────────────────────────────────────────────

def test_config_schema_and_rows():
    cfg = fl.load_leaderboard_config(LB_CFG)
    names = fl.enabled_names(cfg)
    assert names[0] == cfg["reference"] == "vjepa_2_1_vitg_frozen"
    assert len(names) >= 6, names
    real_kinds = {"vjepa_native", "hf_vjepa2", "hf_videomaev2", "hf_image", "hf_siglip_vision"}
    heads = cfg["action_probe"]["num_heads"]
    for n in names:
        s = cfg["encoders"][n]
        assert s["kind"] in real_kinds, (n, s["kind"])
        assert s["embed_dim"] % heads == 0, (n, s["embed_dim"])
        assert len(s["pixel_mean"]) == 3 and len(s["pixel_std"]) == 3
    for n, s in cfg["encoders"].items():
        if not s["enabled"]:
            assert s["disabled_reason"] and s["kind"] not in fl.LOADERS, n
    ids = [s["checkpoint_id"] for s in cfg["encoders"].values()]
    assert len(ids) == len(set(ids)), ids
    assert cfg["encoders"][cfg["reference"]]["registry_name"] == cfg["reference"]


def test_bad_config_refused():
    cfg = yaml.safe_load(LB_CFG.read_text())
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.yaml"
        bad = json.loads(json.dumps(cfg))
        del bad["encoders"]["dinov2_vitg_frozen"]["prefix_tokens"]
        p.write_text(yaml.safe_dump(bad))
        raises(ValueError, fl.load_leaderboard_config, p)
        bad = json.loads(json.dumps(cfg))
        bad["encoders"]["videoprism_vitB_288_frozen"]["disabled_reason"] = None
        p.write_text(yaml.safe_dump(bad))
        raises(ValueError, fl.load_leaderboard_config, p)


def test_util_cli_lists_enabled_rows_reference_first():
    cfg = fl.load_leaderboard_config(LB_CFG)
    saved, buf = (sys.argv, sys.stdout), io.StringIO()
    sys.argv, sys.stdout = ["frozen_leaderboard.py", "enabled", "--config", str(LB_CFG)], buf
    try:
        fl.main()
    finally:
        sys.argv, sys.stdout = saved
    rows = buf.getvalue().split()
    assert rows == fl.enabled_names(cfg) and rows[0] == cfg["reference"], rows
    assert "videoprism_vitB_288_frozen" not in rows and "internvideo_2_vitg_frozen" not in rows


def test_disabled_row_refused():
    cfg = fl.load_leaderboard_config(LB_CFG)
    e = raises(SystemExit, fl.load_frozen_encoder, "videoprism_vitB_288_frozen",
               cfg["encoders"]["videoprism_vitB_288_frozen"], "cpu", None)
    assert "disabled" in str(e)


# ── 2. loader interface ───────────────────────────────────────────────

def test_frame_index():
    assert fl.frame_index(8, 16).tolist() == [i // 2 for i in range(16)]
    assert fl.frame_index(16, 8).tolist() == list(range(0, 16, 2))
    assert fl.frame_index(16, 16).tolist() == list(range(16))


def test_video_tokens_grid_and_prefix():
    s = spec("tiny_video")
    e = enc_of(s)
    x = clip_batch()
    tok = e.tokens(x)
    assert tok.shape == (3, NF // 2, CROP // PATCH, CROP // PATCH, D), tok.shape
    raw = e._fwd(x)                                        # (B, 1 + t*h*w, D)
    assert torch.allclose(tok.reshape(3, -1, D), raw[:, 1:])
    assert e.tokens(x[:, :OBS]).shape[1] == OBS // 2
    wrong = fl.FrozenEncoder("wrong", dict(s, prefix_tokens=2), "cpu", e._fwd)
    raises(RuntimeError, wrong.tokens, x)
    raises(ValueError, e.tokens, torch.zeros(1, NF, 3, CROP + 8, CROP + 8))


def test_image_tokens_per_frame():
    e = enc_of(spec("tiny_image"))
    x = clip_batch()
    tok = e.tokens(x)
    assert tok.shape == (3, NF, 4, 4, D)
    one = e._fwd(x[1, 5][None])[0, 1:]                     # frame 5 of clip 1 alone
    assert torch.allclose(tok[1, 5].reshape(-1, D), one, atol=1e-5)


def test_fixed_frames_resample():
    e = enc_of(spec("tiny_video", fixed_frames=NF))
    x = clip_batch(t=OBS)
    tok = e.tokens(x)                                      # 8 frames resampled to 16 -> 8 temporal tokens
    assert tok.shape[1] == NF // 2
    assert torch.allclose(tok, e.tokens(x.repeat_interleave(2, dim=1)))


def test_clip_outputs_definitions():
    for kind in ("tiny_video", "tiny_image"):
        e = enc_of(spec(kind))
        x = clip_batch(seed=1)
        o = fl.clip_outputs(e, x, OBS, CELLS, 16, with_cells=True)
        full = e.tokens(x)
        b, t = full.shape[:2]
        assert o["pooled"].shape == (3, D) and o["pooled"].dtype == np.float32
        assert np.allclose(o["pooled"], full.mean(dim=(1, 2, 3)).numpy(), atol=1e-5)
        want_tok = _pool_tokens(full.reshape(b, -1, D), 16).numpy().astype(np.float16)
        assert o["tokens"].shape == (3, 16, D) and np.array_equal(o["tokens"], want_tok)
        n_cells = int(np.prod(CELLS))
        for f in ("ctx", "tgt"):
            assert o[f].shape == (3, n_cells, D) and o[f].dtype == np.float16, (kind, f, o[f].shape)
        t_obs = t // 2
        assert np.array_equal(o["tgt"], fl.pool_cells(full[:, t_obs:], CELLS).numpy().astype(np.float16))
        alone = fl.pool_cells(e.tokens(x[:, :OBS]), CELLS).numpy().astype(np.float32)
        sliced = fl.pool_cells(full[:, :t_obs], CELLS).numpy().astype(np.float32)
        assert np.allclose(o["ctx"].astype(np.float32), alone, atol=2e-3), kind
        if kind == "tiny_video":                           # time mixing: the first half alone differs from a slice
            assert not np.allclose(alone, sliced, atol=1e-2)
        else:                                              # per frame: identical, so the slice is reused
            assert np.allclose(alone, sliced, atol=2e-3)
        assert set(fl.clip_outputs(e, x, OBS, CELLS, 16, with_cells=False)) == {"pooled", "tokens"}


def test_preprocess_normalisation():
    frames = np.full((4, 40, 48, 3), 255, dtype=np.uint8)
    im = fl.preprocess(frames, spec("tiny_video"))
    assert torch.equal(im, resize_and_normalize(frames, CROP))
    sig = fl.preprocess(frames, spec("tiny_video", pixel_mean=[0.5] * 3, pixel_std=[0.5] * 3))
    assert sig.shape == (4, 3, CROP, CROP)
    assert torch.allclose(sig, torch.ones_like(sig), atol=1e-5)    # white -> (1 - 0.5) / 0.5


# ── 3. scoring path ───────────────────────────────────────────────────

def m12b_motion_score(emb, labels):
    """m12b_motion_cos._per_clip_motion_score (N x N reference, copied)."""
    emb_n = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
    s = emb_n @ emb_n.T
    same = labels[:, None] == labels[None, :]
    np.fill_diagonal(same, False)
    diff = ~same
    np.fill_diagonal(diff, False)
    return (s * same).sum(1) / same.sum(1).clip(min=1) - (s * diff).sum(1) / diff.sum(1).clip(min=1)


def test_motion_cos_and_dispersion():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(50, 12))
    y = rng.integers(0, 4, size=50)
    assert np.allclose(fl.motion_score(emb, y), m12b_motion_score(emb, y), atol=1e-10)
    u = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    assert np.allclose(fl.per_clip_dispersion(emb), ((u - u.mean(0)) ** 2).sum(1), atol=1e-12)


def test_token_median_l1_matches_torch_lower_median():
    rng = np.random.default_rng(1)
    tgt = rng.normal(size=(7, 32, 5)).astype(np.float16)
    t = torch.from_numpy(tgt.astype(np.float32))
    ref = (t - t.median(dim=1, keepdim=True).values).abs().mean(dim=(1, 2)).numpy()
    assert np.allclose(fl.token_median_l1(tgt), ref, atol=1e-6)


def _fold_labels(keys, n_outer=5, n_inner=4, seed=42):
    vids = np.array([m12j._extract_video_id(k) for k in keys])
    rng = np.random.default_rng(seed)
    outer = video_folds(vids, n_outer, rng)
    inner = np.full((n_outer, len(keys)), -1, dtype=np.int64)
    for f in range(n_outer):
        tr = outer != f
        inner[f, tr] = video_folds(vids[tr], n_inner, rng)
    return outer, inner


def _keys(n_videos, per_video, prefix="vid"):
    return [f"tier1/testcity/drive/{prefix}{v:02d}/{prefix}{v:02d}-{c:03d}.mp4"
            for v in range(n_videos) for c in range(per_video)]


def test_skill_probe_beats_token_median_on_a_linear_future():
    rng = np.random.default_rng(2)
    keys = _keys(10, 8)
    outer, inner = _fold_labels(keys)
    lab = {"outer_fold": outer, "inner_fold": inner}
    n, cells, d = len(keys), 4, 6
    ctx = rng.normal(size=(n, cells, d))
    w = rng.normal(size=(cells * d, cells * d)) / np.sqrt(cells * d)
    tgt = (ctx.reshape(n, -1) @ w).reshape(n, cells, d) + 0.05 * rng.normal(size=(n, cells, d))
    r = fl.skill_cross_fit(ctx.astype(np.float16), tgt.astype(np.float16), lab, [1e-3, 1e-2, 1e-1, 1.0, 10.0])
    assert r["probe_l1"].shape == (n,) and np.isfinite(r["probe_l1"]).all()
    skill = 1 - r["probe_l1"].sum() / r["median_l1"].sum()
    assert skill > 0.5, skill
    noise = fl.skill_cross_fit(ctx.astype(np.float16), rng.normal(size=(n, cells, d)).astype(np.float16), lab,
                               [1e-3, 1e-1, 10.0, 1e3])
    assert 1 - noise["probe_l1"].sum() / noise["median_l1"].sum() < 0.2
    vids = np.array([m12j._extract_video_id(k) for k in keys])
    one = fl.skill_interval([r["probe_l1"]], [r["median_l1"]], vids, 500, 0.95, 0)
    assert one["ci_lo"] <= one["value"] <= one["ci_hi"]
    same = fl.skill_interval([r["probe_l1"]] * 2, [r["median_l1"]] * 2, vids, 500, 0.95, 0)
    assert same["value"] == 0.0 and same["ci_lo"] == 0.0 and same["ci_hi"] == 0.0


def test_attentive_probe_learns_separable_tokens():
    rng = np.random.default_rng(3)
    n_cls = 3

    def make(n):
        y = rng.integers(0, n_cls, size=n)
        x = rng.normal(size=(n, 16, D)).astype(np.float16)
        x[np.arange(n), :, y] += 3.0
        return x, y
    x_tr, y_tr = make(120)
    x_val, y_val = make(45)
    hp = {"depth": 1, "wd": 0.05, "batch_size": 32, "seed": 99, "epochs": 15, "warmup_pct": 0.1,
          "lrs": [5e-3], "num_heads": 16, "mlp_ratio": 4.0}
    with tempfile.TemporaryDirectory() as td:
        best = fl.train_attentive_probe(x_tr, y_tr, x_val, y_val, n_cls, hp, "cpu", Path(td) / "log.jsonl")
        lines = (Path(td) / "log.jsonl").read_text().splitlines()
    assert len(lines) == hp["epochs"] and best["lr"] == 5e-3
    assert best["best_val_acc"] > 0.9, best["best_val_acc"]
    probe = fl.make_attentive_probe(D, n_cls, hp)
    probe.load_state_dict(best["state"])
    assert (fl.probe_predict(probe, x_val, 16, "cpu") == y_val).mean() == best["best_val_acc"]


# ── 4. integration: the m12j CLI on synthetic clips ──────────────────

CLASSES = ["fast__upward", "slow__upward", "still__upward"]


def fake_frames_uint8(mp4_bytes, tmp_dir, clip_key, num_frames):
    """Stand-in for utils.background_swap.frames_uint8 (PyAV): the shard's .mp4 member holds an npy array."""
    arr = np.load(io.BytesIO(mp4_bytes))
    assert arr.shape[0] == num_frames, arr.shape
    return arr


def write_shards(local: Path, keys: list, cls_of: dict, seed: int) -> None:
    rng = np.random.default_rng(seed)
    shard_dir = local / "m00d_download_subset"
    shard_dir.mkdir(parents=True)
    (local / "manifest.json").write_text(json.dumps({"n": len(keys)}))
    with tarfile.open(shard_dir / "subset-000000.tar", "w") as tar:
        for i, k in enumerate(keys):
            section, vid, src = k.rsplit("/", 2)
            frames = rng.integers(0, 60, size=(NF, 40, 48, 3)).astype(np.uint8)
            frames += np.uint8(80 * cls_of[k])                 # class shows as brightness
            buf = io.BytesIO()
            np.save(buf, frames)
            for ext, data in (("json", json.dumps({"section": section, "video_id": vid, "source_file": src}).encode()),
                              ("mp4", buf.getvalue())):
                info = tarfile.TarInfo(f"{i:06d}.{ext}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


def build_world(td: Path) -> dict:
    rng = np.random.default_rng(5)
    test_keys = _keys(10, 6, "vid")
    train_keys = _keys(8, 8, "trn")
    val_keys = _keys(4, 6, "val")
    cls_of = {k: int(rng.integers(0, len(CLASSES))) for k in test_keys + train_keys + val_keys}
    write_shards(td / "heldout_local", test_keys, cls_of, 6)
    write_shards(td / "train_local", train_keys + val_keys, cls_of, 7)
    held = {k: {"class": CLASSES[cls_of[k]], "class_id": cls_of[k], "split": "test"} for k in test_keys}
    trn = {k: {"class": CLASSES[cls_of[k]], "class_id": cls_of[k], "split": "train"} for k in train_keys}
    trn.update({k: {"class": CLASSES[cls_of[k]], "class_id": cls_of[k], "split": "val"} for k in val_keys})
    (td / "held_labels.json").write_text(json.dumps(held))
    (td / "train_labels.json").write_text(json.dumps(trn))
    rcfg = load_config(ROAD_CFG)
    keys = sorted(test_keys)
    n = len(keys)
    outer, inner = _fold_labels(keys, rcfg["folds"]["n_outer"], rcfg["folds"]["n_inner"], rcfg["folds"]["seed"])
    grid = rcfg["geometry"]["grid_rows"] * rcfg["geometry"]["grid_cols"]
    occ_last = rng.uniform(0, 0.3, size=(n, grid))
    entry = rng.integers(0, 2, size=(n, len(rcfg["entry"]["horizons_s"]))).astype(np.float64)
    entry[rng.random(n) < 0.1] = np.nan
    meta = {"config": rcfg, "stats": {"n_clips": n, "sanity": False}}
    np.savez(td / "labels.npz", clip_keys=np.array(keys),
             occ_future=np.clip(occ_last + rng.normal(0, 0.05, (n, grid)), 0, 1), occ_last=occ_last, entry=entry,
             horizons_s=np.array(rcfg["entry"]["horizons_s"], dtype=np.float64), outer_fold=outer, inner_fold=inner,
             crop=np.array(CROP), patch=np.array(PATCH), meta=np.array(json.dumps(meta)))
    lb = yaml.safe_load(LB_CFG.read_text())
    lb["reference"] = "tiny_ref"
    disabled = dict(lb["encoders"]["videoprism_vitB_288_frozen"])
    lb["encoders"] = {"tiny_ref": spec("tiny_video"), "tiny_img": spec("tiny_image"), "tiny_off": disabled}
    lb["sanity"] = {"n_train": 12, "n_val": 6}             # a SANITY slice smaller than the POC probe splits
    (td / "lb.yaml").write_text(yaml.safe_dump(lb))
    return {"keys": keys, "n_train": len(train_keys), "n_val": len(val_keys), "rcfg": rcfg}


def cli(td: Path, stage: str, encoder=None, extra=(), mode="--POC"):
    argv = [mode, "--stage", stage, "--config", str(td / "lb.yaml"), "--road-user-config", str(ROAD_CFG),
            "--labels", str(td / "labels.npz"), "--output-root", str(td / "out"), "--cache-policy", "1", "--no-wandb"]
    if encoder is not None:
        argv += ["--encoder", encoder, "--device", "cpu", "--heldout-action-labels", str(td / "held_labels.json"),
                 "--train-action-labels", str(td / "train_labels.json")]
    if stage == "features":
        argv += ["--local-data", str(td / "heldout_local"), "--train-local-data", str(td / "train_local")]
    m12j.main(argv + list(extra))


def _patch_m12j(calls: dict) -> None:
    m12j.frames_uint8 = fake_frames_uint8                  # no PyAV on the devbox
    m12j.cleanup_temp = lambda: calls.__setitem__("cleanup_temp", calls["cleanup_temp"] + 1)   # leave /tmp alone


def test_cli_end_to_end():
    calls = {"cleanup_temp": 0}
    _patch_m12j(calls)
    with tempfile.TemporaryDirectory() as tdn:
        td = Path(tdn)
        w = build_world(td)
        n, n_cells = len(w["keys"]), int(np.prod(CELLS))
        for enc in ("tiny_ref", "tiny_img"):
            cli(td, "features", enc)
        assert calls["cleanup_temp"] == 2
        out = td / "out"
        z = np.load(out / "tiny_ref" / "features_heldout.npz")
        assert z["keys"].tolist() == w["keys"]
        assert z["pooled"].shape == (n, D) and z["tokens"].shape == (n, 16, D)
        assert z["ctx"].shape == (n, n_cells, D) and z["tgt"].shape == (n, n_cells, D)
        p = np.load(out / "tiny_img" / "features_probe_train.npz")
        assert p["tokens"].shape == (w["n_train"] + w["n_val"], 16, D) and set(p.files) == {"keys", "tokens"}

        # resume: drop the final file, keep the checkpoint -> identical arrays
        before = {f: z[f].copy() for f in z.files}
        (out / "tiny_ref" / "features_heldout.npz").unlink()
        assert (out / "tiny_ref" / ".m12j_heldout_ckpt.npz").exists()
        cli(td, "features", "tiny_ref")
        z2 = np.load(out / "tiny_ref" / "features_heldout.npz")
        assert all(np.array_equal(before[f], z2[f]) for f in before)

        # parity gate on the reference row: other road-user numbers stop the run, a missing file is refused
        lab = m12j.load_labels(td / "labels.npz")
        ru = fl.road_user_cross_fit(z2["ctx"].astype(np.float32).reshape(n, -1), lab, w["rcfg"]["probe"])
        entry = lab["entry"]
        aucs = [float(m12j.weighted_auc(entry[ok, j], ru["entry_prob"][ok, j], np.ones((1, int(ok.sum()))))[0])
                for j in range(entry.shape[1]) for ok in [np.isfinite(entry[:, j])]]
        good = {"n_clips": n, "occ_l1_mean": float(ru["occ_l1"].mean()),
                "occ_res_l1_mean": float(ru["occ_res_l1"].mean()), "entry": [{"auroc": a} for a in aucs]}
        (td / "parity_bad.json").write_text(json.dumps(dict(good, occ_l1_mean=good["occ_l1_mean"] + 0.05)))
        (td / "parity_good.json").write_text(json.dumps(good))
        e = raises(SystemExit, cli, td, "score", "tiny_ref", ["--parity-aggregate", str(td / "parity_bad.json")])
        assert "does not reproduce" in str(e), e
        assert (out / "tiny_ref" / "parity_failure.json").exists()
        assert not (out / "tiny_ref" / "aggregate.json").exists()
        e = raises(SystemExit, cli, td, "score", "tiny_ref")
        assert "parity-aggregate" in str(e), e
        cli(td, "score", "tiny_ref", ["--parity-aggregate", str(td / "parity_good.json")])
        cli(td, "score", "tiny_img")

        for enc in ("tiny_ref", "tiny_img"):
            pc = np.load(out / enc / "per_clip.npz")
            assert set(pc.files) == set(fl.PER_CLIP_FIELDS) | {"clip_keys"}, pc.files
            assert pc["clip_keys"].tolist() == w["keys"]
            for f in fl.PER_CLIP_FIELDS:
                want = (n, entry.shape[1]) if f.startswith("entry") else (n,)
                assert pc[f].shape == want, (enc, f, pc[f].shape)
            assert set(np.unique(pc["action_correct"])) <= {0, 1}
            assert np.array_equal(np.isfinite(pc["entry_prob"]), np.isfinite(entry))
            assert np.isfinite(pc["skill_probe_l1"]).all() and (pc["skill_median_l1"] > 0).all()
            agg = json.loads((out / enc / "aggregate.json").read_text())
            assert agg["n_clips"] == n and agg["action_n_train"] == w["n_train"] and agg["action_n_val"] == w["n_val"]
            assert abs(agg["action_top1"] - pc["action_correct"].mean()) < 1e-6
            assert (out / enc / "action_probe.pt").exists()
        ref_agg = json.loads((out / "tiny_ref" / "aggregate.json").read_text())
        assert ref_agg["parity"]["checked"] and ref_agg["parity"]["pass"]

        # box Dec 9 2026: an enabled row that was not scored (tiny_extra, like VideoMAE v2 and DINOv3 waiting on a
        # package and a licence) failed the leaderboard; the stage now covers the runner's rows and lists the rest
        lb = yaml.safe_load((td / "lb.yaml").read_text())
        lb["encoders"]["tiny_extra"] = spec("tiny_image")
        (td / "lb.yaml").write_text(yaml.safe_dump(lb))
        e = raises(SystemExit, cli, td, "leaderboard")
        assert "--rows" in str(e), e
        e = raises(SystemExit, cli, td, "leaderboard", None, ["--rows", "tiny_img"])
        assert "leave out the reference" in str(e), e
        e = raises(SystemExit, cli, td, "leaderboard", None, ["--rows", "tiny_ref", "tiny_off"])
        assert "not enabled rows" in str(e), e
        e = raises(SystemExit, cli, td, "leaderboard", None, ["--rows", "tiny_ref", "tiny_extra"])
        assert "no per_clip.npz for ['tiny_extra']" in str(e), e
        cli(td, "leaderboard", None, ["--rows", "tiny_img", "tiny_ref"])
        lbd = json.loads((out / "leaderboard.json").read_text())
        assert list(lbd["rows"]) == ["tiny_ref", "tiny_img"]
        assert list(lbd["minus_reference"]) == ["tiny_img_minus_tiny_ref"]
        assert "tiny_off" in lbd["disabled"] and lbd["n_clips"] == n
        assert lbd["not_run"] == ["tiny_extra"]
        cli(td, "leaderboard", None, ["--rows", "tiny_ref", "tiny_img"])          # same rows: kept
        e = raises(SystemExit, cli, td, "leaderboard", None, ["--rows", "tiny_ref"])
        assert "rerun the leaderboard stage with --cache-policy 2" in str(e), e
        for row in lbd["rows"].values():
            m = row["metrics"]
            for k in ("action_top1", "motion_cos", "dispersion", "occ_l1", "occ_res_l1"):
                vc = m[k]["video_clustered"]
                assert vc["ci_lo"] <= m[k]["mean"] <= vc["ci_hi"], (k, m[k])
                assert m[k]["clip_bca"]["ci_lo"] <= m[k]["mean"] <= m[k]["clip_bca"]["ci_hi"], (k, m[k])
            assert m["skill"]["ci_lo"] <= m["skill"]["value"] <= m["skill"]["ci_hi"]
            assert len(m["entry"]) == entry.shape[1]
        d = lbd["minus_reference"]["tiny_img_minus_tiny_ref"]
        rows = lbd["rows"]
        assert abs(d["motion_cos"]["mean"] - (rows["tiny_img"]["metrics"]["motion_cos"]["mean"]
                                              - rows["tiny_ref"]["metrics"]["motion_cos"]["mean"])) < 2e-6
        assert abs(d["skill"]["value"] - (rows["tiny_img"]["metrics"]["skill"]["value"]
                                          - rows["tiny_ref"]["metrics"]["skill"]["value"])) < 2e-6


def test_cli_resume_checkpoint_guards():
    _patch_m12j({"cleanup_temp": 0})
    with tempfile.TemporaryDirectory() as tdn:
        td = Path(tdn)
        w = build_world(td)
        enc_dir = td / "out" / "tiny_img"
        cli(td, "features", "tiny_img", mode="--SANITY")            # class-balanced 12 + 6 probe clips
        sp = np.load(enc_dir / "features_probe_train.npz")["keys"]
        assert len(sp) == 18 and len(np.load(enc_dir / "features_heldout.npz")["keys"]) == len(w["keys"])
        e = raises(SystemExit, cli, td, "features", "tiny_img")     # POC must not reuse the SANITY slice
        assert "another mode or clip set" in str(e), e
        cli(td, "features", "tiny_img", ["--cache-policy", "2"])     # recompute for POC
        assert len(np.load(enc_dir / "features_probe_train.npz")["keys"]) == w["n_train"] + w["n_val"]
        e = raises(SystemExit, cli, td, "score", "tiny_img", (), "--SANITY")   # SANITY score on POC features
        assert "not this mode's probe train + val split" in str(e), e
        ckpt = enc_dir / ".m12j_heldout_ckpt.npz"
        z = dict(np.load(ckpt))
        z["tokens"] = z["tokens"][:, :8]                    # a checkpoint from another pool_tokens setting
        np.savez(ckpt, **z)
        (enc_dir / "features_heldout.npz").unlink()
        e = raises(SystemExit, cli, td, "features", "tiny_img")
        assert "other shapes" in str(e), e
        cli(td, "features", "tiny_img", ["--cache-policy", "2"])     # recompute drops the stale checkpoint
        assert np.load(enc_dir / "features_heldout.npz")["tokens"].shape[1] == 16


def test_cli_refuses_leaks_and_stale_labels():
    _patch_m12j({"cleanup_temp": 0})
    with tempfile.TemporaryDirectory() as tdn:
        td = Path(tdn)
        build_world(td)
        trn = json.loads((td / "train_labels.json").read_text())
        held = json.loads((td / "held_labels.json").read_text())
        leak = next(iter(held))
        trn[leak] = dict(held[leak], split="train")
        (td / "train_labels.json").write_text(json.dumps(trn))
        e = raises(SystemExit, cli, td, "features", "tiny_ref")
        assert "held-out test clips" in str(e), e
        z = dict(np.load(td / "labels.npz"))
        meta = json.loads(str(z["meta"]))
        meta["config"]["obs_frames"] = 4
        z["meta"] = np.array(json.dumps(meta))
        np.savez(td / "labels.npz", **z)
        e = raises(SystemExit, cli, td, "leaderboard", None, ["--rows", "tiny_ref", "tiny_img"])
        assert "differ from the config" in str(e), e


def _collect():
    return [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]


if __name__ == "__main__":
    print(f"attentive probe: {PROBE_IMPL}")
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
        except BaseException:
            results["ERROR"] += 1
            print(f"ERROR {name}")
            traceback.print_exc()
    total = sum(results.values())
    print(f"\n{results['PASS']}/{total} passed · {results['FAIL']} failed · {results['ERROR']} errors")
    sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)
