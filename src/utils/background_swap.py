"""Background swap test, shared CPU parts: pair selection, compositing, token weights, summary. CPU-only.

Built Sun Nov 29 2026 for the Continual Causality draft (judge item C2, "interventional-view shortcut test"):
the road users of clip A (their m10 agent mask) are pasted onto the background of clip B, where B's own road users
are blurred away with the curriculum's layout view (m11 make_layout_only, the D_L recipe of the train config). Clip
B comes from another source video of the same scene type. The GPU side (src/m12g_background_swap.py) runs each
model's Future-frame L1 on A and on the swapped clip with the SAME prediction mask, so the per-clip change is
paired; a model that leans on the scene to predict road users degrades more.

Subcommands (all paths are CLI args, every tunable lives in configs/eval/background_swap.yaml):
  subset   video-stratified clip subset (+ round-robin shards) that m10 segments; m10 is the slow step on a shared box
  pairs    pick (A, B) pairs once from the m10 segments of that subset -> pairs.json (shared by every arm)
  grid     save an original-vs-swapped frame grid PNG/PDF for a few pairs (visual check)
  summary  per-arm means and paired intervals (clip BCa + video-clustered) plus between-arm differences of change

USAGE:
  python -u src/utils/background_swap.py subset --config configs/eval/background_swap.yaml \\
      --action-labels outputs/heldout_video/probe_action/action_labels.json --out-dir outputs/heldout_video/background_swap \\
      --masks-dir data/heldout_video_local/m10_sam_segment/masks --todo-dir outputs/heldout_video/background_swap/m10_todo_<ts>
  python -u src/utils/background_swap.py pairs --config configs/eval/background_swap.yaml \\
      --segments data/heldout_video_local/m10_sam_segment/segments.json \\
      --action-labels outputs/heldout_video/probe_action/action_labels.json \\
      --subset outputs/heldout_video/background_swap/subset_all.json \\
      --out outputs/heldout_video/background_swap/pairs.json
  python -u src/utils/background_swap.py grid --config configs/eval/background_swap.yaml \\
      --train-config configs/train/surgery_3stage_DI_diheavy_encoder.yaml \\
      --pairs outputs/heldout_video/background_swap/pairs.json --masks-dir data/heldout_video_local/m10_sam_segment/masks \\
      --local-data data/heldout_video_local --n-pairs 3 --out outputs/heldout_video/background_swap/swap_grid
  python -u src/utils/background_swap.py summary --root outputs/heldout_video/background_swap \\
      --arms vjepa_2_1_vitg_pretrain_encoder vjepa_2_1_vitg_surgery_raw_encoder ... \\
      --pairs-of-arms vjepa_2_1_vitg_surgery_raw_encoder:vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder ... \\
      --out outputs/heldout_video/background_swap/summary.json
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image as PILImage
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m11_factor_datasets import make_layout_only  # noqa: E402  (the curriculum's D_L recipe, single source)
from utils.action_labels import _extract_video_id  # noqa: E402
from utils.bootstrap import paired_bca, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED  # noqa: E402
from utils.config import load_train_config_with_extends  # noqa: E402
from utils.factor_streaming import _align_mask  # noqa: E402  (m11's mask-to-frame alignment, single source)
from utils.paired_ladder import video_clustered_ci  # noqa: E402
from utils.video_io import decode_video_bytes  # noqa: E402

# per-clip arrays written by m12g for each arm (name -> what it holds); the summary reads exactly these
PER_CLIP_ARRAYS = ("l1_orig", "l1_swap", "agent_l1_orig", "agent_l1_swap", "bg_l1_orig", "bg_l1_swap")


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def layout_cfg_from_train(train_config: str) -> dict:
    """The D_L recipe (method, blur, feather) of the train config the curriculum used; no copies of the values."""
    f = load_train_config_with_extends(train_config)["factor_datasets"]
    return {"layout_method": f["layout_patch_method"], "blur_sigma": f["blur_sigma"],
            "feather_sigma": f["feather_sigma"]}


def scene_of(clip_key: str, level_from_end: int) -> str:
    """Scene type of a clip key: e.g. tier1/delhi/<drive>/<vid>/<file> -> 'drive' for level_from_end=3."""
    parts = clip_key.split("/")
    if len(parts) < level_from_end:
        raise ValueError(f"clip key {clip_key!r} has fewer than {level_from_end} parts")
    return parts[-level_from_end]


def select_pairs(segments: dict, test_keys: list, sel: dict) -> tuple:
    """Pick one background clip B for every eligible road-user clip A. Deterministic for a given seed.

    A: test clip with >= a_min_agents agents and agent pixel ratio in [a_agent_ratio_min, a_agent_ratio_max].
    B: test clip with agent pixel ratio <= b_agent_ratio_max (so little of B is blurred), from a DIFFERENT source
       video of the SAME scene type (scene_of at match_scene_level). Returns (pairs, stats).
    """
    missing = [k for k in test_keys if k not in segments]
    if missing:
        raise RuntimeError(f"{len(missing)} test clips have no m10 segment (first: {missing[0]}); run m10 on all of them")
    lvl = sel["match_scene_level"]
    a_keys = sorted(k for k in test_keys
                    if segments[k]["n_agents"] >= sel["a_min_agents"]
                    and sel["a_agent_ratio_min"] <= segments[k]["agent_pixel_ratio"] <= sel["a_agent_ratio_max"])
    b_keys = sorted(k for k in test_keys if segments[k]["agent_pixel_ratio"] <= sel["b_agent_ratio_max"])
    b_by_scene = {}
    for k in b_keys:
        b_by_scene.setdefault(scene_of(k, lvl), []).append(k)
    rng = np.random.default_rng(sel["seed"])
    pairs, no_b = [], 0
    for a in a_keys:
        va = _extract_video_id(a)
        cands = [b for b in b_by_scene.get(scene_of(a, lvl), []) if _extract_video_id(b) != va]
        if not cands:
            no_b += 1
            continue
        b = cands[int(rng.integers(len(cands)))]
        pairs.append({"a": a, "b": b, "scene": scene_of(a, lvl),
                      "a_agent_ratio": round(float(segments[a]["agent_pixel_ratio"]), 5),
                      "b_agent_ratio": round(float(segments[b]["agent_pixel_ratio"]), 5)})
    if sel["max_pairs"] is not None and len(pairs) > sel["max_pairs"]:
        idx = np.sort(rng.choice(len(pairs), size=sel["max_pairs"], replace=False))
        pairs = [pairs[i] for i in idx]
    stats = {"n_test": len(test_keys), "n_a_eligible": len(a_keys), "n_b_pool": len(b_keys),
             "n_a_without_b": no_b, "n_pairs": len(pairs),
             "n_a_videos": len({_extract_video_id(p["a"]) for p in pairs}),
             "n_b_distinct": len({p["b"] for p in pairs})}
    return pairs, stats


def mask_path(masks_dir: Path, clip_key: str) -> Path:
    """m10's per-clip mask file name (save_clip_masks: '/' -> '__')."""
    return Path(masks_dir) / f"{clip_key.replace('/', '__')}.npz"


def frames_uint8(mp4_bytes: bytes, tmp_dir: str, clip_key: str, num_frames: int) -> np.ndarray:
    """Decode like m10/m11 and the eval path: decode_video_bytes -> (T, H, W, 3) uint8. FATAL on failure."""
    t = decode_video_bytes(mp4_bytes, tmp_dir, clip_key, num_frames=num_frames)
    if t is None:
        raise RuntimeError(f"decode failed for {clip_key}")
    f = t.permute(0, 2, 3, 1).numpy()
    return (f * 255).astype(np.uint8) if f.max() <= 1.0 else f.astype(np.uint8)


def _resize_frames(frames: np.ndarray, hw: tuple) -> np.ndarray:
    H, W = hw
    return np.stack([np.asarray(PILImage.fromarray(fr).resize((W, H), PILImage.BILINEAR)) for fr in frames])


def composite_swap(frames_a: np.ndarray, agent_a: np.ndarray, frames_b: np.ndarray, agent_b: np.ndarray,
                   layout_cfg: dict) -> tuple:
    """A's road users over B's layout view. Returns (swapped (T,H,W,3) uint8, alpha_a (T,H,W) float32).

    B's layout view = make_layout_only(B) (B's agents blurred, the curriculum's D_L). B is resized to A's frame size
    when they differ. A's agent mask is feathered with the same sigma, so swapped = alpha*A + (1-alpha)*D_L(B).
    """
    T, H, W = frames_a.shape[:3]
    m_a = _align_mask(agent_a, target_T=T, target_hw=(H, W))
    m_b = _align_mask(agent_b, target_T=frames_b.shape[0], target_hw=frames_b.shape[1:3])
    bg_b = make_layout_only(frames_b, m_b, method=layout_cfg["layout_method"],
                            blur_sigma=layout_cfg["blur_sigma"], feather_sigma=layout_cfg["feather_sigma"])
    if bg_b.shape[0] != T:
        bg_b = bg_b[np.linspace(0, bg_b.shape[0] - 1, T, dtype=int)]
    if bg_b.shape[1:3] != (H, W):
        bg_b = _resize_frames(bg_b, (H, W))
    fs = layout_cfg["feather_sigma"]
    alpha = gaussian_filter(m_a.astype(np.float32), sigma=(0, fs, fs))
    out = alpha[..., None] * frames_a.astype(np.float32) + (1.0 - alpha[..., None]) * bg_b.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), alpha


def token_agent_weight(alpha: np.ndarray, crop: int, tubelet: int, patch: int) -> np.ndarray:
    """Per-token road-user share in [0,1], token order t*(Hp*Wp)+h*Wp+w (predictor_eval.token_grid).

    Same geometry as frozen_features.resize_and_normalize (shorter side -> crop, bilinear+antialias, centre crop),
    then the mean over each tubelet x patch x patch cell.
    """
    t = torch.from_numpy(alpha.astype(np.float32))[:, None]          # (T,1,H,W)
    _, _, H, W = t.shape
    short = min(H, W)
    new_h, new_w = int(round(H * crop / short)), int(round(W * crop / short))
    t = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True)
    top, left = (new_h - crop) // 2, (new_w - crop) // 2
    t = t[:, 0, top:top + crop, left:left + crop]                     # (T,crop,crop)
    T = t.shape[0]
    if T % tubelet or crop % patch:
        raise ValueError(f"frames {T} / crop {crop} not divisible by tubelet {tubelet} / patch {patch}")
    w = t.reshape(T // tubelet, tubelet, crop // patch, patch, crop // patch, patch).mean(dim=(1, 3, 5))
    return w.reshape(-1).numpy().astype(np.float32)


def weighted_l1(tok_l1: np.ndarray, w: np.ndarray, min_weight: float) -> float:
    """sum(w*l)/sum(w) over the predicted tokens; NaN when the tokens hold less than min_weight of road users."""
    s = float(w.sum())
    return float((w * tok_l1).sum() / s) if s >= min_weight else float("nan")


# ── subcommands ────────────────────────────────────────────────────────────────────────────────────────────────

def mask_subset(test_keys: list, msub: dict) -> list:
    """Video-stratified clip subset for m10: up to clips_per_video clips of every source video (seeded draw)."""
    by_vid = {}
    for k in sorted(test_keys):
        by_vid.setdefault(_extract_video_id(k), []).append(k)
    rng = np.random.default_rng(msub["seed"])
    out = []
    for v in sorted(by_vid):
        ks = by_vid[v]
        n = min(len(ks), msub["clips_per_video"])
        out += [ks[i] for i in sorted(rng.choice(len(ks), size=n, replace=False))]
    return out


def _test_keys(action_labels: Path) -> list:
    labels = json.loads(Path(action_labels).read_text())
    keys = sorted(k for k, v in labels.items() if v["split"] == "test")
    if not keys:
        sys.exit(f"FATAL: no test clips in {action_labels}")
    return keys


def cmd_subset(a):
    """subset_all.json in --out-dir, and round-robin m10 shards of the clips that still lack a mask in --masks-dir
    written to --todo-dir (only non-empty shards; none when every mask exists, so a re-run skips m10)."""
    msub = load_config(a.config)["mask_subset"]
    keys = mask_subset(_test_keys(a.action_labels), msub)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "subset_all.json").write_text(json.dumps({"clip_keys": keys}, indent=1))
    todo = [k for k in keys if not mask_path(a.masks_dir, k).exists()]
    a.todo_dir.mkdir(parents=True, exist_ok=True)
    n_shards = 0
    for w in range(msub["n_shards"]):
        shard = todo[w::msub["n_shards"]]
        if shard:
            (a.todo_dir / f"subset_w{w}.json").write_text(json.dumps({"clip_keys": shard}, indent=1))
            n_shards += 1
    print(f"m10 subset: {len(keys)} clips from {len({_extract_video_id(k) for k in keys})} videos; "
          f"{len(todo)} still need masks -> {n_shards} shard(s) in {a.todo_dir}")


def cmd_pairs(a):
    cfg = load_config(a.config)
    segments = json.loads(Path(a.segments).read_text())
    test_keys = _test_keys(a.action_labels)
    subset = set(json.loads(Path(a.subset).read_text())["clip_keys"])
    if not subset <= set(test_keys):
        sys.exit(f"FATAL: {len(subset - set(test_keys))} subset clips are not test clips of {a.action_labels}")
    pairs, stats = select_pairs(segments, sorted(subset), cfg["selection"])
    if not pairs:
        sys.exit(f"FATAL: 0 pairs selected ({stats})")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"selection": cfg["selection"], "stats": stats, "pairs": pairs}, indent=1))
    print(f"pairs: {stats}\nwrote {a.out}")


def cmd_grid(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.data_download import iter_clips_parallel
    cfg = load_config(a.config)
    layout_cfg = layout_cfg_from_train(a.train_config)
    pairs = json.loads(Path(a.pairs).read_text())["pairs"][:a.n_pairs]
    need = {p["a"] for p in pairs} | {p["b"] for p in pairs}
    clip_q, stop, _r = iter_clips_parallel(local_data=str(a.local_data), subset_keys=need)
    blobs = {}
    while len(blobs) < len(need):
        item = clip_q.get(timeout=600)
        if item is None:
            break
        blobs[item[0]] = item[1]
    stop.set()
    if len(blobs) < len(need):
        sys.exit(f"FATAL: found {len(blobs)} of {len(need)} clips in {a.local_data}")
    show_t = cfg["grid"]["frames_shown"]
    rows = len(pairs) * 3
    fig, axes = plt.subplots(rows, len(show_t), figsize=(2.6 * len(show_t), 1.6 * rows))
    with tempfile.TemporaryDirectory() as tmp:
        for i, p in enumerate(pairs):
            fa = frames_uint8(blobs[p["a"]], tmp, p["a"], cfg["num_frames"])
            fb = frames_uint8(blobs[p["b"]], tmp, p["b"], cfg["num_frames"])
            ma = np.load(mask_path(a.masks_dir, p["a"]))["agent_mask"]
            mb = np.load(mask_path(a.masks_dir, p["b"]))["agent_mask"]
            sw, _ = composite_swap(fa, ma, fb, mb, layout_cfg)
            fb_show = fb if fb.shape[1:3] == fa.shape[1:3] else _resize_frames(fb, fa.shape[1:3])
            for r, (name, arr) in enumerate((("A original", fa), ("B background", fb_show), ("A over B", sw))):
                for c, t in enumerate(show_t):
                    ax = axes[3 * i + r, c]
                    ax.imshow(arr[t])
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if c == 0:
                        ax.set_ylabel(f"pair {i + 1}\n{name}", fontsize=8, fontweight="bold")
                    if 3 * i + r == 0:
                        ax.set_title(f"frame {t}", fontsize=9, fontweight="bold")
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=cfg["grid"]["dpi"])
    print(f"wrote {a.out}.png/.pdf")


def _load_arm(root: Path, arm: str) -> dict:
    d = root / arm
    keys = [str(k) for k in np.load(d / "clip_keys.npy", allow_pickle=True)]
    out = {"keys": keys}
    for n in PER_CLIP_ARRAYS:
        v = np.load(d / f"{n}.npy").astype(np.float64)
        if len(v) != len(keys):
            raise RuntimeError(f"{arm}: {n} has {len(v)} values for {len(keys)} keys")
        out[n] = dict(zip(keys, v))
    return out


def _interval(values: np.ndarray, keys: list) -> dict:
    ok = ~np.isnan(values)
    v, k = values[ok], [kk for kk, o in zip(keys, ok) if o]
    if len(v) == 0:
        raise RuntimeError("no finite per-clip values for an interval")
    clip = paired_bca(v)
    vid = video_clustered_ci(v, k, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)
    return {"mean": round(float(v.mean()), 6), "n": int(len(v)), "clip_bca": clip, "video_clustered": vid}


def cmd_summary(a):
    data = {arm: _load_arm(a.root, arm) for arm in a.arms}
    shared = sorted(set.intersection(*[set(d["keys"]) for d in data.values()]))
    if not shared:
        sys.exit("FATAL: arms share no pair keys")
    for arm, d in data.items():
        if len(d["keys"]) != len(shared):
            print(f"  NOTE {arm}: {len(d['keys'])} pairs, {len(shared)} shared by every arm (summary uses shared)")
    out = {"n_pairs_shared": len(shared), "n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "arms": {}, "between": {}}
    for arm, d in data.items():
        g = {n: np.array([d[n][k] for k in shared]) for n in PER_CLIP_ARRAYS}
        out["arms"][arm] = {
            "l1_orig": round(float(g["l1_orig"].mean()), 6), "l1_swap": round(float(g["l1_swap"].mean()), 6),
            "change": _interval(g["l1_swap"] - g["l1_orig"], shared),
            "agent_change": _interval(g["agent_l1_swap"] - g["agent_l1_orig"], shared),
            "bg_change": _interval(g["bg_l1_swap"] - g["bg_l1_orig"], shared),
        }
        c = out["arms"][arm]["change"]
        print(f"{arm:60s} orig={out['arms'][arm]['l1_orig']:.4f} swap={out['arms'][arm]['l1_swap']:.4f} "
              f"change={c['mean']:+.5f} video[{c['video_clustered']['ci_lo']:+.5f},{c['video_clustered']['ci_hi']:+.5f}]")
    for p in a.pairs_of_arms:
        x, y = p.split(":")
        res = {}
        for name, (s, o) in {"change": ("l1_swap", "l1_orig"), "agent_change": ("agent_l1_swap", "agent_l1_orig"),
                             "bg_change": ("bg_l1_swap", "bg_l1_orig")}.items():
            cx = np.array([data[x][s][k] - data[x][o][k] for k in shared])
            cy = np.array([data[y][s][k] - data[y][o][k] for k in shared])
            res[name] = _interval(cy - cx, shared)   # B minus A: < 0 means B degrades less under the swap
        out["between"][p] = res
        r = res["change"]
        print(f"  {p}: change(B)-change(A)={r['mean']:+.5f} video[{r['video_clustered']['ci_lo']:+.5f},"
              f"{r['video_clustered']['ci_hi']:+.5f}] agent={res['agent_change']['mean']:+.5f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("subset")
    u.add_argument("--config", type=Path, required=True)
    u.add_argument("--action-labels", type=Path, required=True)
    u.add_argument("--out-dir", type=Path, required=True)
    u.add_argument("--masks-dir", type=Path, required=True, help="canonical m10 masks dir (existing masks skipped)")
    u.add_argument("--todo-dir", type=Path, required=True, help="fresh dir for this run's m10 shard files")
    p = sub.add_parser("pairs")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--segments", type=Path, required=True)
    p.add_argument("--action-labels", type=Path, required=True)
    p.add_argument("--subset", type=Path, required=True, help="subset_all.json from the subset command")
    p.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("grid")
    g.add_argument("--config", type=Path, required=True)
    g.add_argument("--train-config", required=True)
    g.add_argument("--pairs", type=Path, required=True)
    g.add_argument("--masks-dir", type=Path, required=True)
    g.add_argument("--local-data", type=Path, required=True)
    g.add_argument("--n-pairs", type=int, required=True)
    g.add_argument("--out", type=Path, required=True, help="output path without extension (.png and .pdf)")
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--pairs-of-arms", nargs="*", required=True,
                   help="A:B, difference = change(B) - change(A); none with a single arm")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"subset": cmd_subset, "pairs": cmd_pairs, "grid": cmd_grid, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
