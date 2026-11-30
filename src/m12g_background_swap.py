"""Background swap test, GPU forward: Future-frame L1 on clip A and on A's road users over clip B's background. GPU-only.

Judge item C2 for the Continual Causality draft (Sun Nov 29 2026): does a model predict road users from the scene
around them? Pairs (A, B) come from ONE shared file (src/utils/background_swap.py pairs). For every pair this module
builds two inputs, the original clip A and the swapped clip (A's road users over B's layout view), draws ONE
V-JEPA prediction mask for the pair (seeded by the pair index, so every arm sees the same mask) and runs the same
encoder -> predictor -> L1 path as m12d (utils.predictor_eval.masked_predict_l1) on both. Per pair it saves:
  l1_orig / l1_swap              mean L1 over all predicted tokens (the m12d Future-frame L1)
  agent_l1_orig / agent_l1_swap  L1 over predicted tokens weighted by A's road-user share (NaN when too few)
  bg_l1_orig / bg_l1_swap        L1 over predicted tokens weighted by the background share
Intervals and between-arm differences: src/utils/background_swap.py summary (clip BCa + video-clustered).

USAGE (every path is a CLI arg; runner: scripts/background_swap_eval.sh):
    python -u src/m12g_background_swap.py --POC --variant vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder \\
        --encoder-ckpt ckpt_lease/.../m09c_ckpt_best.pt --model-config configs/model/vjepa2_1_vitg.yaml \\
        --config configs/eval/background_swap.yaml --train-config configs/train/surgery_3stage_DI_diheavy_encoder.yaml \\
        --pairs outputs/heldout_video/background_swap/pairs.json \\
        --masks-dir data/heldout_video_local/m10_sam_segment/masks --local-data data/heldout_video_local \\
        --output-root outputs/heldout_video/background_swap --cache-policy 1 --no-wandb \\
        2>&1 | tee logs/m12g_background_swap_$(date +%Y%m%d_%H%M%S).log
    --SANITY runs the first pipeline.yaml sanity clip-limit pairs only (smoke), into the same layout.
"""
import argparse
import json
import os
import queue
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from utils.background_swap import (
    PER_CLIP_ARRAYS, composite_swap, frames_uint8, layout_cfg_from_train, load_config, mask_path,
    token_agent_weight, weighted_l1,
)
from utils.bootstrap import bootstrap_ci
from utils.cache_policy import add_cache_policy_arg, guarded_delete, resolve_cache_policy_interactive
from utils.cgroup_monitor import print_cgroup_header, start_oom_watchdog
from utils.checkpoint import save_json_checkpoint
from utils.config import add_local_data_arg, check_gpu, get_sanity_clip_limit
from utils.data_download import ensure_local_data, iter_clips_parallel
from utils.decode_feeder import DecodeFeeder
from utils.frozen_features import resize_and_normalize
from utils.gpu_batch import AdaptiveBatchSizer, cleanup_temp, cuda_cleanup
from utils.predictor_eval import (
    CROP, PATCH_SIZE, TUBELET_SIZE, build_mask_gen, load_encoder_predictor, masked_predict_l1, to_pixel,
)
from utils.progress import make_pbar
from utils.wandb_utils import add_wandb_args, finish_wandb, init_wandb, log_metrics
from utils.config import get_pipeline_config

_PCFG = get_pipeline_config()
_N_COND = 2   # original, swapped


def _pair_masks(mask_gen, seed: int):
    """One (m_enc, m_pred) for a pair, reproducible from the seed whatever ran before (both RNGs are reset)."""
    torch.manual_seed(seed)                      # block positions use the global torch RNG
    with mask_gen._itr_counter.get_lock():       # block sizes use a generator seeded by the call counter
        mask_gen._itr_counter.value = seed - 1
    m_enc, m_pred = mask_gen(1)
    m_enc = torch.stack(m_enc, 0) if isinstance(m_enc, list) else m_enc
    m_pred = torch.stack(m_pred, 0) if isinstance(m_pred, list) else m_pred
    return m_enc, m_pred


@torch.no_grad()
def _forward_pair(encoder, predictor, pixel2, m_enc, m_pred, sizer):
    """pixel2 (2,3,T,H,W) [original, swapped] with the SAME masks; sub-batched by the sizer (2 or 1 clips).
    Returns per-token L1 (2, n_pred) float32 numpy."""
    rows, i = [], 0
    while i < pixel2.shape[0]:
        n = min(sizer.size, pixel2.shape[0] - i)
        sub = pixel2[i:i + n]
        try:
            _, out, h_t = masked_predict_l1(encoder, predictor, sub, m_enc.expand(n, -1).contiguous(),
                                            m_pred.expand(n, -1).contiguous())
        except torch.cuda.OutOfMemoryError:
            cuda_cleanup()
            if not sizer.on_oom():
                raise
            continue
        rows.append((out.float() - h_t.float()).abs().mean(dim=-1).cpu().numpy())
        sizer.after_batch_success()
        i += n
    return np.concatenate(rows, 0).astype(np.float32)


def _save_ckpt(path: Path, acc: dict, keys: list) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, keys=np.array(keys, dtype=object), **{k: np.array(v, dtype=np.float32) for k, v in acc.items()})
    os.replace(tmp, path)


def run(args, wb) -> None:
    check_gpu()
    print_cgroup_header(prefix="[m12g_background_swap]")
    start_oom_watchdog(prefix="[m12g_background_swap]-oom-watchdog")
    cleanup_temp()
    ensure_local_data(args)
    cfg = load_config(args.config)
    fcfg = cfg["forward"]
    num_frames = cfg["num_frames"]
    layout_cfg = layout_cfg_from_train(args.train_config)

    out_dir = args.output_root / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    finals = [out_dir / f"{n}.npy" for n in PER_CLIP_ARRAYS] + [out_dir / "clip_keys.npy", out_dir / "aggregate.json"]
    if all(f.exists() for f in finals) and args.cache_policy == "1":
        print(f"  [keep] {out_dir} complete -- skipping (--cache-policy 2 to redo)")
        return
    for f in finals:
        guarded_delete(f, args.cache_policy, f.name)

    pairs = json.loads(args.pairs.read_text())["pairs"]
    if args.SANITY:
        pairs = pairs[:get_sanity_clip_limit("default")]
    for p in pairs:
        for k in (p["a"], p["b"]):
            if not mask_path(args.masks_dir, k).exists():
                sys.exit(f"FATAL: no m10 mask for {k} in {args.masks_dir}")

    ckpt_file = out_dir / ".m12g_ckpt.npz"
    acc = {n: [] for n in PER_CLIP_ARRAYS}
    keys_acc = []
    if ckpt_file.exists():
        d = np.load(ckpt_file, allow_pickle=True)
        keys_acc = [str(k) for k in d["keys"]]
        for n in PER_CLIP_ARRAYS:
            acc[n] = list(d[n].tolist())
            if len(acc[n]) != len(keys_acc):
                sys.exit(f"FATAL: resume ckpt {ckpt_file} is inconsistent ({n})")
        print(f"  Resume: {len(keys_acc)} pairs already done")
    done = set(keys_acc)
    todo = [(i, p) for i, p in enumerate(pairs) if p["a"] not in done]
    print(f"Background swap: {len(pairs)} pairs, {len(todo)} to run, variant={args.variant}")

    if todo:
        # every needed clip's bytes once (A and B), held in RAM: the held-out set is ~1.6 GB of mp4
        need = {p["a"] for _, p in todo} | {p["b"] for _, p in todo}
        clip_q, tar_stop, _r = iter_clips_parallel(local_data=args.local_data, subset_keys=need)
        blobs = {}
        while True:
            item = clip_q.get(timeout=600)
            if item is None:
                break
            blobs[item[0]] = item[1]
        tar_stop.set()
        lost = need - set(blobs)
        if lost:
            sys.exit(f"FATAL: {len(lost)} pair clips missing from {args.local_data} (first: {sorted(lost)[0]})")

        encoder, predictor, _ = load_encoder_predictor(args.encoder_ckpt, num_frames, args.model_config)
        mask_gen = build_mask_gen(num_frames)
        sizer = AdaptiveBatchSizer(initial_size=_N_COND, min_size=1, max_size=_N_COND,
                                   memory_cap=_PCFG["gpu"]["gpu_memory_target"])
        tmp_base = out_dir / "tmp_decode"
        tmp_base.mkdir(parents=True, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(dir=tmp_base)

        work_q = queue.Queue()
        for i, p in todo:
            work_q.put((p["a"], (i, p)))
        work_q.put(None)

        def build(a_key, payload):
            i, p = payload
            fa = frames_uint8(blobs[p["a"]], tmp_dir, p["a"], num_frames)
            fb = frames_uint8(blobs[p["b"]], tmp_dir, p["b"], num_frames)
            ma = np.load(mask_path(args.masks_dir, p["a"]))["agent_mask"]
            mb = np.load(mask_path(args.masks_dir, p["b"]))["agent_mask"]
            sw, alpha = composite_swap(fa, ma, fb, mb, layout_cfg)
            x = torch.stack([resize_and_normalize(fa, CROP), resize_and_normalize(sw, CROP)], 0)  # (2,T,3,C,C)
            return i, x, token_agent_weight(alpha, CROP, TUBELET_SIZE, PATCH_SIZE)

        feeder = DecodeFeeder(work_q, decode_one=build, n_workers=fcfg["decode_workers"],
                              ready_depth=fcfg["ready_depth"], timeout_s=600)
        pbar = make_pbar(total=len(pairs), desc="m12g_background_swap", unit="pair", initial=len(done))
        n_since = 0
        try:
            for a_key, (i, x, w_tok) in feeder:
                m_enc, m_pred = _pair_masks(mask_gen, fcfg["mask_seed"] + i)
                tok = _forward_pair(encoder, predictor, to_pixel(x), m_enc.to("cuda"), m_pred.to("cuda"), sizer)
                w = w_tok[m_pred[0].numpy()]
                mw = fcfg["min_agent_token_weight"]
                for c, tag in enumerate(("orig", "swap")):
                    acc[f"l1_{tag}"].append(float(tok[c].mean()))
                    acc[f"agent_l1_{tag}"].append(weighted_l1(tok[c], w, mw))
                    acc[f"bg_l1_{tag}"].append(weighted_l1(tok[c], 1.0 - w, mw))
                keys_acc.append(a_key)
                pbar.update(1)
                n_since += 1
                if n_since >= fcfg["checkpoint_every"]:
                    _save_ckpt(ckpt_file, acc, keys_acc)
                    n_since = 0
        finally:
            pbar.close()
        _save_ckpt(ckpt_file, acc, keys_acc)

    if len(keys_acc) != len(pairs):
        sys.exit(f"FATAL: {len(keys_acc)} of {len(pairs)} pairs produced a result (see SKIP lines above)")
    for n in PER_CLIP_ARRAYS:
        np.save(out_dir / f"{n}.npy", np.asarray(acc[n], dtype=np.float32))
    np.save(out_dir / "clip_keys.npy", np.array(keys_acc, dtype=object))
    arr = {n: np.asarray(acc[n], dtype=np.float64) for n in PER_CLIP_ARRAYS}
    change = arr["l1_swap"] - arr["l1_orig"]
    agent_change = arr["agent_l1_swap"] - arr["agent_l1_orig"]
    agg = {"variant": args.variant, "n_pairs": len(keys_acc), "num_frames": num_frames,
           "encoder_ckpt": str(args.encoder_ckpt), "pairs_file": str(args.pairs),
           "l1_orig_mean": round(float(arr["l1_orig"].mean()), 6), "l1_swap_mean": round(float(arr["l1_swap"].mean()), 6),
           "change_mean": round(float(change.mean()), 6), "change_ci": bootstrap_ci(change),
           "n_agent_finite": int(np.isfinite(agent_change).sum()),
           "agent_change_mean": round(float(np.nanmean(agent_change)), 6)}
    save_json_checkpoint(agg, out_dir / "aggregate.json")
    print(f"  {args.variant}: L1 original={agg['l1_orig_mean']:.4f} swapped={agg['l1_swap_mean']:.4f} "
          f"change={agg['change_mean']:+.5f}  road-user change={agg['agent_change_mean']:+.5f} "
          f"(n={agg['n_pairs']}, road-user n={agg['n_agent_finite']})")
    log_metrics(wb, {"l1_orig": agg["l1_orig_mean"], "l1_swap": agg["l1_swap_mean"], "change": agg["change_mean"]})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--SANITY", action="store_true")
    p.add_argument("--POC", action="store_true")
    p.add_argument("--FULL", action="store_true")
    p.add_argument("--variant", required=True)
    p.add_argument("--encoder-ckpt", type=Path, required=True)
    p.add_argument("--model-config", required=True)
    p.add_argument("--config", type=Path, required=True, help="configs/eval/background_swap.yaml")
    p.add_argument("--train-config", required=True, help="train yaml whose factor_datasets D_L recipe blurs B")
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--masks-dir", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    add_local_data_arg(p)
    add_cache_policy_arg(p)
    add_wandb_args(p)
    args = p.parse_args()
    if not (args.SANITY or args.POC or args.FULL):
        sys.exit("ERROR: specify --SANITY, --POC, or --FULL")
    if args.local_data is None:
        sys.exit("FATAL: --local-data is required")
    args.cache_policy = resolve_cache_policy_interactive(args.cache_policy)
    mode = "SANITY" if args.SANITY else ("POC" if args.POC else "FULL")
    wb = init_wandb("m12g_background_swap", mode, config=vars(args), enabled=not args.no_wandb)
    try:
        t0 = time.time()
        run(args, wb)
        print(f"m12g_background_swap: {time.time() - t0:.0f}s")
    finally:
        finish_wandb(wb)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        print(f"\nFATAL: {Path(__file__).name} crashed, traceback below", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
