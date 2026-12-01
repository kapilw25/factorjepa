"""Road-user forecasting probe: frozen first-half embeddings -> second-half road-user occupancy and path entry.

Judge item for the Human-Centric AgMS draft (Mon Nov 30 2026): "from the first half of each test clip, predict the
second-half occupancy grid of tracked road users and whether any road user enters the central lower region of the
frame (the camera's path) within 1 to 2 s; frozen embeddings", compared across FactorJEPA, RAW, LoRA, plain continued
pretraining and the frozen V-JEPA 2.1, with intervals.

Stages (targets and folds come from ONE labels file, src/utils/road_user_forecast.py labels, shared by every arm):
  features  GPU. Each test clip is decoded as the 16 uniform frames m10 segmented; only frames 0..obs_frames-1 (the
            first half) go through the frozen encoder (eval pixel path: shorter side -> crop, centre crop, ImageNet
            norm). Final-layer tokens (tubelets x patches) are average-pooled to pool_t x pool_h x pool_w cells and
            saved per clip -> <output-root>/<variant>/features.npy (N, cells, D) fp16 in labels order.
  probe     CPU. 5-fold cross-fitting grouped by source video (folds from the labels file): ridge regression for the
            occupancy grid and L2 logistic regression per horizon for path entry, regularisation chosen on inner
            video-grouped folds. Per clip: occ_l1 (mean absolute error over grid cells), entry_prob, entry_brier.
Intervals across arms: src/utils/road_user_forecast.py summary (clip BCa, video-clustered, AUROC cluster bootstrap).

USAGE (every path is a CLI arg; runner: scripts/road_user_forecast_eval.sh):
    python -u src/m12h_road_user_forecast.py --POC --stage features \\
        --variant vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder \\
        --encoder-ckpt ckpt_lease_forecast/.../student_encoder.pt --config configs/eval/road_user_forecast.yaml \\
        --labels outputs/heldout_video/road_user_forecast/labels.npz --local-data data/heldout_video_local \\
        --output-root outputs/heldout_video/road_user_forecast --cache-policy 1 --no-wandb \\
        2>&1 | tee logs/m12h_features_$(date +%Y%m%d_%H%M%S).log
    python -u src/m12h_road_user_forecast.py --POC --stage probe \\
        --variant vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder --config configs/eval/road_user_forecast.yaml \\
        --labels outputs/heldout_video/road_user_forecast/labels.npz \\
        --output-root outputs/heldout_video/road_user_forecast --cache-policy 1 --no-wandb \\
        2>&1 | tee logs/m12h_probe_$(date +%Y%m%d_%H%M%S).log
    --SANITY / --POC / --FULL only name the run; the clip set is the labels file's (labels --sanity for a smoke).
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent))
from utils.background_swap import frames_uint8
from utils.cache_policy import add_cache_policy_arg, guarded_delete, resolve_cache_policy_interactive
from utils.cgroup_monitor import print_cgroup_header, read_cgroup_cpu_limit, start_oom_watchdog
from utils.checkpoint import save_json_checkpoint
from utils.config import add_local_data_arg, check_gpu, get_pipeline_config
from utils.data_download import ensure_local_data, iter_clips_parallel
from utils.decode_feeder import DecodeFeeder
from utils.frozen_features import PATCH_SIZE, TUBELET_SIZE, load_encoder_by_kind, resize_and_normalize
from utils.gpu_batch import AdaptiveBatchSizer, cleanup_temp, cuda_cleanup
from utils.progress import make_pbar
from utils.road_user_forecast import LABEL_KEYS, PER_ARM_ARRAYS, fit_fold, load_config, load_labels, weighted_auc
from utils.wandb_utils import add_wandb_args, finish_wandb, init_wandb, log_metrics

_PCFG = get_pipeline_config()


@torch.no_grad()
def _forward_pooled(model, x: torch.Tensor, pool: tuple) -> torch.Tensor:
    """x (B, T, 3, C, C) cpu -> final-layer tokens average-pooled on the GPU to pool=(t, h, w) cells
    -> (B, t*h*w, D) fp32 cpu. Token order after patch_embed is t*(Hp*Wp) + h*Wp + w."""
    B, T, _, C, _ = x.shape
    pixel = x.to("cuda", dtype=torch.bfloat16).permute(0, 2, 1, 3, 4).contiguous()
    out = model(pixel)
    if isinstance(out, (list, tuple)):
        out = out[-1]                                    # final layer, as frozen_features.forward_vjepa
    tp, hp = T // TUBELET_SIZE, C // PATCH_SIZE
    if out.shape[1] != tp * hp * hp:
        raise RuntimeError(f"encoder returned {out.shape[1]} tokens, expected {tp}x{hp}x{hp}")
    tok = out.float().reshape(B, tp, hp, hp, -1).permute(0, 4, 1, 2, 3)
    pooled = F.adaptive_avg_pool3d(tok, pool)            # (B, D, t, h, w)
    return pooled.flatten(2).transpose(1, 2).contiguous().cpu()


def _save_ckpt(path: Path, feats: list, keys: list) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, features=np.stack(feats).astype(np.float16), keys=np.array(keys))
    os.replace(tmp, path)


def run_features(args, wb, cfg: dict, lab: dict) -> None:
    check_gpu()
    print_cgroup_header(prefix="[m12h_road_user_forecast]")
    start_oom_watchdog(prefix="[m12h_road_user_forecast]-oom-watchdog")
    cleanup_temp()
    ensure_local_data(args)
    fc = cfg["features"]
    obs, nf = cfg["obs_frames"], cfg["num_frames"]
    pool = (fc["pool_t"], fc["pool_h"], fc["pool_w"])
    out_dir = args.output_root / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    finals = [out_dir / "features.npy", out_dir / "feature_keys.npy"]
    if all(f.exists() for f in finals) and args.cache_policy == "1":
        print(f"  [keep] {out_dir}/features.npy complete -- skipping (--cache-policy 2 to redo)")
        return
    for f in finals:
        guarded_delete(f, args.cache_policy, f.name)
    keys = [str(k) for k in lab["clip_keys"]]

    ckpt_file = out_dir / ".m12h_features_ckpt.npz"
    feats_acc, keys_acc = [], []
    if ckpt_file.exists():
        d = np.load(ckpt_file, allow_pickle=False)
        if d["features"].shape[1] != int(np.prod(pool)):
            sys.exit(f"FATAL: resume ckpt {ckpt_file} has {d['features'].shape[1]} cells, config pools to "
                     f"{int(np.prod(pool))}; delete it with --cache-policy 2")
        feats_acc, keys_acc = list(d["features"]), [str(k) for k in d["keys"]]
        print(f"  Resume: {len(keys_acc)} clips already encoded")
    todo = set(keys) - set(keys_acc)
    print(f"Road-user forecast features: {len(keys)} clips, {len(todo)} to encode, variant={args.variant}, "
          f"first {obs} of {nf} frames, pool {pool}")

    if todo:
        model, crop, _ = load_encoder_by_kind(args.variant, args.encoder_ckpt, obs)
        if crop != int(lab["crop"]) or PATCH_SIZE != int(lab["patch"]):
            sys.exit(f"FATAL: encoder view crop={crop} patch={PATCH_SIZE} differs from the labels' "
                     f"crop={int(lab['crop'])} patch={int(lab['patch'])}; the targets would not line up")
        gcfg = _PCFG["gpu"]
        sizer = AdaptiveBatchSizer(initial_size=gcfg["inference_vjepa_probe_initial_bs"], min_size=1,
                                   max_size=gcfg["inference_adapted_probe_bs"], memory_cap=gcfg["gpu_memory_target"])
        tmp_base = out_dir / "tmp_decode"
        tmp_base.mkdir(parents=True, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(dir=tmp_base)

        def build(ck, mp4):
            return resize_and_normalize(frames_uint8(mp4, tmp_dir, ck, nf)[:obs], crop)   # (obs, 3, crop, crop)

        clip_q, tar_stop, _r = iter_clips_parallel(local_data=args.local_data, subset_keys=todo)
        feeder = DecodeFeeder(clip_q, decode_one=build, n_workers=fc["decode_workers"],
                              ready_depth=fc["ready_depth"], timeout_s=fc["queue_timeout_s"])
        pbar = make_pbar(total=len(keys), desc="m12h_features", unit="clip", initial=len(keys_acc))
        pend_k, pend_x = [], []
        state = {"since": 0}
        t0 = time.time()

        def flush():
            if not pend_x:
                return
            batch = torch.stack(pend_x)
            i = 0
            while i < batch.shape[0]:
                n = min(sizer.size, batch.shape[0] - i)
                try:
                    f = _forward_pooled(model, batch[i:i + n], pool)
                except torch.cuda.OutOfMemoryError:
                    cuda_cleanup()
                    if not sizer.on_oom():
                        raise
                    continue
                feats_acc.extend(f.numpy().astype(np.float16))
                keys_acc.extend(pend_k[i:i + n])
                pbar.update(n)
                sizer.after_batch_success()
                state["since"] += n
                i += n
            pend_k.clear()
            pend_x.clear()
            if state["since"] >= fc["checkpoint_every"]:
                _save_ckpt(ckpt_file, feats_acc, keys_acc)
                state["since"] = 0

        try:
            for ck, x in feeder:
                pend_k.append(ck)
                pend_x.append(x)
                if len(pend_x) >= sizer.max_size:
                    flush()
            flush()
        finally:
            pbar.close()
            tar_stop.set()
        _save_ckpt(ckpt_file, feats_acc, keys_acc)
        dt = time.time() - t0
        print(f"  encoded {len(todo)} clips in {dt:.0f}s ({len(todo) / dt:.2f} clips/s)")

    lost = set(keys) - set(keys_acc)
    if lost:
        sys.exit(f"FATAL: {len(lost)} labelled clips were not encoded (first: {sorted(lost)[0]}; see SKIP lines)")
    row = {k: i for i, k in enumerate(keys_acc)}
    feats = np.stack([feats_acc[row[k]] for k in keys]).astype(np.float16)
    np.save(out_dir / "features.npy", feats)
    np.save(out_dir / "feature_keys.npy", np.array(keys))
    print(f"  wrote {out_dir}/features.npy {feats.shape}")
    log_metrics(wb, {"n_clips": len(keys)})


def run_probe(args, wb, cfg: dict, lab: dict) -> None:
    out_dir = args.output_root / args.variant
    finals = [out_dir / f"{n}.npy" for n in PER_ARM_ARRAYS] + [out_dir / "clip_keys.npy", out_dir / "aggregate.json"]
    if all(f.exists() for f in finals) and args.cache_policy == "1":
        print(f"  [keep] {out_dir} probe outputs complete -- skipping (--cache-policy 2 to redo)")
        return
    for f in finals:
        guarded_delete(f, args.cache_policy, f.name)
    fk = np.load(out_dir / "feature_keys.npy", allow_pickle=False)
    if not np.array_equal(fk, lab["clip_keys"]):
        sys.exit(f"FATAL: {out_dir}/features.npy is not in the labels' clip order (re-run --stage features)")
    feats = np.load(out_dir / "features.npy").astype(np.float32)
    feats = feats.reshape(feats.shape[0], -1)
    n, n_h = len(fk), lab["entry"].shape[1]
    occ_pred = np.full(lab["occ_future"].shape, np.nan)
    occ_res_pred = np.full(lab["occ_future"].shape, np.nan)
    entry_prob = np.full((n, n_h), np.nan)
    folds = []
    n_outer = int(lab["outer_fold"].max()) + 1
    # BLAS threads = the container's CPU quota (runtime discovery), not the host core count it would default to
    n_threads = read_cgroup_cpu_limit() or len(os.sched_getaffinity(0))
    print(f"  probe: {n} clips, {feats.shape[1]} features, {n_outer} outer folds, BLAS threads {n_threads}")
    t0 = time.time()
    pbar = make_pbar(total=n_outer, desc="m12h_probe", unit="fold")
    with threadpool_limits(limits=n_threads):
        for k in range(n_outer):
            r = fit_fold(feats, lab, k, cfg["probe"])
            occ_pred[r["te"]] = r["occ_pred"]
            occ_res_pred[r["te"]] = r["occ_res_pred"]
            entry_prob[r["te"]] = r["entry_prob"]
            folds.append({"fold": k, "n_test": int(len(r["te"])), "alpha": r["alpha"],
                          "alpha_at_edge": r["alpha_at_edge"], "alpha_res": r["alpha_res"],
                          "alpha_res_at_edge": r["alpha_res_at_edge"], "C": r["C"], "C_at_edge": r["C_at_edge"]})
            pbar.update(1)
    pbar.close()
    if np.isnan(occ_pred).any() or np.isnan(occ_res_pred).any():
        sys.exit("FATAL: some clips got no out-of-fold occupancy prediction")
    occ_l1 = np.abs(occ_pred - lab["occ_future"]).mean(axis=1)
    occ_res_l1 = np.abs(occ_res_pred - lab["occ_future"]).mean(axis=1)
    entry = lab["entry"]
    brier = (entry_prob - entry) ** 2                    # NaN where not eligible
    for j in range(n_h):
        if not np.array_equal(np.isfinite(entry_prob[:, j]), np.isfinite(entry[:, j])):
            sys.exit(f"FATAL: horizon {j}: predictions and eligible clips do not line up")
    np.save(out_dir / "occ_pred.npy", occ_pred)
    np.save(out_dir / "occ_l1.npy", occ_l1)
    np.save(out_dir / "occ_res_pred.npy", occ_res_pred)
    np.save(out_dir / "occ_res_l1.npy", occ_res_l1)
    np.save(out_dir / "entry_prob.npy", entry_prob.T)    # (n_horizons, N)
    np.save(out_dir / "entry_brier.npy", brier.T)
    np.save(out_dir / "clip_keys.npy", fk)
    aucs = []
    for j in range(n_h):
        ok = np.isfinite(entry[:, j])
        aucs.append(round(float(weighted_auc(entry[ok, j], entry_prob[ok, j], np.ones((1, int(ok.sum()))))[0]), 6))
    agg = {"variant": args.variant, "n_clips": int(n), "feature_shape": list(np.load(out_dir / "features.npy",
                                                                                      mmap_mode="r").shape),
           "occ_l1_mean": round(float(occ_l1.mean()), 6),
           "occ_res_l1_mean": round(float(occ_res_l1.mean()), 6),
           "entry": [{"horizon_s": float(lab["horizons_s"][j]), "n_eligible": int(np.isfinite(entry[:, j]).sum()),
                      "n_positive": int(np.nansum(entry[:, j])), "auroc": aucs[j],
                      "brier_mean": round(float(np.nanmean(brier[:, j])), 6)} for j in range(n_h)],
           "folds": folds, "probe_seconds": round(time.time() - t0, 1)}
    n_edge = (sum(f["alpha_at_edge"] for f in folds) + sum(f["alpha_res_at_edge"] for f in folds)
              + sum(sum(f["C_at_edge"]) for f in folds))
    if n_edge:
        print(f"  NOTE: {n_edge} fold choices sit at the edge of the config grid (aggregate.json folds); "
              f"widen probe.ridge_alphas / probe.logistic_Cs if this persists")
    save_json_checkpoint(agg, out_dir / "aggregate.json")
    ent = "  ".join(f"{e['horizon_s']:.0f}s AUROC={e['auroc']:.3f} Brier={e['brier_mean']:.4f} "
                    f"(n={e['n_eligible']}, pos={e['n_positive']})" for e in agg["entry"])
    print(f"  {args.variant}: occupancy L1={agg['occ_l1_mean']:.5f} residual L1={agg['occ_res_l1_mean']:.5f}  {ent}  "
          f"({agg['probe_seconds']}s)")
    log_metrics(wb, {"occ_l1": agg["occ_l1_mean"], "occ_res_l1": agg["occ_res_l1_mean"],
                     **{f"auroc_{j}": aucs[j] for j in range(n_h)}})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--SANITY", action="store_true")
    p.add_argument("--POC", action="store_true")
    p.add_argument("--FULL", action="store_true")
    p.add_argument("--stage", required=True, choices=["features", "probe"])
    p.add_argument("--variant", required=True, help="encoder registry name (configs/eval/probe_encoders.yaml)")
    p.add_argument("--encoder-ckpt", type=Path, help="checkpoint for --stage features (V-JEPA encoders)")
    p.add_argument("--config", type=Path, required=True, help="configs/eval/road_user_forecast.yaml")
    p.add_argument("--labels", type=Path, required=True, help="labels.npz from road_user_forecast.py labels")
    p.add_argument("--output-root", type=Path, required=True)
    add_local_data_arg(p)
    add_cache_policy_arg(p)
    add_wandb_args(p)
    args = p.parse_args()
    if not (args.SANITY or args.POC or args.FULL):
        sys.exit("ERROR: specify --SANITY, --POC, or --FULL")
    if args.stage == "features" and (args.local_data is None or args.encoder_ckpt is None):
        sys.exit("FATAL: --stage features needs --local-data and --encoder-ckpt")
    args.cache_policy = resolve_cache_policy_interactive(args.cache_policy)
    cfg = load_config(args.config)
    lab = load_labels(args.labels)
    stale = [k for k in LABEL_KEYS if lab["meta"]["config"][k] != cfg[k]]
    if stale:
        sys.exit(f"FATAL: {args.config} {stale} differ from the config the labels were built with; rebuild the labels")
    mode = "SANITY" if args.SANITY else ("POC" if args.POC else "FULL")
    wb = init_wandb(f"m12h_road_user_forecast_{args.stage}", mode, config={**vars(args), "labels_stats":
                    lab["meta"]["stats"]}, enabled=not args.no_wandb)
    try:
        t0 = time.time()
        (run_features if args.stage == "features" else run_probe)(args, wb, cfg, lab)
        print(f"m12h_road_user_forecast --stage {args.stage}: {time.time() - t0:.0f}s")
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
