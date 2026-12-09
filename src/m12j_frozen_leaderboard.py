"""Frozen-encoder leaderboard (G9 part 2): existing frozen video encoders on the 1,702 unseen-video test clips, with
the scores our arms get where they apply without our predictor. GPU (features, score) + CPU (leaderboard).

Plan row G9 part 2 (overleaf/TODOs.md), built Tue Dec 8 2026. Rows, checkpoint ids, licences and packages:
configs/eval/frozen_leaderboard.yaml; loader interface and scoring helpers: src/utils/frozen_leaderboard.py.
Patterns: m12a (attentive probe on cached tokens), m12b (pooled vector, Motion cosine), m12h (features then probe,
labels-file clip order and folds). Gold standard for the probe: https://github.com/facebookresearch/vjepa2
(attentive probe, configs/eval/vitg-384/ssv2.yaml). Data rule (owner, Tue Dec 8 2026): the 10k stratified subset
only: probe training on its train split, model choice on its val split, scores on the unseen-video test clips.

Stages (one encoder per call for features and score):
  features     GPU. The test clips (--labels order, the road-user labels file of the 1,702 clips), 16 uniform frames
               each: one 16-frame forward -> pooled vector, 16 probe tokens, second-half cells; the first 8 frames
               alone -> first-half cells (utils.frozen_leaderboard.clip_outputs). Then the train and val clips of
               --train-action-labels (the 10k subset): 16-frame forward -> 16 probe tokens. Resumable per part.
               -> <output-root>/<encoder>/features_heldout.npz, features_probe_train.npz
  score        Per test clip: Action top-1 (m12a attentive probe trained on the 10k train split, epoch and LR picked
               on its val split, recipe from configs/pipeline.yaml probe + probe_head_train.<mode>), Motion cosine
               (m12b formula on the pooled vector, held-out motion classes), dispersion D
               (utils.contraction_tests.per_clip_dispersion), road-user occupancy L1, residual L1, path-entry
               probability and Brier (m12h probes, same labels and folds), forecast skill against the clip's token
               median (ridge from first-half to second-half cells, same folds). The reference row's road-user means
               must reproduce our existing m12h aggregate.json (--parity-aggregate, tolerances in the yaml).
               -> <output-root>/<encoder>/per_clip.npz, aggregate.json, action_probe.pt, action_train_log.jsonl
  leaderboard  CPU. Every enabled row: mean with a clip BCa and a video-clustered 95% interval (AUROC: cluster
               bootstrap; skill: video bootstrap of the ratio), and each row minus the reference row on the same clips.
               -> <output-root>/leaderboard.json

USAGE (box, repo root; runner scripts/frozen_leaderboard_eval.sh loops the rows):
    python -u src/m12j_frozen_leaderboard.py --POC --stage features --encoder vjepa_2_vitL_256_frozen \\
        --config configs/eval/frozen_leaderboard.yaml --road-user-config configs/eval/road_user_forecast.yaml \\
        --labels outputs/heldout_video/road_user_forecast/labels.npz \\
        --heldout-action-labels outputs/heldout_video/probe_action/action_labels.json \\
        --train-action-labels outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action/action_labels.json \\
        --local-data data/heldout_video_local --train-local-data data/eval_10k_local \\
        --output-root outputs/heldout_video/frozen_leaderboard --device cuda --cache-policy 1 --no-wandb \\
        2>&1 | tee logs/m12j_features_$(date +%Y%m%d_%H%M%S).log
    python -u src/m12j_frozen_leaderboard.py --POC --stage score --encoder vjepa_2_vitL_256_frozen \\
        --config configs/eval/frozen_leaderboard.yaml --road-user-config configs/eval/road_user_forecast.yaml \\
        --labels outputs/heldout_video/road_user_forecast/labels.npz \\
        --heldout-action-labels outputs/heldout_video/probe_action/action_labels.json \\
        --train-action-labels outputs/poc/vjepa_2_1_vitg_1B/eval/eval_10k/probe_action/action_labels.json \\
        --output-root outputs/heldout_video/frozen_leaderboard --device cuda --cache-policy 1 --no-wandb \\
        2>&1 | tee logs/m12j_score_$(date +%Y%m%d_%H%M%S).log
    The reference row (vjepa_2_1_vitg_frozen) adds --encoder-ckpt checkpoints/vjepa2_1_vitg_384.pt to features and
    --parity-aggregate outputs/heldout_video/road_user_forecast/vjepa_2_1_vitg_frozen/aggregate.json to score.
    python -u src/m12j_frozen_leaderboard.py --POC --stage leaderboard --config configs/eval/frozen_leaderboard.yaml \\
        --road-user-config configs/eval/road_user_forecast.yaml --labels outputs/heldout_video/road_user_forecast/labels.npz \\
        --output-root outputs/heldout_video/frozen_leaderboard --cache-policy 1 --no-wandb \\
        --rows vjepa_2_1_vitg_frozen vjepa_2_vitL_256_frozen dinov2_vitg_frozen \\
        2>&1 | tee logs/m12j_leaderboard_$(date +%Y%m%d_%H%M%S).log
    --SANITY uses a sanity labels file (road_user_forecast.py labels --sanity) and a class-balanced slice of the
    probe splits (yaml sanity block); --POC and --FULL differ only in probe_head_train epochs.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent))
from utils.action_labels import _extract_video_id, load_action_labels
from utils.background_swap import frames_uint8
from utils.bootstrap import CI_LEVEL, N_BOOTSTRAP, _DEFAULT_SEED
from utils.cache_policy import add_cache_policy_arg, guarded_delete, is_recompute, resolve_cache_policy_interactive
from utils.cgroup_monitor import print_cgroup_header, read_cgroup_cpu_limit, start_oom_watchdog
from utils.checkpoint import save_json_checkpoint
from utils.config import check_gpu, get_pipeline_config
from utils.data_download import iter_clips_parallel
from utils.data_paths import artifact
from utils.decode_feeder import DecodeFeeder
from utils.frozen_leaderboard import (
    BATCH_TIER_KEYS,
    FEATURE_FIELDS,
    PER_CLIP_FIELDS,
    clip_outputs,
    enabled_names,
    leaderboard_rows,
    load_frozen_encoder,
    load_leaderboard_config,
    make_attentive_probe,
    motion_score,
    per_clip_dispersion,
    preprocess,
    probe_predict,
    road_user_cross_fit,
    skill_cross_fit,
    skill_interval,
    train_attentive_probe,
)
from utils.gpu_batch import AdaptiveBatchSizer, cleanup_temp, cuda_cleanup
from utils.progress import make_pbar
from utils.road_user_forecast import LABEL_KEYS, auc_interval, interval, load_config, load_labels, weighted_auc
from utils.wandb_utils import add_wandb_args, finish_wandb, init_wandb, log_metrics

_PCFG = get_pipeline_config()
PARTS = {"heldout": FEATURE_FIELDS, "probe_train": ("tokens",)}
HIGHER_IS_BETTER = {"action_top1": True, "motion_cos": True, "dispersion": None, "occ_l1": False,
                    "occ_res_l1": False, "entry_brier": False, "entry_auroc": True, "skill": True}


# ── clip sets ─────────────────────────────────────────────────────────

def _check_local(local: Path) -> None:
    if not (Path(local) / artifact("manifest")).exists():
        sys.exit(f"FATAL: {local} has no {artifact('manifest')}; download it first (scripts/setup_new_box.sh)")


def heldout_keys(args, lab: dict) -> list:
    """The labels file's clips, which must all be test clips of the held-out action labels (test-all), and in
    POC / FULL every one of them."""
    keys = [str(k) for k in lab["clip_keys"]]
    held = load_action_labels(args.heldout_action_labels)
    test = {k for k, v in held.items() if v["split"] == "test"}
    if len(test) != len(held):
        sys.exit(f"FATAL: {args.heldout_action_labels} has non-test clips; the held-out labels are test-all")
    missing = set(keys) - test
    if missing:
        sys.exit(f"FATAL: {len(missing)} labels-file clips are not held-out test clips (first {sorted(missing)[0]})")
    if not args.SANITY and set(keys) != test:
        sys.exit(f"FATAL: labels file holds {len(keys)} clips, the held-out test set {len(test)}; POC / FULL score all")
    return keys


def probe_train_keys(args, cfg: dict, held: list) -> dict:
    """{train, val}: the 10k probe splits of --train-action-labels (SANITY: a class-balanced slice, yaml sanity
    block). FATAL when any clip or source video is shared with the held-out test clips."""
    labels = load_action_labels(args.train_action_labels)
    out = {}
    for split, n_key in (("train", "n_train"), ("val", "n_val")):
        ks = sorted(k for k, v in labels.items() if v["split"] == split)
        if not ks:
            sys.exit(f"FATAL: no {split} clips in {args.train_action_labels}")
        if args.SANITY:                                  # round-robin over classes, so every class keeps clips
            by_cls = {}
            for k in ks:
                by_cls.setdefault(labels[k]["class_id"], []).append(k)
            rr = []
            for depth in range(max(len(v) for v in by_cls.values())):
                rr += [by_cls[c][depth] for c in sorted(by_cls) if depth < len(by_cls[c])]
            ks = sorted(rr[:cfg["sanity"][n_key]])
        out[split] = ks
    shared = (set(out["train"]) | set(out["val"])) & set(held)
    if shared:
        sys.exit(f"FATAL: {len(shared)} probe-training clips are held-out test clips (first {sorted(shared)[0]})")
    vids = {_extract_video_id(k) for k in out["train"] + out["val"]} & {_extract_video_id(k) for k in held}
    if vids:
        sys.exit(f"FATAL: {len(vids)} source videos give clips to both probe training and the test set "
                 f"(first {sorted(vids)[0]})")
    return out


# ── stage: features ───────────────────────────────────────────────────

def _save_npz(path: Path, **arrays) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def kept_features(path: Path, keys: list, policy: str) -> bool:
    """True when a finished features file is kept (cache policy keep) and holds exactly `keys` in order; FATAL when
    it holds another clip set (e.g. a SANITY slice reused by a POC run in the same output root)."""
    if not path.exists() or is_recompute(policy):
        return False
    with np.load(path, allow_pickle=False) as z:
        have = [str(k) for k in z["keys"]]
    if have != list(keys):
        sys.exit(f"FATAL: {path} holds {len(have)} clips, this run needs {len(keys)} (another mode or clip set); "
                 f"use another --output-root or --cache-policy 2")
    print(f"  [keep] {path} present ({len(keys)} clips) -- skipping (--cache-policy 2 to redo)")
    return True


def extract_part(args, enc, cfg: dict, geo: dict, keys: list, local: Path, part: str, out_dir: Path, wb) -> None:
    """Encode `keys` from `local` into <out_dir>/features_<part>.npz (labels order), resumable."""
    fields = PARTS[part]
    final = out_dir / f"features_{part}.npz"
    ckpt_file = out_dir / f".m12j_{part}_ckpt.npz"
    guarded_delete(final, args.cache_policy, final.name)
    guarded_delete(ckpt_file, args.cache_policy, ckpt_file.name)       # recompute = no resume either
    acc, done = {f: [] for f in fields}, []
    if ckpt_file.exists():
        with np.load(ckpt_file, allow_pickle=False) as d:
            want = {"pooled": (enc.spec["embed_dim"],), "tokens": (geo["pool_tokens"], enc.spec["embed_dim"]),
                    "ctx": (int(np.prod(geo["cells"])), enc.spec["embed_dim"]),
                    "tgt": (int(np.prod(geo["cells"])), enc.spec["embed_dim"])}
            stale = [f for f in fields if d[f].shape[1:] != want[f]]
            if stale:
                sys.exit(f"FATAL: resume checkpoint {ckpt_file} has other shapes for {stale} than this config; "
                         f"rerun with --cache-policy 2")
            acc = {f: list(d[f]) for f in fields}
            done = [str(k) for k in d["keys"]]
        print(f"  Resume {part}: {len(done)} clips already encoded")
    todo = set(keys) - set(done)
    ex = cfg["extraction"]
    print(f"[{part}] {enc.name}: {len(keys)} clips from {local}, {len(todo)} to encode, fields {fields}")
    if todo:
        _check_local(local)
        init_key, max_key = BATCH_TIER_KEYS[enc.spec["batch_tier"]]
        sizer = AdaptiveBatchSizer(initial_size=_PCFG["gpu"][init_key], min_size=1, max_size=_PCFG["gpu"][max_key],
                                   memory_cap=_PCFG["gpu"]["gpu_memory_target"])
        tmp_base = out_dir / "tmp_decode"
        tmp_base.mkdir(parents=True, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(dir=tmp_base)
        nf = geo["num_frames"]

        def build(ck, mp4):
            return preprocess(frames_uint8(mp4, tmp_dir, ck, nf), enc.spec)

        clip_q, tar_stop, _r = iter_clips_parallel(local_data=str(local), subset_keys=todo)
        feeder = DecodeFeeder(clip_q, decode_one=build, n_workers=ex["decode_workers"],
                              ready_depth=ex["ready_depth"], timeout_s=ex["queue_timeout_s"])
        pbar = make_pbar(total=len(keys), desc=f"m12j_{part}", unit="clip", initial=len(done))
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
                    o = clip_outputs(enc, batch[i:i + n], geo["obs_frames"], geo["cells"], geo["pool_tokens"],
                                     with_cells=(part == "heldout"))
                except torch.cuda.OutOfMemoryError:
                    cuda_cleanup()
                    if not sizer.on_oom():
                        raise
                    continue
                for f in fields:
                    acc[f].extend(o[f])
                done.extend(pend_k[i:i + n])
                pbar.update(n)
                if args.device == "cuda":
                    sizer.after_batch_success()
                state["since"] += n
                i += n
            pend_k.clear()
            pend_x.clear()
            if state["since"] >= ex["checkpoint_every"]:
                _save_npz(ckpt_file, keys=np.array(done), **{f: np.stack(acc[f]) for f in fields})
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
        _save_npz(ckpt_file, keys=np.array(done), **{f: np.stack(acc[f]) for f in fields})
        dt = time.time() - t0
        print(f"  [{part}] encoded {len(todo)} clips in {dt:.0f}s ({len(todo) / max(dt, 1e-9):.2f} clips/s)")
        log_metrics(wb, {f"{part}_clips_per_s": len(todo) / max(dt, 1e-9)})
    lost = set(keys) - set(done)
    if lost:
        sys.exit(f"FATAL: {len(lost)} {part} clips were not encoded (first {sorted(lost)[0]}; see SKIP lines)")
    row = {k: i for i, k in enumerate(done)}
    idx = [row[k] for k in keys]
    _save_npz(final, keys=np.array(keys), **{f: np.stack(acc[f])[idx] for f in fields})
    print(f"  wrote {final} ({len(keys)} clips)")


def run_features(args, cfg: dict, geo: dict, lab: dict, wb) -> None:
    if args.device == "cuda":
        check_gpu()
    else:
        print("  [device cpu] CPU run: the CPU test harness only (tests/test_g9_leaderboard.py)")
    print_cgroup_header(prefix="[m12j_frozen_leaderboard]")
    start_oom_watchdog(prefix="[m12j_frozen_leaderboard]-oom-watchdog")
    cleanup_temp()
    held = heldout_keys(args, lab)
    probe = probe_train_keys(args, cfg, held)
    out_dir = args.output_root / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {"heldout": (held, args.local_data), "probe_train": (probe["train"] + probe["val"], args.train_local_data)}
    todo = [p for p, (ks, _) in parts.items() if not kept_features(out_dir / f"features_{p}.npz", ks,
                                                                   args.cache_policy)]
    if not todo:
        return
    enc = load_frozen_encoder(args.encoder, cfg["encoders"][args.encoder], args.device, args.encoder_ckpt)
    for p in todo:
        extract_part(args, enc, cfg, geo, parts[p][0], parts[p][1], p, out_dir, wb)


# ── stage: score ──────────────────────────────────────────────────────

def _class_ids(labels: dict, keys) -> np.ndarray:
    return np.array([labels[str(k)]["class_id"] for k in keys], dtype=np.int64)


def _check_class_maps(a: dict, b: dict) -> int:
    """Both label files must give a class name the same id, and the ids must be 0..K-1; returns K."""
    ma = {v["class"]: v["class_id"] for v in a.values()}
    mb = {v["class"]: v["class_id"] for v in b.values()}
    bad = sorted(c for c in set(ma) & set(mb) if ma[c] != mb[c])
    if bad:
        sys.exit(f"FATAL: the held-out and the 10k action labels give {bad} different ids: {ma} vs {mb}")
    ids = set(ma.values()) | set(mb.values())
    if ids != set(range(len(ids))):
        sys.exit(f"FATAL: action class ids {sorted(ids)} are not 0..{len(ids) - 1}")
    return len(ids)


def _parity(args, agg: dict, cfg: dict) -> dict:
    """The reference row against our existing m12h road-user aggregate.json (same checkpoint, loader, clips, folds)."""
    ex = json.loads(Path(args.parity_aggregate).read_text())
    tol = cfg["parity"]
    if ex["n_clips"] != agg["n_clips"]:
        if not args.SANITY:
            sys.exit(f"FATAL: parity: existing aggregate has {ex['n_clips']} clips, this run {agg['n_clips']}")
        print(f"  parity not checked: SANITY labels hold {agg['n_clips']} clips, the existing aggregate "
              f"{ex['n_clips']}")
        return {"checked": False, "reason": "SANITY clip set differs from the existing aggregate"}
    rows = [("occ_l1_mean", agg["occ_l1_mean"], ex["occ_l1_mean"], tol["occ_l1_abs_tol"]),
            ("occ_res_l1_mean", agg["occ_res_l1_mean"], ex["occ_res_l1_mean"], tol["occ_l1_abs_tol"])]
    rows += [(f"auroc_{e['horizon_s']:g}s", e["auroc"], x["auroc"], tol["auroc_abs_tol"])
             for e, x in zip(agg["entry"], ex["entry"])]
    checks = [{"metric": m, "this_run": round(float(a), 6), "existing": round(float(b), 6),
               "abs_diff": round(abs(float(a) - float(b)), 6), "tol": t, "pass": abs(float(a) - float(b)) <= t}
              for m, a, b, t in rows]
    return {"checked": True, "existing": str(args.parity_aggregate), "checks": checks,
            "pass": all(c["pass"] for c in checks)}


def run_score(args, cfg: dict, rcfg: dict, lab: dict, wb) -> None:
    if args.device == "cuda":
        check_gpu()
    else:
        print("  [device cpu] CPU run: the CPU test harness only (tests/test_g9_leaderboard.py)")
    is_ref = args.encoder == cfg["reference"]
    if is_ref and args.parity_aggregate is None:
        sys.exit(f"FATAL: the reference row {args.encoder} needs --parity-aggregate (existing m12h aggregate.json)")
    out_dir = args.output_root / args.encoder
    finals = [out_dir / "per_clip.npz", out_dir / "aggregate.json", out_dir / "action_probe.pt"]
    if all(f.exists() for f in finals) and not is_recompute(args.cache_policy):
        print(f"  [keep] {out_dir} scores complete -- skipping (--cache-policy 2 to redo)")
        return
    for f in finals:
        guarded_delete(f, args.cache_policy, f.name)
    t0 = time.time()
    with np.load(out_dir / "features_heldout.npz", allow_pickle=False) as z:   # read once (NpzFile re-reads per key)
        h = {k: z[k] for k in z.files}
    with np.load(out_dir / "features_probe_train.npz", allow_pickle=False) as z:
        p = {k: z[k] for k in z.files}
    keys = h["keys"]
    if not np.array_equal(keys, lab["clip_keys"]):
        sys.exit(f"FATAL: {out_dir}/features_heldout.npz is not in the labels' clip order (re-run --stage features)")
    probe_keys = probe_train_keys(args, cfg, [str(k) for k in keys])
    if [str(k) for k in p["keys"]] != probe_keys["train"] + probe_keys["val"]:
        sys.exit(f"FATAL: {out_dir}/features_probe_train.npz holds {len(p['keys'])} clips, not this mode's probe "
                 f"train + val split (re-run --stage features with --cache-policy 2)")
    held_labels = load_action_labels(args.heldout_action_labels)
    train_labels = load_action_labels(args.train_action_labels)
    n_classes = _check_class_maps(held_labels, train_labels)
    split = np.array([train_labels[str(k)]["split"] for k in p["keys"]])
    tr, va = split == "train", split == "val"
    y_te = _class_ids(held_labels, keys)
    y_all = _class_ids(train_labels, p["keys"])
    n = len(keys)

    # Action top-1: the m12a recipe on cached tokens
    pc, ph = _PCFG["probe"], _PCFG["probe_head_train"][args.mode.lower()]
    hp = {"depth": pc["depth"], "wd": pc["wd"], "batch_size": pc["batch_size"], "seed": pc["seed"],
          "epochs": ph["epochs"], "warmup_pct": ph["warmup_pct"],
          "lrs": [float(x) for x in str(ph["lr_sweep"]).split()],
          "num_heads": cfg["action_probe"]["num_heads"], "mlp_ratio": cfg["action_probe"]["mlp_ratio"]}
    print(f"[score] {args.encoder}: action probe on {int(tr.sum())} train / {int(va.sum())} val clips, "
          f"{n_classes} classes, tokens {tuple(p['tokens'].shape[1:])}, epochs {hp['epochs']}, LRs {hp['lrs']}")
    best = train_attentive_probe(p["tokens"][tr], y_all[tr], p["tokens"][va], y_all[va], n_classes, hp,
                                 args.device, out_dir / "action_train_log.jsonl")
    probe = make_attentive_probe(p["tokens"].shape[-1], n_classes, hp).to(args.device)
    probe.load_state_dict(best["state"])
    pred = probe_predict(probe, h["tokens"], hp["batch_size"], args.device)
    correct = (pred == y_te).astype(np.int8)

    pooled = h["pooled"].astype(np.float64)
    mcos = motion_score(pooled, y_te)
    disp = per_clip_dispersion(pooled)

    n_threads = read_cgroup_cpu_limit() or len(os.sched_getaffinity(0))   # BLAS threads = the container's quota
    print(f"  road-user and skill probes: {n} clips, {h['ctx'].shape[1]} cells x {h['ctx'].shape[2]} dims, "
          f"BLAS threads {n_threads}")
    pbar = make_pbar(total=2, desc="m12j_probes", unit="probe")
    with threadpool_limits(limits=n_threads):
        ru = road_user_cross_fit(h["ctx"].astype(np.float32).reshape(n, -1), lab, rcfg["probe"])
        pbar.update(1)
        sk = skill_cross_fit(h["ctx"], h["tgt"], lab, cfg["skill"]["ridge_alphas"])
        pbar.update(1)
    pbar.close()

    per_clip = {"action_pred": pred, "action_correct": correct, "motion_cos": mcos, "dispersion": disp,
                "occ_l1": ru["occ_l1"], "occ_res_l1": ru["occ_res_l1"], "entry_prob": ru["entry_prob"],
                "entry_brier": ru["entry_brier"], "skill_probe_l1": sk["probe_l1"], "skill_median_l1": sk["median_l1"]}
    if set(per_clip) != set(PER_CLIP_FIELDS):
        sys.exit(f"FATAL: per-clip fields {sorted(per_clip)} differ from PER_CLIP_FIELDS")
    _save_npz(out_dir / "per_clip.npz", clip_keys=keys, **per_clip)
    entry = lab["entry"]
    agg = {"encoder": args.encoder, "mode": args.mode, "n_clips": int(n),
           "spec": {k: cfg["encoders"][args.encoder][k] for k in ("checkpoint_id", "revision", "licence", "package",
                                                                  "crop", "embed_dim")},
           "action_top1": round(float(correct.mean()), 6), "action_best_val_acc": round(best["best_val_acc"], 6),
           "action_best_lr": best["lr"], "action_n_train": int(tr.sum()), "action_n_val": int(va.sum()),
           "motion_cos_mean": round(float(mcos.mean()), 6), "dispersion_mean": round(float(disp.mean()), 6),
           "occ_l1_mean": round(float(ru["occ_l1"].mean()), 6),
           "occ_res_l1_mean": round(float(ru["occ_res_l1"].mean()), 6),
           "entry": [{"horizon_s": float(lab["horizons_s"][j]),
                      "auroc": round(float(weighted_auc(entry[ok, j], ru["entry_prob"][ok, j],
                                                        np.ones((1, int(ok.sum()))))[0]), 6),
                      "brier_mean": round(float(np.nanmean(ru["entry_brier"][:, j])), 6),
                      "n_eligible": int(ok.sum())}
                     for j in range(entry.shape[1]) for ok in [np.isfinite(entry[:, j])]],
           "skill": round(float(1.0 - sk["probe_l1"].sum() / sk["median_l1"].sum()), 6),
           "skill_folds": sk["folds"], "road_user_folds": ru["folds"], "seconds": round(time.time() - t0, 1)}
    torch.save(best["state"], out_dir / "action_probe.pt")
    if is_ref:
        agg["parity"] = _parity(args, agg, cfg)
        if agg["parity"]["checked"] and not agg["parity"]["pass"]:
            save_json_checkpoint(agg, out_dir / "parity_failure.json")
            sys.exit(f"FATAL: {args.encoder} does not reproduce the existing road-user results: "
                     f"{[c for c in agg['parity']['checks'] if not c['pass']]} (see {out_dir}/parity_failure.json)")
    save_json_checkpoint(agg, out_dir / "aggregate.json")
    ent = "  ".join(f"{e['horizon_s']:g}s AUROC={e['auroc']:.3f}" for e in agg["entry"])
    print(f"  {args.encoder}: Action top-1={agg['action_top1']:.4f}  Motion cosine={agg['motion_cos_mean']:.4f}  "
          f"D={agg['dispersion_mean']:.4f}  occupancy L1={agg['occ_l1_mean']:.5f}  residual L1="
          f"{agg['occ_res_l1_mean']:.5f}  {ent}  skill={agg['skill']:.4f}  ({agg['seconds']}s)")
    log_metrics(wb, {k: agg[k] for k in ("action_top1", "motion_cos_mean", "dispersion_mean", "occ_l1_mean",
                                         "occ_res_l1_mean", "skill")})


# ── stage: leaderboard ────────────────────────────────────────────────

def _row_metrics(d: dict, keys: np.ndarray, vids: np.ndarray, entry: np.ndarray, horizons) -> dict:
    out = {"action_top1": interval(d["action_correct"].astype(np.float64), keys),
           "motion_cos": interval(d["motion_cos"], keys), "dispersion": interval(d["dispersion"], keys),
           "occ_l1": interval(d["occ_l1"], keys), "occ_res_l1": interval(d["occ_res_l1"], keys),
           "skill": skill_interval([d["skill_probe_l1"]], [d["skill_median_l1"]], vids, N_BOOTSTRAP, CI_LEVEL,
                                   _DEFAULT_SEED),
           "entry": []}
    for j, hs in enumerate(horizons):
        ok = np.isfinite(entry[:, j])
        out["entry"].append({"horizon_s": float(hs), "entry_brier": interval(d["entry_brier"][:, j], keys),
                             "entry_auroc": auc_interval(entry[ok, j], [d["entry_prob"][ok, j]], vids[ok])})
    return out


def _delta_metrics(a: dict, b: dict, keys: np.ndarray, vids: np.ndarray, entry: np.ndarray, horizons) -> dict:
    """Row b minus row a on the same clips (paired clip BCa and video-clustered intervals)."""
    out = {m: interval(b[f].astype(np.float64) - a[f].astype(np.float64), keys)
           for m, f in (("action_top1", "action_correct"), ("motion_cos", "motion_cos"),
                        ("dispersion", "dispersion"), ("occ_l1", "occ_l1"), ("occ_res_l1", "occ_res_l1"))}
    out["skill"] = skill_interval([a["skill_probe_l1"], b["skill_probe_l1"]],
                                  [a["skill_median_l1"], b["skill_median_l1"]], vids, N_BOOTSTRAP, CI_LEVEL,
                                  _DEFAULT_SEED)
    out["entry"] = []
    for j, hs in enumerate(horizons):
        ok = np.isfinite(entry[:, j])
        out["entry"].append({"horizon_s": float(hs),
                             "entry_brier": interval(b["entry_brier"][:, j] - a["entry_brier"][:, j], keys),
                             "entry_auroc": auc_interval(entry[ok, j], [a["entry_prob"][ok, j],
                                                                        b["entry_prob"][ok, j]], vids[ok])})
    return out


def run_leaderboard(args, cfg: dict, lab: dict, wb) -> None:
    out = args.output_root / "leaderboard.json"
    try:
        names = leaderboard_rows(cfg, args.rows)
    except ValueError as e:
        sys.exit(f"FATAL: --rows: {e}")
    if out.exists() and not is_recompute(args.cache_policy):
        kept = list(json.loads(out.read_text())["rows"])
        if kept != names:
            sys.exit(f"FATAL: {out} holds rows {kept}, this pass asks for {names}: rerun the leaderboard stage "
                     f"with --cache-policy 2")
        print(f"  [keep] {out} present with the same rows -- skipping (--cache-policy 2 to redo)")
        return
    guarded_delete(out, args.cache_policy, out.name)
    not_run = [nm for nm in enabled_names(cfg) if nm not in names]
    if not_run:
        print(f"  enabled rows not in this pass (recorded under not_run): {not_run}")
    missing = [nm for nm in names if not (args.output_root / nm / "per_clip.npz").exists()]
    if missing:
        sys.exit(f"FATAL: no per_clip.npz for {missing} under {args.output_root} (run --stage score for each)")
    keys = lab["clip_keys"]
    vids = np.array([_extract_video_id(str(k)) for k in keys])
    entry, horizons = lab["entry"], lab["horizons_s"]
    data = {}
    for nm in names:
        z = np.load(args.output_root / nm / "per_clip.npz", allow_pickle=False)
        if not np.array_equal(z["clip_keys"], keys):
            sys.exit(f"FATAL: {nm}/per_clip.npz is not in the labels' clip order")
        data[nm] = {f: z[f] for f in PER_CLIP_FIELDS}
    ref = cfg["reference"]
    t0 = time.time()
    pbar = make_pbar(total=2 * len(names) - 1, desc="m12j_leaderboard", unit="row")
    rows, deltas = {}, {}
    for nm in names:
        spec = cfg["encoders"][nm]
        rows[nm] = {"spec": {k: spec[k] for k in ("kind", "checkpoint_id", "revision", "licence", "package", "crop",
                                                  "embed_dim")},
                    "metrics": _row_metrics(data[nm], keys, vids, entry, horizons)}
        pbar.update(1)
        if nm != ref:
            deltas[f"{nm}_minus_{ref}"] = _delta_metrics(data[ref], data[nm], keys, vids, entry, horizons)
            pbar.update(1)
    pbar.close()
    res = {"what": "G9 part 2 frozen-encoder leaderboard on the unseen-video test clips (src/m12j_frozen_leaderboard.py)",
           "labels": str(args.labels), "n_clips": int(len(keys)), "n_videos": int(len(np.unique(vids))),
           "reference": ref, "higher_is_better": HIGHER_IS_BETTER, "n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL,
           "seed": _DEFAULT_SEED,
           "disabled": {nm: s["disabled_reason"] for nm, s in cfg["encoders"].items() if not s["enabled"]},
           "not_run": not_run,
           "rows": rows, "minus_reference": deltas, "seconds": round(time.time() - t0, 1)}
    save_json_checkpoint(res, out)
    print(f"\nLeaderboard ({len(keys)} clips, {res['n_videos']} videos; mean [95% video-clustered interval]):")
    for nm in names:
        m = rows[nm]["metrics"]
        cells = [f"{k}={m[k]['mean']:.4f} [{m[k]['video_clustered']['ci_lo']:.4f}, "
                 f"{m[k]['video_clustered']['ci_hi']:.4f}]" for k in ("action_top1", "motion_cos", "dispersion",
                                                                     "occ_res_l1")]
        cells.append(f"skill={m['skill']['value']:.4f} [{m['skill']['ci_lo']:.4f}, {m['skill']['ci_hi']:.4f}]")
        print(f"  {nm:30s} " + "  ".join(cells))
    print(f"wrote {out}")
    log_metrics(wb, {"n_rows": len(names)})


# ── CLI ───────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--SANITY", action="store_true")
    p.add_argument("--POC", action="store_true")
    p.add_argument("--FULL", action="store_true")
    p.add_argument("--stage", required=True, choices=["features", "score", "leaderboard"])
    p.add_argument("--encoder", help="row of --config (features, score)")
    p.add_argument("--rows", nargs="+", help="leaderboard: the rows this pass scored, reference included (the runner "
                                             "passes its row list)")
    p.add_argument("--config", type=Path, required=True, help="configs/eval/frozen_leaderboard.yaml")
    p.add_argument("--road-user-config", type=Path, required=True, help="configs/eval/road_user_forecast.yaml")
    p.add_argument("--labels", type=Path, required=True, help="road-user labels.npz: the test clips, order, folds")
    p.add_argument("--heldout-action-labels", type=Path, help="held-out action_labels.json (test-all)")
    p.add_argument("--train-action-labels", type=Path, help="10k action_labels.json (probe train and val splits)")
    p.add_argument("--local-data", type=Path, help="held-out clip shards (features)")
    p.add_argument("--train-local-data", type=Path, help="10k clip shards (features)")
    p.add_argument("--encoder-ckpt", type=Path, help="native checkpoint for kind vjepa_native (features)")
    p.add_argument("--parity-aggregate", type=Path, help="existing m12h aggregate.json of the reference row (score)")
    p.add_argument("--device", choices=["cuda", "cpu"], help="features, score: cuda on the box (cpu = CPU tests)")
    p.add_argument("--output-root", type=Path, required=True)
    add_cache_policy_arg(p)
    add_wandb_args(p)
    return p


_STAGE_ARGS = {"features": ("encoder", "heldout_action_labels", "train_action_labels", "local_data",
                            "train_local_data", "device"),
               "score": ("encoder", "heldout_action_labels", "train_action_labels", "device"),
               "leaderboard": ("rows",)}


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if sum((args.SANITY, args.POC, args.FULL)) != 1:
        sys.exit("ERROR: specify exactly one of --SANITY, --POC, --FULL")
    args.mode = "SANITY" if args.SANITY else ("POC" if args.POC else "FULL")
    missing = [a for a in _STAGE_ARGS[args.stage] if vars(args)[a] is None]
    if missing:
        sys.exit(f"FATAL: --stage {args.stage} needs {['--' + a.replace('_', '-') for a in missing]}")
    args.cache_policy = resolve_cache_policy_interactive(args.cache_policy)
    cfg = load_leaderboard_config(args.config)
    rcfg = load_config(args.road_user_config)
    lab = load_labels(args.labels)
    stale = [k for k in LABEL_KEYS if lab["meta"]["config"][k] != rcfg[k]]
    if stale:
        sys.exit(f"FATAL: {args.road_user_config} {stale} differ from the config the labels were built with")
    if rcfg["num_frames"] != _PCFG["probe"]["num_frames"]:
        sys.exit(f"FATAL: road-user num_frames {rcfg['num_frames']} != pipeline probe.num_frames "
                 f"{_PCFG['probe']['num_frames']}: the leaderboard clips must match our arms' 16-frame view")
    if args.encoder is not None and (args.encoder not in cfg["encoders"]
                                     or not cfg["encoders"][args.encoder]["enabled"]):
        sys.exit(f"FATAL: --encoder {args.encoder} is not an enabled row of {args.config}")
    fc = rcfg["features"]
    geo = {"num_frames": rcfg["num_frames"], "obs_frames": rcfg["obs_frames"],
           "cells": (fc["pool_t"], fc["pool_h"], fc["pool_w"]), "pool_tokens": _PCFG["probe"]["pool_tokens"]}
    args.output_root.mkdir(parents=True, exist_ok=True)
    wb = init_wandb(f"m12j_frozen_leaderboard_{args.stage}", args.mode, config={k: str(v) for k, v in vars(args).items()},
                    enabled=not args.no_wandb)
    try:
        t0 = time.time()
        if args.stage == "features":
            run_features(args, cfg, geo, lab, wb)
        elif args.stage == "score":
            run_score(args, cfg, rcfg, lab, wb)
        else:
            run_leaderboard(args, cfg, lab, wb)
        print(f"m12j_frozen_leaderboard --stage {args.stage}: {time.time() - t0:.0f}s")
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
