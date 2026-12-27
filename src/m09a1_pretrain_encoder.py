"""Vanilla Ch10 Continual Pretraining (V-JEPA 2.1 with drift control + lambda ablation sweep). GPU-only.
Gold standard: https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_2_1/train.py
Claude Code: re-WebSearch this URL on every read of this file.

Split from m09_pretrain.py on 2026-04-15 (#49). Pairs with m09b_explora.py (LoRA variant)
and m09c1_surgery_encoder.py (factor surgery). Shared primitives live in utils.training.

USAGE — FULL arg set (run_train.sh is the canonical caller; it wires EVERY arg below.
Eyeball this block to confirm nothing is silently cfg-defaulted. Swap --FULL→--SANITY/
--POC for other tiers; <LD> = pipeline.yaml data.local_data_dir; <M> = sanity|poc|full):
    python -u src/m09a1_pretrain_encoder.py --FULL \
        --model-config         configs/model/vjepa2_1.yaml \
        --train-config         configs/train/pretrain_encoder.yaml \
        --subset               <LD>/train_pool.json \
        --local-data           <LD> \
        --val-subset           <LD>/val_split.json \
        --val-local-data       <LD> \
        --output-dir           outputs/<M>/m09a_pretrain_encoder \
        --cache-policy         <1=keep|2=recompute> \
        --lambda-reg           <yaml drift_control.lambda_reg> \
        --probe-subset         <LD>/val_split.json \
        --probe-local-data     <LD> \
        --probe-tags           <LD>/tags.json \
        --probe-action-labels  outputs/<M>/probe_action/action_labels.json \
        --motion-features-path <LD>/m04d_motion_features/motion_features.npy \
        --taxonomy-labels-json outputs/<M>/probe_taxonomy/taxonomy_labels.json \
        --no-wandb 2>&1 | tee logs/m09a_pretrain_encoder_full.log
    # --subset is the LEAKAGE-SAFE pool (universe − val − test), built once by
    #   src/utils/clip_splits.py (iter17). pretrain_2X_encoder: identical + run_train.sh
    #   adds --max-epochs <2×yaml.full>. Optional force-disables: --no-probe / --no-multi-task /
    #   --no-motion-aux. --batch-size / --max-epochs override yaml when passed.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # Must be before torch import
os.environ.setdefault("MKL_NUM_THREADS", "1")   # Prevent OpenMP thread explosion in workers

import argparse
import copy
import csv
import gc
import json
import math
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

# Add src to path for utils import
sys.path.insert(0, str(Path(__file__).parent))
# iter11 live-debug: SIGUSR1/SIGUSR2 stack dump so stuck GPU runs can be
# inspected without CAP_SYS_PTRACE (py-spy / gdb / strace are blocked in
# the training container). See src/utils/live_debug.py for usage.
from utils.live_debug import install_debug_handlers
install_debug_handlers()

from utils.config import (
    check_gpu, get_module_output_dir, load_subset,
    get_pipeline_config, load_merged_config,
)
from utils.data_download import ensure_local_data
from utils.gpu_batch import AdaptiveBatchSizer
from utils.cgroup_monitor import print_cgroup_header, start_oom_watchdog
from utils.progress import make_pbar
from utils.plots import (
    plot_training_curves, plot_val_loss_curves, plot_combined_losses,
    plot_probe_trajectory_trio, plot_val_loss_with_kill_switch_overlay,
)
from utils.wandb_utils import (
    add_wandb_args, init_wandb, log_metrics, finish_wandb,
)
from utils.cache_policy import (
    resolve_cache_policy_interactive, guarded_delete, wipe_output_dir,
)
# iter13 v13 R1+R2 (2026-05-07): shared CLI + config-merge helpers — replaces
# ~70 LoC of inline boilerplate that was duplicated with m09c1_surgery_encoder.py.
# require_val_data=True preserved at call site (m09a contract).
from utils.m09_common import add_m09_common_args, merge_m09_common_config
from utils.mfu_calculator import build_calculator, measured_peak_flops

import torch

# vjepa2 imports via shim (avoids src/ namespace collision)
# iter17 DRY #31: ViT/predictor constructors now live behind utils.training.build_student_predictor

# Shared video I/O from utils (Rule 32: no cross-imports between m*.py)
from utils.video_io import get_clip_key, create_stream, decode_video_bytes

_create_stream = create_stream

# Shared training primitives — moved to utils/training.py in Phase 1 of iter8 split.
# Note: `cleanup_old_checkpoints` is re-implemented inline below because the
# utils version hardcodes the m09 legacy prefix; m09a uses `m09a_ckpt`.
from utils import data_paths   # iter17: canonical local-data path accessors (single source)
from utils.training import (
    MAX_STREAM_RETRIES,
    build_student_predictor,       # iter17 DRY #31: shared student+predictor construction
    load_config, load_val_subset, augment_clip_consistent,
    producer_thread,
    build_mask_generators,
    _train_step_grad_accum,
    compute_total_loss,
    update_teacher_ema,
    build_optimizer, build_scheduler, update_weight_decay,
    run_validation,
    save_training_checkpoint, load_training_checkpoint,
    TimedSaveGate,
    enable_gradient_checkpointing,
    build_probe_clips,
    cleanup_old_checkpoints,
    run_trio_at_val, track_block_drift_at_val, update_best_state_on_score,
    BEST_METRIC_DIRECTION,
    export_student_for_eval, finalize_training,
)
from utils.clear_resume_anchors import assert_finalized, clear_anchors_on_completion  # noqa: E402
from utils.action_labels import load_action_labels
from utils.multi_task_loss import (
    build_multi_task_head_from_cfg,
    attach_head_to_optimizer, run_multi_task_step,
)
# iter13 v12 (2026-05-06): motion_aux loss — joint K-class CE + 13-D MSE on
# RAFT optical-flow targets. REPLACES multi_task_probe (15 retrieval tag dims)
# as the sole supervised aux loss for v12. See plan_v12_motion_aux.md.
from utils.motion_aux_loss import (
    build_motion_aux_head_from_cfg,
    attach_motion_aux_to_optimizer, run_motion_aux_step,
)
from utils.probe_labels import ensure_probe_labels_for_mode
from utils.data_paths import artifact  # iter18 W4: canonical artifact names (pipeline.yaml)

# iter18 W7 (PLR2004): semantic named constants.
_MIN_VAL_CLIPS = 5           # val_jepa viability floor (POC/FULL)
_DATA_EXHAUST_WARN_PCT = 95  # warn if stream ends before this % of planned steps
_SELECT_WINNER_ARGC = 5      # --select-winner <sweep_dir> <out_dir> <cfg>
_MIN_CLI_ARGC = 2
_RATE_WINDOW_S = get_pipeline_config()["plots"]["rate_print_window_s"]

# Constants — paths come from CLI args only (CLAUDE.md no-default rule)
CHECKPOINT_PREFIX = "m09a_ckpt"
_pcfg = get_pipeline_config()
PREFETCH_QUEUE_SIZE = _pcfg["streaming"]["prefetch_queue_train"]


# iter13 v13 C2-fix (2026-05-07): retired local _cleanup_old_checkpoints wrapper
# — was a one-line delegate to utils.training.cleanup_old_checkpoints. Calls
# now invoke the shared util directly with `prefix=CHECKPOINT_PREFIX`, matching
# m09c's pattern. Eliminates the discrepancy without behavioural change.


# iter13 v13 C3-fix (2026-05-07): _render_m09a_probe_plots was retired.
# val_jepa overlay moved to utils.plots.plot_val_loss_with_kill_switch_overlay
# (shared with m09c). Trio trajectory was always via plot_probe_trajectory_trio
# in utils.plots — no change there. Caller (line ~1260) now invokes both shared
# utils directly.
def _render_m09a_probe_plots(probe_history: list, output_dir: Path,
                              best_state: dict, kill_state: dict, drift_cfg: dict) -> None:
    """Thin compat wrapper — calls shared utils. Kept so existing call sites
    don't need touching. May be removed in a future R6 utils-refactor pass."""
    plot_val_loss_with_kill_switch_overlay(
        probe_history, output_dir,
        best_state=best_state, kill_state=kill_state,
        file_prefix="m09a",
        title_prefix=f"m09a · λ={drift_cfg['lambda_reg']} · ",
    )
    plot_probe_trajectory_trio(
        probe_history, output_dir,
        title_prefix=f"m09a · λ={drift_cfg['lambda_reg']} · ",
        file_prefix="m09a",
    )


# ═════════════════════════════════════════════════════════════════════════
# CONFIG (merge_config_with_args stays here — argparse-coupled dispatch)
# ═════════════════════════════════════════════════════════════════════════

def merge_config_with_args(cfg: dict, args) -> dict:
    if args.SANITY:
        mode_key = "sanity"
    elif args.POC:
        mode_key = "poc"
    else:
        mode_key = "full"
    # iter13 v13 R2 (2026-05-07): shared CLI overrides + per-mode flatten +
    # multi_task / motion_aux delegation now live in utils.m09_common. Replaces
    # ~60 LoC of boilerplate that mirrored m09c's body 1:1.
    merge_m09_common_config(cfg, args, mode_key)

    # m09a-specific: SANITY default lambda when neither yaml nor CLI sets it. The value
    # (small λ that keeps the drift-control branch alive without dominating the loss) is
    # DECLARED in pretrain_encoder.yaml drift_control.lambda_reg_sanity — single source;
    # was hardcoded 0.001 here (CLAUDE.md no-hardcode). Missing key → KeyError = fail loud.
    if args.lambda_reg is None and args.SANITY:
        cfg["drift_control"]["lambda_reg"] = cfg["drift_control"]["lambda_reg_sanity"]

    # Output dir: explicit --output-dir, or auto from mode + lambda
    if args.output_dir:
        cfg["checkpoint"]["output_dir"] = args.output_dir
        return cfg
    base_out = get_module_output_dir("m09a1_pretrain_encoder", args.subset,
                                    sanity=args.SANITY, poc=args.POC)
    lam = cfg["drift_control"]["lambda_reg"]
    if lam is None:
        cfg["checkpoint"]["output_dir"] = str(base_out / "pending_ablation")
        return cfg
    lam_str = f"{lam:g}".replace(".", "_")
    cfg["checkpoint"]["output_dir"] = str(base_out / f"lambda{lam_str}")
    return cfg


# ═════════════════════════════════════════════════════════════════════════
# MODEL SETUP (Q1-Q5 corrected: no wrappers, vit_giant_xformers, RoPE)
# ═════════════════════════════════════════════════════════════════════════

def build_model(cfg: dict, device: torch.device) -> dict:
    """Build student encoder, teacher encoder (EMA), and predictor. Vanilla (no LoRA)."""
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    # iter17 DRY #31: shared student+predictor construction via utils.training (kwargs
    # identical across m09a1/a2/c1/c2). Predictor is built here too — it was constructed
    # lower; behaviour-neutral (construction is deterministic + independent of ckpt-load).
    # This cell still owns the Meta-ckpt load + EMA-teacher + predictor-load logic below.
    student, predictor = build_student_predictor(model_cfg, data_cfg)

    # Load pretrained weights — checkpoint path from model config YAML
    project_root = Path(__file__).parent.parent
    ckpt_path = project_root / model_cfg["checkpoint_path"]
    ckpt_url = model_cfg["checkpoint_url"]
    if ckpt_path.exists():
        print(f"Loading pretrained weights from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    elif ckpt_url is None:
        # L6b (Dec 27 2026): a backbone with no direct .pt download (VideoMAE v2: a converted safetensors release).
        print(f"FATAL: {ckpt_path} missing and model.checkpoint_url is null: this backbone's checkpoint is built, "
              f"not downloaded (see the header of the --model-config yaml; VideoMAE v2: src/utils/videomae_v2.py "
              f"convert, overleaf/runbook_gpu.md L6b step 1)")
        sys.exit(1)
    else:
        print(f"Downloading pretrained weights: {ckpt_url}")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt = torch.hub.load_state_dict_from_url(ckpt_url, map_location="cpu",
                                                    model_dir=str(ckpt_path.parent))

    # Q3: Use target_encoder (EMA teacher = best quality starting point)
    if "target_encoder" in ckpt:
        state_dict = ckpt["target_encoder"]
    elif "encoder" in ckpt:
        state_dict = ckpt["encoder"]
    else:
        state_dict = ckpt

    # Q5: Strip DDP + wrapper prefixes
    state_dict = {k.replace("module.", "").replace("backbone.", ""): v
                  for k, v in state_dict.items()}

    msg = student.load_state_dict(state_dict, strict=False)
    total_keys = len(list(student.state_dict().keys()))
    loaded_keys = total_keys - len(msg.missing_keys)
    load_pct = loaded_keys / max(total_keys, 1) * 100
    print(f"Student loaded: {sum(p.numel() for p in student.parameters()):,} params "
          f"({loaded_keys}/{total_keys} keys = {load_pct:.0f}%)")
    if msg.missing_keys:
        # pos_embed is expected missing when using RoPE
        unexpected_missing = [k for k in msg.missing_keys if "pos_embed" not in k]
        if unexpected_missing:
            print(f"FATAL: {len(unexpected_missing)} unexpected missing keys in student checkpoint:")
            for k in unexpected_missing[:10]:
                print(f"    {k}")
            print("  These layers will be randomly initialized — training results invalid.")
            print("  Fix: verify checkpoint matches model architecture.")
            sys.exit(1)
    min_student_pct = model_cfg["min_student_load_pct"]
    if load_pct < min_student_pct:
        print(f"FATAL: Only {load_pct:.0f}% of student keys loaded. "
              f"Checkpoint likely incompatible.")
        print(f"  Checkpoint keys sample: {list(state_dict.keys())[:3]}")
        print(f"  Model keys sample:      {list(student.state_dict().keys())[:3]}")
        sys.exit(1)
    student = student.to(device)

    # V-JEPA 2.1: student + teacher MUST produce hierarchical output (4 * embed_dim)
    # The 2.1 predictor's predictor_embed expects 4 * 1664 = 6656 input dim.
    # Without this, predictor crashes: RuntimeError mat1 and mat2 shapes cannot be multiplied.
    if hasattr(student, "return_hierarchical"):
        student.return_hierarchical = True

    # V-JEPA 2.1 requires RoPE (no pos_embed registered in model)
    if model_cfg["predict_all"] or model_cfg["n_output_distillation"] > 1:
        if not model_cfg["use_rope"]:
            print("FATAL: V-JEPA 2.1 requires use_rope=True (no pos_embed registered in model)")
            sys.exit(1)

    # iter13 Fix #2 (2026-05-04): wire `layer_freeze` from yaml into m09a.
    # The yaml directive (pretrain_encoder.yaml:layer_freeze) was previously a SILENT
    # NO-OP — m09a never read it, so all 48 blocks were nominally trainable. With
    # the LR bump from 1e-5 → 1e-4 (Fix #1), an actual freeze of early blocks
    # anchors low-level visual features against catastrophic forgetting. Mirrors
    # the LayerLock convention (arXiv:2509.10156): ViT layers converge in depth
    # order, so the bottom is most stable and benefits least from continual
    # training. Freeze [0, freeze_below); train [freeze_below, n_blocks).
    # Norms (LayerNorm/LN) stay trainable everywhere — Meta convention.
    layer_freeze_cfg = cfg["layer_freeze"]
    if layer_freeze_cfg["enabled"]:
        freeze_below = layer_freeze_cfg["freeze_below"]
        n_blocks = len(student.blocks)
        for i, blk in enumerate(student.blocks):
            req = i >= freeze_below
            for param in blk.parameters():
                param.requires_grad = req
        # Norms are always trainable (Meta convention)
        for name, param in student.named_parameters():
            if "norm" in name or "ln" in name:
                param.requires_grad = True
        # patch_embed stays trainable iff freeze_below == 0 (consistent with
        # "freeze nothing" mode); otherwise frozen alongside early blocks.
        if freeze_below > 0:
            for name, param in student.named_parameters():
                if name.startswith("patch_embed"):
                    param.requires_grad = False
        trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
        total = sum(p.numel() for p in student.parameters())
        print(f"  layer_freeze: blocks [0, {freeze_below}) frozen + "
              f"[{freeze_below}, {n_blocks}) trainable + norms always trainable. "
              f"Trainable params: {trainable:,}/{total:,} = {100*trainable/total:.1f}%")
    else:
        print("  layer_freeze: disabled (all blocks trainable)")

    # Teacher (EMA copy, frozen)
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    print("Teacher created (deepcopy of student, hierarchical output enabled)")

    # Predictor constructed above via build_student_predictor (2.1 version when predict_all).
    # L6b (Dec 27 2026): model.predictor_init names where the predictor starts. checkpoint = the 'predictor' key of the
    # backbone checkpoint (every V-JEPA yaml; a missing key stays FATAL below). fresh = a backbone that ships no JEPA
    # predictor (VideoMAE v2: an MAE pixel decoder instead), so this plain arm trains the predictor's own init from
    # scratch; a 'predictor' key in such a checkpoint is a contradiction and stops the run.
    predictor_init = model_cfg["predictor_init"]
    if predictor_init not in ("checkpoint", "fresh"):
        print(f"FATAL: model.predictor_init must be checkpoint or fresh, got {predictor_init!r}")
        sys.exit(1)
    if predictor_init == "fresh":
        if "predictor" in ckpt:
            print(f"FATAL: model.predictor_init=fresh but {ckpt_path} carries a 'predictor' key; "
                  f"set predictor_init: checkpoint or use the encoder-only checkpoint")
            sys.exit(1)
        print(f"Predictor: FRESH init (model.predictor_init=fresh; {ckpt_path.name} ships no JEPA predictor) — "
              f"trained from scratch in this run")
    # Q3: Load predictor weights if available
    elif "predictor" in ckpt:
        pred_state = {k.replace("module.", "").replace("backbone.", ""): v
                      for k, v in ckpt["predictor"].items()}
        pred_msg = predictor.load_state_dict(pred_state, strict=False)
        pred_total = len(list(predictor.state_dict().keys()))
        pred_loaded = pred_total - len(pred_msg.missing_keys)
        pred_pct = pred_loaded / max(pred_total, 1) * 100
        print(f"Predictor loaded from checkpoint ({pred_loaded}/{pred_total} keys = {pred_pct:.0f}%)")
        min_pred_pct = model_cfg["min_predictor_load_pct"]
        if pred_pct < min_pred_pct:
            print(f"FATAL: Predictor only {pred_pct:.0f}% loaded ({pred_loaded}/{pred_total} keys).")
            print("  Near-random predictor init will produce garbage predictions → invalid loss.")
            print("  Fix: verify checkpoint has 'predictor' key with matching architecture.")
            sys.exit(1)
    else:
        print("FATAL: Checkpoint has no 'predictor' key — predictor would be randomly initialized.")
        print("  V-JEPA 2 official checkpoint includes predictor weights.")
        print("  This likely means a wrong/corrupt checkpoint file.")
        sys.exit(1)

    predictor = predictor.to(device)
    print(f"Predictor: {sum(p.numel() for p in predictor.parameters()):,} params")

    # Save initial params for drift control (on CPU to save ~4GB VRAM)
    init_params = {name: p.clone().detach().cpu()
                   for name, p in student.named_parameters()}

    del ckpt
    gc.collect()

    return {
        "student": student,
        "teacher": teacher,
        "predictor": predictor,
        "init_params": init_params,
        "explora_enabled": False,
    }


# ═════════════════════════════════════════════════════════════════════════
# TRAINING LOOP (Ch10 vanilla pretrain)
# ═════════════════════════════════════════════════════════════════════════

def train(cfg: dict, args):
    """Epoch-based training loop (proposal Sec 10.5)."""
    check_gpu()
    # iter15 (2026-05-14): cgroup envelope + OOM watchdog (utils/cgroup_monitor.py)
    print_cgroup_header(prefix="[m09a1]")
    start_oom_watchdog(prefix="[m09a1]-oom-watchdog")
    device = torch.device("cuda")

    # Reproducibility seeds (matches Meta's train.py lines 45-48, 152-154)
    seed = cfg["data"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    # Disable auto GC, collect manually every 50 steps (matches Meta's sync_gc pattern)
    gc.disable()
    gc.collect()

    # Auto-bootstrap probe labels (action_labels.json + taxonomy_labels.json) if
    # missing. Lets `python -u src/m09a1_pretrain_encoder.py ...` run end-to-end without
    # the shell having pre-run run_eval.sh Stage 1. No-op when both files
    # already exist (~1ms stat()s). Mirrors run_eval.sh:342-358 exactly.
    mode_flag = "--SANITY" if args.SANITY else ("--POC" if args.POC else "--FULL")
    # iter14 recipe-v3 (2026-05-09): pass cfg so probe_labels reads ALL paths +
    # numbers from yaml (CLAUDE.md "no hardcoded values"). For POC mode, the
    # bootstrap also generates the stratified-by-motion-class subset in-process.
    ensure_probe_labels_for_mode(
        mode_flag=mode_flag,
        project_root=Path(__file__).parent.parent,
        cache_policy=args.cache_policy,
        cfg=cfg,
    )

    output_dir = Path(cfg["checkpoint"]["output_dir"])
    student_path = output_dir / artifact("student_encoder")
    # iter11 v3 (2026-04-26): cache-policy=2 nukes the WHOLE output_dir at startup
    # so load_checkpoint() finds nothing → fresh step-0 run.
    wipe_output_dir(output_dir, args.cache_policy, label=f"output_dir ({output_dir.name})")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build model
    print("\n=== Building Model ===")
    models = build_model(cfg, device)
    student = models["student"]
    teacher = models["teacher"]
    predictor = models["predictor"]
    init_params = models["init_params"]

    student.train()
    predictor.train()

    # Gradient checkpointing — enabled at SANITY 24GB to fit ViT-G; disabled at
    # FULL 96GB for max throughput. Mirrors m09c1_surgery_encoder.py:418-420. Flag value
    # was flattened from per-mode dict by merge_config_with_args() above.
    # Direct subscript (NOT .get()) — base_optimization.yaml provides scalar
    # default `gradient_checkpointing: false` so the key is always present.
    if cfg["optimization"]["gradient_checkpointing"]:
        enable_gradient_checkpointing(student)

    # Multi-task probe head — adds CrossEntropy/BCE loss on 16 taxonomy dims
    # to JEPA L1 → direct gradient signal toward eval metric. See
    # utils/multi_task_loss.py + base_optimization.yaml `multi_task_probe`.
    mt_head, mt_labels_by_clip, mt_dims_spec, mt_cfg = build_multi_task_head_from_cfg(cfg, device)

    # iter13 v12 (2026-05-06): motion_aux head — JOINT K-class CE + 13-D MSE on
    # RAFT optical-flow targets from m04d. Sole supervised aux loss in v12 (replaces
    # multi_task_probe which was disabled in pretrain_encoder.yaml; v11 confirmed
    # 15 retrieval tag dims gave flat motion-flow top1).
    ma_head, ma_lookup, ma_cfg = build_motion_aux_head_from_cfg(cfg, device)

    # Build mask generators
    mask_generators = build_mask_generators(cfg)
    print(f"Mask generators: {len(mask_generators)} "
          f"(blocks: {[m['num_blocks'] for m in cfg['mask']]})")

    # Compute epoch geometry
    # Train: --subset keys minus val keys. Val: --val-subset keys (pre-sampled via m00c).
    subset_keys = load_subset(args.subset) if args.subset else set()
    val_key_set = load_val_subset(args.val_subset)

    # iter19 (2026-07-05): the val subsample is done ONCE upstream by src/utils/val_repartition.py (invoked in
    # run_train.sh) — val_split.json is already a STRATIFIED ≤max_val_clips draw (motion-class balanced), and the
    # freed clips were moved into the test split. So there is NO per-module cap here anymore: the old
    # `sorted(val)[:N]` slice was a NON-stratified alphabetical prefix that biased best-ckpt selection (fixed via
    # the shared, single-source split per CLAUDE.md SHARED-DERIVATION). FAIL LOUD if a caller ever hands us an
    # oversized val — that means the repartition step was skipped, and silently slicing would re-introduce the bias.
    _val_cap = cfg["validation"]["max_val_clips"]
    if len(val_key_set) > _val_cap:
        raise RuntimeError(
            f"val_split has {len(val_key_set)} clips > validation.max_val_clips={_val_cap} — the val_repartition "
            f"step (run_train.sh, src/utils/val_repartition.py) did not run. Re-run it so val is a stratified "
            f"≤{_val_cap} draw; do NOT slice here (that re-introduces the sorted-prefix bias).")

    # Exclude val keys from training (no leakage)
    if subset_keys and val_key_set:
        overlap = subset_keys & val_key_set
        if overlap:
            print(f"Excluding {len(overlap)} val clips from training set")
            train_keys = subset_keys - val_key_set
        else:
            train_keys = subset_keys
    elif subset_keys:
        train_keys = subset_keys
    else:
        train_keys = set()

    # iter17 (2026-05-26): SANITY/POC clip-count is now governed by clip_pool_ratio[mode]
    # (configs/pipeline.yaml) applied in clip_splits.py — the --subset train_pool is ALREADY
    # ratio-scaled (FULL=all, POC/SANITY = the per-mode fraction, scaling with corpus size on
    # both eval_10k_local 10k AND full_local 115k). The old fixed in-trainer sanity_train_clips
    # cap was removed: it would override the ratio-scaled pool AND can't scale to 115k. val_key_set
    # stays the (ratio-scaled) val_split as loaded — no separate cap.

    # iter14 (2026-05-08): POC mode pool capping happens UPSTREAM via the shell
    # generating data/eval_10k_local/eval_10k_poc.json (first N keys of eval_10k.json) →
    # action_labels.json → train/val/test split files. By the time m09a reads
    # train_keys/val_key_set here, they're already proportionally sized
    # (a stratified_split per action_labels' probe_split[mode] ratio, from a ~500-clip pool). No
    # in-script POC cap needed — single source of truth = poc_total_clips yaml key.

    # Discover n_train: from subset, local manifest, or fail
    if train_keys:
        n_train = len(train_keys)
    else:
        # Full dataset: read clip count from local manifest
        local_data = cfg["data"]["local_data"]
        manifest_path = data_paths.corpus_manifest_path(local_data) if local_data else None
        if manifest_path and manifest_path.exists():
            manifest = json.load(open(manifest_path))
            # Corpus manifests vary across dataset versions (n / n_clips / total_clips).
            # Tolerate the schema variants but FAIL LOUD if none present (was a silent
            # .get()-chain → None → cryptic TypeError downstream).
            n_total = None
            for _ck in ("n", "n_clips", "total_clips"):
                if _ck in manifest:
                    n_total = manifest[_ck]
                    break
            if n_total is None:
                sys.exit(f"FATAL: corpus manifest {manifest_path} has no clip-count key "
                         f"(expected one of n / n_clips / total_clips).")
            n_train = n_total - len(val_key_set)
            print(f"Dataset size from manifest: {n_total:,} total, {n_train:,} train "
                  f"({len(val_key_set)} val excluded)")
        else:
            print("FATAL: Cannot determine dataset size.")
            print("Provide --subset <file> or --local-data <dir> with manifest.json")
            sys.exit(1)
    batch_size = cfg["optimization"]["batch_size"]
    max_epochs = cfg["optimization"]["max_epochs"]
    steps_per_epoch = max(1, n_train // batch_size)
    total_steps = steps_per_epoch * max_epochs

    # MFU (Model FLOPs Utilization) — real-time; peak measured on THIS GPU (dense BF16
    # GEMM), N counted at runtime, honest + 6N logged (utils.mfu_calculator, 2026-07-28).
    mfu_calc = build_calculator(
        forward_modules=[student, predictor],
        trainable_modules=[student, predictor],   # only requires_grad params -> N_train
        model_cfg=cfg["model"], num_frames=cfg["data"]["num_frames"],
        peak_flops=measured_peak_flops(get_pipeline_config(), device))
    print(f"[mfu] peak={mfu_calc.peak/1e12:.0f} TFLOPS(dense bf16) "
          f"N_fwd={mfu_calc.n_fwd/1e9:.2f}B N_train={mfu_calc.n_train/1e9:.3f}B "
          f"T={mfu_calc.seq_len} tok/clip", flush=True)
    saves_per_epoch = cfg["checkpoint"]["saves_per_epoch"]
    ckpt_interval = max(1, steps_per_epoch // saves_per_epoch)
    keep_last_n = cfg["checkpoint"]["keep_last_n"]
    # iter11 v3 (2026-04-26): val + ckpt share the SAME cadence
    # (`checkpoint.saves_per_epoch`). Removed redundant `validation.evals_per_epoch`.
    val_interval = ckpt_interval

    print(f"Train clips: {n_train:,} | Val clips: {len(val_key_set):,}")
    print(f"Epochs: {max_epochs} | Steps/epoch: {steps_per_epoch:,} | Total steps: {total_steps:,}")
    print(f"Checkpoint every {ckpt_interval} steps ({saves_per_epoch}x/epoch, keep last {keep_last_n})")
    print(f"Validation every {val_interval} steps ({saves_per_epoch}x/epoch, {len(val_key_set)} val clips)")
    # iter18 (2026-06-06): wall-clock save gate — PyTorch Lightning
    # ModelCheckpoint(train_time_interval) semantics (WEBSEARCH 2026-06-06).
    # Backstops the step-based ckpt_interval above: when a loaded box stretches
    # steps so the interval lands > timed_save_interval_s apart, ckpt_latest
    # still saves every interval → a kill/crash loses ≤ the interval.
    timed_gate = TimedSaveGate(
        get_pipeline_config()["checkpointing"]["timed_save_interval_s"])

    # Optimizer & scheduler (cosine over total_steps)
    optimizer = build_optimizer(student, predictor, cfg["optimization"])
    # Multi-task head gets its own param group at base_lr × head_lr_multiplier.
    # Must run AFTER build_optimizer so 8-bit/paged AdamW machinery is intact.
    attach_head_to_optimizer(optimizer, mt_head, mt_cfg, cfg["optimization"]["lr"])
    # iter13 v12: motion_aux head gets its own param group too (independent
    # head_lr_multiplier from multi_task — both default to 10×).
    attach_motion_aux_to_optimizer(optimizer, ma_head, ma_cfg, cfg["optimization"]["lr"])
    scheduler = build_scheduler(optimizer, cfg["optimization"], total_steps)
    mp_cfg = cfg["mixed_precision"]
    use_scaler = mp_cfg["enabled"] and mp_cfg["dtype"] == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Resume from checkpoint
    start_step = 0
    # iter18 (2026-06-05): best-ckpt selection by yaml `probe.best_ckpt_metric`
    # (future_l1, lower=better — the paper's temporal headline; was probe_top1
    # from iter13 v11, the one heatmap metric where surgery always ties vanilla).
    # Direction-aware init so the first non-NaN probe always wins.
    best_ckpt_metric = cfg["probe"]["best_ckpt_metric"]
    best_metric_higher = BEST_METRIC_DIRECTION[best_ckpt_metric]
    best_sel_score = -float("inf") if best_metric_higher else float("inf")
    ckpt_path = output_dir / f"{CHECKPOINT_PREFIX}{artifact('ckpt_latest_suffix')}"
    if ckpt_path.exists():
        # `best_metric` slot in the ckpt stores best_sel_score (probe.best_ckpt_metric).
        start_step, best_sel_score = load_training_checkpoint(
            ckpt_path, student, teacher, predictor, optimizer, scheduler, scaler)
        print(f"Resumed from step {start_step}, best {best_ckpt_metric}: {best_sel_score:.4f}")

    # ── Collect val clips into memory (from --val-subset, once before training) ──
    val_batches = []
    val_collected_keys = []

    if val_key_set:
        print(f"\nCollecting {len(val_key_set)} val clips into memory...")
        _val_tmp = tempfile.mkdtemp(prefix="m09a_val_")
        # --val-local-data is required=True (add_m09_common_args require_val_data=True)
        # → always present; no fallback to --local-data. Read directly (fail loud on typo).
        val_local = args.val_local_data
        _val_ds = _create_stream(0, local_data=val_local)
        _val_batch_buf = []
        for _ex in _val_ds:
            _ck = get_clip_key(_ex)
            if _ck not in val_key_set:
                continue
            _mp4 = _ex.get("mp4", b"")
            _mp4b = _mp4["bytes"] if isinstance(_mp4, dict) else _mp4
            if not _mp4b:
                continue
            _vt = decode_video_bytes(_mp4b, _val_tmp, _ck, cfg["data"]["num_frames"])
            if _vt is None:
                continue
            _aug = augment_clip_consistent(_vt, cfg["augmentation"], cfg["data"]["crop_size"])
            _val_batch_buf.append(_aug)
            val_collected_keys.append(_ck)
            if len(_val_batch_buf) >= batch_size:
                _batch = torch.stack(_val_batch_buf, dim=0).permute(0, 2, 1, 3, 4)
                val_batches.append(_batch)
                _val_batch_buf = []
            if len(val_collected_keys) >= len(val_key_set):
                break
        if _val_batch_buf:
            _batch = torch.stack(_val_batch_buf, dim=0).permute(0, 2, 1, 3, 4)
            val_batches.append(_batch)
        shutil.rmtree(_val_tmp, ignore_errors=True)
        print(f"Val clips collected: {len(val_collected_keys)} in {len(val_batches)} batches")
        if len(val_collected_keys) < len(val_key_set):
            pct = len(val_collected_keys) / len(val_key_set) * 100
            # SANITY validates code paths only — partial val coverage is fine. Skip
            # the auto-download (which requires --master-tags that this caller
            # doesn't have) and proceed with whatever val clips were collected.
            if args.SANITY:
                print(f"  [SANITY] Only {len(val_collected_keys)}/{len(val_key_set)} val clips ({pct:.0f}%) — proceeding (SANITY = code-path validation, not metric quality)")
            elif len(val_collected_keys) >= _MIN_VAL_CLIPS:
                print(f"  WARN: Only {len(val_collected_keys)}/{len(val_key_set)} val clips ({pct:.0f}%) — proceeding with partial coverage (>=5 clips ok for val_jepa)")
            else:
                print(f"WARNING: Only {len(val_collected_keys)}/{len(val_key_set)} val clips ({pct:.0f}%). Auto-downloading...")
                subprocess.run([sys.executable, "-u", "src/m00d_download_subset.py",
                               "--FULL", "--subset", args.val_subset, "--no-wandb"], check=True)
                # Retry collection with fresh data — ONLY after auto-download (which
                # may have fetched the missing clips). Skipped when SANITY bypass or
                # >=5-clips bypass fired above (those already have usable val_batches).
                val_batches = []
                val_collected_keys = []
                _val_tmp = tempfile.mkdtemp(prefix="m09a_val_retry_")
                _val_ds = _create_stream(0, local_data=val_local)
                _val_batch_buf = []
                for _ex in _val_ds:
                    _ck = get_clip_key(_ex)
                    if _ck not in val_key_set:
                        continue
                    _mp4 = _ex.get("mp4", b"")
                    _mp4b = _mp4["bytes"] if isinstance(_mp4, dict) else _mp4
                    if not _mp4b:
                        continue
                    _vt = decode_video_bytes(_mp4b, _val_tmp, _ck, cfg["data"]["num_frames"])
                    if _vt is None:
                        continue
                    _aug = augment_clip_consistent(_vt, cfg["augmentation"], cfg["data"]["crop_size"])
                    _val_batch_buf.append(_aug)
                    val_collected_keys.append(_ck)
                    if len(_val_batch_buf) >= batch_size:
                        _batch = torch.stack(_val_batch_buf, dim=0).permute(0, 2, 1, 3, 4)
                        val_batches.append(_batch)
                        _val_batch_buf = []
                    if len(val_collected_keys) >= len(val_key_set):
                        break
                if _val_batch_buf:
                    _batch = torch.stack(_val_batch_buf, dim=0).permute(0, 2, 1, 3, 4)
                    val_batches.append(_batch)
                shutil.rmtree(_val_tmp, ignore_errors=True)
                print(f"Val clips collected (retry): {len(val_collected_keys)} in {len(val_batches)} batches")
    else:
        # --val-subset is required=True (CLAUDE.md no-default rule), so val_key_set
        # being empty means the JSON file itself was empty — degenerate, FAIL LOUD.
        print(f"FATAL: --val-subset {args.val_subset} loaded but val_key_set is empty.")
        sys.exit(1)

    # ── Mid-training probe init (iter13 backport from m09c) ─────────────
    # Pre-decode probe clips ONCE so subsequent run_probe_acc_eval calls only
    # do GPU forwards (~10-30 s/eval). Skipped when cfg.probe.enabled=False
    # (SANITY mode auto-disables — n=21 too small for stable BCa CI).
    probe_clips, probe_labels = None, None
    probe_history = []
    probe_history_path = output_dir / "probe_history.jsonl"
    # iter13 Task #19: per-validation block-drift diagnostic. Each entry is
    # {"step", "rel_l2_per_block": [n_blocks], "freeze_below": int}. Plot
    # rendered every val cycle to m09_block_drift.{png,pdf} → catches the
    # uniform-noise pathology (all 48 blocks at ~1e-5) in 1 min instead of 5 h.
    block_drift_history = []

    # iter13 (2026-05-05): per-STEP block_drift_mean uses the SAME metric as
    # per-val block_drift_mean — `mean_i(‖Δθ_block_i‖ / ‖θ₀_block_i‖)` over the
    # 48 transformer blocks. Calls utils.plots.compute_block_drift each step.
    # Earlier (same-day) we used a cheap global rel_l2 proxy
    # (`sqrt(loss_drift / lambda / theta_init_l2_sq)`) — that worked but gave
    # NUMERICALLY DIFFERENT values from the val-cycle metric, causing user
    # confusion when drift_table.py merged both sources. Now both per-step and
    # per-val records carry identical-semantics block_drift_mean. Cost: ~100 ms
    # per step (588 named_parameters × .cpu() + norm + reduction). Total run
    # overhead: ~100ms × 1085 ≈ 1.8 min on a 7-h run = 0.4%.
    from utils.plots import compute_block_drift  # local import: avoid circular
    # iter14 (2026-05-08): early-stop is top@1 plateau ONLY. val_jepa
    # plateau_state retired alongside its detector.
    best_state = {"val_loss": float("inf"), "step": -1, "probe_acc": -1.0}
    kill_state = {"triggered": False, "reason": None}
    top1_plateau_state = {"recent_top1": []}
    # iter14 recipe-v2 (2026-05-09): cfg[key] strict access (CLAUDE.md "no DEFAULT").
    # Missing probe block → no probe (acceptable). Present block missing "enabled" → FATAL.
    _probe_block = cfg["probe"] if "probe" in cfg else None
    if _probe_block is not None and "enabled" not in _probe_block:
        print("❌ FATAL [probe]: cfg['probe'] block present but missing 'enabled' key. "
              "Set `enabled: true` or `enabled: false` explicitly in yaml.", file=sys.stderr)
        sys.exit(3)
    if _probe_block is not None and _probe_block["enabled"]:
        probe_cfg = cfg["probe"]
        action_labels_path = (args.probe_action_labels or
                              str(Path(probe_cfg["subset"]).parent / artifact("action_labels")))
        if not Path(action_labels_path).exists():
            # iter14 recipe-v2 (2026-05-09): FAIL LOUD per CLAUDE.md. Probe
            # top-1 is the paper-grade metric — silent val_jepa-only fallback
            # produces JSONL rows with null `probe_top1`, breaking downstream
            # plots and analysis. Fix the missing labels, don't run blind.
            print(f"❌ FATAL [probe]: action_labels.json not found at {action_labels_path}", file=sys.stderr)
            print("   probe.enabled=true requires action_labels.json — top-1 accuracy is paper-grade,", file=sys.stderr)
            print("   not optional telemetry. To run without probe, set yaml `probe.enabled: false`.", file=sys.stderr)
            print("   To regenerate labels: python -u src/m04e_action_labels.py --<MODE> ...", file=sys.stderr)
            sys.exit(3)
        probe_labels = load_action_labels(Path(action_labels_path))
        try:
            # iter18 (2026-06-06) probe-leak fix: probe the HELD-OUT val split
            # (same pool as the m09c-family), NOT probe_cfg["subset"]. The old
            # path probed a 1000-subsample of action_labels.json — ~77% of which
            # were m09a's OWN train clips — and the probe is the best-ckpt
            # selection metric (future_l1). subset_keys_override skips the JSON
            # load; train_pool_keys arms the [probe-leak guard].
            print(f"  [probe] decoding {len(val_key_set)} held-out val clips "
                  f"({args.val_subset}) ...", flush=True)
            probe_clips = build_probe_clips(
                probe_subset_path=probe_cfg["subset"],
                probe_local_data=probe_cfg["local_data"],
                probe_tags_path=probe_cfg["tags_path"],
                num_frames=cfg["data"]["num_frames"],
                crop_size=cfg["model"]["crop_size"],
                subset_keys_override=val_key_set,
                max_clips=cfg["monitoring"]["knn_probe_clips"],   # cap N to avoid /dev/shm overflow
                train_pool_keys=train_keys,
            )
            print(f"  [probe] decoded {len(probe_clips)} clips ({len(probe_labels)} have action labels)", flush=True)
        except Exception as _probe_build_err:
            # iter13 (2026-05-05): per CLAUDE.md FAIL HARD — no WARN-without-exit.
            # Mid-train probe is research signal (top1 trajectory across val cycles),
            # not optional telemetry. Re-raise so the run aborts and the bug gets fixed.
            print(f"  [probe] FATAL: build_probe_clips failed: {_probe_build_err}", flush=True)
            print("  [probe] traceback follows; aborting per CLAUDE.md FAIL HARD:", flush=True)
            raise

    # Data stream (producer loops over epochs automatically)
    q = queue.Queue(maxsize=PREFETCH_QUEUE_SIZE)
    stop_event = threading.Event()
    prod = threading.Thread(
        target=producer_thread,
        args=(cfg, q, stop_event, train_keys, start_step),
        daemon=True,
    )
    prod.start()

    # WandB — include lambda in run name for ablation comparison
    mode = "SANITY" if args.SANITY else ("POC" if args.POC else "FULL")
    lam_val = cfg["drift_control"]["lambda_reg"]
    lam_tag = f"_lambda{f'{lam_val:g}'.replace('.', '_')}"
    wb_run = init_wandb("m09a", f"{mode}{lam_tag}", config=cfg, enabled=not args.no_wandb)

    # Training config
    ema_momentum = cfg["optimization"]["ema_momentum"]
    loss_exp = cfg["optimization"]["loss_exp"]
    drift_cfg = cfg["drift_control"]
    # Supported mixed-precision dtypes (whitelist mirrors base_optimization.yaml
    # mixed_precision.dtype). KeyError = fail loud on a bad/typo'd dtype string —
    # no getattr, no silent fallback. Unified across m09a1/a2/c1/c2.
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[mp_cfg["dtype"]]

    pbar = make_pbar(total=total_steps, initial=start_step,
                     desc="m09a1_pretrain_encoder", unit="step")

    # JSONL loss log — crash-safe (fsync after every write, survives OOM/SIGKILL)
    # Each line is a self-contained JSON record. Partial last line = only that step lost.
    jsonl_path = output_dir / "loss_log.jsonl"
    jsonl_file = open(jsonl_path, "a")

    def _log_step(record: dict):
        """Write one JSON record + flush + fsync (Detectron2 pattern)."""
        jsonl_file.write(json.dumps(record) + "\n")
        jsonl_file.flush()
        os.fsync(jsonl_file.fileno())

    # Also keep CSV for backward compat (plots, wandb upload)
    csv_path = output_dir / artifact("loss_log_csv")
    csv_exists = csv_path.exists()
    csv_file = open(csv_path, "a", newline="")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(["step", "epoch", "loss_jepa", "loss_drift", "loss_total",
                             "lr", "grad_norm", "throughput", "val_loss"])
        csv_file.flush()

    # Windowed throughput
    window_start = time.time()
    window_steps = 0
    running_loss = 0.0

    print(f"\n=== Training: {start_step} → {total_steps} steps ({max_epochs} epochs) ===")
    print(f"Batch size: {batch_size}")
    print(f"Grad checkpointing: {cfg['model']['use_activation_checkpointing']}")
    print(f"Mixed precision: {mp_cfg['dtype']}")
    print(f"EMA momentum: {ema_momentum}")
    print(f"Drift control: lambda={drift_cfg['lambda_reg'] if drift_cfg['enabled'] else 0}")
    print(f"Loss log: {csv_path}")

    # AdaptiveBatchSizer for gradient accumulation (#48). Effective BS stays = batch_size
    # (preserves optimizer dynamics: Adam momentum, LR scaling, weight decay scheduling),
    # but each forward+backward runs on a micro-batch sized by VRAM availability. Sub-batches
    # accumulate gradients before a single optimizer step. All 3 sizer params from yaml.
    _gpu_cfg = get_pipeline_config()["gpu"]
    train_sizer = AdaptiveBatchSizer(
        initial_size=min(_gpu_cfg["training_initial_bs"], batch_size),
        min_size=1, max_size=batch_size,
        memory_cap=_gpu_cfg["gpu_memory_target"])
    print(f"AdaptiveBatchSizer (training, grad-accum): start={train_sizer.size}, "
          f"max={batch_size} (= effective BS), target VRAM={_gpu_cfg['gpu_memory_target']:.0%}")

    # Danger zone #1 fix: local NaN-strike counter (was main._nan_strikes in m09_pretrain.py).
    nan_strikes = 0

    # Pre-init loss locals — they'd otherwise be UnboundLocalError if 0
    # successful steps complete before the train loop exits (SANITY OOM
    # retry path can do this; see probe_pretrain_sanity_v3.log crash).
    jepa_val = drift_val = total_val = masked_val = context_val = 0.0
    lr_val = cfg["optimization"]["lr"]
    gn_val = 0.0
    mt_loss_val = 0.0

    step = start_step
    # Per-epoch memory hygiene — clears fragmented blocks accumulated across steps.
    # Paired with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True env at shell level (#47).
    _last_epoch_cleared = -1
    try:
        for step in range(start_step, total_steps):
            epoch = step // steps_per_epoch
            epoch_step = step % steps_per_epoch
            if epoch != _last_epoch_cleared:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                _last_epoch_cleared = epoch

            # Get batch from producer
            try:
                msg_type, batch_clips, batch_keys = q.get(timeout=600)
            except queue.Empty:
                print(f"Producer timeout at step {step}/{total_steps}. "
                      f"GPU idle for 10 min — saving checkpoint and stopping gracefully.")
                break
            if msg_type == "error":
                print(f"FATAL: Producer stream failed at step {step}/{total_steps}. "
                      f"Data source unreachable after {MAX_STREAM_RETRIES} retries.")
                print("  Checkpoint saved. Check network/disk and resume.")
                sys.exit(1)
            if msg_type == "done":
                pct_done = (step + 1) / total_steps * 100
                if pct_done < _DATA_EXHAUST_WARN_PCT:
                    print(f"\n  Data exhausted at step {step}/{total_steps} ({pct_done:.0f}%). "
                          f"Training {100-pct_done:.0f}% incomplete — finishing with available data.")
                else:
                    print(f"\nData exhausted at step {step}/{total_steps} ({pct_done:.0f}%).")
                break

            batch_clips = batch_clips.to(device)
            actual_bs = batch_clips.shape[0]

            # Generate masks
            all_masks_enc, all_masks_pred = [], []
            for mg in mask_generators:
                m_enc, m_pred = mg(actual_bs)
                all_masks_enc.append(m_enc.to(device))
                all_masks_pred.append(m_pred.to(device))

            # Adaptive grad-accumulation forward+backward (#48). Replaces the inline
            # forward/backward block — same semantics (loss-scaled by micro/macro ratio so
            # accumulated gradient is bit-equivalent to a single full-batch step), but the
            # micro-batch is sized by AdaptiveBatchSizer to track VRAM target.
            #
            # Bug B fix (iter13, mirrors m09c #55): retry the SAME macro on OOM
            # rather than `continue` to the next step. The old `continue` advanced
            # the for-loop iterator → SANITY total_steps=1 exited the loop with 0
            # successful steps → exported untrained Meta weights silently
            # (probe_pretrain_sanity_v3.log:60). The while-loop here halves the
            # sub-batch via sizer.on_oom() (fired inside the helper) and retries
            # at the new size until success OR sub-batch hits min — at which point
            # we fail-hard with the standard #55 mitigation hint.
            step_succeeded = False
            while not step_succeeded:
                try:
                    (jepa_val, masked_val, context_val, drift_val,
                     _infonce_val, _tcc_val,
                     _uw_w_jepa, _uw_w_infonce, _uw_w_tcc) = _train_step_grad_accum(
                        student, teacher, predictor, batch_clips,
                        all_masks_enc, all_masks_pred,
                        cfg, dtype, mp_cfg, scaler, train_sizer, loss_exp,
                        init_params=init_params, drift_cfg=drift_cfg,
                        loss_cfg=cfg["optimization"]["loss"], uw=None)
                    step_succeeded = True
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad()  # discard partial grads from incomplete macro
                    # Force release of fragmented memory between retries (probe_pretrain_sanity_v4.log
                    # bug: orphan tensors from the failed forward stayed allocated, so each
                    # successive sub-batch shrink started with LESS free VRAM than the previous
                    # → eventually OOM at sub-batch=1 even though sub-batch=1 forward should fit).
                    # gc.collect() releases Python references; empty_cache() returns blocks to
                    # the CUDA driver. Without these, ~3 OOMs of orphan memory accumulated.
                    gc.collect()
                    torch.cuda.empty_cache()
                    if train_sizer.size <= train_sizer.min_size:
                        raise RuntimeError(
                            f"m09a step {step}: OOM persists at minimum sub-batch="
                            f"{train_sizer.size}. GPU memory budget cannot fit V-JEPA "
                            f"ViT-G + AdamW state. Gold-standard mitigations: (1) gradient "
                            f"checkpointing on transformer blocks, (2) bitsandbytes AdamW8bit, "
                            f"(3) move pretrain to FULL hardware (96GB). See errors_N_fixes.md #55."
                        ) from None
                    print(f"  OOM at step {step}: sub-batch shrunk to "
                          f"{train_sizer.size}, retrying SAME macro")

            # Multi-task forward+backward (no-op when mt_head is None — returns 0.0).
            # Accumulates onto the same param.grad buffer as the JEPA grads
            # → single optimizer.step() below consumes both losses.
            try:
                mt_loss_val, mt_per_dim = run_multi_task_step(
                    student, mt_head, mt_cfg, mt_labels_by_clip, mt_dims_spec,
                    batch_clips, batch_keys, scaler, mp_cfg, dtype, device)
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad()
                print(f"  OOM at step {step} (multi-task forward): macro discarded, retrying")
                torch.cuda.empty_cache()
                continue

            # iter13 v12: motion_aux forward+backward (no-op when ma_head is None — returns 0.0).
            # Same param.grad accumulation pattern → optimizer.step() consumes
            # JEPA + multi_task + motion_aux gradients in one update.
            try:
                ma_loss_val, ma_per_branch = run_motion_aux_step(
                    student, ma_head, ma_cfg, ma_lookup,
                    batch_clips, batch_keys, scaler, mp_cfg, dtype, device)
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad()
                print(f"  OOM at step {step} (motion_aux forward): macro discarded, retrying")
                torch.cuda.empty_cache()
                continue

            # iter14 (2026-05-08): canonical total via shared utils.training.compute_total_loss
            # — fixes pre-iter14 m09a bug where motion_aux contribution was silently dropped from
            # total_val (the `if mt_head:` branch only added mt, never ma). Now mirrors val_total
            # at training.py:939 exactly. mt_loss_val / ma_loss_val are 0.0 when head is None
            # (run_*_step's documented no-op return).
            total_val = compute_total_loss(
                jepa=jepa_val, drift=drift_val,
                mt=mt_loss_val, mt_cfg=mt_cfg if mt_head is not None else None,
                ma=ma_loss_val, ma_cfg=ma_cfg if ma_head is not None else None)

            # Single optimizer step per macro batch — preserves effective BS = batch_size
            scaler.unscale_(optimizer)
            _clip_params = list(student.parameters()) + list(predictor.parameters())
            if mt_head is not None:
                _clip_params += list(mt_head.parameters())
            grad_norm = torch.nn.utils.clip_grad_norm_(
                _clip_params, cfg["optimization"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
            update_weight_decay(optimizer, cfg["optimization"], step, total_steps)

            # EMA teacher update
            update_teacher_ema(student, teacher, ema_momentum)

            # Periodic GC (every 50 steps, matches Meta's sync_gc pattern)
            if step % cfg["optimization"]["gc_interval"] == 0:
                gc.collect()

            # Per-step logging + NaN/Inf guard. jepa_val/masked_val/context_val/drift_val/
            # total_val already populated by _train_step_grad_accum (#48) — they are the
            # macro-batch mean losses (weighted sum across micro-batches).
            lr_val = scheduler.get_last_lr()[0]
            gn_val = grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm

            if math.isnan(jepa_val) or math.isinf(jepa_val):
                nan_strikes += 1
                print(f"  NaN/Inf loss at step {step} (strike {nan_strikes}/3). "
                      f"GradScaler will auto-adjust.")
                if nan_strikes >= cfg["optimization"]["nan_tolerance"]:
                    print("FATAL: 3 consecutive NaN/Inf losses. Model diverged.")
                    print("  Debug: check loss_log.csv for divergence point.")
                    sys.exit(1)
            else:
                nan_strikes = 0  # reset on valid loss

            if math.isnan(gn_val) or math.isinf(gn_val):
                print(f"  Gradient norm {gn_val} at step {step} — GradScaler auto-skipped this step.")

            running_loss += total_val
            window_steps += 1
            now = time.time()
            window_elapsed = now - window_start
            throughput = window_steps / window_elapsed if window_elapsed > 0 else 0
            mfu_rep = mfu_calc.report(   # real-time MFU: honest + 6N + tokens/sec
                mfu_calc.tokens_per_sec_from_steps(throughput, batch_size), "train")

            # iter13 (2026-05-05): per-step block_drift_mean — IDENTICAL metric
            # to per-val (utils.training.track_block_drift_at_val). Both compute
            # `mean_i(‖Δθ_block_i‖ / ‖θ₀_block_i‖)`. Earlier same-day we used a
            # cheap global rel_l2 proxy — fast but numerically different, causing
            # drift_table.py to mix two metrics under one column. Now unified.
            drift_per_block = compute_block_drift(student, init_params)
            block_drift_mean = (float(sum(drift_per_block) / len(drift_per_block))
                                if drift_per_block else 0.0)
            step_record = {
                "step": step, "epoch": epoch,
                "stage": "single",   # iter18 H3: schema parity with m09c (plots read strict)
                "loss_jepa": round(jepa_val, 6),
                "loss_masked": round(masked_val, 6),
                "loss_context": round(context_val, 6),
                "loss_drift": round(drift_val, 6),
                "loss_total": round(total_val, 6), "lr": lr_val,
                "grad_norm": round(gn_val, 4), "throughput": round(throughput, 2),
                "block_drift_mean": round(block_drift_mean, 8),
                **mfu_rep,   # mfu (honest), mfu_6n, tokens_per_sec
            }
            if mt_head is not None:
                step_record["loss_multi_task"] = round(mt_loss_val, 6)
                step_record["loss_multi_task_per_dim"] = {
                    d: round(v, 6) for d, v in mt_per_dim.items()}
            # iter13 v12: motion_aux per-step logging (CE + MSE branches, n_kept).
            if ma_head is not None:
                step_record["loss_motion_aux"]     = round(ma_loss_val, 6)
                step_record["loss_motion_aux_ce"]  = round(ma_per_branch["ce"], 6)
                step_record["loss_motion_aux_mse"] = round(ma_per_branch["mse"], 6)
                step_record["motion_aux_n_kept"]   = ma_per_branch["n_kept"]
            _log_step(step_record)  # JSONL: crash-safe (fsync per write)

            csv_writer.writerow([step, epoch, f"{jepa_val:.6f}", f"{drift_val:.6f}",
                                 f"{total_val:.6f}", f"{lr_val:.2e}",
                                 f"{gn_val:.4f}", f"{throughput:.2f}", ""])
            if step % 10 == 0:
                csv_file.flush()

            wb_metrics = {
                "loss/jepa": jepa_val,
                "loss/masked": masked_val,
                "loss/context": context_val,
                "loss/drift": drift_val,
                "loss/total": total_val,
                "lr": lr_val,
                "grad_norm": gn_val,
                "epoch": epoch,
                "throughput_steps_per_s": throughput,
                "mfu": mfu_rep["mfu"], "mfu_6n": mfu_rep["mfu_6n"],
                "tokens_per_s": mfu_rep["tokens_per_sec"],
            }
            if mt_head is not None:
                wb_metrics["loss/multi_task"] = mt_loss_val
                for d, v in mt_per_dim.items():
                    wb_metrics[f"loss/multi_task/{d}"] = v
            # iter13 v12: motion_aux wandb metrics.
            if ma_head is not None:
                wb_metrics["loss/motion_aux"]     = ma_loss_val
                wb_metrics["loss/motion_aux/ce"]  = ma_per_branch["ce"]
                wb_metrics["loss/motion_aux/mse"] = ma_per_branch["mse"]
            log_metrics(wb_run, wb_metrics, step=step)

            if window_elapsed >= _RATE_WINDOW_S:
                pbar.set_postfix_str(
                    f"E{epoch} loss={running_loss/window_steps:.4f} "
                    f"drift={drift_val:.4f} "
                    f"lr={lr_val:.2e} "
                    f"grad={gn_val:.2f} "
                    f"{throughput:.2f} step/s "
                    f"mfu={mfu_rep['mfu']:.3f}")
                window_start = now
                window_steps = 0
                running_loss = 0.0

            pbar.update(1)

            # Periodic checkpoint (every ckpt_interval steps)
            if (step + 1) % ckpt_interval == 0:
                pct = (epoch_step + 1) / steps_per_epoch * 100
                print(f"\n--- Checkpoint at {pct:.0f}% of epoch {epoch + 1} (step {step + 1}) ---")
                save_training_checkpoint(
                    output_dir / f"{CHECKPOINT_PREFIX}_step{step+1}.pt",
                    student, teacher, predictor, optimizer, scheduler, scaler,
                    step + 1, best_sel_score, full=False)
                save_training_checkpoint(
                    ckpt_path, student, teacher, predictor, optimizer, scheduler,
                    scaler, step + 1, best_sel_score, full=cfg["checkpoint"]["full_resume_anchor"])
                cleanup_old_checkpoints(output_dir, prefix=CHECKPOINT_PREFIX,
                                        keep_n=keep_last_n)
                timed_gate.mark()

            # iter18 (2026-06-06): wall-clock anchor (Lightning train_time_interval
            # semantics) — backstops the step-based ckpt_interval when a loaded box
            # stretches steps past timed_save_interval_s. Same artifact + the
            # existing load_training_checkpoint resume path above.
            if timed_gate.due():
                save_training_checkpoint(
                    ckpt_path, student, teacher, predictor, optimizer, scheduler,
                    scaler, step + 1, best_sel_score, full=cfg["checkpoint"]["full_resume_anchor"])
                timed_gate.mark()
                print(f"  [timed-ckpt] {ckpt_path.name} @ step {step + 1} — wall-clock anchor",
                      flush=True)

            # Periodic validation (every val_interval steps)
            if (step + 1) % val_interval == 0 and val_batches:
                pct = (epoch_step + 1) / steps_per_epoch * 100
                # iter13 (2026-05-05): run_validation now returns dict with
                # all 4 losses (jepa + multi_task + drift + total). Backward-
                # compat: pull `val_loss = result["jepa"]` for downstream
                # kill-switch / best-ckpt / plateau (which expect a scalar).
                # New fields land in probe_record (see end-of-val block).
                # iter13 v13 FIX-5 (2026-05-07): pass ma_head + ma_lookup + ma_cfg
                # so val_motion_aux_loss is computed alongside mt + drift —
                # closes the asymmetry where motion_aux trained invisibly at val time.
                val_result = run_validation(
                    student, teacher, predictor, mask_generators,
                    val_batches, cfg, device, step + 1,
                    val_keys=val_collected_keys,
                    mt_head=mt_head, mt_dims_spec=mt_dims_spec,
                    mt_labels_by_clip=mt_labels_by_clip, mt_cfg=mt_cfg,
                    init_params=init_params, drift_cfg=drift_cfg,
                    ma_head=ma_head, ma_lookup=ma_lookup, ma_cfg=ma_cfg)
                val_loss = val_result["jepa"]
                log_metrics(wb_run, {
                    "val/jepa_loss":       val_result["jepa"],
                    "val/multi_task_loss": val_result["multi_task"],
                    "val/motion_aux_loss": val_result["motion_aux"],
                    "val/drift_loss":      val_result["drift"],
                    "val/total_loss":      val_result["total"],
                    "val/epoch_pct":       pct,
                }, step=step)

                # Write all 5 val losses to JSONL (crash-safe) + CSV (legacy: jepa only).
                _log_step({"step": step, "epoch": epoch,
                           "val_loss":            round(val_result["jepa"], 6),
                           "val_multi_task_loss": round(val_result["multi_task"], 6),
                           "val_motion_aux_loss": round(val_result["motion_aux"], 6),
                           "val_drift_loss":      round(val_result["drift"], 8),
                           "val_total_loss":      round(val_result["total"], 6),
                           "epoch_pct": round(pct, 1)})
                csv_writer.writerow([step, epoch, "", "", "",
                                     "", "", "", f"{val_loss:.6f}"])
                csv_file.flush()

                # Live training plots (regenerate on each validation)
                try:
                    plot_training_curves(
                        runs=[{"csv_path": str(csv_path),
                               "label": f"V-JEPA 2.0 (\u03bb={drift_cfg['lambda_reg']})",
                               "color": "blue",
                               "batch_size": batch_size}],
                        output_dir=str(output_dir),
                        title_prefix=f"{n_train:,} clips × {max_epochs} ep × BS={batch_size} × LR={cfg['optimization']['lr']:.1e} ({total_steps:,} steps)\n",
                        file_prefix="m09a",
                    )
                except Exception as e:
                    # iter13 (2026-05-05): per CLAUDE.md FAIL HARD — no silent
                    # except: pass. Plot failures often hide real bugs (mismatched
                    # CSV schema, missing column). Surface and abort.
                    print(f"  [plot] FATAL: training_curves render failed: {e}", flush=True)
                    print("  [plot] traceback follows; aborting per CLAUDE.md FAIL HARD:", flush=True)
                    raise

                # iter13: 4-loss decomposition (jepa | drift | multi_task | total) on
                # one image — total_loss BOLD shows which component drives the optimizer.
                # Critical for diagnosing the "multi-task dominates" pattern visible in
                # FULL training where jepa-L1 saturates but mt-loss drives total drop.
                try:
                    plot_combined_losses(
                        jsonl_path=output_dir / "loss_log.jsonl",
                        output_dir=output_dir,
                        title_prefix=f"m09a · LR={cfg['optimization']['lr']:.1e} · ",
                        file_prefix="m09a",
                    )
                except Exception as e:
                    # iter13 (2026-05-05): per CLAUDE.md FAIL HARD.
                    print(f"  [plot] FATAL: combined-loss render failed: {e}", flush=True)
                    print("  [plot] traceback follows; aborting per CLAUDE.md FAIL HARD:", flush=True)
                    raise

                # ── Mid-training m06d trio (top-1 + motion-cos + future-L1) ──
                # iter13 Task #11: replaces the iter11 kNN-centroid action probe.
                # Single shared encoder forward emits all 3 metrics (~25% cheaper
                # than running probe_action+probe_motion_cos+probe_future_mse
                # separately). Trajectory uses VAL split; paper-final m06d uses
                # TEST split (different N, different absolute numbers — by design).
                probe_record = {"step": step, "epoch": epoch,
                                "val_jepa_loss":       round(val_result["jepa"], 6),
                                "val_multi_task_loss": round(val_result["multi_task"], 6),
                                "val_motion_aux_loss": round(val_result["motion_aux"], 6),
                                "val_drift_loss":      round(val_result["drift"], 8),
                                "val_total_loss":      round(val_result["total"], 6),
                                "epoch_pct": round(pct, 1)}
                if probe_clips is not None and probe_labels:
                    # D3 fix (2026-05-16): symmetric head-vs-encoder semantics —
                    # encoder cell's trio now ALSO consumes motion_aux head augment
                    # so its top1/motion_cos use the same feature schema as head
                    # cells. Without this, head-vs-encoder paired-Δ comparison at
                    # training time would be asymmetric (head augmented, encoder not).
                    run_trio_at_val(
                        student, predictor, probe_clips, probe_labels,
                        mask_gen=mask_generators[0], cfg=cfg, device=device,
                        step=step, wb_run=wb_run, probe_record=probe_record,
                        motion_aux_head=ma_head,        # D3 fix
                        # iter15 D15 (2026-05-16): encoder cell — encoder weights
                        # change every step → probe-trio outputs are NOT cacheable.
                        # Explicit no-cache documents the architectural impossibility
                        # (NOT a rationalization — encoder cells genuinely cannot
                        # reuse cached forward results). See src/CLAUDE.md
                        # "NO RATIONALIZING" → TRUE-impossibility carve-out.
                        encoder_cache=None,
                        encoder_frozen=False)

                # iter13 Task #19: per-block drift diagnostic. Catches the
                # v5+v6+v7 "uniform ~1e-5 across all 48 blocks" pathology in
                # 1 min instead of 5 h of waiting on downstream metrics.
                _freeze_below = (cfg["layer_freeze"]["freeze_below"]
                                 if cfg["layer_freeze"]["enabled"] else 0)
                track_block_drift_at_val(
                    student, init_params, freeze_below=_freeze_below,
                    block_drift_history=block_drift_history,
                    output_dir=output_dir, step=step,
                    probe_record=probe_record,
                    title_prefix=f"m09a step={step} · ",
                    file_prefix="m09a")

                probe_history.append(probe_record)
                with open(probe_history_path, "a") as ph_f:
                    ph_f.write(json.dumps(probe_record) + "\n")
                    ph_f.flush()
                    os.fsync(ph_f.fileno())

                # iter13 Task #25: use shared update_best_state_on_score helper
                # so m09a + m09c share identical best-ckpt selection plumbing.
                # iter18 (2026-06-05): selection by yaml `probe.best_ckpt_metric`
                # (future_l1 — paper temporal headline; was probe_top1 from iter13
                # v11, the one heatmap metric where surgery always ties vanilla).
                # FAIL LOUD: probe_record[...] — run_trio_at_val populates or raises.
                probe_top1_for_best = probe_record["probe_top1"]
                improved_state = update_best_state_on_score(
                    best_state, probe_record[best_ckpt_metric],
                    score_key=best_ckpt_metric,
                    higher_is_better=best_metric_higher, step=step)
                if improved_state:
                    # iter18 H3: unified key "top1" (matches m09c _save_best +
                    # plots.py strict read) — was "probe_top1" bridge.
                    best_state["top1"] = probe_top1_for_best
                # Mirror val_loss onto best_state for the plot helper (line 161-163)
                # which annotates the "val_loss AT best-top1 step" for context.
                best_state["val_loss_at_best"] = val_loss
                # iter14 (2026-05-08): top@1 plateau early-stop (THE ONLY trigger
                # — val_jepa-based detectors retired). Mirrors apply_val_cycle_triggers
                # logic in utils/training.py; m09a is single-stage so no stage gate.
                probe_cfg_es = cfg["probe"]
                if probe_cfg_es["prec_plateau_enabled"]:
                    top1_plateau_state["recent_top1"].append(probe_top1_for_best)
                    patience = probe_cfg_es["prec_plateau_patience"]
                    min_delta = probe_cfg_es["prec_plateau_min_delta"]
                    pwin = top1_plateau_state["recent_top1"][-(patience + 1):]
                    if len(pwin) >= patience + 1:
                        spread = max(pwin) - min(pwin)
                        if spread < min_delta:
                            kill_state["triggered"] = True
                            kill_state["reason"] = "top1_plateau"
                            print(f"  [top1-plateau-kill] top@1 range over last "
                                  f"{patience+1} probes = {spread:.4f} < {min_delta} "
                                  f"→ early-stop")

                # m09a-specific live plots: val_loss curve + probe_acc trajectory.
                try:
                    _render_m09a_probe_plots(probe_history, output_dir,
                                             best_state, kill_state, drift_cfg)
                except Exception as e:
                    # iter13 (2026-05-05): per CLAUDE.md FAIL HARD.
                    print(f"  [plot] FATAL: live probe-plot render failed: {e}", flush=True)
                    print("  [plot] traceback follows; aborting per CLAUDE.md FAIL HARD:", flush=True)
                    raise

                # Best model selection by lowest val loss.
                # full=True (Bug A fix, iter13): include predictor + teacher + opt
                # state so probe_future_mse Stage 8 can load the predictor key.
                # Pre-iter13 used full=False which saved encoder-only → Stage 8
                # FATAL on KeyError 'predictor' (run_src_probe_sanity_v2.log:778).
                # File grows ~7GB → ~15GB; acceptable on 200GB workspace and
                # symmetric with surgery_base.yaml convention.
                # iter18 (2026-06-05): best.pt save gate uses yaml
                # `probe.best_ckpt_metric` (future_l1, lower=better; was probe_top1).
                # NaN guard mirrors update_best_state_on_score — NaN never wins.
                score_now = probe_record[best_ckpt_metric]
                _is_nan = isinstance(score_now, float) and score_now != score_now
                improved_now = (not _is_nan and
                                ((score_now > best_sel_score) if best_metric_higher
                                 else (score_now < best_sel_score)))
                if improved_now:
                    best_sel_score = score_now
                    # iter13 disk-budget fix (2026-05-04, after v6 ENOSPC at step 744):
                    # include_optimizer=False → best.pt drops 16 GB optimizer state.
                    # Downstream (m05 re-embed, Stage 8 future_mse) needs only
                    # student+predictor; teacher + optimizer are dead weight here (EMA-rebuilt on resume).
                    # latest.pt still saves include_optimizer=True + teacher for resume.
                    save_training_checkpoint(
                        output_dir / f"{CHECKPOINT_PREFIX}{artifact('ckpt_best_suffix')}",
                        student, teacher, predictor, optimizer, scheduler,
                        scaler, step + 1, best_sel_score,
                        full=True, include_optimizer=False, include_teacher=False)
                    print(f"  🎯 New best {best_ckpt_metric}: {best_sel_score:.4f} "
                          f"(val_jepa at this step: {val_loss:.4f})")

            # End-of-epoch logging
            if epoch_step == steps_per_epoch - 1:
                print(f"\n--- Epoch {epoch + 1}/{max_epochs} complete (step {step + 1}) ---")
                log_metrics(wb_run, {"epoch_complete": epoch + 1}, step=step)

    except KeyboardInterrupt:
        print("\nInterrupted! Saving checkpoint (model NOT exported — training incomplete).")
        pbar.close()
        csv_file.close()
        jsonl_file.close()
        stop_event.set()
        gc.enable()
        save_training_checkpoint(
            ckpt_path, student, teacher, predictor, optimizer, scheduler,
            scaler, step + 1, best_sel_score, full=cfg["checkpoint"]["full_resume_anchor"])
        print(f"  Checkpoint saved at step {step + 1}/{total_steps}. Resume with same command.")
        sys.exit(0)  # user-initiated, not an error
    finally:
        pbar.close()
        csv_file.close()
        jsonl_file.close()
        stop_event.set()
        gc.enable()

    # Cooldown phase: switch to 64f, linear LR decay (V-JEPA 2.1 recipe).
    # iter19 (2026-07-05): the 64f cooldown was a STUB — the old block only walked the optimizer LR
    # (zero 64f data/forward/backward, "full implementation needs producer restart") yet printed a
    # "=== COOLDOWN PHASE === Frames 16→64" banner, so the log falsely advertised a cooldown that never
    # ran. Disabled in base_optimization.yaml (the model already trains without it, matching the
    # no-cooldown POC → clean scale-replication; a faithful 64f epoch costs +60-90h/arm). FAIL LOUD if
    # re-enabled before the real producer restart at 64f exists — never silently no-op + fake-log again.
    cooldown_cfg = cfg["cooldown"]
    if cooldown_cfg["enabled"] and not args.SANITY:
        raise NotImplementedError(
            "cooldown.enabled=true but the 64f cooldown is NOT implemented — the removed stub only "
            "stepped the LR with zero 64f training. Set cooldown.enabled=false (the model already "
            "trains without it, matching POC), OR implement the real 64f producer restart first.")

    # Bug B fix (iter13, mirrors m09c #55): fail-hard if zero successful training
    # steps completed. Without this, m09a would silently export the *initial*
    # (frozen Meta) student weights and report "TRAINING COMPLETE" — passing CI
    # but producing untrained encoders downstream (probe_pretrain_sanity_v3.log
    # was the canonical case: OOM at step 0, sizer shrunk, then for-loop ended
    # because total_steps=1). Per CLAUDE.md "Silent failures = garbage metrics".
    if step + 1 == start_step:
        raise RuntimeError(
            f"M09A FAILED: 0 successful training steps (start_step={start_step}, "
            f"step+1={step + 1}). The exported student would be identical to the input "
            f"frozen V-JEPA weights — refusing to write a misleading checkpoint. "
            f"See errors_N_fixes.md #55 for memory-budget mitigations. Likely cause: "
            f"OOM-retry exhausted sub-batch shrink budget in SANITY's total_steps=1 run."
        )

    # iter15 (2026-05-15): post-loop guarantee for m09a_ckpt_best.pt. If no probe
    # cycle improved best_sel_score (e.g. every probe NaN'd on best_ckpt_metric),
    # the in-loop save never fires → run_eval.sh Stage 8 (probe_future_mse)
    # FATALs on missing best.pt. SANITY/POC/FULL all run probes (probe.enabled
    # is universal-true; the old "SANITY disables probes" note was stale) →
    # this branch is normally a no-op, kept as the fail-safe for Stage 8.
    best_ckpt_path = output_dir / f"{CHECKPOINT_PREFIX}{artifact('ckpt_best_suffix')}"
    if not best_ckpt_path.exists():
        print(f"  [iter15] {CHECKPOINT_PREFIX}_best.pt absent at end-of-train "
              f"(best_sel_score={best_sel_score:.4f} — probe likely disabled this mode). "
              f"Saving FINAL trained state as best.pt to satisfy Stage 8 contract.", flush=True)
        save_training_checkpoint(
            best_ckpt_path,
            student, teacher, predictor, optimizer, scheduler,
            scaler, step + 1, best_sel_score,
            full=True, include_optimizer=False, include_teacher=False)
        print(f"  [iter15] Wrote fallback best.pt → {best_ckpt_path}", flush=True)

    # iter13 v13 R4 (2026-05-07): end-of-train via shared utils.
    # Step 1: export student encoder (m09a is vanilla → explora_enabled=False).
    # Step 2-4: shared finalize_training (assert_diverged + mt_head + ma_head).
    export_student_for_eval(student, student_path, explora_enabled=False)
    clear_anchors_on_completion(output_dir)
    assert_finalized(output_dir)   # self-check (iter19): FAIL LOUD if finalize left no *ckpt_best* or an uncleaned anchor
    init_ckpt_path = Path(__file__).parent.parent / cfg["model"]["checkpoint_path"]
    finalize_training(
        student=student, mt_head=mt_head, mt_dims_spec=mt_dims_spec,
        ma_head=ma_head, output_dir=output_dir,
        init_ckpt_path=init_ckpt_path,
        embed_dim=cfg["model"]["embed_dim"],
        label="m09a pretrain encoder",
        # iter13 v13 (2026-05-07): SANITY runs total_steps=1 with 20% warmup
        # → lr=0 at step 0 → encoder bit-identical to init by design.
        # The assert is a paper-grade gate; gate it on mode.
        skip_diverged_check=args.SANITY,
    )

    # iter11 META-fix: gate post-training checkpoint cleanup through --cache-policy.
    # student_encoder.pt is the deliverable, but intermediate step*.pt files are
    # resume points — user must explicitly authorize their destruction.
    # Bug A complement (iter13): preserve `_best.pt`. Bug A fixed content (full=True)
    # so it carries the predictor; this glob would still wipe the file. Stage 8
    # future_mse requires it as input; without this skip, downstream FATAL.
    # Mirrors m09c R8 pattern (cleanup glob `_stage*.pt` excludes `_best.pt`).
    BEST_NAME = f"{CHECKPOINT_PREFIX}{artifact('ckpt_best_suffix')}"
    for ckpt_file in output_dir.glob(f"{CHECKPOINT_PREFIX}{artifact('ckpt_any_glob')}"):
        if ckpt_file.name == BEST_NAME:
            continue
        guarded_delete(ckpt_file, args.cache_policy,
                       label=f"m09a checkpoint {ckpt_file.name}")

    # Save training summary as JSON (for winner selection, not stdout parsing)
    total_epochs_done = (step + 1) / max(steps_per_epoch, 1)
    summary = {
        "steps": step + 1,
        "epochs": round(total_epochs_done, 2),
        "clips_seen": (step + 1) * batch_size,
        "final_jepa_loss": jepa_val,
        "final_drift_loss": drift_val,
        "final_total_loss": total_val,
        # iter18: best tracked by yaml probe.best_ckpt_metric; keep "best_val_loss"
        # field name in training_summary.json for backward compat with downstream
        # consumers (lambda-ablation winner picker), but value is now NaN-equivalent
        # (-1.0) when the probe-metric path is active.
        "best_ckpt_metric": best_ckpt_metric,
        "best_sel_score": best_sel_score,
        "best_val_loss": -1.0,    # legacy field — see above
        "final_lr": lr_val,
        "final_grad_norm": gn_val,
        "lambda_reg": drift_cfg["lambda_reg"],
        "batch_size": batch_size,
    }
    summary_path = output_dir / artifact("training_summary")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    finish_wandb(wb_run)
    print("\n=== TRAINING COMPLETE ===")
    print(f"Steps:        {step + 1} ({total_epochs_done:.1f} epochs)")
    print(f"Clips seen:   {(step + 1) * batch_size:,}")
    print(f"Student:      {student_path}")
    print(f"Loss log:     {csv_path}")
    print(f"Summary:      {summary_path}")


# ═════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════

def main():
    # Reduce CUDA fragmentation — pairs with AdaptiveBatchSizer + per-epoch gc (#47/#48/#53).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser(
        description="V-JEPA 2 continual pretraining on Indian urban clips (Ch10 vanilla)")
    # iter13 v13 R1 (2026-05-07): 16 shared CLI args (mode flags, --batch-size,
    # --max-epochs, --output-dir, --lambda-reg, --val-subset, --val-local-data,
    # --probe-* + --probe-action-labels + --no-probe, --taxonomy-labels-json,
    # --no-multi-task, --motion-features-path, --no-motion-aux, --subset,
    # --local-data, --cache-policy) live in utils.m09_common. Replaces ~70 LoC
    # of inline boilerplate. require_val_data=True preserves m09a's contract
    # that --val-subset + --val-local-data are mandatory (pretrain MUST have
    # external val data; m09c can fall back to train_val_split).
    add_m09_common_args(parser, require_val_data=True)
    add_wandb_args(parser)
    args = parser.parse_args()

    # Cache-policy prompt — shells stay thin (CLAUDE.md DELETE PROTECTION).
    args.cache_policy = resolve_cache_policy_interactive(args.cache_policy)

    if not (args.SANITY or args.POC or args.FULL):
        parser.print_help()
        print("\nERROR: Specify --SANITY, --POC, or --FULL")
        sys.exit(1)

    ensure_local_data(args)

    # Load config: --model-config + --train-config (new) or --config (legacy).
    # Both are required=True via add_model_config_arg/add_train_config_arg, so
    # args.train_config is guaranteed unless --config (legacy) is used.
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = load_merged_config(args.model_config, args.train_config)
    cfg = merge_config_with_args(cfg, args)

    # Auto-ablation: if no --lambda-reg specified, find or run ablation
    if args.lambda_reg is None:
        out_dir = Path(cfg["checkpoint"]["output_dir"]).parent
        ablation_dir = out_dir / "ablation"
        winner_json = ablation_dir / artifact("ablation_winner")

        if winner_json.exists():
            w = json.load(open(winner_json))
            cfg["drift_control"]["lambda_reg"] = float(w["winner_lambda"])
            lam_str = f"{float(w['winner_lambda']):g}".replace(".", "_")
            cfg["checkpoint"]["output_dir"] = str(out_dir / f"lambda{lam_str}")
            print(f"Using ablation winner: lambda={w['winner_lambda']} "
                  f"(best_val_loss={w.get('winner_val_loss', '?')}) from {winner_json}")
        else:
            ablation_dir = out_dir / "ablation"
            print(f"\n{'='*60}")
            print(f"  AUTO-ABLATION: No {winner_json} found.")
            print("  Running 4 lambda sweep on data/subset_10k_local (~2h)")
            print(f"  Ablation (10K) → {ablation_dir}/lambda*/")
            print(f"  Full training  → {out_dir}/lambda<winner>/")
            print(f"{'='*60}\n")

            drift_cfg = cfg["drift_control"]
            ablation_lambdas = drift_cfg["ablation_lambdas"]

            for lam in ablation_lambdas:
                lam_str = f"{lam:g}".replace(".", "_")
                lam_out = ablation_dir / f"lambda{lam_str}"

                # Skip if already trained with valid val_loss
                summary_path = lam_out / artifact("training_summary")
                if summary_path.exists():
                    s = json.load(open(summary_path))
                    if s.get("best_val_loss") is not None and s["best_val_loss"] != float("inf"):
                        print(f"  lambda={lam}: already trained (val_loss={s['best_val_loss']:.4f}), skipping")
                        continue

                print(f"\n--- Ablation: lambda={lam} ---")
                mode_flag = "--SANITY" if args.SANITY else ("--POC" if args.POC else "--FULL")
                config_flags = (["--config", args.config] if args.config
                                else ["--model-config", args.model_config,
                                      "--train-config", args.train_config])
                ablation_cmd = [
                    sys.executable, "-u", os.path.abspath(__file__),
                    *config_flags,
                    mode_flag,
                    "--local-data", drift_cfg["ablation_local_data"],
                    "--val-subset", drift_cfg["ablation_val_subset"],
                    "--val-local-data", drift_cfg["ablation_val_local_data"],
                    "--lambda-reg", str(lam),
                    "--max-epochs", str(drift_cfg["ablation_epochs"]),
                    "--output-dir", str(lam_out),
                ]
                if args.batch_size is not None:
                    ablation_cmd += ["--batch-size", str(args.batch_size)]
                # Pass parent's resolved cache-policy so ablation worker doesn't re-prompt.
                ablation_cmd += ["--cache-policy", args.cache_policy]
                result = subprocess.run(ablation_cmd)
                if result.returncode != 0:
                    print(f"FATAL: Ablation failed for lambda={lam}")
                    sys.exit(1)

            select_ablation_winner(str(ablation_dir), [str(l) for l in ablation_lambdas])

            if not winner_json.exists():
                print("FATAL: ablation_winner.json not created after ablation")
                sys.exit(1)
            w = json.load(open(winner_json))
            cfg["drift_control"]["lambda_reg"] = float(w["winner_lambda"])
            lam_str = f"{float(w['winner_lambda']):g}".replace(".", "_")
            cfg["checkpoint"]["output_dir"] = str(out_dir / f"lambda{lam_str}")
            print(f"\nProceeding with winner: lambda={w['winner_lambda']} "
                  f"(best_val_loss={w['winner_val_loss']:.4f})")

    # Dispatch: vanilla pretrain only (m09b/m09c are separate modules)
    train(cfg, args)


def select_ablation_winner(output_dir: str, lambdas: list):
    """Compare best_val_loss across lambda ablation runs → write ablation_winner.json.

    USAGE (lambdas + configs all required — NO DEFAULT per CLAUDE.md):
        python -u src/m09a1_pretrain_encoder.py --select-winner outputs/poc \\
            configs/model/vjepa2_1.yaml configs/legacy2/ch10_pretrain.yaml \\
            2>&1 | tee logs/m09a_select_winner.log
    """
    # Bug fix 2026-04-27: removed `if lambdas is None` fallback that referenced
    # DEFAULT_MODEL_CONFIG / DEFAULT_TRAIN_CONFIG (undefined names — F821 crash).
    # Per CLAUDE.md NO DEFAULT: caller MUST pass `lambdas` explicitly.
    assert isinstance(lambdas, list) and lambdas, \
        "select_ablation_winner: `lambdas` must be a non-empty list"

    out = Path(output_dir)
    results = {}

    print("\n=== Lambda Ablation Winner Selection ===")
    print(f"Output dir: {out}")
    print("Selection metric: best_val_loss (lowest wins)\n")

    for lam in lambdas:
        lam_dir = "lambda" + lam.replace(".", "_")
        summary_path = out / lam_dir / artifact("training_summary")
        if not summary_path.exists():
            print(f"  lambda={lam}: MISSING ({summary_path})")
            continue
        s = json.load(open(summary_path))
        val_loss = s.get("best_val_loss")
        if val_loss is None or val_loss == float("inf"):
            print(f"  lambda={lam}: NO VALID val_loss (was validation run?)")
            continue
        results[lam] = {"val_loss": val_loss, "dir": lam_dir,
                        "jepa_loss": s.get("final_jepa_loss"),
                        "batch_size": s["batch_size"],   # iter18 H6: for plot x-axis (clips seen)
                        "epochs": s.get("epochs"), "steps": s.get("steps")}
        print(f"  lambda={lam}: best_val_loss={val_loss:.4f} "
              f"(jepa_loss={s.get('final_jepa_loss', '?'):.4f}, "
              f"{s.get('epochs', '?')} epochs, {s.get('steps', '?')} steps)")

    if not results:
        print("\nFATAL: No valid ablation results found. Run POC ablation first.")
        sys.exit(1)

    winner = min(results, key=lambda k: results[k]["val_loss"])
    winner_info = {
        "winner_lambda": winner,
        "winner_dir": results[winner]["dir"],
        "winner_val_loss": results[winner]["val_loss"],
        "selection_metric": "best_val_loss (lowest)",
        "all_results": {k: v["val_loss"] for k, v in results.items()},
    }

    winner_path = out / artifact("ablation_winner")
    with open(winner_path, "w") as f:
        json.dump(winner_info, f, indent=2)

    print(f"\n  Winner: lambda={winner} (best_val_loss={results[winner]['val_loss']:.4f})")
    print(f"  Saved: {winner_path}")
    print("  run_pretrain.sh --FULL will read this automatically.")

    # Plot val_loss curves for all lambdas (publication quality)
    try:
        # iter18 H6: pass the winner run's actual batch size (was a silent =32 default).
        plot_val_loss_curves(out, lambdas, winner,
                             results[winner]["batch_size"])
    except Exception as e:
        # iter13 (2026-05-05): per CLAUDE.md FAIL HARD.
        print(f"  FATAL: ablation plot failed: {e}", flush=True)
        raise


if __name__ == "__main__":
    import traceback as _traceback
    try:
        # --select-winner subcommand: positional args = output_dir, model_config, train_config.
        # All required — derive lambdas from cfg["drift_control"]["ablation_lambdas"]
        # (NO DEFAULT, per CLAUDE.md "no hardcoded paths" rule).
        if len(sys.argv) >= _MIN_CLI_ARGC and sys.argv[1] == "--select-winner":
            if len(sys.argv) != _SELECT_WINNER_ARGC:
                print("FATAL: --select-winner requires 3 positional args:")
                print("  python -u src/m09a1_pretrain_encoder.py --select-winner "
                      "<output_dir> <model_config.yaml> <train_config.yaml>")
                sys.exit(2)
            _out_dir, _model_cfg_path, _train_cfg_path = sys.argv[2], sys.argv[3], sys.argv[4]
            _cfg = load_merged_config(_model_cfg_path, _train_cfg_path)
            _lambdas = [str(l) for l in _cfg["drift_control"]["ablation_lambdas"]]
            select_ablation_winner(_out_dir, _lambdas)
        else:
            main()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)   # force exit: CUDA atexit + producer threads can deadlock at exit
    except SystemExit:
        raise         # honor explicit sys.exit() codes
    except BaseException as _exc:
        # Fail-loud + force-kill non-daemon threads (producer TAR readers, multi_task
        # forwards) that otherwise keep the process alive after the main thread raised.
        # 2026-05-03 incident: disk-full at step 86 left PID 294680 alive 1h+ after
        # torch.save raised — log captured the traceback but tmux session never freed.
        # Mirrors m10_sam_segment.py:1127-1133 pattern.
        print(f"\nFATAL (unhandled m09a exception): {type(_exc).__name__}: {_exc}",
              file=sys.stderr)
        _traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
