# G5: CaSSLe and EWC rival code, status (Thu Dec 3 2026 ~6:50 PM PST)

Code: `src/m09d_contssl_encoder.py` (own trainer, copied from m09c1), `src/utils/contssl.py`, `configs/train/cassle_encoder.yaml`, `configs/train/ewc_encoder.yaml`. Arms `cassle_encoder` and `ewc_encoder` in `configs/arm_registry.yaml`, wired in `scripts/run_train.sh` (unchanged). Gold standards: CaSSLe (Fini et al., CVPR 2022, arXiv:2112.04215, [repo](https://github.com/DonkeyShot21/cassle), predictive distiller: Linear, BatchNorm, ReLU, Linear predictor, hidden 2048, λ 1) and EWC (Kirkpatrick et al., PNAS 2017, doi:10.1073/pnas.1611835114, reference [ewc.pytorch](https://github.com/moskomule/ewc.pytorch): per-sample squared grads, penalty λ Σ F (θ − θ*)²). Both are cited in the trainer docstring. No GPU was used; nothing was launched.

## What was fixed

| # | Problem found | Fix |
|---|---|---|
| 1 | EWC estimated the Fisher online over the first 10 training steps and only then switched the anchor on. With 10 or fewer steps (always at SANITY, 1 step) the anchor never fired, with no error; the first 10 steps were unanchored; it squared batch-mean gradients and evaluated them at a moving θ | A Fisher pass at θ* before the first update: one backward per clip over 320 training-pool clips (the old budget, 10 × 32), its own loader and seed so the training stream is unchanged, anchor on from step 0. FAIL LOUD on zero samples, non-finite grads or an all-zero Fisher |
| 2 | Resume dropped the regularizer state: EWC restarted with a zero Fisher (no anchor for the rest of the run, silently), CaSSLe restarted the predictor g from random weights while its Adam moments were restored | Every resume anchor (latest and stage) carries g's weights or the Fisher; resume restores them; an old anchor without them raises KeyError |
| 3 | The CaSSLe loss and the EWC penalty were computed and thrown away: not in the loss log, not in wandb, not in the total loss | Both logged per step in the loss log and wandb, and added to the total loss |
| 4 | The CaSSLe step skipped its backward silently when the scaler was None or the loss had no grad path (the arm would be plain full fine-tuning) | Raises RuntimeError |
| 5 | The CaSSLe criterion was a fixed L1, not tied to the SSL loss as CaSSLe prescribes | The V-JEPA criterion, mean of abs(p − z̄) to the power loss_exp, over loss_exp, read from the config (same value at loss_exp 1) |
| 6 | No config check: a teacher-mode override to EMA would make CaSSLe distill to the moving student; drift on would double-anchor; missing keys surfaced only mid-run | A config check runs in main() before any GPU work |
| 7 | m09d lacked m09c1's skip-all resume guard (commit cefdf186): a finalize-only resume would crash on an unbound optimizer, scheduler and validation loss | The three are set to None before the stage loop |
| 8 | The batch-building code was inline in the step loop | Shared closures build batches and masks for the training stages and the Fisher pass (same constructor arguments as before); the argument parser is split out of main() for the CLI test |

Code names per row: 1 `contssl.ewc.n_fisher_samples` (replaces `n_fisher_batches`), `utils.contssl.estimate_empirical_fisher`; 2 `contssl_resume_state`, `restore_contssl_state` via `save_training_checkpoint(extra=...)`; 3 `loss_cassle`, `loss_ewc`, `loss_total` in `loss_log.jsonl`; 4 `run_cassle_step`; 5 `cassle_distill_loss`; 6 `validate_contssl_cfg` (catches `TEACHER_MODE_OVERRIDE=EMA`); 7 `optimizer = scheduler = jepa_val = None`; 8 `_make_batch_source`, `_next_batch`, `_make_masks`, `build_parser()`.

## What the CPU tests cover

`tests/test_contssl.py`, 16 tests, **16/16 pass** (Thu Dec 3, venv `/workspace/cita_ecliptica/venv_CITA`, torch 2.15.0 CPU). Toy models and random tensors only.

| Area | Tests |
|---|---|
| CaSSLe | predictor layout matches the cassle repo; optimizer group (LR × multiplier, no weight decay); criterion equals L1 at loss_exp 1 and MSE/2 at 2, target detached; loss and every student and g gradient equal a hand-written reference; frozen teacher gets no grad and is unchanged; the hierarchical-output flag is restored, also after an exception; gradients scale with the weight; a missing scaler or no grad path raises |
| EWC Fisher | equals the per-sample reference (1/N) Σ g² from autograd, and differs from the squared batch mean; loss-scale division; frozen params excluded; zero samples and non-finite grads raise; grads cleared after the pass |
| EWC penalty | analytic grad and value equal autograd of λ Σ F (θ − θ*)²; zero at θ*; adds onto existing grads; frozen params skipped; on two toy regression tasks the anchor keeps task-A loss under half of naive fine-tuning |
| Resume state | g and the Fisher survive the real checkpoint writer's round trip bit for bit; anchors without them raise |
| Config | both train yamls load through the project's config merger and validate; bad configs (EMA teacher for CaSSLe, drift on, zero Fisher samples, missing λ, unknown method) raise |
| CLI wiring | the run_train case blocks point both arms at m09d with the registry dirs; every flag run_train passes is accepted by the m09d parser; the yaml-resolved recipe parses, merges and validates; the mask-remap flag stays m09c1-only |

Code names: `run_train.sh`, `arm_registry.arm2dir()` (`m09d_cassle_encoder`, `m09d_ewc_encoder`), `m09d.build_parser()`, `merge_config_with_args`, `load_merged_config`, `save_training_checkpoint`.

```bash
# WHERE: devbox shell, repo root. CPU only, about 1 min.
set -o pipefail
python -u tests/test_contssl.py 2>&1 | tee logs/test_contssl_$(date +%Y%m%d_%H%M%S).log
```

## N26: CaSSLe shared forward (Thu Dec 3 2026 ~9:17 PM PST, owner pick ~9:05 PM)

Switch `contssl.cassle.shared_forward`: `false` in `configs/train/surgery_base.yaml` (the base default), `true` in `configs/train/cassle_encoder.yaml`. Only m09d reads it, and only for the CaSSLe arm. When it is on, the CaSSLe term reuses two forwards the step already runs instead of its own student and teacher full-clip forwards. Every other arm and trainer runs the old code path (the new parameters default to None).

| Piece | Off (old path, every other arm) | On (CaSSLe only) |
|---|---|---|
| Teacher target | own full-clip teacher forward in the CaSSLe step | pooled final layer of the JEPA target forward, collected by the shared training step (1) |
| Student feature | own full-clip student forward and a separate backward | pooled feature of the motion_aux forward, one joint backward (2) |
| Loss | the separate CaSSLe step (3) | the shared-forward CaSSLe loss (4): same criterion, weight and predictor g, same loss log column |
| Needs | nothing | motion_aux on (on in every mode for this arm; the config check (5) stops the run otherwise) |

Code names: (1) `utils.training._train_step_grad_accum(..., teacher_pool_sink=list)`; (2) `utils.motion_aux_loss.run_motion_aux_step(..., pooled_loss_fn=...)`; (3) `utils.contssl.run_cassle_step`; (4) `utils.contssl.CassleSharedForwardLoss`, logged as `loss_cassle`; (5) `validate_contssl_cfg`.

The target is the same tensor: in the V-JEPA 2.1 ViT (`app/vjepa_2_1/models/vision_transformer.py`, checked Dec 3) the last chunk of the hierarchical output is `norms_block[-1]` of the last block, which is exactly what the forward returns with `return_hierarchical=False`; `training=True` changes nothing else in the forward.

Tests: `tests/test_n26_cassle_shared_forward.py`, **9/9 pass** (CPU, venv_CITA, torch 2.15). Reruns: test_contssl 16/16, test_m09_finalize_resume 7/7, test_m09_mfu_wiring 6/6, test_n27_eval_outputs 11/11, test_m10_object_ids 6/6. ruff F,E9 clean on every touched file.

| Check | Result |
|---|---|
| Off path against the pre-N26 code (git a7751564), m09d step order, 4 toy cases (2.1 with micro-batching, drift, saliency, InfoNCE, uncertainty weights; 2.0) | losses, all gradients (29 to 36) and all updated parameters and buffers (34 to 41) bit-identical, both without the new arguments (how other trainers call it) and with them set to None (m09d, switch off). A copy with one gradient scaled by 1.0000001 is caught |
| On against off, same toy batch | JEPA and motion_aux losses bit-identical; teacher target and CaSSLe loss bit-identical on CPU; student gradients differ by at most 7.5e-8 (relative 6.9e-7), parameters after one AdamW step by at most 3e-8. Cause: one backward sums the two terms' gradients in a different order than two backwards (fp32 rounding) |
| Passes per step | full-clip forwards: student 2 to 1, teacher (micro-batches + 1) to micro-batches; backward passes through the student: one fewer |
| Fail loud | hook without the motion_aux forward, no scaler, loss without grad path, empty or misaligned target, double call, teacher output width that hides the final layer; the sink is cleared on entry (OOM retry) |
| Config | among all arms only `cassle_encoder` is on; a non-bool switch and switch-on with motion_aux off (pre- and post-merge forms) are rejected |

**Expected step time (estimate, not measured).** Unit F = one full-clip encoder forward over the 32-clip batch; with the model's activation checkpointing a forward plus backward costs about 4F. JEPA step about 3F (teacher 1F, student on the ~36% context tokens of the two masks about 1.4F, predictor about 0.6F), motion_aux 4F: a full fine-tuning step is about 7F. The old CaSSLe step adds 4F + 1F, about 12F. With the switch on it is about 7F, so CaSSLe should run at about the EWC (full fine-tuning) step time, about 0.58 times its old step (1.6 to 1.8 times faster across checkpointing on or off and the mask-size assumption). Applied to June's 213.8 s/step at 2B: about 125 s/step at 2B. Caveats: FLOPs explain only about 1.7 times of CaSSLe over full fine-tuning; if the June step was also slowed by memory pressure (a second 32-clip student graph), the gain can be larger. The ~24 s/step reference is FactorJEPA at 1B with staged unfreezing, not a like-for-like target for an all-block run at 2B.

What the G5 GPU SANITY must check for N26 (added to the grep below):
- The line `[CaSSLe] shared_forward=True` is printed and no RuntimeError comes from `CassleSharedForwardLoss`: the micro-batched teacher target is row-aligned with the 32-clip motion_aux batch on the real model.
- `loss_cassle` > 0 and finite in `loss_log.jsonl`, next to `loss_motion_aux`.
- Step time: s/step and `tokens_per_sec` of cassle against ewc on the same backbone (expected close); peak memory not above ewc's.
- Optional A/B on real bf16 kernels: one SANITY with `shared_forward: false` (local edit on the box, `git checkout` the yaml after): step-0 `loss_jepa` and `loss_motion_aux` identical, `loss_cassle` equal up to bf16 rounding. Only a GPU run shows whether micro-batched teacher features equal full-batch ones under batch-size-dependent GEMM tiling.

```bash
# WHERE: devbox shell, repo root. CPU only, under 1 min.
set -o pipefail
python -u tests/test_n26_cassle_shared_forward.py 2>&1 | tee logs/test_n26_cassle_shared_forward_$(date +%Y%m%d_%H%M%S).log
```

## What only a GPU SANITY run can still show

- The real V-JEPA 2.1 encoder with `return_hierarchical=False` gives the (B, N, D) tokens g expects, under bf16 autocast and gradient checkpointing.
- Memory at the real batch of 32: CaSSLe adds a full-clip student forward and backward plus a teacher forward on top of the JEPA and motion_aux passes; EWC adds one fp32 copy of the encoder as the Fisher (about 4 GB at 1B, 8 GB at 2B) and moves θ* from CPU each step.
- The Fisher pass itself: wall time of 320 single-clip backwards, the printed mean F (sets the scale of λ = 1000, never swept), the all-zero guard, the second streaming loader.
- `loss_cassle` and `loss_ewc` rows in `loss_log.jsonl`. At SANITY (1 step) `loss_ewc` is exactly 0 because θ = θ* at step 0; a nonzero penalty first shows at POC step 1.
- Saving the Fisher or g inside real anchors and the finalize path (export, `m09c_ckpt_best.pt`, anchor cleanup, `assert_finalized`). A resume is only exercised if a run is killed and restarted.
- Step time. CaSSLe was parked in June at 213.8 s/step (2B); with the N26 shared forward it is expected at about the EWC step time (estimate, see N26).

```bash
# WHERE: GPU box, in tmux, repo root (/home/fj/factorjepa), train venv active. Owner launches.
# BACKBONE must be the backbone of the G5 POC (1B shown, the paper's 1B rivals). SANITY on that same backbone.
# SURGERY_INIT = the 1B POC pretrain checkpoint, the base every 1B arm starts from.
# CACHE_POLICY_ALL=1 keeps caches. If a June-era SANITY resume anchor of an arm is still on disk, that arm FATALs
# (KeyError: anchor has no contssl state); rerun just that arm with CACHE_POLICY_ALL=2, which makes the trainer
# wipe only its own output dir (cached probe labels are reused either way).
set -o pipefail
cd /home/fj/factorjepa && git pull -q && git log --oneline -1
for ARM in cassle_encoder ewc_encoder; do
  BACKBONE=vjepa_2_1_vitg CACHE_POLICY_ALL=1 \
  SURGERY_INIT=outputs/poc/vjepa_2_1_vitg_1B/train/m09a_pretrain_encoder/m09a_ckpt_best.pt \
    ./scripts/run_train.sh "$ARM" --SANITY 2>&1 | tee logs/g5_sanity_${ARM}_$(date +%Y%m%d_%H%M%S).log
done
```

```bash
# WHERE: GPU box, after both SANITY runs. Pass = every line below prints.
grep -h -E "\[contssl\] method=|\[CaSSLe\] distill predictor|\[CaSSLe\] shared_forward=True|\[EWC\] Fisher at|SURGERY COMPLETE" logs/g5_sanity_*_encoder_*.log
grep -h -E "surgery:(cassle|ewc)_single.*s/step" logs/g5_sanity_*_encoder_*.log | tail -n 4   # N26: cassle s/step close to ewc
tail -n 1 outputs/sanity/vjepa_2_1_vitg_1B/train/m09d_cassle_encoder/loss_log.jsonl   # has loss_cassle > 0
tail -n 1 outputs/sanity/vjepa_2_1_vitg_1B/train/m09d_ewc_encoder/loss_log.jsonl      # has loss_ewc (0 at step 0)
```

## Open risks

- CaSSLe cost: done in N26 (above), behind `contssl.cassle.shared_forward`; the speed-up is an estimate until the SANITY or POC step time is measured.
- Untuned: CaSSLe weight 1.0 and hidden 2048 (cassle defaults), EWC λ 1000 and 320 Fisher clips. The printed mean F at SANITY decides whether λ needs a POC sweep.
- Not in G5 scope, same class as fix 7: m09e and m09f still lack the skip-all resume guard. m09d (like m09e and m09f) has no MFU logging, which m09c1 and m09b have.
