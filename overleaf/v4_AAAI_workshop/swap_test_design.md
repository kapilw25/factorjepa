# 🔀 Background swap test (v5 Continual Causality, judge item C2)

> Owner pick Sun Nov 29 2026 ~6:40 PM PST. Origin: [by_claude.md](feedback/output/v5_Continual_Causality/by_claude.md) item C2 ("interventional-view shortcut test") and the SWAP skeleton in [make_previews.py](make_previews.py).

## 🎯 What the judge asked, and what we run

| Item | Judge C2 wording | What we run |
|---|---|---|
| Question | Does adaptation make road-user prediction lean on background context? | Same question, one intervention: replace the background, keep the road users |
| Intervention | Road-user tokens with background present vs suppressed; layout tokens with road users present vs blurred | **Swap**: A's road users over another clip's background. Suppression (D_A) and blurring (D_L) are FactorJEPA's own training views, so they would favour FactorJEPA; a swap is out of distribution for every model |
| Claim level | Intervention on the input, no causal identification | Same; the paper sentence says "intervention on the input", not "causal" |

## 🧪 How a swapped clip is built

| Step | What | Code |
|---|---|---|
| 1 | Road-user masks: m10 (Grounding DINO boxes, SAM 3 tracking, 17 road-user classes, same settings as the curriculum) on a video-stratified subset of the 1,702 held-out test clips: up to 4 clips per source video, 529 clips from all 136 videos | `background_swap.py subset`, `m10_sam_segment.py` in 2 parallel shards, `m10_merge.py` |
| 2 | Pairs: every clip A with 1+ road users covering 2% to 50% of pixels gets one background clip B: **same scene type** (drive / walking / rain / drone), **different source video**, B's road users cover at most 5% | `background_swap.py pairs` (seed 42, one file shared by every arm) |
| 3 | B's background = the curriculum's layout view of B (B's road users blurred, `make_layout_only`, blur 15, feather 3, read from the FactorJEPA train config) | `composite_swap` |
| 4 | Swapped = alpha x A + (1 - alpha) x background(B), alpha = A's road-user mask feathered with sigma 3; B resized to A's frame size if they differ | `composite_swap` |
| 5 | Both clips then take the exact eval pixel path (16 frames, shorter side 384, centre crop, ImageNet norm) | `resize_and_normalize` |

## 📏 Diagnostics (per pair, per model)

| Array | Meaning | Paper use |
|---|---|---|
| `l1_orig`, `l1_swap` | Future-frame L1 (m12d path: encoder, predictor, L1 over the predicted tokens) on A and on the swap | Table columns "original", "swapped" |
| change = `l1_swap - l1_orig` | How much the model degrades when the scene changes | Table column "change" |
| `agent_l1_*` | Same L1, weighted by each predicted token's road-user share (the judge's "road-user tokens"); NaN when the predicted tokens hold under 1 token of road-user pixels | Second sentence: does road-user prediction itself degrade? |
| `bg_l1_*` | Weighted by the background share | Control: background difficulty shift |

**Pairing that makes it clean:** one V-JEPA prediction mask per pair, seeded by the pair index (`mask_seed + i`, both RNGs reset), used for the original AND the swapped clip AND every model. The only thing that differs inside a pair is the background; across models only the weights differ.

## 📊 Intervals and comparisons

| Quantity | Interval | Code |
|---|---|---|
| Per-model change (swap minus original) | Clip BCa 95% (10k resamples) + video-clustered percentile 95% (resample A's source videos) | `background_swap.py summary` (reuses `paired_bca`, `paired_ladder.video_clustered_ci`) |
| Between models: change(other) minus change(FactorJEPA) | Same two intervals on the per-pair difference of changes | `summary --pairs-of-arms`, every arm against the first arm spec |
| Headline | FactorJEPA vs RAW (same recipe on raw clips) is the attribution pair; Plain and LoRA give the context | |

## 🤖 Models (1B, 10k, seed 1)

| Row | Variant | HF arm dir | Checkpoint |
|---|---|---|---|
| FactorJEPA | `vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder` | `m09c_surgery_3stage_DI_diheavy_encoder` | `m09c_ckpt_best.pt` |
| RAW | `vjepa_2_1_vitg_surgery_raw_encoder` | `m09c_surgery_raw_encoder` | `m09c_ckpt_best.pt` |
| Plain continued pretraining | `vjepa_2_1_vitg_pretrain_encoder` | `m09a_pretrain_encoder` | `m09a_ckpt_best.pt` |
| LoRA | `vjepa_2_1_vitg_peft_lora_encoder` | `m09b_peft_lora_encoder` | `m09c_ckpt_best.pt` |

## ⏱️ GPU time (measured on the shared box, beside a 62 GB 1B training)

| Step | Measured | Estimate for the run |
|---|---|---|
| m10 masks | 20 clips in 614 s (4 min of that is model load and compile); 11 to 47 s per clip, slower with more road users; about 9 GB GPU per worker, passes under an 11 GB cap on the 4 heaviest smoke clips | 524 clips / 2 shards (2 x 11 GB): about 1.5 h |
| Forward, per model | 16 pairs in 50 s, about 2 s per pair after a 25 s load (20 GB cap) | about 330 pairs (estimate from the 10k mask stats): about 12 min + 2 min lease = about 15 min per model, 1 h for 4 models |
| Checkpoint lease per model | 4.3 GB download, 1 to 2 min | |
| Total | | about 2.5 h of eval-class GPU (22 GB) beside a training |

## ✅ Validation done (Sun Nov 29 2026, on the GPU box beside the running training, MPS env)

| Check | Result |
|---|---|
| Frame grid (A, B, A over B, frames 0/5/10/15, 3 pairs) | Road users land where they were, B's own road users blurred; seams visible but small |
| m12g smoke, FactorJEPA seed 1, 16 pairs | original 0.5666, swapped 0.5803, change +0.0137 (video-clustered 95% [+0.0012, +0.0240]); road-user change +0.0236 (smoke only, no conclusion) |
| Re-run with another processing order | All per-pair arrays bit-identical (per-pair seeded masks) |
| Runner end to end (20 clips, 2 m10 shards, merge, pairs, grid, 1 arm, summary) | Exit 0; the 4 re-segmented clips reproduce the same numbers |

## ⚠️ Caveats to state in the paper

| Caveat | Handling |
|---|---|
| Compositing seams raise L1 for every model | Seams are identical across models (same pairs, same masks), so the between-model difference of change is fair; the absolute change is not a shortcut score on its own |
| FactorJEPA saw feathered-mask and blurred views in training, so it may be used to edit artefacts | B's road users are kept under 5% of pixels, so little blur is shown; the road-user-weighted L1 is measured on A's untouched road-user pixels; say this in one clause |
| Targets come from each model's own encoder on the swapped clip | Same as Future-frame L1 everywhere in the paper |
| Subset, not all 1,702 clips | m10 costs about 25 s per clip beside the training; 4 clips per video keeps every video and the video-clustered interval |
| Ego-motion mismatch (A's road users move with A's camera, B's background with B's) | This is the intervention: a model that predicts road users from scene flow is hurt by it |

## 🚀 Queue line (logs/gpu_queue_jobs.txt on the box, after a git pull)

```bash
# eval-class job: 22 GB cap for m12g, 2 m10 shards at 11 GB each; FactorJEPA first = the reference arm of the summary
eval_swap|EVAL_FRAME_CACHE_DIR=/dev/shm/fj_frame_cache_heldout bash scripts/background_swap_eval.sh 22 11 anonymousML123/factorjepa-outputs outputs/poc/vjepa_2_1_vitg_1B/train data/heldout_video_local outputs/heldout_video/probe_action outputs/heldout_video/background_swap ckpt_lease_swap configs/model/vjepa2_1_vitg.yaml configs/train/surgery_3stage_DI_diheavy_encoder.yaml configs/eval/background_swap.yaml data/full_local/tags.json "vjepa_2_1_vitg_surgical_3stage_DI_diheavy_encoder|m09c_surgery_3stage_DI_diheavy_encoder|m09c_ckpt_best.pt" "vjepa_2_1_vitg_surgery_raw_encoder|m09c_surgery_raw_encoder|m09c_ckpt_best.pt" "vjepa_2_1_vitg_pretrain_encoder|m09a_pretrain_encoder|m09a_ckpt_best.pt" "vjepa_2_1_vitg_peft_lora_encoder|m09b_peft_lora_encoder|m09c_ckpt_best.pt"
```

Outputs: `outputs/heldout_video/background_swap/{pairs.json, swap_grid.png, <variant>/*.npy, summary.json}`; masks in `data/heldout_video_local/m10_sam_segment`.
