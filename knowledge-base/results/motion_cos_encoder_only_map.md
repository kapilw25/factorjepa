# Motion cosine on encoder features only: every printed number, old and new

Plan row N32, owner decision Thu Dec 3 2026 ~8:20 PM PST: "Encoder-only, fix text". The saved Motion cosine of every
adapted arm was computed on [encoder dims | motion-aux head outputs], while the frozen backbone has no head. Every value
below is recomputed on the encoder dims only (the first model.embed_dim columns: 1664 at 2B, 1408 at 1B), so all
models are scored on the same features. Built by src/utils/motion_cos_encoder_only.py; density rows by
src/utils/density_split.py on the encoder-only per-clip arrays.

Parity: the m12b cosine-stage function on the full saved features reproduces every saved per-clip value (55 arms,
5 eval sets, max abs difference 3.4e-7), and the old paired deltas and intervals, seed means, the Figure 3 value
(20.0) and the 2B-to-1B Spearman rho (0.952) all reproduce the numbers the drafts print. Widths are 1664/1712 (2B) and
1408/1456 (1B); the last 48 columns are the head, whose final 14 (10k, 11 classes) or 11 (115k, 14 classes) columns
are all-zero padding.

## Keys used in the tables

Files: S = common/sec_eval.tex, N = common/numbers.tex, H = v1_Human_Centric/0_main.tex,
D = v4_Data2AgentEx/0_main.tex, C = v5_Continual_Causality/0_main.tex.
Drafts that print the cell: H (Human-Centric, v1), D (Data2AgentEx, v4), C (Continual Causality, v5). The Cog2Soc
branches of S print only in the frozen v2/v3 drafts and are listed at the end.

New sources: E = common/results/motion_cos_encoder_only.json, ED = common/results/motion_cos_encoder_only_density_1B10k_heldout.json.
Old sources: J2 = common/results/vjepa_2_1_vitG_2B.json, J1 = common/results/vjepa_2_1_vitg_1B.json,
JH = common/results/heldout_video_1B10k_paired.json, JR = common/results/randview_heldout_1B10k_paired.json,
JW = common/results/western_1B10k_paired.json, JD = common/results/density_split_1B10k_heldout.json,
M = eval_metrics.json of that scale (HF outputs/.../probe_plot/metrics_watch, mcos = m12b intra_inter_ratio.json),
NC = the seed-mean comments in N.

Arms: Ours = surgical_3stage_DI_diheavy_encoder, RAW = surgery_raw_encoder, plain = pretrain_encoder,
LoRA = peft_lora_encoder, FT = full_ft_encoder, rand = surgical_3stage_DI_randview_encoder. Sets: 2B10k, 1B10k,
1B115k, heldout (1B*, 1,702 unseen-video clips), western (1B dagger, 1,555 clips). Deltas are B minus A; "clip" and
"video" are the 95% clip BCa and video-clustered intervals.

## Table 1 (tab:headline), motion-cos row, file S, drafts H D C

| Cell | Old | Old source | New | New source | Claim change |
|---|---|---|---|---|---|
| 2B10k Ours | 0.116 | M 2B | 0.107 | E rivals 2B10k | value only |
| 2B10k Rival | **0.244** F | M 2B | **0.233** F | E rivals 2B10k | none: FT still leads, Ours-FT -0.126, video [-0.133, -0.120] |
| 1B10k Ours | 0.048 | M 1B | 0.030 | E rivals 1B10k | value only |
| 1B10k Rival | **0.090** F | M 1B | **0.057** F | E rivals 1B10k | none: FT still leads, Ours-FT -0.027, video [-0.029, -0.025] |
| 1B115k Ours | **0.097** | M 115k | 0.071 (not bold) | E rivals 1B115k | YES: bold moves to the rival |
| 1B115k Rival | 0.078 L | M 115k | **0.077** L | E rivals 1B115k | YES: LoRA now leads, Ours-LoRA -0.0059, clip [-0.0061, -0.0058], video [-0.0070, -0.0047] |

Frozen backbone (no head, value unchanged): 0.009 (2B), 0.007 (1B), 0.006 (115k). Ours minus frozen at 115k stays
positive: +0.065, video [+0.061, +0.070].

## Table 2 (tab:ladder), Motion column, file S, drafts H D C

| Row | Old | Old source | New | New source | Claim change |
|---|---|---|---|---|---|
| 2B plain | **0.151** | J2 means | **0.142** | E sets 2B10k | none (plain stays best of the three) |
| 2B RAW | 0.133 | J2 means | 0.123 | E sets 2B10k | value only (RAW-plain -0.0184, clip and video exclude 0) |
| 2B Ours | 0.116 | J2 means | 0.107 | E sets 2B10k | value only (Ours-RAW -0.0165, exclude 0) |
| 1B plain | 0.054 | J1 means | **0.035** | E sets 1B10k | YES: gains bold |
| 1B RAW | **0.060** | J1 means | 0.034 | E sets 1B10k | YES: loses bold; RAW-plain flips from +0.0053 to -0.0010 (clip [-0.0014, -0.0005], video [-0.0018, -0.0002]) |
| 1B Ours | 0.048 | J1 means | 0.030 | E sets 1B10k | value only (Ours-RAW -0.0039, exclude 0) |
| 1B* RAW | **0.066** | JH means | **0.038** | E sets heldout | none (still best of the three) |
| 1B* Ours | 0.053 | JH means | 0.034 | E sets heldout | value only |
| 1B* random views | 0.055 | JR means | 0.033 | E sets heldout | order flips: Ours now above rand, +0.0010, video [+0.0008, +0.0011] (no sentence states it) |
| RAW, mean (macro nRawSeedMeanMot, N) | 0.067 | NC, 3 seeds | 0.037 | E seed families RAW | value only |
| Ours, mean (typed in S) | 0.053 | NC, 3 seeds | 0.034 | E seed families Ours | value only |
| LoRA, mean (macro nLoraSeedMeanMot, N) | 0.072 | NC, 3 seeds | 0.043 | E seed families LoRA | value only |
| Ours-RAW double dagger (macro nPairMot, N) | -.0139 | NC seed pairs | -.0033 | E seed pairs | none: all three pairs stay negative (-.0043, -.0041, -.0014), so "one sign except Mask in seed 2" holds |
| Ours-RAW, low (density) | -.0125 | JD crowd density | -.0048 | ED crowd density | value only |
| medium | -.0120 | JD | -.0035 | ED | value only |
| high | -.0112 | JD | -.0036 | ED | value only |
| high-low | +.0012 with ° | JD did | +.0012, no ° | ED did | YES (marker): interval now excludes 0, [+0.0004, +0.0020]; within-video [-0.0006, +0.0014] still includes 0 |

## Western block (macro westrows in S): Table 2 in H and C, appendix Table tab:west in D

| Row | Old | Old source | New | New source | Claim change |
|---|---|---|---|---|---|
| 1B dagger RAW | 0.033 | JW means | 0.019 | E sets western | value only |
| 1B dagger Ours | 0.026 | JW means | 0.016 | E sets western | value only |
| 1B dagger LoRA | **0.036** | JW means | **0.021** | E sets western | none (still best) |
| Ours-RAW * | -.0122 | JW indian | -.0043 | E pairs heldout | value only |
| Ours-RAW dagger | -.0074 | JW western | -.0027 | E pairs western | value only |
| Ours-LoRA * | -.0212 | JW indian | -.0104 | E pairs heldout | value only |
| Ours-LoRA dagger | -.0099 | JW western | -.0050 | E pairs western | value only |
| RAW-plain * | +.0034 | JW indian | -.0024 | E pairs heldout | YES: sign flips (video [-0.0032, -0.0016]) |
| RAW-plain dagger | +.0046 | JW western | -.0005 with ° | E pairs western | YES: sign flips and the video interval now includes 0, [-0.0014, +0.0004] (clip [-0.0008, -0.0002]) |
| Ours-plain dagger (macro ladderwestret, C only) | -.0028 | JW western | -.0032 | E pairs western | value only |

## Macros in N that print a Motion cosine number

| Macro | Drafts | Old | New | New source | Claim change |
|---|---|---|---|---|---|
| nPairMot | H D C | -.0139 | -.0033 | E seed pairs | see Table 2 |
| nRawSeedMeanMot | H D C | 0.067 | 0.037 | E seed families | see Table 2 |
| nLoraSeedMeanMot | H D C | 0.072 | 0.043 | E seed families | see Table 2 |
| nWestOursPlainMotPct | C | 9.6\% | 16.5\% | E pairs western, relative pct | value only ("at a 16.5% lower Motion cosine") |
| nRawSeedSDMot | none (macro rawsdrow is defined but not used) | .0014 | .0011 | E seed families | not printed |

Comments in N that carry old Motion values (not printed; update with the macros): per-pair notes seed 1 Mot -.0122
(new -.0043), seed 2 Mot -.0172 (new -.0041), seed 3 Mot -.0123 (new -.0014); RAW seed 2 0.0662 (new 0.0361); RAW seed 1
0.0656 (new 0.0382), seed 3 0.0682 (new 0.0366); FactorJEPA seed 2 0.0490 (new 0.0319); FactorJEPA 3-seed Mot 0.0528,
SD 0.0035 (new 0.0337, SD 0.0017); LoRA 3-seed 0.072468, SD .0019 (new 0.04271, SD .0014).

## Sentences whose claim is affected

| File | Drafts | Sentence (short) | Verdict | Evidence (new) |
|---|---|---|---|---|
| S Findings | H D C | "Trained on the full split, FactorJEPA separates from both available comparators on all four diagnostics, Motion cosine included" | CHANGES: three of four; LoRA leads Motion cosine at 115k | Ours 0.071 vs LoRA 0.077, Ours-LoRA -0.0059 (-7.6%), video [-0.0070, -0.0047]; Ours still above frozen |
| S Findings | H | "13.9 to 43.3 interval widths apart (Figure 3)" | holds for the three remaining diagnostics | Forward L1 13.9 and Mask-ratio 43.3 set the range; Motion cosine was 20.0, now -7.0 |
| S Findings | H D C | "Full fine-tuning, the Motion cosine leader at 10k, is untested at 115k." | literally true, but its role (qualifying a 115k Motion win) is gone | LoRA leads at 115k |
| S Findings | H D C | "below the rule, the strongest rival keeps the lead on six diagnostics" (H adds "by 8.3 to 146.5 interval widths") | holds for the lower nine rows; counting the whole of Figure 3, the rival now leads 7 of 13 at 115k | Motion cosine -7.0 widths; counted with the six, the range becomes 7.0 to 146.5 |
| S Findings | H D C | "Motion cosine favors full fine-tuning" (10k) | holds | FT best at 2B (0.233) and 1B (0.057), Ours-FT intervals exclude 0 |
| S Findings | H D C | "Method rankings on the four diagnostics replicate from 2B to 1B (Spearman rho >= 0.895)" | holds | Motion rho 0.952 to 0.960 over the same 14 arms; the bound is set by Mask-ratio slope (0.8945) |
| S Table 1 caption | H D C | "Bold: the better of each pair" | bold moves at 1B115k (see Table 1) | |
| S Table 2 caption | H D C | "All RAW-plain and Ours-RAW differences exclude zero (95%, clip and video resampling) except Ours-RAW Future-frame L1 at 2B" | holds | Motion 2B RAW-plain [-0.0238, -0.0135] video, 1B RAW-plain [-0.0018, -0.0002] video, Ours-RAW exclude 0 at both |
| S ladder text | H D C | "The views trade this against Motion cosine, lower at both scales" | holds | Ours-RAW -0.0165 (2B), -0.0039 (1B), intervals exclude 0 |
| S ladder text | H D C | "On unseen videos every 1B sign repeats; ... LoRA leads on Motion cosine" | holds (RAW-plain is now negative at 1B and 1B*, so the sign still repeats) | 1B* RAW-plain -0.0024, Ours-RAW -0.0043, Ours-LoRA -0.0104 |
| S ladder text | H D C | "On Western clips every ladder sign holds; the Forward L1 gap to LoRA is within its interval" | INCOMPLETE: signs hold, but RAW-plain dagger on Motion cosine is now also within its interval | western RAW-plain -0.0005, video [-0.0014, +0.0004] |
| S ladder text | H D C | random views "match FactorJEPA on both L1 diagnostics" | holds (no Motion claim); note Ours is now above random views on Motion cosine | +0.0010, video [+0.0008, +0.0011] |
| S definition | H D C | Motion cosine: "how much closer a test clip's mean-pooled embedding lies ..." | now matches the computation; optional: say "encoder embedding (motion-aux head outputs excluded)" | |
| C line 72 | C | "predictive gains come with lower Motion cosine and long-horizon coherence (Table 1)" | holds, now also at 115k | Ours below the rival at all three scales |
| C line 72 | C | "at a nWestOursPlainMotPct lower Motion cosine" | value 9.6% to 16.5% | E pairs western Ours-plain -0.0032, video [-0.0040, -0.0025] |
| D abstract | D | "at a cost in motion readout" | holds | Ours below RAW at 2B, 1B and in all three unseen-video seed pairs |

Frozen Cog2Soc drafts (v2, v3; not rebuilt), Cog branch of S: "Full fine-tuning achieves higher Motion cosine" holds;
"At 115k clips, FactorJEPA improves all four predictive-structure diagnostics relative to the two available comparators,
LoRA and the frozen backbone, including Motion cosine, with every 95% interval excluding zero" would CHANGE; "the
staged-adaptation and structured-view contrasts keep their direction, and the Forward L1 gap to LoRA has a 95% interval
including zero" would become incomplete (Western RAW-plain Motion).

## Figures that plot Motion cosine

| Figure | Drafts | What changes | Script that would regenerate it |
|---|---|---|---|
| Figure 3 (forest, 115k) | H C | motion-cos bar 20.0 (green) becomes -7.0 (red) and moves from row 3 to row 7 (rows are sorted by value), between action top-1 (-0.6) and arrow of time (-8.3) | see below |
| density figure | D | nothing: Mask-ratio slope only | its script, below |

Figure 3 is common/figs/forest_115k_col.png and .pdf (label fig:forest). The density figure is
common/figs/density_effects.pdf (label fig:density_effects), built by common/figs/edits/density_effects_fig.py; it does
not plot Motion cosine.

Figure 3 regeneration path (not run): (1) m12b --stage cosine on encoder-only features (or copy the per-clip arrays
from the util's --perclip-out tree) so outputs/full/.../probe_motion_cos/<arm>/intra_inter_ratio.json carries the
encoder-only score_mean and score_ci; (2) src/m13_eval_plot.py metrics_watch regeneration, which writes mcos into
eval_metrics.json from intra_inter_ratio.json; (3) src/utils/tmp/fig6_forest_3panel.py, whose FULL panel is the 115k
column, then crop that panel; (4) the label fixes made by common/figs/edits/forest_relabel_forward_l1.py,
forest_numbers_9pt.py, forest_tick_gap_and_nicks.py and forest_drop_times.py. Those four edit a fixed 1842x2372 raster
by pixel coordinates, so they will not apply to a new render; their effects (row label forward L1, 9 pt values, no x
suffix, tick spacing) need to move into the plot script.

Outside the three open drafts, src/utils/tmp/fig6_forest_3panel.py (3-panel forest) and the m13 metrics_watch figures
(forest_plot_*, scale_replication, eval_scorecard_combined) also plot Motion cosine at 2B and 1B 10k.

## Context, not printed

Head-only Motion cosine is 0.43 to 0.62 at 2B, 0.30 to 0.49 at 1B 10k (0.05 to 0.19 for the three WiSE-FT
interpolations), 0.35 to 0.48 on unseen videos, 0.22 to 0.28 on Western clips, and 0.45 (Ours) versus 0.11 (LoRA) at
115k; encoder-only values are 0.006 to 0.233. At 115k the saved
Motion cosine lead of FactorJEPA over LoRA came from its head. The three stage-checkpoint arms on the unseen-video set
(stage1only, stage2only, stages) have identical encoder features (0.031 each), as the M2 analysis noted.
The 115k video-clustered intervals use the source-video ids of utils.action_labels._extract_video_id as changed on
Dec 3 2026 (N30: the 845 chunked clips of 3 source videos grouped by source video, 141 videos in the 115k test set);
the 10k, unseen-video and Western sets have no chunked clips, so their intervals do not depend on that change.

## Reproduce (devbox, CPU)

Download (about 1 GB plus 181 MB of tags) with huggingface_hub.snapshot_download from anonymousML123/factorjepa-outputs:
each set's probe_motion_cos folder (no dotfiles), probe_action/action_labels.json, and data/full_local/tags.json. Then,
from the download folder, run src/utils/motion_cos_encoder_only.py with the five --eval-set specs, --head-width 48,
--recompute-tol 1e-5, and the --pair, --seed-family, --seed-pairs, --rival, --rank-corr and --forest specs recorded
under "inputs" in E (about 140 s), and src/utils/density_split.py on the encoder-only tree with the arms, pairs and
bin rule recorded in ED.
