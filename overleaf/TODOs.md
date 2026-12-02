# ✅ FactorJEPA TODOs (workshops and ICML 2027)

Updated Wed Dec 2 2026, 4:31 AM PST. One TODO file for the four FactorJEPA workshop drafts and ICML 2027 (owner order Fri Nov 27 ~7:00 PM PST), with [venues.md](v4_AAAI_workshop/venues.md). It replaces `v2_Cog2Soc/TODOs.md`, archived at [legacy/v2_Cog2Soc/TODOs.md](v4_AAAI_workshop/legacy/v2_Cog2Soc/TODOs.md). Submissions are tracked on the [Workshop Deadlines](https://claude.ai/artifact/FemMusSPv4xxXJBTWGcw6b) page, not here. Sources: the official AAAI-27 reviews ([main track](official_review/v1_AAAI27_main.md), reject; [student abstract](official_review/v3_AAAI27_student_abstract.md), weak accept and borderline) and, per draft, the judges in `feedback/output/<draft>/`. The shared sections live once in [common](v4_AAAI_workshop/common/), so a shared fix reaches all four drafts in one [build](v4_AAAI_workshop/build_all.py).

Layout (owner order Sat Nov 28, 9:55 PM PST): the GPU, non-GPU and human-annotation tables hold only open work (running, queued, open, blocked, owner); finished and closed rows live in the Done table. Every table cell has at most five words.

**Legend:** 🔴 open · ⏳ queued · 🟡 running · ✅ done · 👤 a person does it · ⚪ closed · ⛔ blocked · 🟢 ChatGPT · 🟠 Claude (claude.ai) · 🔵 Gemini · 🟣 Claude fresh · 📜 official review

**💰 RoI** (acceptance gain per hour): 🔥 high · 🟢 medium · 🔸 low. Rows are ranked by RoI.

## 🎯 Where each draft stands

| 📄 Draft | ⏰ Due (PST) | 🟢 ChatGPT | 🟠 Claude | 🔵 Gemini | 🟣 Claude fresh |
|---|---|---|---|---|---|
| 👥 [v3 Cog2Soc](v4_AAAI_workshop/v3_Cog2Soc_fixes/0_main.pdf) | ✅ submitted Mon 3:46 AM, #14 | 🔹 68, 65% | 🔹 60, 55% | 🔹 71, 62% | 🔹 51, 40% |
| 📦 [v4 Data2AgentEx](v4_AAAI_workshop/v4_Data2AgentEx/0_main.pdf) | 🟡 Tue Dec 1, 9 PM | 🔹 77, 79% | 🔹 61, 70% | 🔹 76, 84% | 🔹 57, 60% |
| 🔁 [v5 Continual Causality](v4_AAAI_workshop/v5_Continual_Causality/0_main.pdf) | 🟡 Tue Dec 8, 3:59 AM (Dec 7 AoE, extended) | 🔹 60, 46% | 🔹 51, 35% | 🔹 65, 54% | 🔹 47, 30% |
| 🚗 [v1 Human-Centric](v4_AAAI_workshop/v1_Human_Centric/0_main.pdf) | 🟢 Fri Dec 25, 8:59 PM | 🔹 75, 77% | 🔹 53, 60% | 🔹 76, 88% | 🔹 54, 50% |

Scores are out of 100, then the judge's acceptance probability, scored at commit 52c2809c. A later Cog2Soc reviewer (Sat Nov 28) gave 69/100 and 63% for a clean four-page version. Previews with pending results (not for submission): [Cog2Soc](v4_AAAI_workshop/preview_Cog2Soc_skeleton/0_main.pdf), [Data2AgentEx](v4_AAAI_workshop/preview_Data2AgentEx_skeleton/0_main.pdf), [Continual](v4_AAAI_workshop/preview_Continual_skeleton/0_main.pdf), [Human-Centric](v4_AAAI_workshop/preview_HumanCentric_skeleton/0_main.pdf).

## 🧭 New direction: diagnose, math, benchmark, interventions

Owner pick Wed Dec 2 2026, ~4:30 AM PST: staged switch from a method paper. Continual gets the reframe only (numbers unchanged); Human-Centric adds the scene-type breakdown, human check v1 and the city retrain; ICML gets all four stages.

### 📋 Plan, highest return first (🖥️ rows need the owner's go; the box stays idle until then)

| # | Task | Type | 🔁 Dec 8 | 🚗 Dec 25 | 🏛️ ICML | Cost | Concern | Start by | ROI |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Reframe Continual as a diagnosis: abstract, intro, discussion; owner picks the title | ✍️ | ✅ core | ✅ reuse | ✅ reuse | ~1 day | 1, 2, 6 | Dec 3 | 🔥 |
| 2 | M1 variance split | 📊 CPU | 🟡 one sentence | ✅ | ✅ math | ~4 h | 1, 7 | Dec 3 | 🔥 |
| 3 | Retention on the remaining Western reference clips (1B) | 🖥️ | ✅ | ✅ | ✅ | ~3 GPU-h | Continual judges | Dec 3 | 🔥 |
| 4 | Breakdown by scene type: occlusion, road-user type, city, density | 📊 CPU | 🟡 if room | ✅ core | ✅ | ~1 day | 3, 4 | Dec 4 | 🔥 |
| 5 | Positioning against video world-model suites | ✍️ | 🟡 one sentence | ✅ | ✅ | ~1 day | 9 | Dec 5 | 🟢 |
| 6 | Human check v1: 300 clips, 3 raters, on the existing rating page | 👥 | ⬜ | ✅ | ✅ seed | 3× the Nov 29 round | 7 | Dec 6 | 🔥 |
| 7 | M2 shrinkage test | 📊 CPU | ⬜ | 🟡 | ✅ math | ~1 day | 5, 6 | Dec 8 | 🟢 |
| 8 | Seeds 4 and 5 for FactorJEPA, RAW and LoRA (M1 decides how many) | 🖥️ | ⬜ | 🟡 | ✅ | from M1 | 1 | Dec 10 | 🟢 |
| 9 | Full fine-tuning, 1B·115k | 🖥️ | ⬜ | 🟡 | ✅ | ~31 GPU-h | 5 | Dec 12 | 🟢 |
| 10 | City held-out retrain | 🖥️ | ⬜ | ✅ | ✅ | 35 to 90 GPU-h | 7 | Dec 18 | 🟢 |
| 11 | Human labels to ~1,000, datasheet, release as video IDs and timestamps | 👥 ✍️ | ⬜ | ⬜ | ✅ gate | several days | 7 | Dec 14 | 🟢 |
| 12 | CaSSLe or EWC rival (code never run end to end) | 🖥️ | ⬜ | ⬜ | 🟡 | ~6 GPU-h | Continual | Dec 15 | 🟡 |

**Concern** (from the [main track](official_review/v1_AAAI27_main.md) and [student abstract](official_review/v3_AAAI27_student_abstract.md) reviews): 1 RAW does about as well · 2 evidence only in the latent space · 3 density on 2 of 5 axes · 4 no failure analysis by scene type · 5 no full fine-tuning at 115k · 6 rivals win the temporal rows · 7 audit set and clip-level split · 9 positioning against evaluation suites.

🚦 **Gate for saying "validated benchmark" at ICML:** at least 1,000 human labels with agreement reported, a video- or city-disjoint test split, all 5 density axes measured against BDD100K and nuScenes, a stated difference from existing suites, and release terms. If any of these is missing, write "an evaluation set we release".

🧮 **Math gate, Sun Dec 20:** M1 (variance split by seed, source video and clip) and M2 (L1 median shrinkage behind the prediction and motion trade-off) go in only if they hold on the data.

## 🗓️ GPU results per submission

✅ = in the draft or planned to land in time for it; ❌ = not included (too late, or off the venue's topic). Results go into a draft only after the owner's review.

| 🧩 GPU task | 👥 Cog2Soc, Nov 30 | 📦 Data2AgentEx, Dec 1 | 🔁 Continual, Dec 7 AoE | 🚗 Human-Centric, Dec 25 | 📝 Note |
|---|---|---|---|---|---|
| 🎬 Video held-out test | ✅ | ✅ | ✅ | ✅ | done, in all drafts |
| 🎲 Random-view control | ✅ | ✅ | ✅ | ✅ | done, Table 2 row |
| 📊 Density split | ✅ | ✅ | ✅ | ✅ | done, in v3 §5 |
| 🌍 Western clips, 4 models | ✅ | ✅ appendix | ✅ + retention row | ✅ | done, signs all hold |
| 🌱 FactorJEPA seeds 2, 3 | ✅ revision | ✅ | ✅ | ✅ | done, mean 0.0528 |
| 🌱 RAW seeds 2, 3 | ✅ | ✅ | ✅ | ✅ | done, FJ flatter 2 of 3 |
| 🌱 LoRA seeds 2, 3 | ❌ | ✅ | ✅ | ✅ | done, LoRA mean 0.0534 |
| 🧩 Stage checkpoints | ❌ | ❌ | ✅ | ❌ | done, mask falls each stage |
| 🔀 Background swap test | ❌ | ❌ | ✅ | ❌ | done, no model moves |
| 📚 General video retention | ❌ | ❌ | ❌ | ❌ | no clip set yet |
| 🚗 Road-user forecasting probe | ❌ | ❌ | ❌ | ✅ | done, in v1 preview |
| 🏙️ City held-out retrain | ❌ | ❌ | ❌ | ✅ | planned Dec 18 |
| 🏋️ Full fine-tuning, 115k | ❌ | ❌ | ❌ | ❌ | not planned |

## 🖥️ GPU tasks

One RTX PRO 6000 (96 GB), user fj, whole box since Sat Nov 28 (FactorJEPA-only since Sun Nov 29 6:05 PM PST, 144 GB disk free); jobs run one at a time through the queue (`src/utils/gpu_queue.py`), each arm uploaded to HF on exit.

| 🧩 Task | 📄 Draft | ⏰ ETA (PST) | 🚦 Status | 💰 RoI |
|---|---|---|---|---|
| 📚 Retention on Western reference clips (rest of 1B) | 🔁 v5 | ⏰ not queued (owner keeps the box idle, Mon Nov 30 ~10:50 PM) | ⚪ not queued, ~3 GPU-h | 🔥 high, Continual +4 pp (ChatGPT judge) |
| 🏙️ City held-out retrain | 🚗 v1 | ⏰ not queued | 🔴 open, 35 to 90 h | 🟢 medium, Human-Centric +3 pp (ChatGPT judge) |
| 🧯 CaSSLe or EWC rival, 1B | 🔁 v5 | ⏰ not queued | 🔴 code never run to the end, ~6 h | 🟢 medium, Continual +1 to +2 pp (estimate) |
| 📧 Watchdog e-mail password | 🔗 ops | 👤 owner | 🔴 old password rejected | 🔸 low, alerts by e-mail |
| 🛑 Stop box, rotate token | 🔗 all | 👤 after Dec 25 | 🔴 owner | 🔸 low, spend, secret |

ELI5: the big computer re-tests the saved models on new clips and trains a few more.

## 💻 Non-GPU tasks

Writing and CPU work on the Mac; every change is rebuilt with all gates (pages, anonymity, disclosure, drift, AI signatures).

| 🧩 Task | 📄 Draft | ⏰ ETA (PST) | 🚦 Status | 💰 RoI |
|---|---|---|---|---|
| 📧 E-mail Cog2Soc chairs: other venues | 👥 v3 | 👤 now, after submit | 🔴 draft ready, owner sends | 🔥 high, disclosure |
| 📏 Effect sizes, not widths | 📦 v4, 🔁 v5, 🚗 v1 | ⏰ Tue Dec 1, before 9 PM | 🔴 v3 done, others open | 🟢 medium, statistical clarity |
| 🖥️ Compute line (GPU, hours) | 🔗 all | ⏰ Tue Dec 1, before 9 PM | 🟡 1B measured, 2B unknown | 🔸 low, checklist C15 |
| 📏 115k raw effects, clustered | 🔗 all | ⏰ Tue Dec 1 | 🔴 needs 115k per-clip data | 🟢 medium, plain-unit effects |
| 📝 Tell Continual chairs: preprint | 🔁 v5 | 👤 before Dec 7 AoE | 🔴 owner | 🔥 high, originality rule |
| ✍️ v1 rewrites, abstract | 🚗 v1 | ⏰ Fri Dec 18 | 🟡 rest after probe | 🔥 high, first thing read |
| 🧾 Norm layers in method | 🔗 all | 👤 owner call | 🔴 asked, one clause | 🔸 low, method completeness |
| 📈 Horizon curve, per-Δt errors | 🚗 v1 | ⏰ Mon Dec 7 | ⏳ only slopes saved | 🟢 medium, planning horizon |
| 🔤 Figure 1 labels, 9 pt | 🔗 all | 👤 owner call | 🔴 thickening failed | 🔸 low, readability |
| 📤 Upload as paper.pdf | 🔗 all | 👤 each upload | 🔴 owner | 🔸 low, file name |

ELI5: fix words, tables and small pictures on the laptop.

## 🧑‍⚖️ Human-annotation tasks

Anything that cannot finish without a human rater lives here. Kit: [Label check page](https://claude.ai/artifact/15dFbZR5JVvphkwQwsD7q6), 100 short clips (60 candidates, 40 negatives, three density levels); share as "Can use" with signed-in raters.

No open human-annotation task: the 100-clip check is done (see the Done table).

ELI5: real people watch 100 short street clips and say whether the computer's pairs really interact.

## ✅ Done and closed

| 🧩 Task | 📄 Draft | ⏰ Done (PST) | 🚦 Result | 💰 RoI |
|---|---|---|---|---|
| 🚗 Road-user forecasting probe | 🚗 v1 | ✅ Mon Nov 30, 10:07 PM | ⚪ entry AUROC ~0.81 all models (label-only 0.66); grid not above persistence | 🔥 high, v1 top fix |
| 🧩 Stage checkpoints | 🔁 v5 | ✅ Mon Nov 30, 7:43 PM | ✅ mask 0.0579→0.0511 | 🟢 medium, stream evidence |
| 🔀 Background swap test | 🔁 v5 | ✅ Mon Nov 30, 5:50 PM | ⚪ all changes include zero | 🟢 medium, causal angle |
| 🌱 LoRA seeds 2, 3 | 📦 v4, 🔁 v5, 🚗 v1 | ✅ Mon Nov 30, 12:33 PM | ✅ mean 0.0534, FJ 0.0528 | 🟢 medium, run variance |
| 📤 Cog2Soc final re-upload | 👥 v3 | ✅ Mon Nov 30, 3:46 AM | ✅ 82805c96, new title | 🔥 high, venue fit |
| ✍️ Cog2Soc review rewrites | 👥 v3, 🔗 all | ✅ Mon Nov 30, 3:39 AM | ✅ Part E, E.2, E.3 | 🟢 medium, claim precision |
| 🪝 Page-1 hook figure | 👥 v3, 🚗 v1 | ✅ Mon Nov 30, 1:23 AM | ✅ Figure 1 all real | 🟢 medium, page-1 clarity |
| 🖼️ Real frames, Figure 1 | 🔗 all | ✅ Mon Nov 30, 1:23 AM | ✅ faces, plates blurred | 🟢 medium, dataset evidence |
| 🔁 Seed fixes in v4, v5, v1 | 📦 v4, 🔁 v5, 🚗 v1 | ✅ Mon Nov 30, ~2:55 AM | ✅ shared §4, Table 3 | 🔥 high, claim matches evidence |
| ⚖️ Matched-code seeds, FJ vs RAW | 🔗 all | ✅ Mon Nov 30, 2:44 AM | ⚠️ FJ flatter 2 of 3 | 🔥 high, reviewer seed concern |
| 🌱 RAW seed 2 | 🔗 all | ✅ Mon Nov 30, 2:44 AM | ⚠️ mask 0.0539, pair reversed | 🔥 high, seed-level claim |
| 📊 Density, scene-controlled | 🔗 all | ✅ Mon Nov 30, 12:49 AM | ✅ grows with pixel share | 🔥 high, Cog2Soc finding |
| 📊 Agreement, precision, recall | 🔗 all | ✅ Sun Nov 29, 11:31 PM | ✅ 70% [58, 80], κ 0.79 | 🔥 high, label validity |
| ✍️ Rate 100 clips, 3 raters | 🔗 all | ✅ Sun Nov 29, 11:12 PM | ✅ 300 yes/no answers | 🔥 high, reviewer's top fix |
| 🌱 Seed pass, §6 seed line | 👥 v3 | ✅ Sun Nov 29, 9:56 PM | ✅ seed spread stated | 🔥 high, reviewer A.4 |
| 🔎 HF dataset anonymity check | 🔗 all | ✅ Sun Nov 29, 9:56 PM | ✅ restore cards Dec 26 | 🔸 low, blind review |
| 🌱 RAW seed 3 | 🔗 all | ✅ Sun Nov 29, 9:53 PM | ✅ mask 0.0575 | 🔥 high, seed-level claim |
| 📤 Cog2Soc first submission | 👥 v3 | ✅ Sun Nov 29 | ✅ owner submitted | 🔥 high, venue fit |
| 🌱 FactorJEPA seeds 2, 3 | 🔗 all | ✅ Sun Nov 29, 10:20 AM | ⚠️ mask slope 0.0528 vs RAW 0.0523 | 🔥 high, headline claim spread |
| 🫥 Cog2Soc footnote dropped | 👥 v3 | ✅ Sun Nov 29, 7:20 AM | ✅ owner pick, gate updated | 🔥 high, blind-review risk |
| 🖼️ Previews, all four drafts | 🔗 all | ✅ Sun Nov 29, 7:15 AM | ✅ results plus skeletons | 🟢 medium, owner review |
| 🌍 Western clips, 4 models | 👥 v3, 🔁 v5, 🚗 v1 | ✅ Sun Nov 29, 12:10 AM | ✅ every ladder sign holds | 🔥 high, cross-cultural check |
| 🎲 Random-view control, 1B·10k | 📦 v4, 🔗 all | ✅ Sat Nov 28, 9:30 PM | ✅ meaningful views needed | 🔥 high, views question |
| 📊 Density split of margin | 🔗 all | ✅ Sat Nov 28, ~9 PM | ✅ grows with crowd density | 🔥 high, crowding premise |
| ✍️ Cog2Soc reframing, new title | 👥 v3 | ✅ Sat Nov 28, ~9 PM | ✅ reviewer rewrites, 4 pages | 🔥 high, contribution first |
| 🧮 Factual fixes, all drafts | 🔗 all | ✅ Sat Nov 28, ~9 PM | ✅ comparators, blocks, Figure 3 | 🔥 high, removes reviewer errors |
| 🎬 Video held-out test | 🔗 all | ✅ Sat Nov 28, 2:48 AM | ✅ 1B ladder keeps signs | 🔥 high, overlap critique |
| 🖼️ Label check kit, 100 clips | 🔗 all | ✅ Sat Nov 28, ~9:45 PM | ✅ live, video clips | 🔥 high, enables the labels |
| 🖥️ Whole box, queue, watchdog | 🔗 all | ✅ Sat Nov 28 | ✅ queue, 15-min reports | 🔥 high, GPU kept busy |
| 🧰 Box setup, held-out clips | 🔗 all | ✅ Fri Nov 27, 11:43 PM | ✅ 1,724 clips cut | 🔥 high, unblocked GPU rows |
| ✍️ v4, v5 rewrites, abstracts | 📦 v4, 🔁 v5 | ✅ Fri Nov 27, 9:32 PM | ✅ judges' rows applied | 🔥 high, first thing read |
| 📚 Continual, causal positioning | 🔁 v5 | ✅ Fri Nov 27, 9:32 PM | ✅ related work, 5 references | 🔥 high, v5 venue fit |
| 🏷️ Rival C named plainly | 🔗 all | ✅ Fri Nov 27, 9:32 PM | ✅ plain continued pretraining | 🔥 high, honest rival list |
| ✍️ v3 rewrites, abstract | 👥 v3 | ✅ Fri Nov 27, 9:25 PM | ✅ abstract, question, Sec 5 | 🔥 high, first thing read |
| 🔎 Dataset card: names removed | 🔗 all | ✅ Fri Nov 27, 9:22 PM | ✅ history squashed | 🔥 high, blind leak stopped |
| 🔤 Causal L1 to Forward L1 | 🔗 all | ✅ Fri Nov 27, 9:22 PM | ✅ text, tables, figure | 🔥 high, no causal misreading |
| 📄 References to page 5 | 🔗 all | ✅ Fri Nov 27, 9:22 PM | ✅ column freed | 🔥 high, room for results |
| 🫥 Footnote: concurrent venues only | 🔗 all | ✅ Fri Nov 27, 7:22 PM | ✅ gate blocks preprint mention | 🔥 high, blind leak stopped |
| 🏷️ Retitle v3, v5 | 👥 v3, 🔁 v5 | ✅ Fri Nov 27, 7:16 PM | ✅ owner pick | 🔥 high, claim matches evidence |
| 🧷 One starting checkpoint stated | 🔗 all | ✅ Fri Nov 27, 7:05 PM | ✅ training clips only | 🔥 high, fair comparison |
| 🎭 Masking called a proxy | 🔗 all | ✅ Fri Nov 27, 7:05 PM | ✅ not real occlusion | 🔥 high, construct validity |
| 🧮 Method text matches code | 🔗 all | ✅ Fri Nov 27, morning | ✅ 3-stage clip curriculum | 🔥 high, main-track R2 |
| 🪜 Attribution ladder, Table 2 | 🔗 all | ✅ Fri Nov 27, morning | ✅ paired, clustered intervals | 🔥 high, ablation critique |
| 🧾 Corpus composition table | 📦 v4 | ✅ Fri Nov 27, 9:32 PM | ✅ Table 3, clips.csv | 🟢 medium, v4 documentation |
| 🖼️ Figure 1 marked generated | 🔗 all | ✅ Fri Nov 27, 9:33 PM | ✅ owner: generated, no blur | 🟢 medium, responsible use |
| ⏱️ Clip length 4-14 s | 🔗 all | ✅ Fri Nov 27, 9:33 PM | ✅ papers and dataset card | 🟢 medium, exact corpus facts |
| 🔍 Figure 3: 9 pt numbers | 🔗 all | ✅ Fri Nov 27, 9:45 PM | ✅ pixel-only, owner pick | 🟢 medium, readability |
| ❓ Why rivals win coherence | 🔗 all | ✅ Fri Nov 27, 9:22 PM | ✅ from saved ladder | 🟢 medium, reviewer ask |
| 📐 Plain diagnostic definitions | 🔗 all | ✅ Fri Nov 27, 9:22 PM | ✅ all 13 defined | 🟢 medium, non-vision readers |
| 🗂️ Judges saved per draft | 🔗 all | ✅ Fri Nov 27, 6:57 PM | ✅ 16 files, verbatim | 🟢 medium, one source |
| 🧾 Table 2 caption exception | 🔗 all | ✅ Fri Nov 27, 7:05 PM | ✅ Ours minus RAW, 2B | 🟢 medium, clear significance |
| 🔢 Slope gains 6.0%, 2.4% | 🔗 all | ✅ Fri Nov 27, 7:05 PM | ✅ from saved results | 🟢 medium, exact numbers |
| ✍️ Shared tone rewrites | 🔗 all | ✅ Fri Nov 27, 7:05 PM | ✅ every number kept | 🟢 medium, tone |
| 🧱 One shared source, gates | 🔗 all | ✅ Fri Nov 27, morning | ✅ all four pass | 🟢 medium, no drift |
| 🔤 Thicken Figure 1 labels | 🔗 all | ⚪ undone Fri Nov 27 | ⚪ failed audit (VM44) | 🔸 low, no gain |
| 🔗 Cross-channel leakage number | 🔗 all | ⚪ closed | ⚪ no factorized predictor | 🟢 medium, main-track R1 |
| 🎞️ RGB decoding results | 🔗 all | ⚪ not planned | ⚪ no room, 4 pages | 🔸 low, student-abstract W4 |
| 🏋️ Full fine-tuning, 1B·115k | 🚗 v1 | ⚪ not planned | ⚪ owner choice, ~31 h | 🟢 medium, third rival |
| 🧯 CaSSLe, EWC rivals | 🔗 all | ⚪ parked, iter18 | ⚪ never finished, never evaluated | 🔸 low, continual rivals |
| 🧪 iter18 dev arms | 🔗 all | ⚪ closed, iter18 | ⚪ variants, FactorJEPA chosen | 🔸 low, internal sweep |

## 🔎 Where each row comes from

| 🧩 Row | 🔗 Source |
|---|---|
| 🎬 Video held-out test | 🟠 S1 · 🔵 v4 C2 |
| 🌍 Western clips | 🟢🟠🔵 v5 C1 |
| 📚 General video retention | 🟠 v5 C1 |
| 🔀 Shortcut test | 🟠 v5 C2 |
| 🎲 Random-view control | 🟢 v4 C3 · 📜 W3 |
| 🧩 Stage checkpoints | 🟢 v5 C2 |
| 🚗 Forecasting probe | 🟢🟠🔵 v1 C1 |
| 🏙️ City held-out retrain | 🟢 v1 C2 |
| 🌱 Seeds | 🔵 v1 C4 |
| 🏋️ Full fine-tuning 115k | 🟢 v1 C4 |
| 🔤 Forward L1 rename | 🟠 S5 · 📜 R2 |
| 📄 References to page 5 | 🟠 shared · 🟢 8 |
| 📝 Tell Continual chairs | 🟢 9 · 🟠 v5 C5 |
| 🏷️ Retitle v3, v5 | 🟠 v3 C2 |
| 🔎 Dataset card check | 🟢🟠🔵 Part D |
| 🔍 Figure 3 audit | visual audit, Nov 27 |
| 📊 Density split | 🟠 S2 · Cog2Soc C.2 |
| 📏 Raw effects, clustered | 🟢 5.2 · 🟣 SH4 |
| 📐 Diagnostic definitions | 🔵 B10 · 🟣 SH6 |
| ❓ Why rivals win | 📜 abstract R2 |
| 🖼️ Figure 1 generated | 🟠 Part D |
| ✍️ Venue rewrites | 🟢🟠🔵 Part E |
| 📚 Continual positioning | 🟠 v5 C3 |
| 🧾 Composition table | 🟠 v4 C4 |
| 📈 Horizon curve | 🟠 v1 C4 |
| 🪝 Hook figure | owner Nov 26 |
| 📤 paper.pdf upload | 🟠 Part D |
| 🫥 Footnote, venues | Part D · Cog2Soc D.2 |
| 🧷 Starting checkpoint | 🟣 SH2 |
| 🎭 Masking proxy | 🟢 S16, M7 |
| 🧾 Table 2 caption | 🟢 S19 · 🟣 SH9 |
| 🔢 Slope gains | 🟠 S5 |
| ✍️ Shared tone rewrites | 🟢 S1 to S23 |
| 🧮 Method matches code | 📜 main R2 |
| 🪜 Attribution ladder | 📜 main R2 |
| 🔗 Leakage number | 📜 main R1 |
| 🎞️ RGB decoding | 📜 abstract W4 |
| ✍️ Human label check | 🟢🟠🔵 v3, v4 C1 |
| 🧮 Factual fixes, reframing | Cog2Soc reviewer, Nov 28 |
| 🧾 Norm layers | draft agent, Nov 28 |
