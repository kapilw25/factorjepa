# 🧭 FactorJEPA TODOs (new direction)

**ICML 2027:** diagnostic evaluation → mathematical characterization → validated DENSEWORLD-115k evaluation benchmark → controlled training interventions.
**Human-Centric AgMS (W4):** the diagnosis by scene type, human check v1 and the city held-out retrain, plus one M1 paragraph; no "validated benchmark" claim.
**Continual Causality:** reframed as a diagnosis of what continual adaptation gains and costs (abstract, introduction and title done); numbers unchanged, no math, no benchmark claim.
**Submitted AAAI workshops (Cog2Soc, Data2AgentEx):** camera-ready only, if accepted.

| 📄 Paper | ⏰ Due (PST) | 🧊 Results freeze | 🧩 Main contribution |
|---|---|---|---|
| 🔁 Continual Causality | Tue Dec 8, 3:59 AM (Dec 7 AoE) | Sun Dec 6 | What continual adaptation gains and costs: seven adaptation methods on 13 diagnostics, controlled interventions on one staged update; retention (G1) if it lands |
| 🚗 Human-Centric AgMS (W4) | Fri Dec 25, 8:59 PM | Tue Dec 22 | Diagnosis by scene type (occlusion, road-user type, city, density), human check v1, city held-out retrain |
| 🏛️ ICML 2027 | abstract Fri Jan 15, 3:59 AM; paper Sat Jan 23, 3:59 AM (Jan 14 and Jan 22 AoE) | Sun Jan 10 | Diagnosis → M1 and M2 → validated evaluation benchmark (gate below) → controlled interventions, in 8 pages |
| 👥 Cog2Soc (#14), 📦 Data2AgentEx (#11) | results Thu Dec 10 and Sun Dec 13 | n/a | camera-ready if accepted |

Results-freeze dates confirmed by the owner (Thu Dec 3 2026, ~6:10 PM PST). Rows in every table are sorted by RoI (🔥, then 🟢, 🟡, 🔵), then by start date.

**Legend:** 🔴 open · ⏳ queued · 🟡 running or partly done · ✅ done · ⛔ blocked · ⚪ waiting or closed · 👤 owner does it · ⬜ not in this paper · 🖥️ GPU · 📊 CPU · ✍️ writing · 👥 human · stage 🔬 diagnose · 📐 math · 🧪 validate · 🎯 intervene · RoI 🔥 high · 🟢 medium · 🟡 optional · 🔵 deferred

## 🧭 Direction → tasks

| 🧭 Stage | 📄 What it must show | 🖥️ GPU tasks | ✍️ 👥 Other tasks |
|---|---|---|---|
| 🔬 Diagnostic evaluation | which skills a continual update gains and which it costs, by scene type, on unseen videos and on source-like clips | G1 | N1, N3, N9 |
| 📐 Mathematical characterization | M1: how much of the FactorJEPA vs RAW gap is seed, source video or clip; M2: why predictive gains cost motion and coherence (L1 median shrinkage) | G2 | N2, N5 |
| 🧪 Validated benchmark | humans agree with the automatic labels, test split disjoint by video or city, density on all 5 axes, a clear difference from existing suites, release terms | G4 | N3, N4, H1, H2 |
| 🎯 Controlled training interventions | what each training choice does: views, stages, seeds, background (done), then full fine-tuning and a continual-learning rival at 115k | G3, G5 | none |

ELI5: find what an update teaches the model and what it costs, explain the pattern with a formula, prove the test clips are fair, then change one training choice at a time.

**✅ Done so far** (no new GPU run since Mon Nov 30; every number is in the drafts):

| ✅ Result | 📄 What it shows | 🧭 Stage |
|---|---|---|
| 🎬 Video held-out test | 1,702 clips from 136 videos unused in training; the 1B ladder keeps its signs | 🧪 |
| 🌱 Seeds, FactorJEPA minus RAW | Mask-ratio slope −0.0013 [−0.0016, −0.0010] in seed 1, +0.0011 and −0.0051 in seeds 2 and 3; mean −0.0018 [−0.0095, +0.0060], within noise | 📐 |
| 🧮 M1 variance split (N2) | Mask-ratio slope: the SD of the gap across seeds (0.0031) is 23× one seed's video-clustered error, so seeds hold 99.5% of the variance and ~15 seeds would be needed to separate it; Future-frame L1, forward L1 and Motion cosine separate with 3 seeds ([M1 result](v4_AAAI_workshop/common/results/m1_variance_split_1B10k_heldout.json)) | 📐 |
| 🎲 Random-view control | random views with the same mask statistics do not flatten the slope | 🎯 |
| 🧩 Stage checkpoints | Mask-ratio slope 0.0579 → 0.0568 → 0.0555 → 0.0511 across the stages of one run | 🎯 |
| 🔀 Background swap, 327 pairs | whole-clip error stays within its interval; road-user error rises 0.022 to 0.024 in all four models; FactorJEPA minus RAW −0.0003 | 🎯 |
| 🚗 Road-user forecasting probe | entry AUROC about 0.81 for every model (label-only 0.66) | 🔬 |
| 🧑‍⚖️ Human check v0 | 100 pairs, 3 raters, 70% confirmed [58, 80], κ 0.79 | 🧪 |
| 🌍 Western clips, 4 models | every ladder sign holds | 🔬 |
| ✍️ Continual reframe and title | diagnosis framing, numbers unchanged (99abe00b, 1b1a6685) | 🔬 |

## 🖥️ GPU tasks

One RTX PRO 6000 (96 GB), user fj. Jobs run one at a time through the queue (`src/utils/gpu_queue.py`), and each arm is uploaded to HF on exit. The box has been idle since Mon Nov 30 ~10:50 PM PST by owner order, and no 🖥️ row starts without the owner's go.

| # | 🧩 Task | 🧭 Stage | ❓ Reviewer concern it answers | 🔁 Dec 8 | 🚗 Dec 25 | 🏛️ ICML | ⏱️ Cost | 📅 Start | 🚦 Status | 💰 RoI |
|---|---|---|---|---|---|---|---|---|---|---|
| G1 | 📚 Retention on the remaining Western reference clips (1B) | 🔬 | Continual judges: retention unmeasured (ChatGPT: +4 pp) | ✅ | ✅ | ✅ | ~3 GPU-h | Dec 3 | ⏳ owner go Dec 3; commands in [runbook](runbook_gpu.md), owner launches (box refused SSH at 6 PM) | 🔥 |
| G2 | 🌱 Seeds 4 and 5 for FactorJEPA, RAW and LoRA (M1: 5 seeds narrow the Mask-ratio interval to ±0.0038, ~15 to exclude zero) | 📐 | 1 · RAW does about as well | ⬜ | 🟡 | ✅ | ~6 runs | Dec 10 | ⏳ owner pick Dec 3: keep as a bound on the gap, after G1 | 🟢 |
| G3 | 🏋️ Full fine-tuning, 1B·115k | 🎯 | 5 · no full fine-tuning at 115k | ⬜ | 🟡 | ✅ | ~31 GPU-h | Dec 12 | ⛔ owner's go | 🟢 |
| G4 | 🏙️ City held-out retrain | 🧪 | 7 · audit set and clip-level split (ChatGPT: +3 pp) | ⬜ | ✅ | ✅ | 35 to 90 GPU-h | Dec 18 | ⛔ owner's go; city split being drawn on CPU (Dec 3) | 🟢 |
| G5 | 🧯 CaSSLe or EWC rival (code never run end to end) | 🎯 | Continual: no continual-learning rival (+1 to +2 pp, estimate) | ⬜ | ⬜ | 🟡 | ~6 GPU-h | Dec 15 | 🟡 code being finished on CPU (Dec 3) | 🟡 |

**❓ Concern** (from the [main track](official_review/v1_AAAI27_main.md) and [student abstract](official_review/v3_AAAI27_student_abstract.md) reviews): 1 RAW does about as well · 2 evidence only in the latent space · 3 density on 2 of 5 axes · 4 no failure analysis by scene type · 5 no full fine-tuning at 115k · 6 rivals win the temporal rows · 7 audit set and clip-level split · 9 positioning against evaluation suites.

## 🚚 GPU queue on the box (RoI order)

| Order | 🧩 Job | 🚦 Status |
|---|---|---|
| 1 | G1 retention, rest of the 1B Western reference clips ([runbook](runbook_gpu.md)) | ⏳ owner launches |
| 2 | G2 seeds 4 and 5, a bound on the gap (M1: settling it needs ~15 seeds) | ⏳ after G1, owner pick Dec 3 |
| 3 | G3 full fine-tuning, 1B·115k | ⛔ owner's go |
| 4 | G4 city held-out retrain | ⛔ owner's go |
| later | 🟡 G5 CaSSLe or EWC | ✍️ code never run end to end |

## ✍️ Non-GPU tasks

| # | 🧩 Task | 🧭 Stage | ❓ Concern | 🔁 Dec 8 | 🚗 Dec 25 | 🏛️ ICML | ⏱️ Cost | 📅 Start | 🚦 Status | 💰 RoI |
|---|---|---|---|---|---|---|---|---|---|---|
| N6 | 📧 E-mail Cog2Soc chairs about the other venues | none | disclosure | ⬜ | ⬜ | ⬜ | 10 min | now | 👤 draft ready, owner sends | 🔥 |
| N7 | 📝 Tell Continual chairs about the preprint | none | originality rule | ✅ | ⬜ | ⬜ | 10 min | now, before Dec 7 AoE | 👤 owner | 🔥 |
| N1 | ✍️ Reframe Continual as a diagnosis: abstract, intro, discussion; owner picks the title | 🔬 | 1, 2, 6 | ✅ core | ✅ reuse | ✅ reuse | ~1 day | Dec 2 | 🟡 abstract, intro, title done; discussion open | 🔥 |
| N2 | 📊 M1 variance split by seed, source video and clip (CPU, [M1 script](../src/utils/variance_split.py)) | 📐 | 1, 7 | ✅ one sentence (owner pick Dec 3) | ✅ | ✅ math | ~4 h | Dec 3 | ✅ Thu Dec 3, result in Done so far | 🔥 |
| N3 | 📊 Breakdown by scene type: occlusion, road-user type, city, density (CPU) | 🔬 🧪 | 3, 4 | 🟡 if room | ✅ core | ✅ | ~1 day | Dec 4 | 🟡 started Dec 3 (CPU), with density axes 3 to 5 | 🔥 |
| N8 | ✍️ Human-Centric rewrites, abstract first | 🔬 | judges | ⬜ | ✅ | ⬜ | ~1 day | by Dec 18 | 🟡 partly done | 🔥 |
| N10 | 🏛️ ICML writing: the four stages in 8 pages | all | all | ⬜ | ⬜ | ✅ | Jan 10 to 22 | Jan 10 | 🔴 | 🔥 |
| N4 | ✍️ Positioning against video world-model suites | 🧪 | 9 | 🟡 one sentence | ✅ | ✅ | ~1 day | Dec 5 | 🟡 started Dec 3 | 🟢 |
| N9 | 📈 Horizon curve, per-Δt errors | 🔬 | 6 | ⬜ | ✅ | ✅ | to measure | Dec 7 | ⏳ only slopes saved | 🟢 |
| N5 | 📊 M2 shrinkage test (CPU) | 📐 | 5, 6 | ⬜ | 🟡 | ✅ math | ~1 day | Dec 8 | 🟡 started Dec 3, with T2 | 🟢 |
| N11 | 🎓 Camera-ready for accepted workshops (Cog2Soc Thu Dec 10, Data2AgentEx Sun Dec 13) | none | none | ⬜ | ⬜ | ⬜ | 1 h each | on decision | ⚪ waiting | 🟢 |
| N12 | 📧 Watchdog e-mail password | none | ops | ⬜ | ⬜ | ⬜ | 5 min | owner | 👤 old password rejected | 🟡 |
| N13 | 🛑 Stop the box, rotate the HF token | none | spend, secret | ⬜ | ⬜ | ⬜ | 10 min | after Dec 25 | 👤 owner, 3 approvals | 🟡 |

## 📝 Text fixes from earlier audits

| # | 🧩 Fix | 📄 Paper | ⏱️ Cost | 💰 RoI |
|---|---|---|---|---|
| T1 | 📏 Effect sizes, not interval widths (Cog2Soc done) | 🔁 🚗 🏛️ | ~30 min | 🟢 |
| T2 | 📏 115k raw effects, clustered by source video (needs the 115k per-clip data) | 🔁 🚗 🏛️ | ~2 h | 🟢 |
| T3 | 🖥️ Compute line: GPU type and hours per run (1B measured, 2B unknown) | 🔁 🚗 🏛️ | ~20 min | 🟡 |
| T4 | 🧾 Norm layers in the method, one clause (👤 owner call) | 🔁 🚗 🏛️ | ~10 min | 🟡 |
| T5 | 🔤 Figure 1 labels at 9 pt (👤 owner call; pixel thickening failed the audit) | 🔁 🚗 🏛️ | owner call | 🟡 |
| T6 | 📤 Upload as paper.pdf (👤 each upload) | 🔁 🚗 🏛️ | 1 min | 🟡 |

## 👥 Human rating

| # | 🧩 Task | ❓ Concern | 🔁 Dec 8 | 🚗 Dec 25 | 🏛️ ICML | ⏱️ Cost | 📅 Start | 🚦 Status | 💰 RoI |
|---|---|---|---|---|---|---|---|---|---|
| H1 | 🧑‍⚖️ Human check v1: 300 clips, 3 raters, on the existing [rating page](https://claude.ai/artifact/15dFbZR5JVvphkwQwsD7q6) (v0: 100 pairs, κ 0.79) | 7 | ⬜ | ✅ | ✅ seed | 3× the Nov 29 round | Dec 6 | 🟡 300-clip sample being drawn (Dec 3); raters needed | 🔥 |
| H2 | 👥 Human labels to ~1,000 with agreement, datasheet, release as video IDs and timestamps | 7 | ⬜ | ⬜ | ✅ gate | several days | Dec 14 | 🟡 datasheet and release list drafting (Dec 3) | 🟢 |

## 🚦 Benchmark gate (ICML)

Call DENSEWORLD-115k "a validated benchmark" only if all hold; otherwise "an evaluation set we release".

| ✅ | Condition |
|---|---|
| ⬜ | At least 1,000 human labels with agreement reported (H1, H2; 100 pairs so far, κ 0.79) |
| 🟡 | A video- or city-disjoint test split: video-disjoint test for the 1B models done (1,702 clips); city held-out retrain open (G4) |
| ⬜ | All 5 density axes measured against BDD100K and nuScenes: count density and occupancy done; occlusion, interaction pressure and heterogeneity open (N3) |
| ⬜ | A stated difference from existing video world-model suites (N4) |
| ⬜ | Release terms: video IDs and timestamps, datasheet (H2) |

More clips answer no review on their own: the reviews asked for disjoint splits, human labels, density on every axis and positioning, not size.

## 🧮 Math gate (ICML), Sun Dec 20

M1 and M2 go into a paper only if they hold on the data.

| ✅ | Condition |
|---|---|
| ✅ | M1 (N2) splits the FactorJEPA minus RAW variance into seed, source video and clip, and explains why seed 1's interval (−0.0016 to −0.0010) excludes zero while the 3-seed interval (−0.0095 to +0.0060) does not: a one-seed interval resamples test videos only, and the seed term it leaves out is 99.8% of the variance (seed SD 0.0031 vs video error 0.00014); G2 at 5 seeds gives ±0.0038, zero is excluded only at ~15 |
| ⬜ | M2 (N5): L1 median shrinkage accounts for the prediction vs motion trade-off in the saved results |

## 💰 GPU budget

| Phase | 🖥️ GPU-h | 💰 RoI |
|---|---|---|
| 🔁 Continual (G1) | ~3 | 🔥 |
| 🚗 Human-Centric (G4) | 35 to 90 | 🟢 |
| 🏛️ ICML interventions (G2, G3) | ~31 plus G2 if kept (6 runs) | 🟢 |
| 🏛️ ICML optional (G5) | ~6 | 🟡 |

Sources: the owner's 12-row plan (Wed Dec 2 2026, ~4:30 AM PST), the official AAAI-27 reviews ([main track](official_review/v1_AAAI27_main.md), [student abstract](official_review/v3_AAAI27_student_abstract.md)), the ICML kit ([kit.json](v6_ICML_2027/feedback/input/kit.json)) and [venues.md](v4_AAAI_workshop/venues.md); submissions on the [Workshop Deadlines](https://claude.ai/artifact/FemMusSPv4xxXJBTWGcw6b) page. Workshop log (judge scores, GPU results per submission, done and closed tasks): [v4_AAAI_workshop/TODOs.md](v4_AAAI_workshop/TODOs.md).
