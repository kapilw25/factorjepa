# 📚 FactorJEPA plan details

Companion to [TODOs.md](../overleaf/TODOs.md), which keeps only the three task tables (GPU, Non-GPU, Human labels).

## ⏰ Papers and deadlines

| 📄 Paper | ⏰ Due (PST) | 🧊 Results freeze | 🧩 Main contribution |
|---|---|---|---|
| 🏛️ ICML 2027 | abstract Fri Jan 15, 3:59 AM; paper Sat Jan 23, 3:59 AM (Jan 14 and Jan 22 AoE) | Sun Jan 10 (math gate Sun Dec 20) | Diagnosis → M1 and M2 → validated evaluation benchmark (gate below) → controlled interventions, in 8 pages |
| 🔁 Continual Causality | Tue Dec 8, 3:59 AM (Dec 7 AoE) | Sun Dec 6 | What continual adaptation gains and costs: seven adaptation methods on 13 diagnostics, controlled interventions on one staged update; retention (G1) if it lands. No math, no benchmark claim |
| 🚗 Human-Centric AgMS (W4) | Fri Dec 25, 8:59 PM | Tue Dec 22 | Diagnosis by scene type, human check v1, city held-out retrain, one M1 paragraph; no "validated benchmark" claim |
| 👥 Cog2Soc (#14), 📦 Data2AgentEx (#11) | results Thu Dec 10 and Sun Dec 13 | n/a | camera-ready only, if accepted |

Results-freeze dates confirmed by the owner (Thu Dec 3 2026, ~6:10 PM PST).

## 🧭 Direction → tasks

| 🧭 Stage | 📄 What it must show | 🖥️ GPU | ✍️ Non-GPU | 👥 Human |
|---|---|---|---|---|
| 🔬 Diagnostic evaluation | which skills a continual update gains and which it costs, by scene type, on unseen videos and on source-like clips | G1, G6 | N1, N3, N21, N32 | none |
| 📐 Mathematical characterization | M1: how much of the FactorJEPA vs RAW gap is seed, source video or clip; M2: why predictive gains cost motion and coherence | G2, G6 | N2, N5, N15 | none |
| 🧪 Validated benchmark | humans agree with the automatic labels, test split disjoint by video or city, density on all 5 axes, a clear difference from existing suites, release terms, scores of existing models | G4, G7, G9 | N4, N14, N16, N17, N23, N35 | H1, H2, N28 |
| 🎯 Controlled training interventions | what each training choice does: views, stages, seeds, background (done), then data size, full fine-tuning and a continual-learning rival | G3, G5, G8, N31 | none | none |

ELI5: find what an update teaches the model and what it costs, explain the pattern with a formula, prove the test clips are fair, then change one training choice at a time.

## ✅ Done so far (every number is in the drafts)

| ✅ Result | 📄 What it shows | 🧭 Stage |
|---|---|---|
| 🎬 Video held-out test | 1,702 clips from 136 videos unused in training; the 1B ladder keeps its signs | 🧪 |
| 🌱 Seeds, FactorJEPA minus RAW | Mask-ratio slope −0.0013 [−0.0016, −0.0010] in seed 1, +0.0011 and −0.0051 in seeds 2 and 3; mean −0.0018 [−0.0095, +0.0060], within noise | 📐 |
| 🧮 M1 variance split (N2) | Mask-ratio slope: the SD of the gap across seeds (0.0031) is 23× one seed's video-clustered error, so seeds hold 99.5% of the variance and ~15 seeds would be needed to separate it; Future-frame L1 and Forward L1 separate with 3 seeds; Motion cosine on encoder features is negative in all 3 seeds but its interval (−0.0074 to +0.0008) needs about 4 ([encoder-only rerun](results/m1_variance_split_1B10k_heldout_motion_enc.json), [M1 result](results/m1_variance_split_1B10k_heldout.json)) | 📐 |
| 🎲 Random-view control | random views with the same mask statistics do not flatten the slope | 🎯 |
| 🧩 Stage checkpoints | Mask-ratio slope 0.0579 → 0.0568 → 0.0555 → 0.0511 across the stages of one run | 🎯 |
| 🔀 Background swap, 327 pairs | whole-clip error stays within its interval; road-user error rises 0.022 to 0.024 in all four models; FactorJEPA minus RAW −0.0003 | 🎯 |
| 🚗 Road-user forecasting probe | entry AUROC about 0.81 for every model (label-only 0.66); evidence outside the latent space, in the ICML skeleton | 🔬 |
| 🧑‍⚖️ Human check v0 | 100 pairs, 3 raters, 70% confirmed [58, 80], κ 0.79 | 🧪 |
| 🌍 Western clips, 4 models | every ladder sign holds | 🔬 |
| 🗺️ Density axes 3 to 5 (N14) | DENSEWORLD-115k mixes more road-user types (1.93 bits) than BDD100K (0.86) and nuScenes (1.55), and more agents are cut by the frame edge (0.17 vs 0.07) | 🧪 |
| 📐 M2 test (N5) | median shrinkage fails; feature contraction and encoder-only motion loss hold at 1B, 2B and 115k | 📐 |
| ✍️ Continual reframe and title | diagnosis framing, numbers unchanged (99abe00b, 1b1a6685) | 🔬 |

## 🚦 Benchmark gate (ICML)

Call DENSEWORLD-115k "a validated benchmark" only if all hold; otherwise "an evaluation set we release".

| ✅ | Condition |
|---|---|
| ⬜ | At least 1,000 human labels with agreement reported (N18 sample, H1, H2; 100 pairs so far, κ 0.79) |
| 🟡 | A video- or city-disjoint test split: video-disjoint test for the 1B models done (1,702 clips); city split drawn (N16, 5 cities, 16,460 clips), retrain G4 open |
| 🟡 | All 5 density axes measured against BDD100K and nuScenes: count density and occupancy done; heterogeneity and truncation measured, both higher than BDD100K and nuScenes (N14); occlusion needs a human check (N28); interaction pressure has no published comparison (N35) |
| 🟡 | A stated difference from existing video world-model suites: 4 differences backed against 15 suites (N4); goes into the ICML text with N10 |
| 🟡 | Release terms: video IDs and timestamps, datasheet drafted (N17); 12 owner questions open (N23) |

More clips answer no review on their own: the reviews asked for disjoint splits, human labels, density on every axis and positioning, not size.

## 🧮 Math gate (ICML), Sun Dec 20

M1 and M2 go into a paper only if they hold on the data.

| ✅ | Condition |
|---|---|
| ✅ | M1 (N2) splits the FactorJEPA minus RAW variance into seed, source video and clip, and explains why seed 1's interval (−0.0016 to −0.0010) excludes zero while the 3-seed interval (−0.0095 to +0.0060) does not: a one-seed interval resamples test videos only, and the seed term it leaves out is 99.8% of the variance (seed SD 0.0031 vs video error 0.00014); G2 at 5 seeds gives ±0.0038, zero is excluded only at ~15 |
| 🟡 | M2 restated (owner pick Dec 3): adapted encoders contract their features and lose motion-class structure. Preregistered at 8:26 PM PST before the Western data was opened; on Western it survives (contraction 4 of 4 pairs, motion structure 3 of 4, none against). LoRA contracts but gains structure, so the claim covers the staged updates, not LoRA. Still needs G2 seeds 4 and 5 or G4 ([preregistration](results/m2v2_preregistration.json), [Western](results/m2v2_western.json)) |

## 💰 GPU budget

| Phase | 🖥️ GPU-h | 💰 RoI |
|---|---|---|
| 🔁 Continual (G1) | ~3 | 🔥 |
| 🧪 H1 clips (G7) | CPU job on the box | 🔥 |
| 📐 Seeds (G2) | ~30 (6 runs at ~5, estimate) | 🟢 |
| 🔬 Diagnosis (G6) | ~3 (estimate) | 🟢 |
| 🎯 Full fine-tuning at 115k (G3) | ~31 | 🟢 |
| 🎯 Data-size curve (G8) | ~20 (estimate) | 🟢 |
| 🚗 🏛️ City held-out (G4) | 35 to 90 | 🟢 |
| 🧪 Benchmark baselines (G9) | not estimated | 🟢 |
| 🏛️ Optional (G5) | ~6 | 🟡 |

The 115k run of July cost about 313 GPU-h (~$456): mask prep ~125, training 77 (measured), test eval ~111 (planned). The GPU points the reviewers raised, plus G4 and G8, come to about 162 GPU-h at 10k scale: about half of the whole 115k bill, or 2.1× its 115k-only training. Against LoRA, 115k is where the three prediction gains clear seed noise: at 10k, 3 seeds leave them within noise (4, 5 and 37 seeds would be needed), while at 115k they stay clear after the seed spread measured at 10k is added (a projection from one seed; m1_one_seed_1B115k.json). Cost review, Fri Dec 4 2026.

## ❓ Reviewer concerns

From the [main track](../overleaf/official_review/v1_AAAI_2027_conference_review.md) and [student abstract](../overleaf/official_review/v3_AAAI_2027_student_abstract_review.md) reviews: 1 RAW does about as well (G2) · 2 evidence only in the latent space (road-user probe done) · 3 density on 2 of 5 axes (N14, N28, N35) · 4 no failure analysis by scene type (N3) · 5 no full fine-tuning at 115k (G3 or G8) · 6 rivals win the temporal rows (G6) · 7 audit set and clip-level split (G4, H1, H2) · 9 positioning against evaluation suites (N4).

## 🧰 Closed engineering and text tasks

| # | 🧩 Task | 🚦 Status |
|---|---|---|
| N9 | 📈 Horizon curve, per-Δt errors | ➡️ runs as G6 (owner pick Dec 3) |
| N18 | 🧑‍⚖️ H1 stratified 300-clip sample | ✅ Dec 3: all 22 cities, density 99 low, 99 medium, 102 high |
| N19 | 🧯 CaSSLe and EWC code with CPU tests | ✅ Dec 3: 8 fixes, 16 of 16 tests ([status](../overleaf/v6_ICML_2027/notes/g5_contssl_status.md)) |
| N20 | 🧑‍⚖️ H1 render mode in the human-label kit | ✅ Dec 3: 300 of 300 usable, every stratum at quota |
| N22 | 💾 Keep the city split and the H1 sample | ✅ Dec 3: in the [release folder](../overleaf/v6_ICML_2027/release/) |
| N24 | 🛠️ Finalize-only resume guard in m09e and m09f | ✅ Dec 3: 7 of 7 tests |
| N25 | ⚡ MFU logging in m09d, m09e, m09f | ✅ Dec 3: 6 of 6 tests |
| N26 | 🐢 CaSSLe shared forward pass, off by default | ✅ Dec 3: off path bit-identical, 9 of 9 tests |
| N27 | 🛠️ Eval outputs for G6 | ✅ Dec 3: behind config flags, 11 of 11 tests |
| N29 | 🐛 Mask object id collision in busy frames | ✅ Dec 3: id blocks sized per clip, 6 of 6 tests |
| N30 | 🐛 Video id for chunked source videos | ✅ Dec 3: 714 source videos, 115k intervals group 141 |
| T1 | 📏 Effect sizes, not interval widths | ✅ Cog2Soc, Continual, Human-Centric |
| T2 | 📏 115k effects clustered by source video | ✅ Continual and Human-Centric (Dec 3); the ICML skeleton uses video intervals |
| Fig 3 | 🟡 Temporal-order label 0.98, not 1.0 (Continual) | ✅ Dec 4 (owner pick) |

Sources: the owner's 12-row plan (Wed Dec 2 2026, ~4:30 AM PST), the official AAAI-27 reviews ([main track](../overleaf/official_review/v1_AAAI_2027_conference_review.md), [student abstract](../overleaf/official_review/v3_AAAI_2027_student_abstract_review.md)), the ICML kit ([kit.json](../overleaf/v6_ICML_2027/feedback/input/kit.json)) and [venues.md](../overleaf/v4_AAAI_workshop/venues.md); submissions on the [Workshop Deadlines](https://claude.ai/artifact/FemMusSPv4xxXJBTWGcw6b) page. Workshop log (judge scores, GPU results per submission, done and closed tasks): [workshop TODOs](../overleaf/v4_AAAI_workshop/TODOs.md).
