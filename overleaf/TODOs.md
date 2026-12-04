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
| 🔬 Diagnostic evaluation | which skills a continual update gains and which it costs, by scene type, on unseen videos and on source-like clips | G1, G6 | N1, N3, N9, N21, N32 |
| 📐 Mathematical characterization | M1: how much of the FactorJEPA vs RAW gap is seed, source video or clip; M2: why predictive gains cost motion and coherence (L1 median shrinkage) | G2, G6 | N2, N5, N15, N27 |
| 🧪 Validated benchmark | humans agree with the automatic labels, test split disjoint by video or city, density on all 5 axes, a clear difference from existing suites, release terms | G4 | N3, N4, N14, N16, N17, N18, N20, N22, N23, N28, N30, H1, H2 |
| 🎯 Controlled training interventions | what each training choice does: views, stages, seeds, background (done), then full fine-tuning and a continual-learning rival at 115k | G3, G5 | N19, N24, N26 |

ELI5: find what an update teaches the model and what it costs, explain the pattern with a formula, prove the test clips are fair, then change one training choice at a time.

**✅ Done so far** (no new GPU run since Mon Nov 30; every number is in the drafts):

| ✅ Result | 📄 What it shows | 🧭 Stage |
|---|---|---|
| 🎬 Video held-out test | 1,702 clips from 136 videos unused in training; the 1B ladder keeps its signs | 🧪 |
| 🌱 Seeds, FactorJEPA minus RAW | Mask-ratio slope −0.0013 [−0.0016, −0.0010] in seed 1, +0.0011 and −0.0051 in seeds 2 and 3; mean −0.0018 [−0.0095, +0.0060], within noise | 📐 |
| 🧮 M1 variance split (N2) | Mask-ratio slope: the SD of the gap across seeds (0.0031) is 23× one seed's video-clustered error, so seeds hold 99.5% of the variance and ~15 seeds would be needed to separate it; Future-frame L1 and Forward L1 separate with 3 seeds; Motion cosine on encoder features is negative in all 3 seeds but its interval (−0.0074 to +0.0008) needs about 4 ([encoder-only rerun](v4_AAAI_workshop/common/results/m1_variance_split_1B10k_heldout_motion_enc.json)) ([M1 result](v4_AAAI_workshop/common/results/m1_variance_split_1B10k_heldout.json)) | 📐 |
| 🎲 Random-view control | random views with the same mask statistics do not flatten the slope | 🎯 |
| 🧩 Stage checkpoints | Mask-ratio slope 0.0579 → 0.0568 → 0.0555 → 0.0511 across the stages of one run | 🎯 |
| 🔀 Background swap, 327 pairs | whole-clip error stays within its interval; road-user error rises 0.022 to 0.024 in all four models; FactorJEPA minus RAW −0.0003 | 🎯 |
| 🚗 Road-user forecasting probe | entry AUROC about 0.81 for every model (label-only 0.66) | 🔬 |
| 🧑‍⚖️ Human check v0 | 100 pairs, 3 raters, 70% confirmed [58, 80], κ 0.79 | 🧪 |
| 🌍 Western clips, 4 models | every ladder sign holds | 🔬 |
| 🗺️ Density axes 3 to 5 (N14) | DENSEWORLD-115k mixes more road-user types (1.93 bits) than BDD100K (0.86) and nuScenes (1.55), and more agents are cut by the frame edge (0.17 vs 0.07) | 🧪 |
| 📐 M2 test (N5) | median shrinkage fails; feature contraction and encoder-only motion loss hold at 1B, 2B and 115k | 📐 |
| ✍️ Continual reframe and title | diagnosis framing, numbers unchanged (99abe00b, 1b1a6685) | 🔬 |

## 🖥️ GPU tasks

One RTX PRO 6000 (96 GB), user fj. Jobs run one at a time through the queue (`src/utils/gpu_queue.py`), and each arm is uploaded to HF on exit. The box has been idle since Mon Nov 30 ~10:50 PM PST by owner order, and no 🖥️ row starts without the owner's go.

| # | 🧩 Task | 🧭 Stage | ❓ Reviewer concern it answers | 🔁 Dec 8 | 🚗 Dec 25 | 🏛️ ICML | ⏱️ Cost | 📅 Start | 🚦 Status | 💰 RoI |
|---|---|---|---|---|---|---|---|---|---|---|
| G1 | 📚 Retention on the remaining Western reference clips (1B) | 🔬 | Continual judges: retention unmeasured (ChatGPT: +4 pp) | ✅ | ✅ | ✅ | ~3 GPU-h | Dec 3 | ⏳ owner go Dec 3; commands in [runbook](runbook_gpu.md), owner launches (box refused SSH at 6 PM) | 🔥 |
| G2 | 🌱 Seeds 4 and 5 for FactorJEPA, RAW and LoRA (M1: 5 seeds narrow the Mask-ratio interval to ±0.0038, ~15 to exclude zero) | 📐 | 1 · RAW does about as well | ⬜ | 🟡 | ✅ | ~6 runs | Dec 10 | ⏳ owner pick Dec 3: keep as a bound on the gap, after G1 | 🟢 |
| G6 | 📈 Horizon curve and M2 outputs: an eval-only pass that saves per-step errors and prediction spread (N27 code first) | 🔬 📐 | 6 · rivals win the temporal rows | ⬜ | ✅ | ✅ | ~3 GPU-h (estimate) | Dec 11 | ⛔ owner pick Dec 3; after G2 (N27 code done) | 🟢 |
| G3 | 🏋️ Full fine-tuning, 1B·115k | 🎯 | 5 · no full fine-tuning at 115k | ⬜ | 🟡 | ✅ | ~31 GPU-h | Dec 12 | ⛔ owner's go | 🟢 |
| G4 | 🏙️ City held-out retrain | 🧪 | 7 · audit set and clip-level split (ChatGPT: +3 pp) | ⬜ | ✅ | ✅ | 35 to 90 GPU-h | Dec 18 | ⛔ owner's go; city split ready (N16); retrain needed, 1,407 of the 7,724 training clips are from held-out cities | 🟢 |
| G5 | 🧯 CaSSLe or EWC rival (code never run end to end) | 🎯 | Continual: no continual-learning rival (+1 to +2 pp, estimate) | ⬜ | ⬜ | 🟡 | ~6 GPU-h | Dec 15 | 🔴 CPU code done (N19); GPU SANITY first, owner's go | 🟡 |

**❓ Concern** (from the [main track](official_review/v1_AAAI27_main.md) and [student abstract](official_review/v3_AAAI27_student_abstract.md) reviews): 1 RAW does about as well · 2 evidence only in the latent space · 3 density on 2 of 5 axes · 4 no failure analysis by scene type · 5 no full fine-tuning at 115k · 6 rivals win the temporal rows · 7 audit set and clip-level split · 9 positioning against evaluation suites.

## 🚚 GPU queue on the box (RoI order)

| Order | 🧩 Job | 🚦 Status |
|---|---|---|
| 1 | G1 retention, rest of the 1B Western reference clips ([runbook](runbook_gpu.md)) | ⏳ owner launches |
| 2 | G2 seeds 4 and 5, a bound on the gap (M1: settling it needs ~15 seeds) | ⏳ after G1, owner pick Dec 3 |
| 3 | G6 horizon curve and M2 outputs, eval only | ⛔ after G2 (N27 code done) |
| 4 | G3 full fine-tuning, 1B·115k | ⛔ owner's go |
| 5 | G4 city held-out retrain | ⛔ owner's go |
| later | 🟡 G5 CaSSLe or EWC | ⛔ CPU code done (N19); GPU SANITY first, owner's go |

## 🧮 CPU queue on the devbox (RoI order)

Owner order Thu Dec 3 2026, ~7:40 PM PST: every non-GPU task queued by RoI, then start date. Helpers run in parallel; the lead session reviews each result before it is pushed.

| Order | 🧩 Job | 🤖 Who | 🚦 Status |
|---|---|---|---|
| 1 | 🔥 N1 Continual discussion, plus T1 and T3 in Continual, before the Sun Dec 6 freeze | lead, with before and after crops | ✅ Dec 3, crops sent |
| 2 | 🔥 N3 scene breakdown and N14 density axes 3 to 5 | helper A | ✅ Dec 3 |
| 3 | 🔥 N32 encoder-only Motion cosine and T2 video-grouped 115k bars in Continual and Human-Centric, Figure 3 redrawn | helpers E, G, I | ✅ Dec 3, crops sent |
| 4 | 🔥 N20 H1 render prep and the top-up to 300 | helper C | ✅ Dec 3, 300 of 300 usable |
| 5 | 🔥 N21 G1 comparison | lead | ⛔ after G1 (GPU) |
| 6 | 🔥 N8 Human-Centric rewrite (owner pick Dec 3) | helper J | ✅ Dec 3 |
| 7 | 🔥 N10 ICML skeleton (owner pick Dec 3), full text from Jan 10 | helper H, then lead | ✅ skeleton Dec 3; text Jan 10 |
| 8 | 🟢 N5 M2 test and N15 M1 at 115k and 2B; restated M2 | helper B | ✅ Dec 3; restated M2 passes Western, waits for G2 or G4 |
| 9 | 🟢 N27 eval outputs for G6 | helper D | ✅ Dec 3 |
| 10 | 🟢 N24 resume guard in m09e and m09f | helper C | ✅ Dec 3 |
| 11 | 🟢 T1 and T3 in Human-Centric | lead, with N8 | ✅ Dec 3, with N8 |
| 12 | 🟢 N22 keep the split and the sample | lead | ✅ Dec 3, in the release folder (owner pick) |
| 13 | 🟢 N30 video id for chunked videos | helper D | ✅ Dec 3 |
| 13b | 🟢 N28 occlusion check by people | with H1 raters | ⏳ queued |
| 14 | 🟢 N9 horizon curve | G6 (GPU) | ➡️ G6, owner pick Dec 3 |
| 15 | 🟡 N25 MFU logging | helper C | ✅ Dec 3 |
| 16 | 🟡 N29 mask id collision | helper D | ✅ Dec 3 |
| 17 | 🟡 N26 CaSSLe speed, behind an off switch | helper F | ✅ Dec 3 |
| 18 | 🔵 N31 stage Motion cosine | GPU eval | ⏳ later |
| 19 | 🟡 Figure 3 temporal-order label reads 1.0 on a 0.98 bar (Continual; Human-Centric cut Figure 3) | lead | ✅ Dec 4: shows 0.98 (owner pick), only that label changed |
| 👤 | N6, N7, N12, N13, N23, N33, T4, T5, T6, H1 raters | owner | 👤 |

## ✍️ Non-GPU tasks

| # | 🧩 Task | 🧭 Stage | ❓ Concern | 🔁 Dec 8 | 🚗 Dec 25 | 🏛️ ICML | ⏱️ Cost | 📅 Start | 🚦 Status | 💰 RoI |
|---|---|---|---|---|---|---|---|---|---|---|
| N6 | 📧 E-mail Cog2Soc chairs about the other venues | none | disclosure | ⬜ | ⬜ | ⬜ | 10 min | now | 👤 draft ready, owner sends | 🔥 |
| N7 | 📝 Tell Continual chairs about the preprint | none | originality rule | ✅ | ⬜ | ⬜ | 10 min | now, before Dec 7 AoE | 👤 owner | 🔥 |
| N1 | ✍️ Reframe Continual as a diagnosis: abstract, intro, discussion; owner picks the title | 🔬 | 1, 2, 6 | ✅ core | ✅ reuse | ✅ reuse | ~1 day | Dec 2 | ✅ Dec 3: abstract, intro, title and discussion (section 5, What the Update Gains and Costs) | 🔥 |
| N2 | 📊 M1 variance split by seed, source video and clip (CPU, [M1 script](../src/utils/variance_split.py)) | 📐 | 1, 7 | ✅ one sentence (owner pick Dec 3) | ✅ | ✅ math | ~4 h | Dec 3 | ✅ Thu Dec 3, result in Done so far | 🔥 |
| N3 | 📊 Breakdown by scene type: city, capture mode, density, occlusion, road-user type (CPU) | 🔬 🧪 | 3, 4 | 🟡 if room | ✅ core | ✅ | ~2 h | Dec 3 | ✅ Dec 3: vs RAW, worse on Forward L1 and Motion cosine in all 43 bins; Mask-ratio gain largest in markets and dense crowds, seed 1 only (seed 2 flips) ([result](v4_AAAI_workshop/common/results/scene_breakdown_1B10k_heldout.json)) | 🔥 |
| N14 | 📊 Density axes 3 to 5: occlusion, interaction pressure, heterogeneity from the 115k masks, against BDD100K and nuScenes (CPU) | 🧪 | 3 | ⬜ | ✅ | ✅ gate | ~3 h | Dec 3 | ✅ Dec 3: heterogeneity 1.93 bits vs BDD100K 0.86 and nuScenes 1.55 (same formula), truncation 0.17 vs 0.07; occlusion needs a human check (N28) ([result](v4_AAAI_workshop/common/results/density_axes_denseworld115k.json)) | 🔥 |
| N18 | 🧑‍⚖️ H1 prep: stratified 300-clip sample for the rating page (CPU) | 🧪 | 7 | ⬜ | ✅ | ✅ | ~30 min | Dec 3 | ✅ Dec 3: 300 clips from all 22 cities, density 99 low, 99 medium, 102 high; the box must render the clips before raters (H1) | 🔥 |
| N32 | ❗ Motion cosine adds a trained motion head's outputs to the embedding; the frozen backbone has no head, and the drafts say "with no training" | 🔬 | 2, 6 | ✅ | ✅ | ✅ | ~2 h CPU recompute | Dec 3 | ✅ Dec 3: encoder-only Motion cosine in Continual and Human-Centric (definition, tables, Western, Figure 3 redrawn); LoRA now leads Motion cosine at 115k; Data2AgentEx text unchanged | 🔥 |
| N20 | 🧑‍⚖️ H1 render prep: a mode for a sample drawn in advance in the human-label kit (reserve rule, pair fields), so the box can cut the 300 clips (CPU code) | 🧪 | 7 | ⬜ | ✅ | ✅ | ~2 h | Dec 3 | ✅ Dec 3: kit mode built; topped up to 300 of 300 usable, every stratum at quota (owner pick); the box cuts the clips next | 🔥 |
| N21 | 📊 G1 comparison: paired ladder of the 8 arms on the Western clips, Continual retention row (CPU) | 🔬 | Continual judges | ✅ | ✅ | ✅ | ~30 min | after G1 | ⛔ waits for G1 (GPU); Motion cosine rescored on encoder features first (runbook step 3) | 🔥 |
| N8 | ✍️ Human-Centric rewrites, abstract first, with the M1 paragraph and the N3 results | 🔬 | judges | ⬜ | ✅ | ⬜ | ~1 day | by Dec 18 | ✅ Dec 3: abstract and new section 5, Diagnosis by Scene Type (scene table, M1, two density axes, T1, T3); Figure 3 cut and Figure 2 at full width (owner picks); 4 pages | 🔥 |
| N10 | 🏛️ ICML writing: the four stages in 8 pages | all | all | ⬜ | ⬜ | ✅ | Jan 10 to 22 | Jan 10 | 🟡 skeleton done Dec 3 ([draft](v6_ICML_2027/draft/0_main.tex), official ICML 2027 template, main text 6 of 8 pages, 14 marked slots); full text from Jan 10 | 🔥 |
| N4 | ✍️ Positioning against video world-model suites, each checked on its official page | 🧪 | 9 | 🟡 one sentence | ✅ | ✅ gate | ~2 h | Dec 3 | ✅ Dec 3: [15 suites](v6_ICML_2027/notes/positioning_suites.md), 4 differences that hold for every row | 🟢 |
| N5 | 📊 M2 shrinkage test on the saved per-clip results, predictions written first (CPU) | 📐 | 5, 6 | ⬜ | 🟡 | ✅ math | ~1 h | Dec 3 | ✅ Dec 3: fails as preregistered (P1 contradicted, P2 mixed); owner pick Dec 3: restated M2 (feature contraction) preregistered and passing on Western, see Math gate | 🟢 |
| N15 | 📊 M1 at 115k and 2B: raw effects clustered by source video (CPU, closes T2) | 📐 | 1, 7 | ⬜ | 🟡 | ✅ | ~1 h | Dec 3 | ✅ Dec 3: 2B and 115k effects with video intervals; seed term not estimable at one seed ([2B](v4_AAAI_workshop/common/results/m1_one_seed_2B10k.json), [115k](v4_AAAI_workshop/common/results/m1_one_seed_1B115k.json)) | 🟢 |
| N16 | 🗺️ City-disjoint split for G4: held-out cities, clip counts, train pool (CPU) | 🧪 | 7 | ⬜ | ✅ | ✅ gate | ~30 min | Dec 3 | ✅ Dec 3: Hyderabad, Indore, Lucknow, Mysuru, Pune held out (16,460 clips, 14.2%, all 5 modes); 17 cities train | 🟢 |
| N17 | 📄 Datasheet and release list of video IDs and timestamps (CPU, part of H2) | 🧪 | gate | ⬜ | ⬜ | ✅ gate | ~1 h | Dec 3 | ✅ Dec 3: [datasheet](v6_ICML_2027/release/datasheet.md) with 12 owner questions, timestamps list | 🟢 |
| N27 | 🛠️ Eval outputs for G6: per-step errors (horizon curve) and M2's per-clip outputs (squared error, prediction and target spread, token-median L1) | 🔬 📐 | 5, 6 | ⬜ | ✅ | ✅ | ~2 h | Dec 3 | ✅ Dec 3: per-step errors and M2 per-clip outputs behind config flags, old outputs byte-identical, 11 of 11 tests; G6 commands in the runbook | 🟢 |
| N28 | 🧑‍⚖️ Occlusion axis check by people: most overlap pairs at IoU ≥ 0.5 looked like one object boxed twice or a group box | 🧪 | 3 | ⬜ | ✅ | ✅ gate | ~1 h | Dec 4 | 🔴 add to H1 | 🟢 |
| N30 | 🐛 The video id read from a clip key splits 3 chunked source videos into 845 ids; 115k clustering should use the manifest's base video id | 🧪 | 7 | ⬜ | 🟡 | ✅ | ~1 h | Dec 4 | ✅ Dec 3: ids now match the manifest's 714 source videos; every existing split regenerates unchanged; 115k intervals now group 141 videos | 🟢 |
| N22 | 💾 Keep the city split and the H1 sample (data/ is not in git) | 🧪 | gate | ⬜ | ✅ | ✅ | ~10 min | Dec 3 | ✅ Dec 3: copied to [release folder](v6_ICML_2027/release/) (owner pick) | 🟢 |
| N23 | 👤 Answer the datasheet's 12 open questions (IRB, takedown contact, host, code license and others) | 🧪 | gate | ⬜ | ⬜ | ✅ gate | ~30 min | before Jan 10 | 👤 owner | 🟢 |
| N33 | 👤 ICML title: the working title echoes the Continual workshop title, which can break double-blind review | 🏛️ | none | ⬜ | ⬜ | ✅ | 5 min | before Jan 14 | 👤 owner | 🟢 |
| N24 | 🛠️ Finalize-only resume guard in m09e and m09f, the bug G5 fixed in m09d (m09f trains G3) | 🎯 | none | ⬜ | ⬜ | ✅ | ~1 h | Dec 3 | ✅ Dec 3: guard in m09e and m09f, 7 of 7 tests | 🟢 |
| N9 | 📈 Horizon curve, per-Δt errors | 🔬 | 6 | ⬜ | ✅ | ✅ | GPU eval pass | Dec 7 | ➡️ G6 (owner pick Dec 3); eval outputs first (N27) | 🟢 |
| N11 | 🎓 Camera-ready for accepted workshops (Cog2Soc Thu Dec 10, Data2AgentEx Sun Dec 13) | none | none | ⬜ | ⬜ | ⬜ | 1 h each | on decision | ⚪ waiting; check the old Figure 3, which prints the 0.98 temporal-order bar as 1.0 | 🟢 |
| N19 | 🧯 G5 prep: finish the CaSSLe and EWC code with CPU tests, no GPU run | 🎯 | Continual rival | ⬜ | ⬜ | 🟡 | ~2 to 3 h | Dec 3 | ✅ Dec 3: 8 fixes, 16 of 16 CPU tests ([status](v6_ICML_2027/notes/g5_contssl_status.md)); a GPU SANITY run is next | 🟡 |
| N29 | 🐛 Mask object ids collide in busy frames (100 ids per anchor and category): 5 agents lost in 2 clips | none | data | ⬜ | ⬜ | 🟡 | ~1 h | Dec 4 | ✅ Dec 3: id blocks sized per clip, fails loud on overflow, 6 of 6 tests; SAM not rerun (2 clips, 5 road users affected in the saved masks) | 🟡 |
| N25 | ⚡ MFU logging in m09d, m09e and m09f, as m09c1 and m09b have | none | ops | ⬜ | ⬜ | ⬜ | ~1 h | Dec 3 | ✅ Dec 3: MFU in m09d, m09e, m09f, 6 of 6 tests; a GPU SANITY run shows the values | 🟡 |
| N26 | 🐢 CaSSLe speed: reuse an existing forward pass (~60 lines in the shared training step) | 🎯 | ops | ⬜ | ⬜ | 🟡 | ~half day | if G5 runs | ✅ Dec 3: switch off by default (bit-identical off path, 9 of 9 tests), on only for CaSSLe; about 1.7x faster by pass count (estimate), G5 SANITY measures it | 🟡 |
| N12 | 📧 Watchdog e-mail password | none | ops | ⬜ | ⬜ | ⬜ | 5 min | owner | 👤 old password rejected | 🟡 |
| N13 | 🛑 Stop the box, rotate the HF token | none | spend, secret | ⬜ | ⬜ | ⬜ | 10 min | after Dec 25 | 👤 owner, 3 approvals | 🟡 |
| N31 | 🐛 Stage checkpoints' Motion cosine on HF used the final encoder (the Dec 1 fix never reached HF); the stage table shows no Motion cosine | 🎯 | none | ⬜ | ⬜ | 🟡 | GPU eval | later | 🔴 | 🔵 |

## 📝 Text fixes from earlier audits

| # | 🧩 Fix | 📄 Paper | ⏱️ Cost | 💰 RoI |
|---|---|---|---|---|
| T1 | 📏 Effect sizes, not interval widths (Cog2Soc done; Continual and Human-Centric done Dec 3) | 🔁 🚗 🏛️ | ~30 min | 🟢 |
| T2 | 📏 115k raw effects, clustered by source video (done Dec 3 in Continual and Human-Centric, 141 source videos; ICML next) | 🔁 🚗 🏛️ | ~2 h | 🟢 |
| T3 | 🖥️ Compute line: GPU type and hours per run (1B measured 2.2 to 5.1 h, in Continual Dec 3; 2B unknown) | 🔁 🚗 🏛️ | ~20 min | 🟡 |
| T4 | 🧾 Norm layers in the method, one clause (👤 owner call) | 🔁 🚗 🏛️ | ~10 min | 🟡 |
| T5 | 🔤 Figure 1 labels at 9 pt (👤 owner call; pixel thickening failed the audit) | 🔁 🚗 🏛️ | owner call | 🟡 |
| T6 | 📤 Upload as paper.pdf (👤 each upload) | 🔁 🚗 🏛️ | 1 min | 🟡 |

## 👥 Human rating

| # | 🧩 Task | ❓ Concern | 🔁 Dec 8 | 🚗 Dec 25 | 🏛️ ICML | ⏱️ Cost | 📅 Start | 🚦 Status | 💰 RoI |
|---|---|---|---|---|---|---|---|---|---|
| H1 | 🧑‍⚖️ Human check v1: 300 clips, 3 raters, on the existing [rating page](https://claude.ai/artifact/15dFbZR5JVvphkwQwsD7q6) (v0: 100 pairs, κ 0.79) | 7 | ⬜ | ✅ | ✅ seed | 3× the Nov 29 round | Dec 6 | 🟡 300 clips ready (N18, N20); box cuts the clips, then 3 raters | 🔥 |
| H2 | 👥 Human labels to ~1,000 with agreement, datasheet, release as video IDs and timestamps | 7 | ⬜ | ⬜ | ✅ gate | several days | Dec 14 | 🟡 datasheet and release list in N17; labels open | 🟢 |

## 🚦 Benchmark gate (ICML)

Call DENSEWORLD-115k "a validated benchmark" only if all hold; otherwise "an evaluation set we release".

| ✅ | Condition |
|---|---|
| ⬜ | At least 1,000 human labels with agreement reported (N18 sample, H1, H2; 100 pairs so far, κ 0.79) |
| 🟡 | A video- or city-disjoint test split: video-disjoint test for the 1B models done (1,702 clips); city split drawn (N16, 5 cities, 16,460 clips), retrain G4 open |
| 🟡 | All 5 density axes measured against BDD100K and nuScenes: count density and occupancy done; heterogeneity and truncation measured, both higher than BDD100K and nuScenes (N14); occlusion needs a human check (N28); interaction pressure has no published comparison |
| 🟡 | A stated difference from existing video world-model suites: 4 differences backed against 15 suites (N4); goes into the ICML text with N10 |
| 🟡 | Release terms: video IDs and timestamps, datasheet drafted (N17); 12 owner questions open (license, consent, takedown contact and others) |

More clips answer no review on their own: the reviews asked for disjoint splits, human labels, density on every axis and positioning, not size.

## 🧮 Math gate (ICML), Sun Dec 20

M1 and M2 go into a paper only if they hold on the data.

| ✅ | Condition |
|---|---|
| ✅ | M1 (N2) splits the FactorJEPA minus RAW variance into seed, source video and clip, and explains why seed 1's interval (−0.0016 to −0.0010) excludes zero while the 3-seed interval (−0.0095 to +0.0060) does not: a one-seed interval resamples test videos only, and the seed term it leaves out is 99.8% of the variance (seed SD 0.0031 vs video error 0.00014); G2 at 5 seeds gives ±0.0038, zero is excluded only at ~15 |
| 🟡 | M2 restated (owner pick Dec 3): adapted encoders contract their features and lose motion-class structure. Preregistered at 8:26 PM PST before the Western data was opened; on Western it survives (contraction 4 of 4 pairs, motion structure 3 of 4, none against). LoRA contracts but gains structure, so the claim covers the staged updates, not LoRA. Still needs G2 seeds 4 and 5 or G4 ([preregistration](v4_AAAI_workshop/common/results/m2v2_preregistration.json), [Western](v4_AAAI_workshop/common/results/m2v2_western.json)) |

## 💰 GPU budget

| Phase | 🖥️ GPU-h | 💰 RoI |
|---|---|---|
| 🔁 Continual (G1) | ~3 | 🔥 |
| 🚗 Human-Centric (G4) | 35 to 90 | 🟢 |
| 🏛️ ICML interventions (G2, G3) | ~31 plus G2 if kept (6 runs) | 🟢 |
| 🚗 🏛️ Diagnosis (G6) | ~3 (estimate) | 🟢 |
| 🏛️ ICML optional (G5) | ~6 | 🟡 |

Sources: the owner's 12-row plan (Wed Dec 2 2026, ~4:30 AM PST), the official AAAI-27 reviews ([main track](official_review/v1_AAAI27_main.md), [student abstract](official_review/v3_AAAI27_student_abstract.md)), the ICML kit ([kit.json](v6_ICML_2027/feedback/input/kit.json)) and [venues.md](v4_AAAI_workshop/venues.md); submissions on the [Workshop Deadlines](https://claude.ai/artifact/FemMusSPv4xxXJBTWGcw6b) page. Workshop log (judge scores, GPU results per submission, done and closed tasks): [v4_AAAI_workshop/TODOs.md](v4_AAAI_workshop/TODOs.md).
