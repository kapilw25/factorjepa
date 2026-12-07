# 🧭 FactorJEPA TODOs

**New Research direction:** ICML 2027: diagnostic evaluation → mathematical characterization → validated DENSEWORLD-115k evaluation benchmark → controlled training interventions.

**Due (PST):** 🔁 Continual Tue Dec 8 (freeze Sun Dec 6) · 🚗 Human-Centric Fri Dec 25 (freeze Tue Dec 22) · 🏛️ ICML abstract Fri Jan 15, paper Sat Jan 23 (freeze Sun Jan 10; math gate Sun Dec 20).

🔴 open · ⏳ queued · 🏃 running · ✅ done · ⛔ blocked · ⚪ waiting · 👤 owner · stage 🔬 diagnose, 📐 math, 🧪 benchmark, 🎯 interventions · 💰 🔥 high, 🟢 medium, 🟡 optional, 🔵 deferred

## 🖥️ GPU (run in this order; the owner launches each)

| # | 🧩 Task | 🚦 Status | 💰 |
|---|---|---|---|
| G1 | 🔬 Retention: the 4 remaining 1B rivals on the Western reference clips (🔁 🚗 🏛️, ~3 GPU-h) | ⏳ owner launches ([runbook](runbook_gpu.md)); N21 on CPU after | 🔥 |
| G7 | 🧪 Cut the 300 H1 clips on the box (CPU job on the GPU box; H1 waits for it) | 🔴 sample ready (N18, N20); no runbook block yet (N34) | 🔥 |
| G2 | 📐 Seeds 4 and 5 for FactorJEPA, RAW and LoRA: a bound on the gap (~15 seeds to exclude zero) and the second data set M2 needs (🏛️, 🚗 optional; 6 runs, ~30 GPU-h estimate) | ⏳ after G1 (owner pick Dec 3); no runbook block yet (N34) | 🟢 |
| G6 | 🔬 📐 Horizon curve (was N9) and M2 outputs, eval only (🚗 🏛️, ~3 GPU-h estimate) | ⛔ after G2; code done (N27), [runbook](runbook_gpu.md) block ready | 🟢 |
| G3 | 🎯 Full fine-tuning, 1B·115k: answers "no full fine-tuning at 115k" (🏛️, ~31 GPU-h) | ⏸️ on hold (owner Sun Dec 6): ROI re-assessed with the [judge prompt](prompt.md) first | 🟢 |
| G8 | 🎯 Data-size curve: 2.5k and 5k for FactorJEPA, RAW, LoRA and full fine-tuning (the 10k points exist); answers the same concern as G3, with all rivals (🏛️, ~20 GPU-h estimate) | ⏸️ on hold (owner Sun Dec 6): ROI of G3 and G8 re-assessed with the [judge prompt](prompt.md) first | 🟢 |
| G4 | 🧪 City held-out retrain, 5 cities (🚗 🏛️, 35 to 90 GPU-h) | ⛔ owner's go; city split ready (N16); no runbook block yet (N34) | 🟢 |
| G9 | 🧪 Benchmark baselines: existing frozen encoders scored on the video-disjoint test, and on the city split after G4 (🏛️, eval only) | 🔴 owner pick Sun Dec 6: add; encoder list and runbook block next (N34); hours: 0.55 h per 1B arm on the 1,702-clip test (measured, [run_times.json](run_times.json)); no ICML slot yet | 🟢 |
| G5 | 🎯 CaSSLe and EWC rivals (🏛️ optional, ~6 GPU-h) | ⛔ GPU SANITY first, owner's go; CPU code done (N19), [runbook](runbook_gpu.md) block ready | 🟡 |
| N31 | 🎯 Stage checkpoints' Motion cosine with the right encoder (the Dec 1 fix never reached HF) (🏛️, eval only) | 🔴 later; the stage table shows no Motion cosine | 🔵 |

## ✍️ Non-GPU

| # | 🧩 Task | 🚦 Status | 💰 |
|---|---|---|---|
| N7 | 📝 Tell the Continual chairs about the preprint (🔁) | 👤 before Dec 7 AoE | 🔥 |
| N6 | 📧 E-mail the Cog2Soc chairs about the other venues | 👤 draft ready, owner sends | 🔥 |
| N21 | 🔬 G1 comparison: paired ladder of the 8 arms on the Western clips, Continual retention row (🔁 🚗 🏛️, ~1:30 CPU) | ⛔ after G1; Motion cosine rescored on encoder features first (runbook step 3) | 🔥 |
| N34 | 🛠️ Runbook blocks for G7, G2, G3 and G4 (G8, G9 if picked) | 🔴 the [runbook](runbook_gpu.md) has G1, G5 and G6 only | 🔥 |
| N10 | 🏛️ ICML writing: the four stages in 8 pages, 14 marked slots ([draft](v6_ICML_2027/draft/0_main.tex)) | 🟡 skeleton done Dec 3 (main text 6 of 8 pages); full text from Jan 10 | 🔥 |
| N35 | 🧪 Interaction pressure and occlusion against BDD100K and nuScenes: our formula on their annotations, or report 3 of 5 axes and say why (🏛️, benchmark gate) | 🔴 no published comparison for interaction pressure; occlusion waits for N28 | 🟢 |
| N23 | 👤 Answer the datasheet's 12 open questions: IRB, takedown contact, host, code license and others (🏛️, benchmark gate) | 👤 before Jan 10 | 🟢 |
| N33 | 👤 ICML title: the working title echoes the Continual workshop title, which can break double-blind review | 👤 before Jan 14 | 🟢 |
| N11 | 🎓 Camera-ready if accepted: Cog2Soc (Thu Dec 10), Data2AgentEx (Sun Dec 13) | ⚪ on decision; the old Figure 3 prints the 0.98 temporal-order bar as 1.0 | 🟢 |
| T3 | 🖥️ Compute line: GPU type and hours per run (🚗 🏛️) | 🟡 1B measured 2.2 to 5.1 h, in Continual; 2B hours unknown | 🟡 |
| T4 | 🧾 Norm layers in the method, one clause | 👤 owner call | 🟡 |
| T5 | 🔤 Figure 1 labels at 9 pt (pixel thickening failed the audit) | 👤 owner call | 🟡 |
| T6 | 📤 Upload as paper.pdf | 👤 each upload | 🟡 |
| N12 | 📧 Watchdog e-mail password | 👤 old password rejected | 🟡 |
| N13 | 🛑 Stop the box, rotate the HF token | 👤 after Dec 25, 3 approvals | 🟡 |
| N1 | 🔬 Continual reframed as a diagnosis: abstract, intro, title, discussion | ✅ Dec 3 | 🔥 |
| N2 | 📐 M1 variance split by seed, source video and clip ([script](../src/utils/variance_split.py)) | ✅ Dec 3: seeds hold 99.5% of the Mask-ratio variance; math gate M1 met | 🔥 |
| N3 | 🔬 Breakdown by scene type: city, capture mode, density, occlusion, road-user type | ✅ Dec 3: vs RAW, worse on Forward L1 and Motion cosine in all 43 bins ([result](../knowledge-base/results/scene_breakdown_1B10k_heldout.json)) | 🔥 |
| N14 | 🧪 Density axes 3 to 5 from the 115k masks, against BDD100K and nuScenes | ✅ Dec 3: heterogeneity 1.93 bits vs 0.86 and 1.55; truncation 0.17 vs 0.07 ([result](../knowledge-base/results/density_axes_denseworld115k.json)) | 🔥 |
| N32 | 🔬 Motion cosine on encoder features only (the motion head had been appended) | ✅ Dec 3: in Continual and Human-Centric; LoRA leads Motion cosine at 115k | 🔥 |
| N8 | 🚗 Human-Centric rewrite around the diagnosis by scene type | ✅ Dec 3: 4 pages | 🔥 |
| N4 | 🧪 Positioning against video world-model suites, each checked on its official page | ✅ Dec 3: [15 suites](v6_ICML_2027/notes/positioning_suites.md), 4 differences hold for every row | 🟢 |
| N5 | 📐 M2 tests, predictions written first | ✅ Dec 3: median shrinkage fails; restated M2 (feature contraction) preregistered and passing on Western, needs G2 or G4 | 🟢 |
| N15 | 📐 M1 at 115k and 2B, effects clustered by source video | ✅ Dec 3 ([2B](../knowledge-base/results/m1_one_seed_2B10k.json), [115k](../knowledge-base/results/m1_one_seed_1B115k.json)) | 🟢 |
| N16 | 🧪 City-disjoint split for G4 | ✅ Dec 3: Hyderabad, Indore, Lucknow, Mysuru, Pune held out (16,460 clips, 14.2%) | 🟢 |
| N17 | 🧪 Datasheet and release list of video IDs and timestamps | ✅ Dec 3: [datasheet](v6_ICML_2027/release/datasheet.md); 12 owner questions in N23 | 🟢 |

## 👥 Human labels

| # | 🧩 Task | 🚦 Status | 💰 |
|---|---|---|---|
| H1 | 🧪 Human check v1: 300 clips over all 22 cities and 3 density levels, 3 raters, on the existing [rating page](https://claude.ai/artifact/15dFbZR5JVvphkwQwsD7q6) (🚗 🏛️) | ⛔ waits for G7 (the box cuts the clips); sample 300 of 300 ready (N18, N20); v0: 100 pairs, κ 0.79 | 🔥 |
| N28 | 🧪 Occlusion check by people: most overlap pairs at IoU ≥ 0.5 looked like one object boxed twice or a group box (🏛️, benchmark gate) | 🔴 add the question to the H1 page | 🟢 |
| H2 | 🧪 Labels to ~1,000 with agreement: the first benchmark-gate condition (🏛️) | 🔴 raters and dates not set (planned start Dec 14) | 🟢 |

Details (deadlines, done results, benchmark and math gates, GPU budget, reviewer concerns, closed tasks): [plan details](../knowledge-base/plan_details.md).
