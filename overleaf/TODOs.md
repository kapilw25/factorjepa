# 🧭 FactorJEPA TODOs

**New Research direction:** ICML 2027: diagnostic evaluation → mathematical characterization → validated DENSEWORLD-115k evaluation benchmark → controlled training interventions.

**Due (PST):** 🔁 Continual Tue Dec 8 (freeze Sun Dec 6) · 🚗 Human-Centric Fri Dec 25 (freeze Tue Dec 22) · 🏛️ ICML abstract Fri Jan 15, paper Sat Jan 23 (freeze Sun Jan 10; math gate Sun Dec 20).

🔴 open · ⏳ queued · 🏃 running · ✅ done · ⛔ blocked · ⚪ waiting · 👤 owner · stage 🔬 diagnose, 📐 math, 🧪 benchmark, 🎯 interventions · 💰 🔥 high, 🟢 medium, 🟡 optional, 🔵 deferred

**Judge merge Mon Dec 7 2026 (ChatGPT v2 [TODOs](TODOs_by_chatgpt_v2.md), Claude v2 [TODOs](TODOs_by_claude_v2.md), both on the ICML v2 PDF):** ➕ new row · ✏️ changed row · ⚖️ the judges differ, owner pick pending (owner: "later, just sync"); a 💰 cell `a/b` is ChatGPT/Claude. Rows run highest ICML ROI first; cost S, M or L as the judges sized it.

## 🖥️ GPU (run in this order; the owner launches each)

| # | 🧩 Task | 🚦 Status | 💰 |
|---|---|---|---|
| G9 | ✏️ 🧪 🔬 Evaluation pass on every arm with a common target (eval only; merges ChatGPT NEW1 into G9): first audit the saved predictions, targets, token masks and normalization (T4); then score every 1B 10k arm (frozen, plain, full FT, LP-FT, LoRA, DoRA, Auto-RGN, RAW, FactorJEPA, random views; seeds 1 to 3 where they exist) on the 1,702-clip video-disjoint test and the 2B arms on the 1,825 test clips; per clip the 13 diagnostics plus the L1 of a predictor that outputs the mean target token (skill score), target dispersion and the scoring target encoder. Second part, the original intent: existing frozen video encoders as benchmark baselines, and on the city split after G4. Cost M | 🔴 both judges' top task (removes the FATAL of gains in each model's own space); needs an N34 block; 0.55 h per 1B arm (measured, [run times](run_times.json)) | 🔥 |
| G7 | ✏️ 🧪 Cut the 300 H1 clips on the box (CPU job on the GPU box; H1 waits for it); verify clip IDs, city and density strata, source-disjoint membership and blinding before rating. Cost S | 🔴 sample ready (N18, N20); no runbook block yet (N34) | 🔥 |
| G6 | ✏️ 🔬 📐 Horizon curve (was N9) and M2 outputs, eval only, now on seeds 1 to 3 (no longer waits for G2): per-step errors, target and output contraction, token-median share of the gain (folded into G9); repeat for seeds 4 and 5 after G2 (🚗 🏛️, ~3 GPU-h estimate). Cost S | 🔴 unblocked (both judges); code done (N27), [runbook](runbook_gpu.md) block ready | 🔥 |
| G4 | ✏️ 🧪 City held-out retrain, 5 cities: plain, RAW, FactorJEPA and LoRA at 1B on the 10k pool minus Hyderabad, Indore, Lucknow, Mysuru and Pune, scored with the G9 pipeline (🚗 🏛️, 35 to 90 GPU-h). Cost L | ⛔ owner's go; ⚖️ ChatGPT: seeds 1 to 3, high · Claude: seed 1, medium (if not run, the abstract says the split is defined for retraining); city split ready (N16); no runbook block yet (N34) | 🔥/🟢 |
| G2 | ✏️ 📐 Seeds 4 and 5 (1B, 10k, same unseen-video split): a bound on the Mask-ratio gap (~15 seeds to exclude zero), a measured Motion cosine cost (Table 11: about 4 seeds) and the second data set M2 needs (🏛️, 🚗 optional). Cost M to L | ⏳ after G1 (owner pick Dec 3); ⚖️ ChatGPT: FactorJEPA, RAW and LoRA, 6 runs (~30 GPU-h estimate) · Claude: FactorJEPA and RAW first, 4 runs; LoRA only if M2 rides on G2; no runbook block yet (N34) | 🔥 |
| G10 | ➕ 🎯 Unstaged RAW control: raw clips, one stage, the same starting checkpoint, total samples, teacher, optimizer budget and projection decay as staged RAW and FactorJEPA (1B, 10k, seeds 1 to 3); tests whether staging carries the predictive gain. If skipped, N10 writes "the staged recipe" and lists its parts. Cost M to L | 🔴 both judges add it; ⚖️ ChatGPT: high, later a staged × views factorial · Claude: medium; needs an N34 block | 🔥/🟢 |
| G11 | ➕ 🎯 Random views, seeds 2 and 3 (1B, 10k; 2 runs): keep §6's "5.1% flatter than random views" only if it holds in all 3 seeds. Cost S | 🔴 ⚖️ Claude only (high); needs an N34 block | 🔥 |
| G1 | ✏️ 🔬 Transfer (not retention): the 4 remaining 1B rivals on the Western reference clips (🔁 🚗 🏛️, ~3 GPU-h); retention probes on the pretraining distribution only if the ICML title keeps "continual" (N33). Cost S | ⏳ owner launches ([runbook](runbook_gpu.md)); N21 on CPU after | 🟢/🟡 |
| N31 | ✏️ 🎯 Stage checkpoints' Motion cosine with the right encoder (the Dec 1 fix never reached HF) (🏛️, eval only). Cost S | 🔴 later; ⚖️ ChatGPT: keep, sync the stage table and HF · Claude: also score seed 2 and 3 stage checkpoints if they exist (a seed spread for "the slope falls at every stage"), else delete | 🟢/🟡 |
| G5 | ✏️ 🎯 CaSSLe and EWC rivals (🏛️ optional, ~6 GPU-h), matched budget, seeds 1 to 3, scored with G9. Cost S to L | ⛔ GPU SANITY first, owner's go; ⚖️ ChatGPT: defer after ICML · Claude: run only if N33 keeps "continual" in the title; CPU code ready (N19), [runbook](runbook_gpu.md) block ready | 🔵/🟡 |
| G3 | ✏️ 🎯 Full fine-tuning, 1B·115k, folded into a matched cross-scale replication after ICML (plain, full FT, LoRA, RAW, FactorJEPA; 115k; seeds 1 to 3); one seed does not close the reviewers' 115k concern (🏛️, ~31 GPU-h per seed). Cost L | ⏸️ deferred after ICML by both judges (owner Dec 6 hold resolved) | 🔵 |
| G12 | ➕ 🧪 Trajectory-level forecasting on human-verified road-user tracks: plain, RAW, FactorJEPA, LoRA (and full FT), 1B, seeds 1 to 3, train-only probes, source- and city-disjoint test (Table 14 already shows a grid forecast where no model beats persistence). Cost L | ⏸️ after ICML (both judges); needs new trajectory labels (H2 follow-up) | 🔵 |
| G13 | ➕ 🧪 Independent world-model family: the same adaptation ladder on a second pretrained family near 1B (G9's frozen baselines are only a precursor). Cost L | ⏸️ after ICML; ⚖️ ChatGPT only; model availability unverified | 🔵 |
| G14 | ➕ 🎯 After-ICML runs for the rebuttal: 2B multi-seed (plain, RAW, FactorJEPA, LoRA; seeds 1 to 5), sequential updates with retention probes (three 10k domains, with CaSSLe and EWC), a powered view study (RAW, FactorJEPA; seeds 1 to 15). Cost L | ⏸️ plan now, run after Jan 10; ⚖️ Claude only | 🔵 |

## ✍️ Non-GPU

| # | 🧩 Task | 🚦 Status | 💰 |
|---|---|---|---|
| N34 | ✏️ 🛠️ Runbook blocks in launch order: G9, G7, G10 and G11 (if picked), G2, G4; G6 amended as needed; no G3 or G8 blocks. Record arms, splits, seeds, checkpoint IDs, output paths and same-budget rules. Cost S to M | 🔴 the [runbook](runbook_gpu.md) has G1, G5 and G6 only; blocks every top GPU task | 🔥 |
| N10 | ✏️ 🏛️ ICML writing in 8 pages ([draft](v6_ICML_2027/draft/0_main.tex)). Start now: cite Tables 11 to 14 from the main text; report in §4 and Limitations that no model beats persistence on the road-user grid forecast and the entry probe separates none; restate §6 under M1 (the 2B view gap with the seed term is [−0.0095, 0.0027]; no single-seed Mask-ratio difference is a finding); Table 3 names its comparison set and adds RAW, frozen and plain as fixed references; §5.2 cites Table 13 (RAW minus plain and LoRA minus plain contract without losing Motion cosine); related work on seed variance, representational collapse, V-JEPA 2/2.1 and continual self-supervision; denominators (16,460 vs 16,445 clips; 141 videos at 115k); remove repository paths and every slot; per-arm results and the estimator in the appendix. Fill result slots after the freeze. Cost L | 🟡 v2: Tables 11 to 14 in the appendix; main text 7 of 8 pages, 14 slots; full text from Jan 10 | 🔥 |
| N36 | ➕ 📐 🔬 Statistics re-analysis (CPU), merging ChatGPT's N2, N3 and N15 follow-ups and Claude's NEW3: rebuild Table 3 with the unseen-video 1B column, video-clustered paired intervals and separated-cell counts (after G9); per-seed video intervals for seeds 2 and 3 of the Mask-ratio gap; a range for Table 11's seed counts from the 2-df seed SD; the estimator, weighting and variance-component uncertainty; all 43 scene bins with denominators and FDR; label the 2B and 115k seed-term projections as sensitivity checks and confirm which 1B contrast supplies each. Cost M | 🔴 both judges; Table 3 part ⛔ after G9 | 🔥 |
| N5 | ✏️ 📐 M2 tests, predictions written first: archive the failed first account and the restatement with time stamps; state that the LoRA exclusion was decided after the Western data; lock the pass rule and core contrasts before G2 or G4 outputs are opened; keep the LoRA counterexample. Optional (Claude): Motion cosine divided by D, or a nearest-neighbour motion-class accuracy, for the four core pairs. Cost S | ✅ Dec 3: median shrinkage fails; restated M2 (feature contraction) preregistered and passing on Western (Table 13: C1 4 of 4, C2 3 of 4); 🔴 independent confirmation (G2 or G4) and the time-stamp appendix open | 🔥/🟡 |
| N33 | ✏️ 👤 ICML title and anonymity: the working title echoes the Continual workshop title; decide it together with the "continual" wording (it settles G5 and the retention part of G1); a fresh anonymous Hugging Face organization and code mirror, metadata, links, task IDs, self-citations and figure watermarks. Cost S | 👤 ⚖️ ChatGPT: before Jan 14 · Claude: now, it changes which GPU runs are needed | 🟢/🔥 |
| N37 | ➕ 👤 Dual submission: the ICML call forbids papers "submitted in parallel to other conferences or journals", and ARR (Jan 5) overlaps ICML review; both judges ask to resolve the overlap before either deadline (owner decision of Dec 6: one paper to both, risk on record in [prompt.md](prompt.md)). Cost S | 👤 before Jan 4 | 🔥 |
| N23 | ✏️ 👤 Answer the datasheet's 12 open questions: IRB, takedown contact, host, code license, annotation governance and others (🏛️, benchmark gate); also the share of the test manifest that still rebuilds today (Claude). No ethics approval is claimed that does not exist. Cost S to M | 👤 before Jan 10 | 🔥/🟢 |
| N35 | ✏️ 🧪 Interaction pressure and occlusion against BDD100K and nuScenes, separately, with matched scene definitions, taxonomies and denominators, or report 3 of 5 axes and say why (🏛️, benchmark gate). Cost M | 🔴 occlusion waits for N28; ⚖️ ChatGPT: their annotations with matched protocols · Claude: our Grounding DINO + SAM 3 pipeline on scene-matched BDD100K and nuScenes clips (inference on the box), which also splits Figure 3's pooled Western series | 🔥/🟢 |
| T4 | ✏️ 🧾 Norm layers in the method, one clause | 👤 owner call; ⚖️ ChatGPT: grow into the shared-target and metric audit (now the first step of G9) · Claude: delete, merged into T3's table | 🔥/— |
| N16 | ✏️ 🧪 City-disjoint split for G4: audit source IDs, train, validation and test overlap and counts, hash the manifests; the city test is never used for tuning. Cost S | ✅ Dec 3: Hyderabad, Indore, Lucknow, Mysuru, Pune held out (16,460 clips, 14.2%; Table 6 gives 16,445 clips and 152 videos, the monument video for a footnote); 🔴 manifest audit open | 🔥 |
| T3 | ✏️ 🖥️ Compute and configuration table per method (appendix): teacher (frozen or EMA), trainable blocks, steps on top of plain's checkpoint, learning rate, norm layers, GPU and measured hours; the main-text hours sentence moves there (🚗 🏛️). Cost S | 🟡 1B measured 2.2 to 5.1 h, in Continual; 2B hours unknown | 🟢 |
| N21 | ✏️ 🔬 G1 comparison: paired ladder of the 8 arms on the Western clips as a transfer row, with video-clustered paired intervals (60 videos) (🔁 🚗 🏛️, ~1:30 CPU); the probe part of Table 14 still needs paired between-model intervals, 2 s uncertainty and label provenance. Cost S | ⛔ after G1; Motion cosine rescored on encoder features first (runbook step 3) | 🟢/🟡 |
| N32 | ✏️ 🔬 Motion cosine on encoder features only: audit that every ICML scorecard, plot, appendix and release file uses it. Cost S | ✅ Dec 3: in Continual and Human-Centric; LoRA leads Motion cosine at 115k; Dec 7: all open drafts label it; ⚖️ the cross-artifact audit is ChatGPT only | 🟢 |
| T5 | ✏️ 🔤 Figure 1 labels at 9 pt (pixel thickening failed the audit) | 👤 owner call; ⚖️ ChatGPT: delete (typography only) · Claude: fix the hook's content: its gain row credits FactorJEPA with +5.8 points over frozen, but plain scores 52.8% against FactorJEPA's 50.0% on that probe, so the caption must say so | —/🟢 |
| N38 | ➕ 👤 arXiv 2608.01049: update it to the ICML numbers and metric names after the ICML text is final, so a reviewer who finds it sees no conflicting definitions. Cost S | 👤 after Jan 10; ⚖️ Claude only | 🟡 |
| N13 | ✏️ 🛑 Stop the box, rotate the HF token; do not stop the box while G9, G10, G4 or G2 are pending (ICML freeze Jan 10) | 👤 after Dec 25, 3 approvals; ⚖️ ChatGPT: off the ranked queue (operational) · Claude: keep | —/🟡 |
| N12 | ✏️ 📧 Watchdog e-mail password | 👤 old password rejected; ⚖️ ChatGPT: off the ranked queue · Claude: keep | —/🟡 |
| T6 | ✏️ 📤 Upload as paper.pdf | 👤 each upload; ⚖️ ChatGPT: off the ranked queue · Claude: keep | —/🟡 |
| N7 | 📝 Tell the Continual chairs about the preprint (🔁) | other paper; 👤 before Dec 7 AoE | 🔥 |
| N6 | 📧 E-mail the Cog2Soc chairs about the other venues | other paper; 👤 draft ready, owner sends | 🔥 |
| N11 | 🎓 Camera-ready if accepted: Cog2Soc (Thu Dec 10), Data2AgentEx (Sun Dec 13) | other paper; ⚪ on decision; the old Figure 3 prints the 0.98 temporal-order bar as 1.0 | 🟢 |

### ✅ Done

| # | 🧩 Task | 🚦 Status | 💰 |
|---|---|---|---|
| N1 | 🔬 Continual reframed as a diagnosis: abstract, intro, title, discussion | ✅ Dec 3 | 🔥 |
| N2 | ✏️ 📐 M1 variance split by seed, source video and clip ([script](../src/utils/variance_split.py)) | ✅ Dec 3: seeds hold 99.5% of the Mask-ratio variance; math gate M1 met; Dec 7: four-diagnostic table (Table 11); follow-ups in N36 | 🔥 |
| N3 | ✏️ 🔬 Breakdown by scene type: city, capture mode, density, occlusion, road-user type | ✅ Dec 3: vs RAW, worse on Forward L1 and Motion cosine in all 43 bins ([result](../knowledge-base/results/scene_breakdown_1B10k_heldout.json)); full 43-bin reporting in N36 | 🔥 |
| N14 | 🧪 Density axes 3 to 5 from the 115k masks, against BDD100K and nuScenes | ✅ Dec 3: heterogeneity 1.93 bits vs 0.86 and 1.55; truncation 0.17 vs 0.07 ([result](../knowledge-base/results/density_axes_denseworld115k.json)) | 🔥 |
| N8 | 🚗 Human-Centric rewrite around the diagnosis by scene type | ✅ Dec 3: 4 pages | 🔥 |
| N4 | ✏️ 🧪 Positioning against video world-model suites, each checked on its official page | ✅ Dec 3: [15 suites](v6_ICML_2027/notes/positioning_suites.md), 4 differences hold for every row; related-work additions in N10 | 🟢 |
| N15 | ✏️ 📐 M1 at 115k and 2B, effects clustered by source video | ✅ Dec 3 ([2B](../knowledge-base/results/m1_one_seed_2B10k.json), [115k](../knowledge-base/results/m1_one_seed_1B115k.json)); Dec 7: Table 12; sensitivity labels in N36 | 🟢 |
| N17 | 🧪 Datasheet and release list of video IDs and timestamps | ✅ Dec 3: [datasheet](v6_ICML_2027/release/datasheet.md); 12 owner questions in N23 | 🟢 |

## 👥 Human labels

| # | 🧩 Task | 🚦 Status | 💰 |
|---|---|---|---|
| N28 | ✏️ 🧪 Occlusion check by people (most overlap pairs at IoU ≥ 0.5 looked like one object boxed twice or a group box): the question and rubric go on the H1 page before H1 starts, or H1 has to be rerun (🏛️, benchmark gate). Cost S | 🔴 add the question to the H1 page; moved first (both judges) | 🔥 |
| H1 | ✏️ 🧪 Human check v1: 300 clips over all 22 cities and 3 density levels, 3 raters, on the existing [rating page](https://claude.ai/artifact/15dFbZR5JVvphkwQwsD7q6) (🚗 🏛️), raters blind to method and automatic label; agreement and an interval per axis (interaction, occlusion, road-user count) and per density level, with denominators; candidate precision is not recall. Cost M | ⛔ waits for G7 (the box cuts the clips); sample 300 of 300 ready (N18, N20); v0: 100 pairs, κ 0.79 | 🔥 |
| H2 | ✏️ 🧪 Labels to ~1,000 with agreement (🏛️ benchmark gate): define whether 1,000 counts items or judgments, stratify by city, density, road-user type, interaction and occlusion; keep the "evaluation set we release" wording until H2 and G4 land. Cost L | 🔴 raters and dates not set (planned start Dec 14); ⚖️ ChatGPT: high · Claude: medium, ICML submits with H1 and says H2 is under way | 🔥/🟢 |

## 🗑️ Removed (both judges, Dec 7)

| # | 🧩 Task | 🚦 Status | 💰 |
|---|---|---|---|
| G8 | 🎯 Data-size curve: 2.5k and 5k for FactorJEPA, RAW, LoRA and full fine-tuning (~20 GPU-h estimate) | 🗑️ deleted: the draft no longer makes the data-effect claim, no Step 3 fix asks for it, and it adds single-seed claims M1 says cannot settle | — |

Details (deadlines, done results, benchmark and math gates, GPU budget, reviewer concerns, closed tasks): [plan details](../knowledge-base/plan_details.md).
