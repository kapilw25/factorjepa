Reading the Data2AgentEx draft now; given the 9:00 PM deadline (~40 min), I'll prioritise the review and fast fixes.

📝 Summary · 💪 Strengths · ⚠️ Weaknesses · 💬 Comments · ⚖️ Rating/Overall · 🎯 Confidence · 🧑‍⚖️ Area chair · 🏁 Decision | 🛑 FATAL · 🔶 MAJOR · 🔹 MINOR | ✅ fully resolved · 🟡 partially resolved · ❌ unresolved · ⬜ no longer central | 🟢 Draft wins · ⚪ Tie · 🔴 Paper wins | 🟩 accept · 🟨 borderline · 🟥 reject

⏰ Your message arrived at 8:17 PM, so you have about 40 minutes before the 9:00 PM deadline. Only writing fixes fit, plus maybe one quick re-analysis of saved results. Every GPU item below is for later versions. I reviewed only the Data2AgentEx draft, as you asked. The Continual Causality and Human-Centric columns say "skipped".

---

# PART 1. Reviewer simulation (Data2AgentEx draft)

## Official Review by Reviewer 1, Data2AgentEx draft

**📝 Summary:** **Central claim:** automatically curated layout, road-user and interaction views of street video give V-JEPA 2.1 a distinct skill: error grows more slowly as more of the scene is hidden (6.0% at 2B). The staged schedule, run on raw clips, carries most of the predictive gain (Abstract, p1). The draft releases DENSEWORLD-115k as metadata plus a rebuild script (115,687 clips, 276 h, 714 videos, 22 cities; Table 2, Table 5). It adapts the model in three stages on blurred-agent, layout and interaction clips (§3). Tests of the claim:
- the plain → RAW → Ours ladder at 2B, 1B and 1B∗ (3 seeds), Table 4
- the random-views control and the crowd-density split, Table 4
- Western clips, Table 6
- seven rivals on 13 diagnostics, Table 3 and Fig. 3

**Verdict: partly established.**
- **Schedule half: established.** RAW beats plain on all four upper diagnostics at both scales, every interval excludes zero (Table 4 caption), and Western clips repeat it (Table 6, RAW−plain†).
- **Curation half: partly established.** It rests on one 2B seed (6.0%), two of three 1B seed pairs, the random-views control at 1B∗ seed 1, and the density gradient.

**💪 Strengths:**
1. The release suits a data-to-experience venue. You ship a manifest, a deterministic rebuild script and a takedown path, under CC BY 4.0 for the metadata (p2, "Release and responsible use"), with per-city and per-mode tables (Tables 2, 5).
2. The ladder separates the schedule from the data. RAW runs "the same staged adaptation as Ours on raw clips only" (Table 4 caption). Random views keep "the mask statistics but not their meaning", and FactorJEPA's Mask-ratio slope is 5.1% flatter with an interval that excludes zero (p4). That control directly targets the "it is just extra masking augmentation" explanation.
3. The automatic labels are checked properly. Three raters with Fleiss κ 0.79 grade candidate, near-miss and far pairs: 70% / 46% / 31% interact (Table 1). Because near-miss and far pairs serve as contrasts, this reads as enrichment, which the text says in so many words: "without claiming to find them all" (p2).
4. Losses are reported. The rival leads most temporal rows (Table 3 caption). Views cost Motion cosine (p4).

**⚠️ Weaknesses:**
1. **[MAJOR] The curation effect is not stable across seeds, and the abstract quotes the best case.** On unseen 1B videos the Mask gain is "2.5% and 8.9% in two matched-seed comparisons and rises by 2.0% in the third, promising but not yet consistent across seeds" (p4). Table 4 ‡ says "one sign except Mask in seed 2". The abstract's "6.0%" is the 2B single-seed number (0.05646 → 0.05309, Table 4) and carries no seed qualifier. This is an existing result that weakens the claim, not a missing experiment. No seed-level interval is reported.
2. **[MAJOR] Strongest alternative: a trade-off presented as "complementary".** Next to RAW, the curated views are significantly worse on 3 of 4 diagnostics. Ours−RAW‡ is +.0030 Fut L1, +.0036 Fwd L1 and −.0139 Motion, and "all ... Ours−RAW differences exclude zero ... except Ours−RAW Future-frame L1 at 2B" (Table 4 caption). Mask-ratio slope is the only metric the views win, and it is the one the story names as "a distinct skill" (p4, item 4). Nothing shows that this metric was chosen before the results were seen. The random-views control rules out "generic masking" only at 1B∗ seed 1.
3. **[MAJOR] Possible intercept artifact at 1B.** A flatter slope can come from higher error at a low mask ratio rather than from robustness. At 1B, Ours has a higher Future-frame L1 than RAW (0.590 vs 0.587; 1B∗ 0.587 vs 0.585). At 2B the two are tied (0.496 vs 0.497), so 2B is not explained this way, but 1B is not ruled out. Per-ratio error curves are missing.
4. **[MINOR] Fairness.** How the "fixed configuration" (30/25/45 epochs, 70/30 and 70/15/15 mixes, 3/8/6 unfrozen blocks; §3) was chosen, and against which split, is never stated. "Same ... optimization budget" (§4) says nothing about hyperparameter search for the rivals. At inference the model is plain V-JEPA, "no detector, tracker, or mask" (p3). That is clean.
5. **[MINOR] Prior work.** The three closest:
   - surgical fine-tuning (Lee et al. 2023, cited), which is essentially the schedule half
   - semantic or motion-guided masking (SemMAE, NeurIPS 2022; MGMAE, ICCV 2023; not cited), which already uses object-aware masking as training signal
   - DriveWorld and SlotFormer (cited, p3)
   
   What is new beyond a dataset: automatic structured views used as training data for adapting a JEPA, plus a ladder with a random-view control that isolates their contribution.
6. **[MINOR] Experiments I would require:** a seed-level interval for Ours−RAW Mask; per-ratio L1 curves; random views at 2B and over 3 seeds; 2B seed repeats; a statement of how the configuration was selected.

**Justification of Recommendation:** This is a careful, honest, data-centred study with an unusually good control (random views) and a reusable release. The schedule half of the claim is solid. The curation half is supported by converging evidence (2B, two of three seed pairs, random views, density gradient, Western clips), but one seed reverses it. The abstract quotes the best single-seed number and calls a 1-vs-3 metric trade-off "complementary". None of this contradicts the claim outright, so there is no FATAL, but the abstract must be brought into line with p4.

**Rating:** +1: Accept
**Confidence:** 3: The reviewer is fairly confident that the evaluation is correct

## Official Review by Reviewer 2, Data2AgentEx draft

**📝 Summary:** **Central claim:** curated views add slower error growth under masking on top of a staged schedule that supplies most of the predictive gain (Abstract). Evidence: Tables 3, 4 and 6 and Fig. 3, with paired 95% BCa intervals, 3 seeds at 1B, an unseen-video split (1B∗) and Western clips (1B†). **Verdict: partly established.** The schedule effect is robust. The curation effect is statistically fragile at the seed level.

**💪 Strengths:**
1. Every margin carries a paired interval (§4 Protocol). Table 4 resamples both clips and videos.
2. One fixed model is reported against the best rival per row, "a conservative reference chosen on the test set" (Table 3 caption), which biases against the authors.
3. Rankings replicate across scales, Spearman ρ ≥ 0.895 (p4).

**⚠️ Weaknesses:**
1. **[MAJOR] Metric space.** The diagnostics are measured "in each model's own embedding space" (§6). Future-frame L1 is the error against "target-encoder embeddings" (§4). Ours and RAW train "against a frozen teacher" (§3), but the draft never says whether every rival in Table 3 is scored against the same target encoder. If they are not, a method can lower its L1 by shrinking its embedding scale, and the cross-method L1 and Mask-slope comparisons in Table 3 and Fig. 3 are not on one scale. Required: score everything against one fixed target encoder, or report a scale-normalised L1.
2. **[MAJOR] Interval units and clustering.** Test clips are "held out per clip ... so a source video can give clips to both sides" (p3). Table 3 and Fig. 3 intervals resample clips only, while Table 4 resamples videos too. "13.9 to 43.3 interval widths apart" (p4) on 23,106 clustered clips describes the precision of a 2.7% L1 difference, not its size. Fig. 3 says so itself ("not a standardized effect size"), but the text still uses widths as the headline. Seeds are never inside an interval.
3. **[MAJOR] Multiple comparisons and post-hoc choice.** 13 diagnostics × 3 settings × several pairs, with no correction. The single metric on which views beat RAW becomes the contribution (item 4). The seed-2 reversal (Table 4 ‡) is exactly what a selected effect looks like.
4. **[MINOR] Definitions.**
   - The Mask-ratio slope is "growth of that error" right after the Forward L1 definition (p3), but a mask ratio can only apply to masked prediction. Which error is meant?
   - "Future-frame L1" measures error on "token blocks hidden by V-JEPA's mask generator", which is masked prediction, not future frames.
   - Elsewhere the definitions are consistent across abstract, tables and appendix. There is one L1 throughout, and Forward L1 means "second half ... from its first half".
5. **[MINOR] Denominators.**
   - 23,106 test clips are scored at full scale, against 27,947 held out (Table 5), with no explanation.
   - "Candidates by crowd density: 70, 50, 90%" (Table 1) sits on about 20 pairs per bin with no intervals, and is not monotone.
   - Near-miss n = 24 and far n = 16 give wide intervals ([29, 63], [13, 56]).
6. **[MINOR] Prior work:** surgical fine-tuning; guided masking (SemMAE, MGMAE); DriveWorld. Required experiments: a common-target re-scoring, a hierarchical (seed × video) bootstrap, Holm correction over the four upper diagnostics, per-ratio curves.

**Justification of Recommendation:** The statistics are well above the workshop norm, but they are pointed at the wrong unit. Clip-level widths overstate certainty, and seed variance (the real threat to the curation claim) sits outside every interval. The metric-space question could undercut the Table 3 comparisons with rivals, though not the Ours-versus-RAW ladder if both share a teacher. The claim is partly established, with existing evidence pointing both ways.

**Rating:** 0: Borderline
**Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct

## Official Review by Reviewer 3, Data2AgentEx draft

**📝 Summary:** **Central claim:** different automatic views of the same footage teach complementary predictive skills: the schedule brings prediction, the curated views bring robustness to hidden content (Abstract). The draft adapts V-JEPA 2.1 at 2B and 1B and evaluates 13 representation-level diagnostics (Table 3) plus an ablation ladder (Table 4). **Verdict: partly established**, and only at the representation level (§6).

**💪 Strengths:**
1. A real distribution shift is documented: more agents per clip and more agent pixels on all six scene types compared (Fig. 2).
2. Inference stays an ordinary V-JEPA (p3), so whatever gain exists is in the weights, not in extra inputs.
3. The temporal-coherence losses get a plausible account: 13 of 23 rival wins go to the frozen backbone, and arrow-of-time falls 0.965 → 0.952 → 0.935 (p4).

**⚠️ Weaknesses:**
1. **[MAJOR] No agent or downstream evidence.** The motivation is "Agents that move among people" (p1), and the venue is about agent experience. Yet every result is "representation-level prediction" (§6). Nothing shows the views help forecasting, planning or control.
2. **[MAJOR] Masking stands in for occlusion.** The motivation is that "clutter keeps road users partly hidden" (p1), but the test is synthetic masking, and the draft concedes that "natural occlusion is a separate test" (p4). The abstract's "partial observability" therefore rests on a proxy. The density gradient (Table 4 §: +3.0 points, CI 2.2 to 3.8) is suggestive, not a natural-occlusion test.
3. **[MAJOR] Coherence regresses.** On the nine lower rows the rival wins 23 of 27 cells (p4, Table 3). Rollout drift, exposure bias and L1-vs-Δt are worse at 10k (Table 3). For a "world model" that is an existing result against the broader framing, though not against the narrow curation claim.
4. **[MINOR] Generalisation scope.** Splits are per clip; unseen videos are tested only at 1B (1B∗). There is no city holdout (§6), and 2B has no seeds. Full fine-tuning, the 10k Motion leader, "is untested at 115k" (p4).
5. **[MINOR] Prior work:** V-JEPA 2.1 adaptation via surgical fine-tuning; object- and motion-guided masking; SlotFormer and DriveWorld (cited). The novelty is in the data views, not the architecture, and the text should say so directly.
6. **[MINOR] Required experiments:** a natural-occlusion split (using SAM 3 mask visibility on test clips); one downstream probe (for example, pedestrian crossing intent or trajectory endpoint, read linearly from frozen features); full fine-tuning at 115k.

**Justification of Recommendation:** For this venue, the turn-video-into-training-signal story fits well and the release is useful. The robustness claim is narrow (synthetic masking, one seed reversed), and nothing connects it to agents. Borderline.

**Rating:** 0: Borderline
**Confidence:** 3: The reviewer is fairly confident that the evaluation is correct

---

# PART 2. 🧑‍⚖️ Area chair

## Meta Review by Area Chair, Data2AgentEx draft

**Metareview:** The draft releases DENSEWORLD-115k (276 h of Indian street video as rebuildable metadata, with automatic road-user masks and human-checked interaction candidates) and adapts V-JEPA 2.1 in three stages on curated views. A plain → RAW → Ours ladder shows the schedule supplies most of the predictive gain, robust at both scales and on Western clips. The curated views flatten error growth under masking: 6.0% at 2B, 2.4% at 1B, 5.1% over random views. They cost Motion cosine and, at 1B, a little L1, and one of three seed pairs reverses the Mask gain.

**Pros:**
- 💪 The ladder plus random-views control isolates data from schedule (Table 4).
- 💪 A reusable, rights-respecting release (p2, Tables 2, 5).
- 💪 The human audit of automatic labels has contrasts and κ (Table 1).
- 💪 Every margin has an interval; negative results are shown (Table 3).
- 💪 The inference path is clean: plain V-JEPA (p3).

**Cons:**
- 🔶 Curation gain is inconsistent across seeds. **Fix:** a seed × video bootstrap, and the abstract qualified to "2B; two of three 1B seed pairs".
- 🔶 Views lose to RAW on 3 of 4 diagnostics. **Fix:** say "trade-off" in the abstract.
- 🔶 Metric space per model is undisclosed. **Fix:** state the target encoder used for every method, or re-score against one shared encoder.
- 🔶 Possible intercept artifact at 1B. **Fix:** per-ratio L1 curves.
- 🔶 No agent or downstream test, and masking is not occlusion. **Fix:** a natural-occlusion split plus one downstream probe.
- 🔹 Configuration selection is unstated. **Fix:** one sentence.
- 🔹 Missing guided-masking prior work. **Fix:** one sentence plus 2 references.
- 🔹 23,106 vs 27,947 test clips is unexplained. **Fix:** one clause.

The schedule half is established. The curation half is supported by several independent analyses and contradicted by one seed, and the draft states the contradiction on p4. That is honest, but the abstract overstates it. At a non-archival data-to-experience workshop, the release, the controlled ladder and the candour outweigh the narrow, latent-only evidence, as long as the abstract matches p4. Overall, I recommend accept.

**Recommendation:** 🟨 Accept (weak)
**Paper Decision**
**🏁 Decision:** Accept

## How the old official reviews map onto this draft

| Concern (quoted, reviewer) | Status | Evidence in the Data2AgentEx draft |
|---|---|---|
| "inference-time construction of the agent and interaction inputs is unclear" (Main R1) | ✅ | p3: "ordinary V-JEPA model that needs no detector, tracker, or mask" |
| "central claim of factor separation is not directly validated" (Main R1) | ⬜ | Claims one predictor and no channel separation (p3) |
| "relies heavily on metrics tied to the JEPA latent space" (Main R1) | 🟡 | Scoped in §6 and small probes added (Table 3), but still all latent; no external task |
| "raw-surgery ablation performs similarly to or better than the factorized variants" (Main R2) | 🟡 | Reframed: the schedule (RAW) is credited with most of the gain (Table 4). Whether views add anything is now the central claim, and it is partly supported |
| "Causal L1 ... appears to be ordinary prediction of the second half" (Main R2) | ✅ | Renamed Forward L1: "second half of a clip is predicted from its first half" (p3) |
| "1,000 hours of professionally collected footage ... 276-hour YouTube-derived corpus" (Main R2) | ✅ | 276 h, 714 YouTube videos (p1, Table 2) |
| "unresolved references such as 'Figure ??'" (Main R2, AI) | ✅ | None in the PDF |
| "related-work discussion and positioning of ... V-JEPA 2.1 ... insufficient" (Main R2) | 🟡 | V-JEPA 2.1 cited (Mur-Labadia 2026); guided-masking prior work still absent |
| "does not isolate one fixed FactorJEPA" (AI) | ✅ | "One fixed FactorJEPA model (Ours)" (Table 3) |
| "interaction sparsity objective is scale-degenerate" (AI) | ⬜ | No sparsity objective in this draft |
| "Operating regime only partially demonstrated" (AI) | ✅ | The claim is narrowed to agents per clip and pixel share (Fig. 2) |
| "normalized visibility gate does not suppress absolutely" (AI) | ⬜ | No gate in this draft |
| "SlotFormer ... DriveWorld ... neither work appears" (AI) | ✅ | Both contrasted, p3 |
| "Predictor information boundary not specified" (AI) | ✅ | p3, inference uses V-JEPA only |
| "Scope ... India ... Global South" (AI suggestion) | ✅ | "22 Indian cities" throughout |
| "Failure analysis by regime" (AI suggestion) | 🟡 | Crowd-density split (Table 4 §); no city or viewpoint breakdown |
| "Cosmos decoder ... not presented" / ρ mismatch (AI minor) | ✅ | Absent; ρ ≥ 0.895 |
| "Inconsistent metric definitions" L1 vs MSE, two Causal L1s (Student R1 W1) | ✅ | One L1 and one Forward L1 within this draft (Mask-slope wording still ambiguous) |
| "city-disjoint ... audit set ... roles ... insufficiently specified" (Student R1 W1) | ✅ | Per-clip split stated and unseen videos added as 1B∗ (p3) |
| "do not fully support attributing the ... trade-off to data scale" (Student R1 W2) | ✅ | No data-scale claim; "Full fine-tuning ... is untested at 115k" (p4) |
| "do not fully separate architecture, regularization, and supervision" (Student R1 W3) | 🟡 | Views are now isolated from the schedule (RAW, random views); schedule components are not ablated |
| "visual decoding evaluation is incomplete" (Student R1 W4) | ⬜ | No decoding claim (§6) |
| "the rival ... is outperforming ... could have highlighted the reason" (Student R2) | 🟡 | The "Temporal cues from general video" paragraph explains it (p4), but the explanation is not tested |

**Comparison across drafts:** only Data2AgentEx was judged. The other two are skipped as you asked. **Venue fit:** strong. The title and "From Street Video to Training Signal" match a data-to-agent-experience venue exactly. The one gap is that no agent appears.

## Required experiments: feasible before 9:00 PM?

| Experiment | Before 9:00 PM? | Cost | ✅ Positive outcome | ❌ Negative outcome | ❔ Inconclusive outcome |
|---|---|---|---|---|---|
| Seed-level interval for Ours−RAW Mask (seed × video bootstrap) | ⚠️ only if the per-clip scores are saved and a script is ready | CPU, about 15 min | Curation con drops to 🔹 and the AC's accept firms up | Interval includes zero: the curation half is "not established" and the paper becomes a schedule-plus-dataset paper (still 🟨 at a workshop) | Keep the "two of three seed pairs" wording |
| Per-ratio L1 curves, Ours vs RAW | ⚠️ only if per-ratio errors were logged | CPU, about 10 min | Rules out the intercept artifact at 1B | 1B effect becomes an artifact and only 2B stands (single seed) | No change |
| Say which target encoder each method is scored against | ✅ one sentence | writing | Ours-vs-RAW comparisons are safe | If rivals use their own targets, the Table 3 L1 comparisons need a caveat | n/a |
| How the configuration was chosen; 23,106 explained; guided-masking references | ✅ | writing | Removes 3 🔹 | n/a | n/a |
| Re-score every method against one shared target encoder | ❌ | about 2 GPU h at 1B (8 models × 1,825 clips) | Strong rebuttal to 🔶 metric space | Table 3 rival comparisons are weakened | n/a |
| Random views at 2B and over 3 seeds; 2B seed repeats | ❌ | roughly 10 to 30 GPU h | Curation half established | Curation half falls | n/a |
| Natural-occlusion split; downstream probe; full fine-tuning at 115k | ❌ | about 1 h of analysis; probe about 2 to 4 GPU h; full FT about 20+ GPU h | Closes the agent and occlusion cons | Narrows the claim to synthetic masking | n/a |

**Improvements ranked by how much rejection risk they remove:**
1. Qualify the abstract's 6.0% and say "trade-off" (removes the 🔶 overclaim).
2. One sentence on target encoders and configuration selection (🔶 metric space, 🔹 fairness).
3. Seed-level interval, if feasible.
4. Per-ratio curves.
5. Guided-masking prior work.

---

# PART 3. Final assessment: Data2AgentEx draft

- **Current recommendation:** 🟨 borderline accept.
- **Decisive rejection grounds:**
  - 🔶 the curation effect reverses in one of three seed pairs while the abstract quotes the single-seed 6.0%
  - 🔶 the views lose to RAW on 3 of 4 diagnostics
  - 🔶 everything is latent-space, with per-model target space not stated
  - 🔶 no agent outcome
- **Minimum evidence to change the verdict:**
  - Toward 🟩: a seed × video interval for Ours−RAW Mask that excludes zero, plus a statement that all methods are scored against the same target encoder.
  - Toward 🟥: an interval that includes zero, or rivals scored in their own spaces.
- **Feasible before 9:00 PM (Data2AgentEx only, since the abstract is this draft's own):**
  1. Abstract: "...grow 6.0% more slowly (2B; in two of three 1B seed pairs) ..., at a cost in motion readout".
  2. In §4, add one sentence naming the target encoder used to score each method, and one clause: "23,106 of the 27,947 test clips [reason]".
  3. In §3, add a clause on how the fixed configuration was selected (validation split?). Only write what is true.
  4. Mask-ratio slope: "growth of the Future-frame L1 as the hidden fraction rises".
  5. At the end of §3: "Unlike semantic and motion-guided masking (SemMAE; MGMAE), the views change what the model trains on, not where it masks." Add the two references.
  6. **To make room, cut:** most of the engineering in §2 (pipeline details, already in Appendix A "Candidate pairs"; saves about 5 lines); compress §5 "Lessons", which repeats §4 (about 6 lines).
  
  Fixes 2 to 6 are shared text. If the other drafts share these sections, apply them to all three.
- **Cannot be fixed before submission:** agent or downstream evidence, natural-occlusion testing, 2B seeds and random views, full fine-tuning at 115k, re-scoring against a shared encoder.

---

# PART 4. Calibration against the accepted papers (not used in Parts 1 to 3)

## 4A. Acceptance head-to-head

| Accepted paper | Data2AgentEx draft ahead of it? | Continual Causality | Human-Centric | Why |
|---|---|---|---|---|
| 3 GFM spatial data | 🔴 Paper wins | skipped | skipped | Fully supported claim, 50 seeds, data-centric theme |
| 4 VLM judge (CU agents) | ⚪ Tie | skipped | skipped | Direct agent payoff, but no control; draft more rigorous, no agent |
| 5 Adaptive env generation | 🟢 Draft wins | skipped | skipped | Paper 5 has zero quantitative results |
| 6 IID → IM (CL) | 🟢 Draft wins | skipped | skipped | Off-theme here; toy single run |
| 7 Local spurious features | 🟢 Draft wins | skipped | skipped | No experiments |
| 8 NERL position | 🟢 Draft wins | skipped | skipped | No evidence |
| 9 Barrier certificates AV | 🟢 Draft wins | skipped | skipped | No baselines; weaker fit to a data venue |
| 10 Tourist LLM trajectories | ⚪ Tie | skipped | skipped | Unique data and clear behaviour use vs draft's rigor; both have flaws |

**Data2AgentEx: Draft wins 5 of 8 (ties 2, loses 1).** The draft out-rigours every paper except 3. It loses to 3 because 3's claim is fully supported and the draft's curation half is not. It ties with 4 and 10 because those papers deliver an agent or behaviour payoff the draft lacks.

## 4B. Ten rubrics (Data2AgentEx row only; the other drafts are skipped)

| # | Rubric | Why it matters here | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 | Draft wins W of 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Venue fit (data → training experience) | The venue's theme | ⚪ | ⚪ | 🔴 | 🟢 | 🟢 | 🟢 | 🟢 | ⚪ | 4 |
| 2 | Central claim supported | Non-compensatory veto | 🔴 | ⚪ | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | ⚪ | 5 |
| 3 | Controls isolating the data effect | A data venue asks "does the data help?" | ⚪ | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 7 |
| 4 | Statistical rigor | Small effects, many metrics | ⚪ | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 7 |
| 5 | Release and reusability | Other people's agents use the data | 🟢 | ⚪ | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 7 |
| 6 | Label and data validation | Automatic labels are the method | ⚪ | ⚪ | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | ⚪ | 5 |
| 7 | Generalisation evidence | Clip-level split risk | ⚪ | ⚪ | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 🟢 | 6 |
| 8 | Agent or downstream payoff | "Agent experience" | 🔴 | 🔴 | 🔴 | ⚪ | ⚪ | ⚪ | 🔴 | 🔴 | 0 |
| 9 | Novelty and positioning | Schedule ≈ surgical FT; guided masking uncited | ⚪ | ⚪ | 🔴 | 🔴 | 🔴 | ⚪ | ⚪ | ⚪ | 0 |
| 10 | Clarity and readability | Dense symbols (1B∗, †, ‡, §, ◦) | 🔴 | ⚪ | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | 🟢 | 2 |

## 4C. Which Part 2 improvements also flip cells

1. **Simplify Table 4 symbols, cut the §2 engineering, add a one-line contribution claim:** rubric 10 could flip P4, P5, P7, P8 and P9 from ⚪ to 🟢 (up to 5 cells; writing only).
2. **Seed-level interval, if positive:** rubric 2 vs P4 and P10, and rubric 4 vs P3 (up to 3 cells).
3. **Guided-masking positioning sentence:** rubric 9 vs P3, P4, P8, P9 and P10 (maybe 1 or 2 cells).
4. **Downstream probe (later venues):** rubric 8 (up to 5 cells).

**What to cut:** pipeline details in §2 (already in Appendix A); repetition in §5; Table 2, which can move to the appendix because Table 5 covers it.

---

# PART 5. Double-blind check (Data2AgentEx draft)

| Item | Risk | Anonymous replacement |
|---|---|---|
| Link `huggingface.co/datasets/anonymousML123/denseworld-115k` (p1) | The account is anonymous, but check the dataset card, the commit authors and any rebuild script for a GitHub link (for example your `kapilw25/factorjepa` repo) or local paths | Scrub the README and script; keep the anonymous account |
| The names "DENSEWORLD" and "FactorJEPA" | Searchable if a public arXiv preprint with author names exists | Usually allowed by workshop preprint policies; otherwise rename for review |
| Footnote 1, listing Cog2Soc, Continual Causality and Human-Centric AgMS | Not identifying, but it links the three submissions across venues | "Concurrently under review at other non-archival AAAI-27 workshops." |
| PDF metadata | Clean (pdfTeX, no author) | n/a |
| Self-citations, acknowledgements | None found | n/a |

---

# PART 6. Tone audit (Data2AgentEx draft)

| # | Page/section | Quoted original (exact) | Problem | Rewrite |
|---|---|---|---|---|
| 1 | p1 Abstract | "Competing methods keep an advantage in temporal coherence." | negative | "Temporal coherence remains a strength of competing methods, which sets a clear target for the next curriculum." |
| 2 | p2 §2 | "an automatic pipeline finds the road users: Grounding DINO ... detects them on anchor frames, SAM 3 ... tracks their masks over 16 evenly spaced frames, and two road users whose centres stay within a fifth of the frame width for 4 consecutive frames form a candidate interaction." | engineering-only | "Open-vocabulary detection and video segmentation (Grounding DINO, SAM 3) supply road-user masks with no manual labels, and a proximity rule proposes candidate interactions (Appendix A)." |
| 3 | p3 §3 | "The first stage unfreezes the encoder's first 3 blocks and the later stages its first 8 of 48 (2B) or 6 of 40 (1B) ... splits its epochs 30/25/45 across the stages." | engineering-only | "Following surgical fine-tuning (Lee et al. 2023), each stage updates only the earliest encoder blocks and keeps weights near their start (block counts and epoch split in Appendix A)." |
| 4 | p3 §4 | "Test clips are held out per clip ..., so a source video can give clips to both sides; 1B∗ tests unseen videos." | criticism | "Test clips are held out per clip (1,825 at 10k, 23,106 at full scale), and 1B∗ extends the test to unseen videos, since a source video can contribute clips to both sides of the per-clip split." |
| 5 | p4 Findings | "Full fine-tuning, the Motion cosine leader at 10k, is untested at 115k." | negative | "At 115k the comparison covers LoRA and the frozen backbone; full fine-tuning, the Motion cosine leader at 10k, was not run at that scale." |
| 6 | p4 "Where the gain comes from" | "rises by 2.0% in the third, promising but not yet consistent across seeds." | negative | "...and rises by 2.0% in the third, so the effect holds in two of three seed pairs and reverses in one." |
| 7 | p4 | "Masking isolates sensitivity to missing evidence; natural occlusion is a separate test." | negative | "Masking provides a controlled probe of sensitivity to missing evidence; natural occlusion is the complementary test, not yet run." |
| 8 | p4 §5 | "Whether the automatic labels are valid: raters call 70% of the candidate pairs interactions (Table 1), and most of the gain holds on raw clips without them." | criticism | "Label validity: raters confirm 70% of candidate pairs as interactions (Table 1), and the schedule's gain needs no labels at all, which lowers the cost of reuse." |
| 9 | p4 §5 | "the detector prompt is the only traffic-specific part, and transfer to another domain is untested." | negative | "The detector prompt is the only traffic-specific part, which makes transfer to another domain a direct next test (not yet run)." |
| 10 | p4 §6 | "Held-out videos, not cities, test generalization at 1B; seeds repeat 1B FactorJEPA, RAW and LoRA." | negative | "Generalisation is tested on held-out videos at 1B, with seed repeats for 1B FactorJEPA, RAW and LoRA; city-level holdout and 2B seeds come next." |
| 11 | p3 Table 3 note | "At 115k the only comparators available are LoRA and the frozen backbone." | engineering | "At 115k the comparators are LoRA and the frozen backbone." |
| 12 | p1 | "Dataset — denseworld-115k on Hugging Face" | style (em dash) | "Dataset: denseworld-115k on Hugging Face" |

**The 3 rewrites that matter most:** #6 (it keeps the reversal visible while leading with the two that support it), #2 (it frees about 5 lines for the Part 3 fixes) and #1 (the abstract's only negative line).

**Rewritten abstract (same facts, no longer than the current one):**
> We release DENSEWORLD-115k, 115,687 street clips from Indian cities cut automatically into layout, road-user, and interaction views with no manual training labels, and FactorJEPA, which adapts V-JEPA 2.1 on these views in three stages, turning unlabelled public street video into structured training experience for a video world model. Comparisons with seven adaptation methods give staging and data curation distinct roles: the staged schedule carries most of the gain in predicting masked and future content, while the curated views make the larger model's prediction error grow 6.0% more slowly as more of the scene is hidden, against the same schedule on raw clips. Temporal coherence remains a strength of competing methods. Different views of the same domain footage thus teach complementary predictive skills, motivating curricula that target partial observability and temporal coherence together.

(Part 3 fix 1 adds the seed qualifier, "2B; in two of three 1B seed pairs". That changes a fact rather than tone, so it is listed there and not folded in here.)