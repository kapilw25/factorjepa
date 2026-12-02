**Emoji legend:** headings: 📝 Summary · 💪 Strengths · ⚠️ Weaknesses · 💬 Comments · ⚖️ Rating or Overall · 🎯 Confidence · 🧑⚖️ Area chair · 🏁 Decision | severity: 🛑 FATAL · 🔶 MAJOR · 🔹 MINOR | official-review concerns: ✅ fully resolved · 🟡 partially resolved · ❌ unresolved · ⬜ no longer central | head-to-head cells: 🟢 Draft wins · ⚪ Tie · 🔴 Paper wins | recommendation: 🟩 accept · 🟨 borderline · 🟥 reject

**Scope:** FactorJEPA's Data2AgentEx draft only. Continual Causality and Human-Centric drafts are excluded from all six parts, as requested. The submission deadline is December 1, 2026, at 9:00 PM PST. Given the current time, I will prioritize changes feasible within approximately 43 minutes, rather than the originally estimated two hours.

# **PART 1. Reviewer simulation**

The three simulated reviewers emphasize different dimensions: scientific attribution, statistical validity, and data-to-agent learning utility. They use the Data2AgentEx draft's current claims, rather than requiring it to establish the broader architectural claims of an earlier submission.

I use the requested fallback rating scale of −1, 0, and +1 because I could not verify a publicly specified Data2AgentEx reviewer scale.

## **Official Review by Reviewer 1, Data2AgentEx draft**

*Perspective: World models, representation learning and experimental controls.*

### **📝 Summary**

**Central claim:** A staged adaptation schedule and semantically curated training views contribute different predictive capabilities when adapting a video world model to dense street footage.

The paper introduces DENSEWORLD-115k, a corpus of 115,687 clips, and studies the learning utility of automatically generated layout, road-user and interaction views. Unlike a new world-model architecture, the proposed method retains the V-JEPA 2.1 architecture and changes its training curriculum.

The results directly testing the central claim are:

| Evidence                                                                           | Location      | Interpretation                        |
| ---------------------------------------------------------------------------------- | ------------- | ------------------------------------- |
| RAW reduces Future-frame L1 from 0.533 to 0.497 at 2B                              | p. 4, Table 4 | 🟢 Staged adaptation helps            |
| RAW reduces Future-frame L1 from 0.607 to 0.587 at 1B                              | p. 4, Table 4 | 🟢 Replicates across scale            |
| Curated views reduce Mask-ratio slope by 6.0% at 2B and 2.4% at 1B relative to RAW | p. 4, Table 4 | 🟢 Incremental curation benefit       |
| Random-view slope 0.05373 versus curated 0.05099                                   | p. 4, Table 4 | 🟢 Evidence beyond random masking     |
| Mask-ratio improvement on two of three unseen-video seed pairs                     | p. 4, §4      | 🟡 Seed-dependent benefit             |
| Curated views worsen Forward L1 and Motion cosine relative to RAW                  | p. 4, Table 4 | 🔴 Capability trade-off               |
| Candidate interactions: 70%, versus 46% near-miss and 31% far                      | p. 2, Table 1 | 🟢 Curation has behavioural relevance |
| Mask-ratio improvement increases with crowd density                                | p. 4, Table 4 | 🟢 Mechanism-consistent association   |
| Western-video evaluation preserves the directions of the RAW comparison            | p. 6, Table 6 | 🟢 Cross-geography corroboration      |
| Competing methods retain advantages on temporal diagnostics                        | p. 3, Table 3 | 🔴 Limits broader utility             |

**Claim status: established at the level of the tested configurations and representation-level diagnostics; partly established as a general semantic-curation principle.** The draft does not establish that the views improve all predictive capabilities or produce a better operational agent.

### **💪 Strengths**

1\. **Meaningful experimental decomposition.** The plain → RAW → curated ladder in Table 4, p. 4, distinguishes the staged adaptation package from the incremental effect of curated training views. This is scientifically more informative than a simple comparison against LoRA.

2\. **A relevant negative control.** The random-view baseline in Table 4 uses masks from another clip. Curated views produce a 5.1% flatter Mask-ratio slope while both L1 diagnostics match to three decimals. This supports the hypothesis that scene-aligned views contribute something beyond the tested random-view augmentation.

3\. **Transparent inference boundary.** Page 3 explicitly states that inference requires no detector, tracker or mask. The scene structure enters through training data, not additional privileged inference information.

4\. **Evidence across different distributions.** Table 4 evaluates 1,702 clips from 136 unseen videos, while Table 6 evaluates 1,555 Western clips from 60 videos in 10 cities. These experiments extend the analysis beyond the primary clip-held-out split.

5\. **A scientifically useful trade-off.** The curated views improve masking robustness but sacrifice some motion information and predictive accuracy relative to RAW. Reporting these distinct capabilities makes the study valuable as an investigation of training-data utility.

### **⚠️ Weaknesses**

1\. 🔶 **[MAJOR] Semantic relevance is not completely isolated from augmentation effects.** The strongest alternative explanation is that correctly positioned foreground suppression, cropping and resizing produce a useful visual augmentation distribution without the model learning the intended layout, agent or interaction semantics. The random-view control partially addresses this, but does not establish which semantic component matters. Page 4 states, “so the robustness comes from meaningful views,” which is stronger than the single random-view comparison establishes.

2\. 🔶 **[MAJOR] The main incremental benefit is not consistent across seeds.** Page 4 reports reductions of 2.5% and 8.9% in Mask-ratio slope on unseen videos, but an increase of 2.0% in the third matched-seed comparison. This actively weakens a claim of reliable improvement across training runs. It does not contradict the narrower claim about the observed 2B configuration.

3\. 🔶 **[MAJOR] The schedule attribution is a bundled intervention.** Section 3, pp. 2–3, combines staged training, selective block unfreezing, projection decay and epoch allocation. The RAW comparison isolates the additional curated views, but RAW versus plain does not isolate staging from these other adaptation choices. “The staged schedule carries most of the gain” should refer to the complete staged adaptation package.

4\. 🔶 **[MAJOR] Evaluation remains representation-dependent.** Section 6 acknowledges that the diagnostics use each model's own embedding space or a small probe. Future-frame L1, Forward L1 and Mask-ratio slope could change because the target representation's geometry changes, rather than because predictions preserve more useful world information. A shared target encoder, common normalized metric or independent prediction endpoint would strengthen the result.

5\. 🔶 **[MAJOR] Natural occlusion is not directly tested.** Page 4 explicitly acknowledges that synthetic masking and natural occlusion are separate tests. The density-stratified analysis is supportive, but dense scenes are predominantly markets, introducing scene-type confounding. The within-video and scene-type checks help without eliminating all confounders.

6\. 🔹 **[MINOR] Hyperparameter selection and computational fairness are insufficiently documented.** Section 4 states that source clips, splits, masking and optimization budgets are matched. It does not establish equal FLOPs, equivalent baseline tuning or whether the 30/25/45 stage allocation and view mixture ratios were selected before inspecting test results. There is no evidence of deliberate test-set tuning, but the provenance of these choices is unspecified.

7\. 🔶 **[MAJOR] Statistical uncertainty is not fully characterized.** Table 4 reports whether intervals exclude zero rather than displaying the actual bounds for the central RAW-to-curated contrasts. The primary evaluation bootstraps clips, although clips can originate from the same video. Video-level intervals and repeated seeds improve this analysis, but multiple comparisons across diagnostics, scales and density strata remain unaddressed. No clear floor effect explains the central slope gain, but the raw slope's magnitude and nonlinear mask-response curves should be inspected.

8\. 🔹 **[MINOR] Methodological novelty needs sharper positioning.** Three close cited works are Surgical Fine-Tuning (Lee et al., 2023), V-JEPA 2.1 (Mur-Labadia et al., 2026) and DriveWorld (Min et al., 2024), pp. 3 and 5. Beyond the new domain, the contribution is the construction and controlled evaluation of semantically structured training experience for an otherwise unchanged video predictor. The novelty is empirical and curricular rather than architectural.

9\. 🔶 **[MAJOR] Required experiments.** I would request a common-representation prediction evaluation; multiple independent 2B seeds; matched random-view repetitions; individual layout, agent and interaction ablations; a non-staged but compute-matched adaptation control; and evaluation on independently annotated naturally occluded scenes. Most are not necessary to report the narrower observed configuration-level finding, but they are necessary for stronger causal and general claims.

### **Justification of Recommendation**

The paper provides meaningful evidence that the staged adaptation package delivers most of the predictive improvement and that structured views add a distinct masking-robustness benefit in the tested configurations. The RAW and random-view controls make this a credible empirical investigation. However, the semantic interpretation and reliability across training seeds remain insufficiently established. I would support acceptance as a preliminary data-curation study if the paper consistently restricts its claims to the measured representation-level effects.

### **⚖️ Rating**

🟨 **0: Borderline**

### **🎯 Confidence**

**4: The reviewer is confident but not absolutely certain that the evaluation is correct.**

## **Official Review by Reviewer 2, Data2AgentEx draft**

*Perspective: Statistical validity, reproducibility and scientific attribution.*

### **📝 Summary**

**Central claim:** Automatically curated views of domain video offer complementary learning utility beyond an otherwise matched raw-video adaptation curriculum.

The strongest evidence is the comparison in Table 4, p. 4. At 2B, curated views reduce Mask-ratio slope from 0.05646 to 0.05309; at 1B, from 0.05279 to 0.05152. The unseen-video comparison gives 0.05231 versus 0.05099, while random views produce 0.05373. The repeated-seed average favors curated views, 0.0528 versus 0.0546, although one seed reverses the direction.

Table 1 supports the semantic enrichment of the candidate interaction data. The density-stratified analysis in Table 4 and Western evaluation in Table 6 provide additional corroboration. Conversely, both L1 metrics at 1B and Motion cosine at both model sizes favor RAW, while Table 3 shows several temporal disadvantages against other baselines.

**Claim status: partly established.** The paper demonstrates a specific measured effect, but the training-run uncertainty and interpretation of the metric limit the generality of that effect.

### **💪 Strengths**

1\. **The paper distinguishes clip-level from source-video-level evaluation.** Section 4 openly describes source overlap in the primary split and separately reports unseen-video results. This prevents the reader from mistaking held-out clips for independent geographic generalization.

2\. **The model comparisons are more controlled than typical adaptation reports.** Section 4 identifies a common continued-pretraining checkpoint for the trained methods, and Table 4 directly compares RAW with curated training under the same staged configuration.

3\. **The human verification includes useful negative examples and uncertainty.** Table 1 reports candidate, near-miss and far pairs with 95% BCa intervals, three raters and Fleiss κ of 0.79 for interaction and 0.65 for two-road-user identification.

4\. **The paper discloses adverse evidence.** The third seed's reversal, the degradation of motion information, and competing methods' temporal advantages are explicitly reported rather than excluded from the presentation.

### **⚠️ Weaknesses**

1\. 🔶 **[MAJOR] The reported sample uncertainty is not equivalent to model-training uncertainty.** Table 4 uses thousands of clips, but only three independent training seeds for the repeated 1B comparison. A large number of evaluation examples cannot substitute for independent model runs. The observed mean Mask-ratio difference is −0.0018, but the individual seed effects include a reversal.

2\. 🔶 **[MAJOR] The primary confidence intervals may overstate precision.** Section 4 describes clip-level BCa intervals over 1,825 or 23,106 clips, while source videos may contribute multiple correlated clips. Figure 3's 13.9–43.3 interval-width separations are therefore not equivalent to standardized effect sizes or independent replications. The unseen-video analysis partially mitigates this problem for the 1B ladder, not every full-scale comparison.

3\. 🔶 **[MAJOR] The metrics lack sufficient operational robustness checks.** Page 3 defines Future-frame L1, Forward L1, Mask-ratio slope, Motion cosine and the nine secondary diagnostics consistently at the conceptual level. Appendix B uses the same abbreviated metrics. However, the draft does not show normalization sensitivity, alternative mask distributions, slope-fitting details or a shared external target space. A flatter error-growth curve could reflect altered embedding geometry or saturation rather than superior information recovery.

4\. 🔶 **[MAJOR] The human check establishes enrichment, not comprehensive annotation accuracy.** Table 1 contains 60 candidate, 24 near-miss and 16 far examples. Candidate interaction frequency is 70% [58, 80], but only 88% contain two distinct road users. The near-miss and far strata still contain interactions. The stratified design does not establish population-level recall, and the confidence intervals for candidate and near-miss rates overlap. A direct between-group contrast with its interval would be preferable; interval overlap alone does not settle its significance.

5\. 🔶 **[MAJOR] Post-selection and multiplicity need clearer treatment.** Table 3 explicitly selects the strongest competitor per diagnostic on the test set. This is conservative for the displayed point-estimate comparison, but ordinary paired intervals against a selected comparator do not automatically account for selection or simultaneous inference. The four highlighted diagnostics, density subdivisions and random-view control also lack a clearly documented pre-specified analysis plan. The manuscript does not establish that any of these were selected improperly.

6\. 🔶 **[MAJOR] Comparability across data scales is restricted.** At 115k, Table 3 includes only LoRA and the frozen backbone. Full fine-tuning, which wins Motion cosine at 10k, is missing at 115k. The manuscript correctly acknowledges this, so it cannot claim that additional data eliminates the earlier motion disadvantage against all adaptation methods.

7\. 🔹 **[MINOR] Some near-chance interpretations require caution.** Table 3 identifies chance or majority-class baselines for the classification diagnostics. It does not specify a comparable null distribution for Motion cosine or the temporal-consistency metrics. The relatively small 1B Motion cosine values should not be interpreted without their scale and variability.

8\. 🔶 **[MAJOR] The most plausible alternative explanation is representation smoothing.** Curated views may encourage invariance to visual variation while simultaneously discarding motion-related information. This would explain the flatter Mask-ratio slope and worse Motion cosine in Table 4 without requiring improved physical reasoning. The random-view comparison supports scene alignment but does not rule out this explanation.

9\. 🔹 **[MINOR] Novelty is primarily experimental.** The three closest methodological references I would prioritize are V-JEPA 2.1, Surgical Fine-Tuning, and *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution* (Kumar et al., 2022), pp. 3 and 5. The new contribution is the measured incremental utility of curated training experience, particularly its capability-specific trade-offs.

10\. 🔶 **[MAJOR] Required experiments.** A seed-by-seed table with absolute paired differences and video-level confidence bounds, a cluster-aware multiplicity analysis, fixed-target or normalized-representation sensitivity analysis, a paired human-enrichment contrast and repeated random-view controls would materially strengthen the conclusions. Independent naturally occluded test data would be needed for a claim about real occlusion.

### **Justification of Recommendation**

The experimental evidence is credible as preliminary configuration-level evidence, but the abstract generalizes the interpretation from a small incremental effect that reverses in one seed and is measured in model-dependent representation spaces. I would not reject the reported observations themselves. I would reject the broader interpretation unless the authors narrow the semantic-learning claim and report the uncertainty in their central contrasts more directly.

### **⚖️ Rating**

🟥 **−1: Reject**

### **🎯 Confidence**

**4: The reviewer is confident but not absolutely certain that the evaluation is correct.**

## **Official Review by Reviewer 3, Data2AgentEx draft**

*Perspective: Data curation, experience construction and agent-learning research.*

### **📝 Summary**

**Central claim:** Raw domain video can be converted into structured training experience that gives an existing predictive video learner complementary skills, with different contributions from the adaptation procedure and semantic views.

The paper operationalizes this idea through a large reconstructible street-video corpus, automatic road-user segmentation and tracking, proximity-based interaction selection, and a staged adaptation curriculum.

The claim is tested through the human pair-validation study (Table 1), comparisons against seven adaptation methods (Table 3), RAW and random-view controls (Table 4), repeated 1B seeds and unseen-video evaluation (Table 4), density-conditioned results (Table 4), and Western-domain video evaluation (Table 6). Temporal diagnostics and motion readouts identify capabilities for which the same experience is less useful.

**Claim status: established for the narrowly defined representation-learning case study.** Actual improvements in agent decisions, actions or physical-world interaction are not established and should not be implied.

### **💪 Strengths**

1\. **Strong problem–contribution alignment.** The title and §1 ask how unlabelled video can become useful training experience. The automatic creation of layout, road-user and interaction views in Figure 1 provides a concrete approach to this problem.

2\. **Data quality is evaluated rather than merely assumed.** Table 1 shows that candidate pair selection enriches observable interactions relative to near-miss and far pairs. The human study is valuable because it tests an important property of the automatically constructed experience.

3\. **The study measures what curated data adds.** Table 4 distinguishes improvements attributable to the overall adaptation procedure from improvements attributable to curated views. This produces a useful finding even though the curated model does not outperform RAW on every metric.

4\. **Practical reuse and responsible-data considerations are addressed.** Section 2 explains the metadata-only release, copyright constraints, source-removal process and lack of individual consent. Appendix A provides a city-level data card.

5\. **The curriculum produces a capability-specific empirical lesson.** Section 5 connects curation with masking sensitivity, interaction-label validity, generalization and reuse. Its contribution is more than assembling a dataset.

### **⚠️ Weaknesses**

1\. 🔶 **[MAJOR] No operational agent learns or acts in the evaluation.** Sections 4–6 evaluate a video world model, not an agent's decisions, planning success or interaction outcomes. This is not fatal for a data-to-learning case study, but it limits conclusions about agent learning beyond the representation component.

2\. 🔶 **[MAJOR] Interaction validity and interaction learning are different claims.** Table 1 establishes that the selection rule enriches behavioural interactions. Table 4 does not show that the interaction-specific views, rather than the layout or agent views, cause the masking improvement. A leave-interaction-out curriculum or interaction-specific predictive task is required to establish that connection.

3\. 🔶 **[MAJOR] Generic augmentation remains a plausible explanation.** The random-view control in Table 4 rules against one form of non-semantic masking as a complete explanation. It does not control every property of the crops, background suppression, spatial alignment or foreground preservation. The experiment supports the curated package rather than identifying each semantic mechanism.

4\. 🔶 **[MAJOR] Cross-seed evidence is promising but incomplete.** The central masking effect reverses in one of three 1B seeds on unseen videos, p. 4. The Western result in Table 6 is useful, but cross-geography evaluation within street video is not cross-domain transfer to a different learning problem.

5\. 🔶 **[MAJOR] Experience cost is missing from the utility comparison.** Sections 2–3 describe detector inference, mask tracking over 16 frames, pair construction and staged training, but do not quantify preprocessing time, GPU consumption, storage or the incremental cost relative to RAW. The same optimization budget does not imply the same total cost.

6\. 🔶 **[MAJOR] Metric choice limits the learning interpretation.** Section 4 defines the primary metrics consistently with Appendix B, and Section 6 appropriately acknowledges their representation-level scope. Nevertheless, lower latent error does not establish useful agent trajectories or interactions. Alternative representations, natural occlusion and independent predictive tasks remain untested.

7\. 🔹 **[MINOR] Statistical and selection details need consolidation.** Tables 1, 3 and 4 report different units of analysis, comparator selection and confidence information. A concise explanation of the primary contrast, experimental unit, multiple testing and seed variability would improve credibility. No direct evidence establishes that the curriculum was tuned on the test set, but the manuscript does not document a pre-test configuration lock.

8\. 🔹 **[MINOR] Prior-work positioning could better emphasize the experience-construction question.** V-JEPA 2.1, DriveWorld and SlotFormer are the three closest cited works from the video-world-model perspective (§3, p. 3). The distinguishing contribution is introducing semantic structure through training experience while keeping the predictor unchanged, and measuring its incremental utility.

9\. 🔶 **[MAJOR] Required experiments.** I would request leave-one-view-out experiments, preprocessing cost reporting, a matched generic augmentation baseline across seeds, a shared-target evaluation, and a held-out interaction-prediction task. An actual agent-policy evaluation would be required for a stronger downstream-agent claim, not for the present case study.

### **Justification of Recommendation**

The paper offers an interesting and reasonably controlled study of turning unlabelled domain video into structured learning experience. Its central contribution is the distinction between the predictive benefits of staged raw-video adaptation and the narrower additional benefit of curated views. The limitations are real, but the contribution remains meaningful when evaluated as an empirical data-curation study rather than a claim of superior agent behaviour or general world modeling.

### **⚖️ Rating**

🟩 **+1: Accept**

### **🎯 Confidence**

**4: The reviewer is confident but not absolutely certain that the evaluation is correct.**

# **PART 2. Area chair**

## **🧑⚖️ Meta Review by Area Chair, Data2AgentEx draft**

### **Metareview**

This paper presents an empirical study of converting unlabelled street videos into structured training experience for a video world model. The principal contribution is the attribution of predictive improvements to two distinct sources: a staged adaptation procedure and automatically curated semantic training views. The RAW and random-view controls in Table 4 provide evidence for this distinction. The human validation of interaction pairs, unseen-video evaluation, cross-geography evaluation and repeated seeds strengthen the study. However, the masking benefit is not consistent across all seeds, and the evaluation does not establish improved natural-occlusion prediction or downstream agent performance.

### **Pros**

- 🟢 Directly relevant data-to-training-experience research question (p. 1, §1).
- 🟢 Strong RAW and random-view control experiments (p. 4, Table 4).
- 🟢 Human verification of automatic interaction selection (p. 2, Table 1).
- 🟢 Generalization checks across unseen videos and Western footage (pp. 4, 6).
- 🟢 Honest identification of predictive, motion and temporal trade-offs (pp. 3–4).
- 🟢 Clear inference-time information boundary (p. 3, §3).

### **Cons**

- 🔶 Training-run uncertainty: report absolute effects and confidence intervals for all three seeds.
- 🔶 Representation-dependent evaluation: add common-target or normalized-embedding sensitivity analysis.
- 🔶 Semantic attribution: restrict conclusions to the curated package and tested random-view control.
- 🔶 Staging attribution: distinguish the staged adaptation package from the effect of stage ordering alone.
- 🔶 Statistical interpretation: prioritize video-level intervals and clarify multiple comparisons.
- 🔶 No downstream agent evaluation: explicitly position the paper as a representation-learning case study.
- 🔹 Full-scale comparator coverage: retain the qualification that only LoRA and the frozen backbone were evaluated at 115k.

The draft establishes a narrow empirical finding that is scientifically interesting and appropriately aligned with a short research contribution. Its strongest evidence is not the full-data comparison in Figure 3, but the controlled attribution ladder in Table 4. While the evidence does not justify general claims about semantic understanding, natural occlusion or agent behaviour, those broader claims are not necessary for the central contribution. The remaining issues warrant cautious interpretation rather than an automatic scientific-validity veto. Overall, I recommend weak accept.

### **Recommendation**

🟩 **Weak accept**

### **🏁 Paper Decision**

**Decision:** 🟩 Accept, narrowly, as a preliminary data-curation and representation-learning study.

This is a simulated decision, not a prediction or official decision from the organizers.

## **2A. Audit against both previous official rejections**

I now incorporate the two historical review documents, including the AI reviewer. The authors' fact-check sections and retrospective submission notes are excluded from the evidence used to assess resolution.

### **Previous AAAI-27 main-track reviews**

| Official reviewer concern                                                               | Status                                     | Evidence in Data2AgentEx draft                                                                                              |
| --------------------------------------------------------------------------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| R1: “The inference-time construction of the agent and interaction inputs is unclear.”   | ✅ Fully resolved                           | p. 3, §3: ordinary V-JEPA inference; no detector, tracker or mask.                                                          |
| R1: “The central claim of factor separation is not directly validated.”                 | ⬜ No longer central                        | pp. 2–3, §3: semantic structure enters through training clips, not separate latent channels.                                |
| R1: “relies heavily on metrics tied to the JEPA latent space.”                          | ❌ Unresolved                               | p. 4, §6 explicitly acknowledges model-specific embedding spaces.                                                           |
| R1: Request for external predictive/downstream evaluation                               | ❌ Unresolved                               | No downstream agent or common-target evaluation reported. Table 6 changes the video distribution, not the evaluation space. |
| R2: “Factorization not shown to be responsible for the gains.”                          | ⬜ No longer central                        | §3 no longer claims architectural factorization.                                                                            |
| R2: “raw-surgery ablation performs similarly to or better than the factorized variants” | ✅ Fully resolved as an attribution concern | Table 4 explicitly credits RAW with most L1 improvements and reports where curated views lose.                              |
| R2: Causal L1 intervention description versus ordinary prediction                       | ✅ Fully resolved in this PDF               | p. 3, §4 renames it Forward L1 and defines second-half prediction.                                                          |
| R2: 1,000-hour professionally collected corpus versus 276-hour YouTube corpus           | ✅ Fully resolved in this PDF               | pp. 1–3 and Appendix A consistently describe 276 hours from 714 public videos.                                              |
| R2: “Manuscript appears unfinished.”                                                    | ✅ Fully resolved                           | No unresolved Figure/Section/Appendix references observed in the current PDF.                                               |
| R2: Insufficient related-work positioning                                               | 🟡 Partially resolved                      | p. 3 explicitly compares SlotFormer and DriveWorld; the positioning relative to other curation curricula is brief.          |
| R2: Exact provenance of V-JEPA 2.1                                                      | 🟡 Partially resolved                      | pp. 1, 5 cite the model paper; exact checkpoint identifiers and version hashes are not reported.                            |

Historical source: main-track human reviewer reports.&#x20;

AAAI_2027_conference.md

AAAI_2027_conference.md



### **Previous AAAI-27 main-track AI reviewer**

| Official reviewer concern                                   | Status                               | Evidence in Data2AgentEx draft                                                                                                                                     |
| ----------------------------------------------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| “Headline evidence does not isolate one fixed FactorJEPA.”  | ✅ Fully resolved                     | Table 3 explicitly uses one fixed model; Table 4 identifies separate controls.                                                                                     |
| “Interaction sparsity objective is scale-degenerate.”       | ⬜ No longer central                  | §3 no longer proposes a sparse latent interaction-dictionary objective.                                                                                            |
| “Operating regime only partially demonstrated.”             | 🟡 Partially resolved                | Figure 2 restricts its quantitative comparison to density and occupancy. Table 1 adds behavioural validation, but not a complete comparative occlusion assessment. |
| “Normalized visibility gate does not suppress absolutely.”  | ⬜ No longer central                  | No visibility-gate mechanism claimed in §3.                                                                                                                        |
| “Novelty under-positioned.”                                 | 🟡 Partially resolved                | p. 3 now distinguishes training-data structure from the architectures of SlotFormer and DriveWorld. Broader semantic-augmentation comparisons remain limited.      |
| “Predictor information boundary not specified.”             | ✅ Fully resolved at manuscript level | p. 3 states that no externally generated structured inputs enter inference.                                                                                        |
| “Scope India vs Global South.”                              | ✅ Fully resolved                     | §2 identifies Indian cities, and Appendix B separately reports Western evaluation.                                                                                 |
| “Linear contribution roadmap.”                              | ✅ Fully resolved                     | p. 1 presents three explicit contributions; §§2–4 follow the data, curriculum and evaluation sequence.                                                             |
| “Failure analysis by regime.”                               | 🟡 Partially resolved                | Table 4 reports density-stratified effects and checks within videos and scene types; rare actors and natural occlusion remain untested.                            |
| Unresolved manuscript references                            | ✅ Fully resolved                     | No unresolved references observed.                                                                                                                                 |
| Different context-masking operations in baseline and method | 🟡 Partially resolved                | §4 reports matched masking policies and §3 retains the existing predictor, but implementation equivalence is not independently verified.                           |
| Diagram and equations use different normalization           | ⬜ No longer central                  | The corresponding factorization equations are no longer claimed.                                                                                                   |
| Inconsistent upper correlation bound                        | ✅ Fully resolved                     | p. 3 reports only Spearman ρ ≥ 0.895.                                                                                                                              |
| 1,000-hour versus 115k corpus discrepancy                   | ✅ Fully resolved                     | §2 and Appendix A describe the actual 276-hour corpus.                                                                                                             |
| Cosmos decoder and oracle absent from experiments           | ⬜ No longer central                  | Neither is claimed in the present draft. The external-evaluation limitation remains.                                                                               |

### **Previous AAAI-27 student-abstract reviews**

| Official reviewer concern                                                                                          | Status                              | Evidence in Data2AgentEx draft                                                                                                                     |
| ------------------------------------------------------------------------------------------------------------------ | ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1-W1: “Inconsistent metric definitions and evaluation descriptions make the main results difficult to interpret.” | ✅ Fully resolved within current PDF | p. 3 defines L1, Forward L1 and the remaining diagnostics; Appendix B uses corresponding names.                                                    |
| R1-W1: City-disjoint versus source-video-disjoint evaluation                                                       | ✅ Fully resolved                    | §4 explicitly identifies the primary clip-held-out split and separate unseen-video evaluation.                                                     |
| R1-W2: “do not fully support attributing the prediction–motion trade-off to data scale.”                           | ✅ Fully resolved as an overclaim    | p. 3 explicitly states that full fine-tuning is untested at 115k.                                                                                  |
| R1-W2: Missing 115k full fine-tuning comparator                                                                    | ❌ Unresolved experimentally         | Table 3 still includes only LoRA and frozen backbone at full scale.                                                                                |
| R1-W3: “do not fully separate architecture, regularization, and supervision.”                                      | 🟡 Partially resolved               | Table 4 isolates incremental curated-data effects, but RAW versus plain does not isolate staging, regularization and block selection individually. |
| R1-W4: “The visual decoding evaluation is incomplete”                                                              | ❌ Unresolved experimentally         | No RGB evaluation. Section 6 appropriately restricts the claim to representation-level prediction.                                                 |
| R2: “In most of the cases, the rival … is outperforming the pruposed model.”                                       | 🟡 Partially resolved               | The temporal disadvantage remains. Tables 3–4 explain that different methods preserve different capabilities.                                      |
| R2: “highlighted the reason behind such outcome with more details.”                                                | 🟡 Partially resolved               | p. 3 gives the frozen → plain → RAW temporal analysis and shows partial TCC recovery from curated views.                                           |

Historical source: student-abstract reviewers' original text.&#x20;

AAAI_2027_student_abstract.md



**Important distinction:** Removing an unsupported claim can resolve a review objection to that claim. It does not establish the underlying scientific result. For example, removing the factor-separation claim is appropriate; it does not demonstrate factor separation.

## **2B. Absolute scientific validity versus venue fit**

### **Data2AgentEx draft: scientific assessment**

Dataset construction and documented scope

🟢 Established

Behavioural enrichment of automatic pairs

🟢 Supported on sampled pairs

Benefit of staged adaptation package

🟢 Established in tested runs

Incremental curated-view masking benefit

🟢 Observed; 🟡 seed-dependent

General semantic mechanism

🟡 Partly established

Natural occlusion robustness

❌ Not established

Downstream agent utility

❌ Not established

### **Venue fit: 🟢 Strong**

Data2AgentEx is officially an AAAI-27 Bridge. Its listed scope explicitly accommodates datasets, experience-collection pipelines, reproducibility studies, failure analyses and domain case studies. Consequently, a controlled investigation of how curated data affects a predictive learner is relevant even without an end-to-end autonomous agent demonstration.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aaai.org\&sz=32)

AAAI



This thematic fit is a reason to consider the contribution appropriate for the venue. It does not excuse unsupported scientific conclusions.

## **2C. Remaining experiments ranked by rejection-risk reduction**

Given the actual remaining submission window, I would not begin new large-model training. The following GPU estimates are planning estimates, not measured runtime; they depend on saved features, predictions and checkpoints being immediately accessible.

| Priority | Experiment or correction                                               | Estimated GPU hours               | Before deadline? | Scope                      |
| -------- | ---------------------------------------------------------------------- | --------------------------------- | ---------------- | -------------------------- |
| 1        | Report exact per-seed Mask-ratio differences and video-level intervals | 0, if saved results exist         | 🟢 Yes           | All drafts' shared results |
| 2        | Resolve test-set denominator discrepancy                               | 0                                 | 🟢 Yes           | All                        |
| 3        | Restrict causal interpretation of random-view comparison               | 0                                 | 🟢 Yes           | Data2AgentEx               |
| 4        | Qualify staged-adaptation attribution                                  | 0                                 | 🟢 Yes           | All                        |
| 5        | Cluster-aware bootstrap and multiplicity sensitivity                   | 0, saved scores                   | 🟢 Conditional   | All                        |
| 6        | Show mask-response curves or per-mask-ratio differences                | 0, saved predictions              | 🟢 Conditional   | All                        |
| 7        | Candidate vs near-miss paired-group enrichment contrast                | 0, saved human ratings            | 🟢 Conditional   | All                        |
| 8        | Report preprocessing and training costs from logs                      | 0                                 | 🟢 Conditional   | Data2AgentEx               |
| 9        | Common-target evaluation                                               | 0.5–3+                            | 🔴 Not reliably  | All                        |
| 10       | Additional matched 1B/2B seeds                                         | Several hours or more             | 🔴 No            | All                        |
| 11       | Individual semantic-view training ablations                            | Several hours or more             | 🔴 No            | All                        |
| 12       | Full fine-tuning at 115k                                               | Potentially tens of hours or more | 🔴 No            | All                        |
| 13       | Natural-occlusion and operational-agent evaluation                     | New evaluation protocol required  | 🔴 No            | All                        |

Here, **All** means a scientifically shared result or correction should be synchronized across the drafts if they reuse the relevant section. I am not claiming to have inspected the two excluded drafts.

### **How experiment outcomes would affect the verdict**

| Proposed analysis                     | 🟢 Positive                                         | 🔴 Negative                                                                        | ⚪ Inconclusive                               |
| ------------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------- |
| Seed-aware masking analysis           | Strengthens weak accept if average benefit survives | Borderline/reject if the apparent benefit is dominated by one run                  | Retain preliminary claim only                |
| Video-clustered intervals             | Strengthens evidence for independent-video effects  | Withdraw any claimed separation that fails                                         | Report uncertainty explicitly                |
| Mask-response curves                  | Supports robustness across multiple mask fractions  | If driven by saturation or one mask fraction, substantially weakens interpretation | Restrict result to measured slope            |
| Human interaction enrichment contrast | Strengthens evidence for semantic data quality      | Weakens the interpretation of candidate selection                                  | Retain descriptive frequencies and intervals |
| Common-target evaluation              | Reduces latent-geometry objection                   | Seriously undermines broader predictive interpretation                             | Maintain representation-level scope          |
| Individual view ablations             | Identifies which curated experience matters         | Remove unsupported component-specific claims                                       | Credit the combined package only             |
| Downstream agent evaluation           | Establishes practical agent-learning utility        | Restricts utility to representation learning                                       | No downstream claim                          |

A negative result must not be hidden or relabeled as success. An inconclusive result does not establish equivalence.

# **PART 3. Final submission recommendation**

## **3.1 Current acceptance recommendation**

Simulated independent reviewers

Reviewer 1

# **0**

🟨 Borderline

Reviewer 2

# **−1**

🟥 Reject

Reviewer 3

# **+1**

🟩 Accept

Area chair

# **🟩 Weak accept**

A defensible short empirical study, but not a consensus acceptance.

The Data2AgentEx framing has a credible scientific contribution because it no longer requires the reader to believe that architectural factorization is responsible for the improvements. Instead, it directly investigates what curated training data contributes.

## **3.2 Decisive potential rejection grounds**

| Severity | Rejection argument                                                                       | Evidence                      |
| -------- | ---------------------------------------------------------------------------------------- | ----------------------------- |
| 🔶 MAJOR | Curated views may change representation geometry rather than improve world understanding | p. 4, §6                      |
| 🔶 MAJOR | Incremental masking benefit not consistent across seeds                                  | p. 4, §4                      |
| 🔶 MAJOR | Semantic interpretation exceeds the random-view control                                  | p. 4, §4                      |
| 🔶 MAJOR | Staging is bundled with other adaptation decisions                                       | pp. 2–3, §3                   |
| 🔶 MAJOR | No actual agent-learning outcome                                                         | pp. 3–4, §§4–6                |
| 🔶 MAJOR | Unexplained evaluation denominator difference                                            | p. 3, §4 versus p. 6, Table 5 |

**No unconditional 🛑 FATAL objection to the narrow case-study claim is established by the current PDF.**

However, either of the following would be fatal to a stronger interpretation: claiming reliable improvement across independent training seeds despite the observed reversal, or claiming improved real-world occlusion handling without a corresponding test.

## **3.3 Minimum evidence required to secure a stronger verdict**

The most valuable evidence is already partly available: the RAW, curated and random-view results, plus seed repeats.

### **What Table 4 actually establishes**

Mask-ratio slope, 1B unseen-video seed 1 · lower is better

Curated views

0.05099

RAW

0.05231

Random views

0.05373

Bars begin at zero. Random views use another clip's masks.

### **Independent matched-seed effects**

Negative change is favorable. Pair labels are illustrative, not the actual seed IDs.

These results support a selective masking-robustness benefit. They do not support universal robustness across runs.

For stronger acceptance, report the actual seed-specific slopes and paired confidence intervals, qualify the mechanism, and make the narrow empirical conclusion unmistakable. A new experiment is not necessary merely to support the configuration-level observation.

## **3.4 Highest-ROI improvements before submission**

### **Submission sprint**

0 of 7 complete

Fix the abstract's scope and include the seed variability

5 min

Verify 23,106 versus 27,947 test-clip denominator

4 min

Replace the strongest semantic and staging causal wording

4 min

Add absolute confidence bounds to the central contrasts, if available

7 min

Re-center the results around Table 4 and compress Figure 3

5 min

Remove identifying links and check the anonymity footnote

4 min

Compile, verify four main pages, inspect PDF and submit

6 min

**Total planned editing time**

**35 min**

Time-box the analysis. Preserve submission time if saved results are difficult to retrieve.

### **Specific edits and what to cut**

| Rank | ADD or CHANGE                                               | CUT to remain within four pages                               | Scope        |
| ---- | ----------------------------------------------------------- | ------------------------------------------------------------- | ------------ |
| 🥇   | Seed variability in the abstract                            | Generic final abstract sentence about future curricula        | Data2AgentEx |
| 🥈   | Exact paired CI bounds for curated versus RAW               | Repeated descriptions of Table 4 in §5                        | All          |
| 🥉   | Clarify 23,106 evaluated clips versus 27,947 held-out clips | One redundant protocol sentence                               | All          |
| 4    | One sentence limiting interpretation of random views        | “so the robustness comes from meaningful views”               | Data2AgentEx |
| 5    | Absolute seed-wise differences or mask-response results     | Reduce or replace the large Figure 3                          | Data2AgentEx |
| 6    | A concise data-curation contribution statement              | Generic introductory motivation                               | Data2AgentEx |
| 7    | Actual compute-cost numbers, if logged                      | Condense the capture-mode details or repetitive reuse wording | Data2AgentEx |

**Figure 3 is the best source of recoverable page space.** Its confidence-interval-width visualization largely reiterates the full-scale comparison already in Table 3. The central research question of Data2AgentEx is answered more directly by Table 4.

## **3.5 Fundamental weaknesses that cannot reliably be resolved before submission**

- 🔶 No common-target or external predictive evaluation.
- 🔶 No complete component-level separation of layout, agent and interaction views.
- 🔶 No replicated 2B curated-view experiment.
- 🔶 No controlled natural-occlusion evaluation.
- 🔶 No city-disjoint generalization experiment reported.
- 🔶 No full-scale RAW ladder or full fine-tuning comparison.
- 🔶 No evidence that the training procedure improves actual agent decisions.

These should remain limitations rather than become promised results or claims inferred from existing diagnostics.

# **PART 4. Calibration against the eight accepted papers from Step 1**

This section is separate from the acceptance decision above.

I recovered the identities and paper-specific findings from our earlier Step 1 calibration. The complete original rubric sheet was not recoverable verbatim, particularly for ShieldBench and Beyond Success Rate. Accordingly, these are provisional comparative judgments based on the recovered calibration evidence, not a fresh full-text review of those papers. I exclude the other two FactorJEPA drafts as requested.

## **4A. Head-to-head acceptance comparison**

Each accepted paper is considered as though submitted to Data2AgentEx today.

| Accepted paper                          | Data2AgentEx draft ahead of it? | Decisive reason                                                                                                                                                            |
| --------------------------------------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 3. ShieldBench                          | 🔴 Paper wins                   | Directly tests persistence of safety interventions across six techniques; stronger connection between intervention and desired behaviour (Step 1, pp. 18–24).              |
| 4. Stochasticity in Agentic Evaluations | 🔴 Paper wins                   | Repeated trials and ICC directly establish the reliability problem being studied (pp. 26–32).                                                                              |
| 5. Beyond Success Rate                  | 🔴 Paper wins                   | Controlled tool-failure injection and recovery evaluation connect the intervention to observable agent outcomes (pp. 37–42).                                               |
| 6. Agent-SafetyBench                    | 🔴 Paper wins                   | Broad interactive evaluation and independently validated scoring methodology (PDF 2, pp. 1–7).                                                                             |
| 7. Tri-Bench                            | 🟢 Draft wins                   | FactorJEPA offers a more extensive adaptation ladder, random-view control, repeated seeds and cross-geography analysis (FactorJEPA, Tables 4 and 6; Tri-Bench, pp. 24–27). |
| 8. AgentTrace                           | 🟢 Draft wins                   | FactorJEPA quantitatively tests learning utility, while AgentTrace primarily contributes instrumentation infrastructure (pp. 30–33).                                       |
| 9. Are We Done Yet?                     | 🔴 Paper wins                   | Human-labelled evaluation and corrective feedback are directly connected to task completion (pp. 35–38).                                                                   |
| 10. DrawingBench                        | ⚪ Tie                           | DrawingBench has a more direct feedback-to-agent-performance loop; FactorJEPA has stronger adaptation controls and larger-scale domain-data construction (pp. 40–45).      |

### **Draft wins 2 of 8 (ties 1, loses 5)**

🟢 2 wins

⚪ 1 tie

🔴 5 losses

The principal difference is not dataset size, manuscript sophistication or the number of evaluation metrics. Several accepted papers connect their central contribution to an observable behavioural outcome more directly than FactorJEPA does.

FactorJEPA's advantage lies in its controlled study of how different forms of training experience affect an existing predictive model. Table 4 is its strongest competitive asset.

## **4B. Ten most relevant review rubrics**

| #  | Rubric                        | Why it matters                                                                    |
| -- | ----------------------------- | --------------------------------------------------------------------------------- |
| 1  | Venue relevance               | Does the research advance understanding of data-to-agent experience?              |
| 2  | Research novelty              | Is the contribution more than dataset collection or adaptation?                   |
| 3  | Central claim validity        | Do experiments directly establish the principal finding?                          |
| 4  | Experimental controls         | Are alternative explanations tested?                                              |
| 5  | Statistical reliability       | Do findings survive repetitions and appropriate uncertainty analysis?             |
| 6  | Data quality validation       | Is the automatically constructed experience meaningful and independently checked? |
| 7  | Evaluation validity           | Do the metrics capture the capability being claimed?                              |
| 8  | Generalization                | Does the result extend beyond the primary evaluation distribution?                |
| 9  | Reproducibility               | Are the dataset, procedure and evaluation sufficiently specified?                 |
| 10 | Actionable scientific insight | Can other researchers derive useful lessons from the findings?                    |

For readability, each column below uses the original Step 1 paper number.

| Rubric                        | 3             | 4             | 5             | 6             | 7             | 8             | 9             | 10            | Draft wins |
| ----------------------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ---------- |
| Venue relevance               | 🟢 Draft wins | ⚪ Tie         | ⚪ Tie         | ⚪ Tie         | 🟢 Draft wins | 🟢 Draft wins | ⚪ Tie         | ⚪ Tie         | **3 of 8** |
| Research novelty              | 🔴 Paper wins | 🔴 Paper wins | 🔴 Paper wins | 🔴 Paper wins | ⚪ Tie         | ⚪ Tie         | 🔴 Paper wins | ⚪ Tie         | **0 of 8** |
| Central claim validity        | 🔴 Paper wins | 🔴 Paper wins | 🔴 Paper wins | 🔴 Paper wins | ⚪ Tie         | 🟢 Draft wins | 🔴 Paper wins | 🔴 Paper wins | **1 of 8** |
| Experimental controls         | ⚪ Tie         | ⚪ Tie         | ⚪ Tie         | ⚪ Tie         | 🟢 Draft wins | 🟢 Draft wins | ⚪ Tie         | 🟢 Draft wins | **3 of 8** |
| Statistical reliability       | ⚪ Tie         | 🔴 Paper wins | ⚪ Tie         | ⚪ Tie         | 🟢 Draft wins | 🟢 Draft wins | ⚪ Tie         | 🟢 Draft wins | **3 of 8** |
| Data quality validation       | ⚪ Tie         | ⚪ Tie         | ⚪ Tie         | 🔴 Paper wins | 🟢 Draft wins | 🟢 Draft wins | 🔴 Paper wins | 🟢 Draft wins | **3 of 8** |
| Evaluation validity           | 🔴 Paper wins | 🔴 Paper wins | 🔴 Paper wins | 🔴 Paper wins | 🔴 Paper wins | 🟢 Draft wins | 🔴 Paper wins | 🔴 Paper wins | **1 of 8** |
| Generalization                | ⚪ Tie         | ⚪ Tie         | ⚪ Tie         | ⚪ Tie         | 🟢 Draft wins | 🟢 Draft wins | 🟢 Draft wins | 🟢 Draft wins | **4 of 8** |
| Reproducibility               | ⚪ Tie         | ⚪ Tie         | ⚪ Tie         | ⚪ Tie         | 🟢 Draft wins | 🔴 Paper wins | ⚪ Tie         | ⚪ Tie         | **1 of 8** |
| Actionable scientific insight | 🔴 Paper wins | 🔴 Paper wins | 🔴 Paper wins | ⚪ Tie         | 🟢 Draft wins | 🟢 Draft wins | 🔴 Paper wins | ⚪ Tie         | **2 of 8** |

### **Evidence supporting the rubric comparisons**

| FactorJEPA evidence                  | Competitive implication                                                                      |
| ------------------------------------ | -------------------------------------------------------------------------------------------- |
| p. 1, contribution list              | Strong venue fit but primarily empirical novelty                                             |
| p. 2, Table 1                        | Human validation strengthens data quality                                                    |
| p. 3, Table 3                        | Broad baseline and capability coverage                                                       |
| p. 4, Table 4, RAW and random views  | Strong experimental attribution relative to several benchmark papers                         |
| p. 4, three matched-seed comparisons | Better repetition analysis than studies without repeated runs, but weaker than Stochasticity |
| p. 4, §6                             | Model-specific representation metrics limit evaluation validity                              |
| p. 6, Table 6                        | Unseen geographic-distribution testing strengthens generalization                            |
| pp. 2–3, §§2–3                       | Reconstructible metadata and training details strengthen reproducibility                     |
| p. 4, §5                             | Capability-specific lessons are actionable, but downstream utility remains untested          |

### **Interpretation**

🟢 **Most competitive rubrics:** Generalization, experimental controls, statistical reporting and data quality.

🔴 **Least competitive rubrics:** Research novelty and evaluation validity.

This explains why another training-scale result is unlikely to be the highest-return investment. The more important question is whether the evaluation measures the scientific property the paper wants to understand.

## **4C. Improvements most likely to flip head-to-head comparisons**

The counts below are estimates of potential rubric-cell changes, conditional on the proposed evidence being favorable. They are not guaranteed outcomes.

| Priority | Improvement                                            | Potential additional Draft wins | Feasible now?       | What to cut                  |
| -------- | ------------------------------------------------------ | ------------------------------- | ------------------- | ---------------------------- |
| 🥇       | Common-target or independent predictive evaluation     | 3–5 cells                       | 🔴 No, not reliably | Figure 3                     |
| 🥈       | Exact seed-level and video-level uncertainty reporting | 2–3 cells                       | 🟢 If cached        | Repetitive §5 discussion     |
| 🥉       | Reframe as controlled experience-utility research      | 1–3 cells                       | 🟢 Yes              | Generic introduction         |
| 4        | Mask-response sensitivity analysis                     | 1–2 cells                       | 🟢 If cached        | Figure 3 or its caption      |
| 5        | Stronger human-enrichment analysis                     | 1–2 cells                       | 🟢 If cached        | Redundant Table 1 discussion |
| 6        | Measured compute-cost comparison                       | 1 cell                          | 🟢 If logged        | Capture-mode exposition      |

There is no guarantee that any of these improvements would flip an overall acceptance comparison. In particular, better presentation cannot replace independent evidence of predictive utility.

# **PART 5. Double-blind check**

I inspected the current Data2AgentEx PDF's visible content, hyperlinks and PDF metadata.

| Risk           | Location             | Current content                                                         | Recommended replacement                                                                                                                  |
| -------------- | -------------------- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| 🔴 High        | p. 1, below abstract | Clickable Hugging Face dataset link to `anonymousML123/denseworld-115k` | “Dataset and reconstruction materials will be released upon acceptance.” Or use a genuinely anonymized artifact repository.              |
| 🟠 Medium–high | Throughout           | Unique searchable name `DENSEWORLD-115k`                                | If the public dataset identifies the authors, use an anonymous dataset name during review.                                               |
| 🟠 Medium–high | Throughout           | Unique searchable method name `FactorJEPA`                              | If prior public versions expose authorship, consider an anonymous method name such as `Structured-view adaptation`.                      |
| 🟠 Medium      | p. 1, footnote 1     | Names three concurrent submissions                                      | If disclosure is required, retain it in an anonymized form or in the confidential submission field. Do not conceal required disclosures. |
| 🟡 Low         | pp. 1–2              | Dataset page and release claims                                         | Use anonymous release language consistent with actual availability.                                                                      |
| 🟢 Clear       | p. 1, author block   | “Anonymous submission”                                                  | Retain.                                                                                                                                  |
| 🟢 Clear       | p. 5, references     | Standard third-person citations                                         | No explicit identifying self-citation observed.                                                                                          |
| 🟢 Clear       | Acknowledgements     | No acknowledgement section observed                                     | Retain omission during review.                                                                                                           |
| 🟢 Clear       | PDF metadata         | Creator: TeX; Producer: pdfTeX-1.40.25; no author name observed         | No metadata edit needed based on the inspected fields.                                                                                   |

**Critical detail:** The dataset hyperlink remains embedded in the PDF even though the visible text does not display its full URL. Merely changing the visible link label is insufficient.

The anonymous repository username itself does not establish that anonymity is compromised. The risk is whether the repository's commit history, documentation, linked project pages or existing public versions identify the authors. I have not independently audited those repository contents.

All anonymity edits are venue-specific unless all submissions require the same anonymized materials.

# **PART 6. Tone audit**

**Data2AgentEx draft only.**

The current manuscript is not excessively negative overall. Its main presentation problem is that it frequently describes what was implemented or what competitors outperform, before explaining the scientific finding.

The following revisions preserve the adverse findings and methodological limitations. Necessary methodological details should remain; the objective is to connect them to the research question, not remove them.

## **6A. Abstract and introduction**

| # | Page/section       | Quoted original                                                                                                                                    | Problem                                      | Rewrite                                                                                                                                                                  |
| - | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1 | p. 1, Abstract     | “the staged schedule carries most of the gain in predicting masked and future content”                                                             | Engineering-only; attribution too broad      | “The controlled adaptation ladder identifies staged adaptation as the primary contributor to masked and future-content prediction.”                                      |
| 2 | p. 1, Abstract     | “Competing methods keep an advantage in temporal coherence.”                                                                                       | Negative-first                               | “The resulting capability profile combines improved masking robustness with a remaining temporal-coherence advantage for competing methods.”                             |
| 3 | p. 1, Abstract     | “Different views of the same domain footage thus teach complementary predictive skills”                                                            | Broad interpretation of preliminary evidence | “The measured capability differences identify complementary predictive properties of structured and raw-video training experience.”                                      |
| 4 | p. 1, §1           | “Such video does not mark the road layout, the road users, or who interacts with whom, so a model trained on raw clips meets all of it at once.”   | Negative motivation                          | “Public street video contains jointly observed layout, road users and interactions, providing an opportunity to construct structured training experience automatically.” |
| 5 | p. 1, §1           | “Our approach. We ask whether splitting each clip into layout, road users and candidate interactions makes street video more useful to a learner.” | Weak contribution framing                    | “Our approach. We investigate the incremental learning utility of layout, road-user and candidate-interaction views constructed from the same street footage.”           |
| 6 | p. 1, §1           | “Automatic road-user masks make the views, with no manual labels for training.”                                                                    | Engineering-only                             | “Automatically generated road-user masks enable structured training views without manual training annotations.”                                                          |
| 7 | p. 1, Contribution | “an ablation that runs the same stages on raw clips to isolate what the curated views add.”                                                        | Procedural framing                           | “a matched raw-video control that measures the incremental contribution of curated training experience.”                                                                 |

## **6B. Dataset construction and method**

| #  | Page/section | Quoted original                                                                                                                                                  | Problem                        | Rewrite                                                                                                                                                                              |
| -- | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 8  | p. 1, §2     | “an automatic pipeline finds the road users”                                                                                                                     | Engineering-only               | “We construct road-user supervision automatically from the training split.”                                                                                                          |
| 9  | p. 1, §2     | “two road users whose centres stay within a fifth of the frame width for 4 consecutive frames form a candidate interaction.”                                     | Engineering-only               | “To enrich the training data with locally interacting road users, we select pairs whose centres remain within a fifth of the frame width for 4 consecutive frames.”                  |
| 10 | p. 2, §2     | “The rule enriches the training views with observable interactions without claiming to find them all.”                                                           | Defensive wording              | “The rule enriches training views with observable interactions; the validation establishes enrichment rather than exhaustive detection.”                                             |
| 11 | p. 2, §2     | “the release ships the source list, the clip manifest with timestamps, and a deterministic script that rebuilds every clip from YouTube, rather than the videos” | Operations-report wording      | “The reconstructible dataset represents each clip through its source, timestamps and deterministic reconstruction procedure, while leaving the original videos with their creators.” |
| 12 | p. 2, §2     | “a video its creator withdraws can no longer be rebuilt.”                                                                                                        | Negative, necessary limitation | “Reconstructibility remains conditional on source availability, allowing creators to withdraw videos from future reconstruction.”                                                    |
| 13 | p. 2, §2     | “The corpus is meant for research on aggregate street behaviour, not on individuals, because the people filmed did not consent individually.”                    | Defensive wording              | “The intended research scope is aggregate street behaviour. Individual-level analysis is outside that scope because the filmed people did not provide individual consent.”           |
| 14 | p. 2, §3     | “FactorJEPA adapts a model through what it trains on and which blocks it updates”                                                                                | Engineering-only               | “FactorJEPA studies structured training experience and selective adaptation while retaining the underlying predictive architecture.”                                                 |
| 15 | p. 2, §3     | “Raw clips fill half of the training samples, anchoring the adaptation to ordinary video.”                                                                       | Operational framing            | “To retain exposure to ordinary video throughout adaptation, raw clips constitute half of the training samples.”                                                                     |
| 16 | p. 3, §3     | “it is an ordinary V-JEPA model that needs no detector, tracker, or mask.”                                                                                       | Undersells contribution        | “The resulting model retains standard V-JEPA inference without a detector, tracker or externally generated mask.”                                                                    |
| 17 | p. 3, §3     | “FactorJEPA keeps one predictor and builds the layout, agent, and interaction structure into what it trains on.”                                                 | Informal explanation           | “FactorJEPA introduces layout, agent and interaction structure through training experience rather than architectural decomposition of the predictor.”                                |

## **6C. Evaluation and findings**

This section contains the most important changes because it determines how reviewers interpret the contribution.

| #  | Page/section | Quoted original                                                                                                                                                    | Problem                                 | Rewrite                                                                                                                                                                                                                                         |
| -- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 18 | p. 3, §4     | “a source video can give clips to both sides”                                                                                                                      | Negative, necessary disclosure          | “The primary evaluation measures held-out-clip prediction and permits shared source videos across splits; the separate 1B unseen-video evaluation tests source-level generalization.”                                                           |
| 19 | p. 3, §4     | “Motion cosine favors full fine-tuning.”                                                                                                                           | Negative-first                          | “The comparative results distinguish predictive adaptation from motion retention: full fine-tuning achieves higher Motion cosine in the limited-data setting.”                                                                                  |
| 20 | p. 3, §4     | “Full fine-tuning, the Motion cosine leader at 10k, is untested at 115k.”                                                                                          | Defensive limitation                    | “The full-data comparisons establish the result against LoRA and the frozen backbone; comparison with the 10k Motion cosine leader, full fine-tuning, remains untested at 115k.”                                                                |
| 21 | p. 3, §4     | “the strongest rival keeps the lead on six diagnostics, by 8.3 to 146.5 interval widths.”                                                                          | Negative-first                          | “The full-data capability profile retains a temporal-performance trade-off: the strongest rivals lead on six diagnostics by 8.3 to 146.5 interval widths.”                                                                                      |
| 22 | p. 3, §4     | “Adaptation trades some of these cues for prediction”                                                                                                              | Negative framing                        | “The adaptation ladder reveals a scale-dependent trade-off between predictive fitting and retention of temporal cues.”                                                                                                                          |
| 23 | p. 3, §4     | “At 1B the staged schedule shows no such cost.”                                                                                                                    | Overly broad                            | “The corresponding staged-adaptation cost is not observed in the reported 1B comparison.”                                                                                                                                                       |
| 24 | pp. 3–4, §4  | “Where the gain comes from.”                                                                                                                                       | Informal heading                        | “Attribution of predictive gains.”                                                                                                                                                                                                              |
| 25 | p. 4, §4     | “Staged adaptation accounts for most predictive improvement”                                                                                                       | Engineering-first                       | “The controlled adaptation ladder identifies complementary contributions from staged adaptation and curated training experience.”                                                                                                               |
| 26 | p. 4, §4     | “On unseen 1B videos it falls by 2.5% and 8.9% in two matched-seed comparisons and rises by 2.0% in the third, promising but not yet consistent across seeds.”     | Self-critical, scientifically necessary | “On unseen 1B videos, the curated-view effect varies across matched seeds, with Mask-ratio slope reductions of 2.5% and 8.9% and an increase of 2.0%, establishing a promising but seed-dependent effect.”                                      |
| 27 | p. 4, §4     | “Masking isolates sensitivity to missing evidence; natural occlusion is a separate test.”                                                                          | Defensive wording                       | “The masking diagnostic isolates prediction sensitivity to controlled evidence removal, while naturally occurring occlusion requires separate evaluation.”                                                                                      |
| 28 | p. 4, §4     | “The views trade this against Motion cosine, lower at both scales, and Forward L1, 0.001 higher at 2B, with Future-frame and Forward L1 about 0.003 higher at 1B.” | Negative-first                          | “The curated views produce a capability-specific trade-off: alongside improved masking robustness, Motion cosine decreases at both scales, Forward L1 increases by 0.001 at 2B, and Future-frame and Forward L1 increase by about 0.003 at 1B.” |
| 29 | p. 4, §4     | “LoRA leads on Motion cosine.”                                                                                                                                     | Negative-first                          | “LoRA retains an advantage in motion representation.”                                                                                                                                                                                           |
| 30 | p. 4, §4     | “Random views keep the mask statistics but not their meaning”                                                                                                      | Informal                                | “The random-view control retains mask statistics while disrupting their correspondence with scene content.”                                                                                                                                     |
| 31 | p. 4, §4     | “so the robustness comes from meaningful views.”                                                                                                                   | Overclaimed mechanism                   | “supporting an incremental masking-robustness benefit from scene-aligned views over the tested random-view control.”                                                                                                                            |
| 32 | p. 4, §4     | “The Mask-ratio gain over RAW grows with crowd density (Table 4; dense clips are mostly markets).”                                                                 | Informal caveat                         | “The masking-robustness advantage over RAW increases with crowd density (Table 4), with markets accounting for most high-density clips.”                                                                                                        |
| 33 | p. 4, §4     | “the Forward L1 gap to LoRA is within its interval.”                                                                                                               | Imprecise statistical interpretation    | “The Western-video Forward L1 contrast with LoRA remains statistically inconclusive under the reported interval.”                                                                                                                               |

**Important:** Rewrite 31 is both a tone correction and a scientific-claim correction. It is one of the most important edits in the paper.

## **6D. Lessons, limitations and appendix**

| #  | Page/section     | Quoted original                                                                                                                                                | Problem                         | Rewrite                                                                                                                                                                                                                                          |
| -- | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 34 | p. 4, §5         | “The same footage, cut differently, teaches different skills”                                                                                                  | Informal; broad interpretation  | “Different constructions of training experience from the same footage yield distinct measured predictive-capability profiles.”                                                                                                                   |
| 35 | p. 4, §5         | “the ladder (Table 4) credits the schedule with most of the predictive gain and the curated views with the flatter Mask-ratio slope, which random views lose.” | Informal, overgeneralized       | “The controlled comparisons in Table 4 identify the staged adaptation package as the primary contributor to predictive gains, with curated views providing an additional Mask-ratio slope benefit over the tested raw and random-view controls.” |
| 36 | p. 4, §5         | “Whether the automatic labels are valid”                                                                                                                       | Defensive question              | “Behavioural validity of automatically constructed experience”                                                                                                                                                                                   |
| 37 | p. 4, §5         | “raters call 70% of the candidate pairs interactions (Table 1), and most of the gain holds on raw clips without them.”                                         | Negative juxtaposition          | “Human raters identify interactions in 70% of candidate pairs (Table 1), while the RAW control establishes that most predictive gains arise from staged adaptation independently of those curated pairs.”                                        |
| 38 | p. 4, §5         | “Training-test overlap”                                                                                                                                        | Negative heading                | “Source-level generalization”                                                                                                                                                                                                                    |
| 39 | p. 4, §5         | “the Mask-ratio gain in two of three seed pairs”                                                                                                               | Informal limitation             | “the incremental masking-robustness benefit is observed in two of three matched seed pairs.”                                                                                                                                                     |
| 40 | p. 4, §5         | “Conditions for reuse”                                                                                                                                         | Operations-report tone          | “Reusability of structured experience”                                                                                                                                                                                                           |
| 41 | p. 4, §5         | “the detector prompt is the only traffic-specific part, and transfer to another domain is untested.”                                                           | Negative-first                  | “The detector prompt is the only traffic-specific component of the construction pipeline; transfer to another domain remains an open empirical question.”                                                                                        |
| 42 | p. 4, §6         | “The diagnostics measure representation-level prediction, in each model’s own embedding space or with a small probe.”                                          | Defensive, important limitation | “Our evaluation characterizes representation-level predictive capabilities through model-specific embedding metrics and small probes. The conclusions are restricted to these measured capabilities.”                                            |
| 43 | p. 4, §6         | “Held-out videos, not cities, test generalization at 1B; seeds repeat 1B FactorJEPA, RAW and LoRA.”                                                            | Engineering-only and defensive  | “The 1B evaluation tests source-video generalization and repeated training seeds for FactorJEPA, RAW and LoRA. City-disjoint generalization remains untested.”                                                                                   |
| 44 | p. 6, Appendix A | “distance is the only criterion.”                                                                                                                              | Negative framing                | “The candidate definition operationalizes spatial proximity as the sole selection criterion.”                                                                                                                                                    |

These are the passages I identified as substantively benefiting from tone revision. I would not rewrite the numerical tables or remove legitimate methodological descriptions merely to make the manuscript sound more positive.

## **6E. The three highest-ROI rewrites**

### **🥇 Semantic-curation attribution**

Major

p. 4, §4, random-view comparison

**Before**

“so the robustness comes from meaningful views.”

**After**

“This comparison supports an incremental masking-robustness benefit from scene-aligned views over the tested random-view control.”

&#x20;Copy rewrite

### **🥈 Central scientific finding**

pp. 3–4, §4

**Before**

“Staged adaptation accounts for most predictive improvement”

**After**

“The controlled adaptation ladder identifies two complementary contributions: the staged adaptation package primarily improves latent prediction, while curated training views provide an additional masking-robustness benefit.”

&#x20;Copy rewrite

### **🥉 Independent-seed variability**

p. 4, §4

**Before**

“promising but not yet consistent across seeds.”

**After**

“The matched-seed comparisons identify a promising, seed-dependent masking-robustness benefit.”

&#x20;Copy rewrite

Keep the three numerical seed effects immediately preceding the third rewrite.

## **6F. Rewritten abstract**

The abstract below leads with the contribution, retains the principal numerical finding, acknowledges the seed-dependent effect and stays within the approximate length of the original.

We introduce DENSEWORLD-115k, a corpus of 115,687 Indian street clips automatically transformed into layout, road-user and interaction views without manual training labels, and FactorJEPA, a three-stage adaptation curriculum for V-JEPA 2.1. Comparisons with seven adaptation methods identify complementary contributions from staged adaptation and curated training experience. The staged adaptation package accounts for most improvements in masked and future-content prediction, while curated views reduce the larger model's Mask-ratio slope by 6.0% relative to matched raw-video adaptation. At 1B, this benefit varies across seeds. Competing methods retain advantages in temporal coherence. These findings characterize capability-specific learning utility from structured video experience and motivate curricula targeting partial observability and temporal coherence jointly.

# **Final verdict**

Data2AgentEx submission

# **🟩 SUBMIT**

Weak accept recommendation

Central narrow empirical claim

Established

General semantic mechanism

Partly established

Venue fit

Strong

New training before submission

Not recommended

Highest-value existing evidence

**Table 4**

The most defensible contribution is not that FactorJEPA is a universally better world model. It is that **staged adaptation and semantically curated training experience make distinguishable contributions to predictive capabilities, as demonstrated through matched controls.**

Prioritize the abstract, Table 4's uncertainty reporting, the semantic-attribution wording, the test denominators and anonymity. Avoid starting expensive new training experiments immediately before the deadline.

**Assessment limitations:** I evaluated the current PDF and the historical reviewer text, not the underlying training implementation or saved GPU results. The historical reviews were automatically surfaced alongside the draft, so complete information isolation in the simulated first-round review was not possible, although I based Part 1 on the current draft's claims. The Part 4 comparisons are provisional because the complete original calibration sheet was only partially recoverable. None of the suggested new analyses has been executed.