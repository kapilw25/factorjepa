# 📄 FactorJEPA: Factorizing Monolithic Futures into Layout–Agent–Interaction Channels for Crowded and Chaotic Global South Urban Worlds

> 🔒 OpenReview copy: site menus, author names and personal details removed (owner pick); every other word as on the page.

## 🗂️ Submission

- 21 Jul 2026 (modified: 24 Sept 2026)
- Submitted to AAAI 2027
- Conference, Area Chairs, Senior Program Committee, Program Committee, Authors
- CC BY 4.0
- **TL;DR:** We introduce DENSEWORLD, a 1,000-hour benchmark from 22 cities, and FactorJEPA, which composes layout, agent, and interaction into visibility-aware, separated predictive channels to improve prediction in dense mixed traffic.

### 📜 Abstract

World models have attracted significant attention for their ability to capture and predict the structure and dynamics of the physical world. Within this landscape, Joint Embedding Predictive Architectures (JEPA) offer a particularly compelling direction.

In this paper, we study a largely unexplored regime: populous, crowded, and chaotic Global South urban environments, which we call DENSEWORLD. Unlike the lower-density, lane-structured settings that dominate existing evaluations, these scenes exhibit soft spatial boundaries, extreme agent heterogeneity, persistent occlusion, and rapid social negotiation under mixed traffic. We introduce the first large-scale dataset for this regime, comprising 1,000 hours of drive-through, walk-through, and aerial video collected across 22 cities. The dataset spans diverse scene types, times of day, weather conditions, crowd and traffic densities, traffic mixtures, pedestrian–vehicle separation patterns, road layouts and surfaces, infrastructure quality, encroachment levels, locally distinctive objects, vegetation, lighting conditions, and video quality. Our evaluation reveals that existing JEPA formulations struggle to preserve dense interaction dynamics under heterogeneity and partial observability.

We introduce FactorJEPA, which makes world structure a first-class predictive primitive. Rather than encoding the future in a monolithic latent, it composes layout, entities, and interactions through visibility-aware, separated predictive channels that preserve partially observed agents and discourage cross-factor shortcuts. FactorJEPA improves (i) future-latent accuracy (Future-frame L1), (ii) intervention-sensitive prediction (Causal L1), and (iii) robustness to reduced visual evidence (Mask-ratio slope), while exposing (iv) a reproducible motion-information trade-off (Motion cosine). Method rankings replicate across 2B and 1B V-JEPA 2.1 backbones, with ρ = 0.895–0.978 across these four diagnostics.

### 🏷️ Submission fields

- **Primary Topic:** ML: World Models, Simulation & Environment Models
- **Secondary Topics:** CV: Datasets & Benchmarks for Vision
- **Country of Institutions:** [removed]
- **Reproducibility Checklist:** pdf
- **Technical Supplement:** pdf
- **Media Supplement:** zip
- **Code and Data Supplement:** zip
- **Submission Policies Acknowledgement:** I confirm that all authors have up-to-date OpenReview profiles, including their full publication name, current position, institution-affiliated email address, and DBLP URL if available.
  I understand that submissions with incomplete author profiles will be subject to desk rejection., I confirm that neither this manuscript nor a substantially similar version of it is currently under review at another archival venue., I confirm that any other relevant simultaneous submissions by any author of this manuscript are cited in this manuscript in anonymous form as "under review" work.
- **Reciprocal Reviewer Nomination:** [removed]
- **Reciprocal Reviewer Nomination Confirmation:** We have nominated a qualified author (see above)
- **Submission Number:** 43837

## 🏁 Paper Decision

Decisionby Program Chairs24 Sept 2026, 11:50 (modified: 25 Sept 2026, 03:35)Program Chairs, Authors, Program Committee Submitted, Area Chairs, Secondary Senior Program Committee, Senior Program CommitteeRevisions

- **Decision:** Reject

  ![ELI5: No: the paper stopped in Phase 1.](visuals/conference/01_decision.png)

- **Comment:** This paper did not advance to Phase 2 review for the AAAI-27 conference. The paper was reviewed by at least two human reviewers and at least one senior member of the program committee in Phase 1. In addition, papers with at least one positive review were examined by one program chair or associate program chair to ensure the rejection was justified. This decision is final. The provided reviews contain more detail, which we hope will be beneficial to the progress of this research.

## 📝 Review 1: Promising structured JEPA formulation and dense-world benchmark, but key methodological and empirical evidence is incomplete

Official Reviewby Program Committee Csju30 Aug 2026, 21:57 (modified: 06 Oct 2026, 12:32)Program Chairs, Area Chairs, Senior Program Committee, Program Committee Csju, Authors, Program Committee SubmittedRevisions

### 📋 Paper Summary:

This paper studies predictive world modeling in crowded and heterogeneous urban environments, a regime the authors refer to as DENSEWORLD. The paper introduces DENSEWORLD 1.0, a dataset containing approximately 1,000 hours of drive-through, walk-through, and aerial video collected across 22 cities, with an emphasis on dense mixed traffic, heterogeneous agents, persistent occlusion, and weakly structured spatial boundaries. The methodological contribution is FactorJEPA, which replaces a monolithic JEPA predictor with explicitly factorized layout, agent, and interaction channels. The model additionally employs a soft visibility gate for agents, sparse interaction modeling, factor-specific supervision derived from a DINOv2-based preprocessing pipeline, and linear/nonlinear channel-separation regularization. The resulting factor coordinates are combined through learned synthesis dictionaries to reconstruct the future JEPA target representation. The authors evaluate FactorJEPA using V-JEPA 2.1 backbones at approximately 2B and 1B scales. The primary diagnostics measure future-latent prediction error, sensitivity to controlled interventions, robustness to increasing masking, and linearly accessible motion information. The paper reports improvements over several full and parameter-efficient adaptation baselines on several predictive diagnostics, with method rankings that are relatively stable across the two backbone scales.

### 💪 Strengths:

- Important and underexplored problem setting. The paper studies world modeling in crowded, heterogeneous, and weakly structured urban environments, where persistent occlusion, mixed traffic, and dense agent interactions pose challenges that are less emphasized in standard driving benchmarks. The proposed DENSEWORLD benchmark therefore targets a meaningful and relatively underexplored regime.

  ![ELI5: An important, little-studied setting.](visuals/conference/02_strength.png)

- Clear structural motivation for FactorJEPA. The idea of decomposing future prediction into layout, agent, and interaction channels is intuitive and well motivated. The visibility gate and channel-separation objectives provide explicit inductive biases rather than relying on a fully entangled predictive latent.

  ![ELI5: Splitting the future into layout, agents and interactions makes sense.](visuals/conference/03_strength.png)

- Thoughtful experimental design in several respects. The paper evaluates the method across two V-JEPA backbone scales and multiple data regimes, compares against several adaptation strategies, and uses a city-disjoint audit set with independent annotations to reduce evaluator leakage from the DINOv2-derived supervision.

  ![ELI5: Several careful choices in the experiments.](visuals/conference/04_strength.png)

### ⚠️ Weaknesses:

- The inference-time construction of the agent and interaction inputs is unclear. The agent and interaction channels depend on per-agent representations oni and candidate interaction pairs En, but the manuscript does not clearly explain how these quantities are obtained at inference time. This is particularly important because the DINOv2 pipeline is described as providing training supervision, while the relationship between that pipeline and the inference graph remains ambiguous.

  ![ELI5: How the agent and interaction inputs are made at test time is unclear.](visuals/conference/05_weakness.png)

- The central claim of factor separation is not directly validated. The paper explicitly defines a cross-channel leakage diagnostic and argues that successful factorization should exhibit strong within-factor predictability and low off-diagonal leakage. However, I could not find the corresponding quantitative leakage results in the reported experiments. Since semantic separation of layout, agent, and interaction channels is the main methodological claim, this evidence appears important.

  ![ELI5: The channels are said to stay separate, but the leakage test is missing.](visuals/conference/06_weakness.png)

- The evidence for improved world modeling relies heavily on metrics tied to the JEPA latent space. The main diagnostics primarily evaluate future-latent prediction, intervention responses in the same representation space, masking robustness, and motion readout. These results support improved JEPA prediction, but provide more limited evidence that FactorJEPA yields a generally stronger world model. An external predictive or downstream evaluation would make the broader claim substantially more convincing.

  ![ELI5: All the evidence is inside the model's own feature space.](visuals/conference/07_weakness.png)

### ⚖️ Justification of Recommendation:

The paper addresses an important and underexplored world-modeling setting, and I find both the DENSEWORLD benchmark and the structural motivation behind FactorJEPA promising. The explicit decomposition into layout, agent, and interaction channels is intuitive, and the evaluation across multiple backbone scales and data regimes provides useful empirical evidence. My rating is 5 mainly because the current manuscript leaves several central aspects insufficiently established. First, the inference-time construction of the agent representations and interaction pairs is not sufficiently clear, making the complete prediction pipeline difficult to understand. Second, although semantic factor separation is a central methodological claim, the paper does not directly report the quantitative leakage results defined for validating this property. Third, most of the primary evidence is based on metrics closely tied to the JEPA latent prediction space, which makes the broader claim of improved world modeling less conclusive. These concerns currently outweigh the paper's strengths, but they do not appear necessarily fundamental. I would be more positive if the rebuttal can clearly explain the inference-time pipeline, provide direct evidence for channel separation, and clarify or strengthen the evidence for improved predictive modeling beyond the JEPA latent-space diagnostics.

### ❓ Specific Points of Feedback for Rebuttal:

- How are the per-agent representations oni and candidate interaction pairs En constructed at inference time? Please clarify whether they are produced internally by FactorJEPA or require the DINOv2 segmentation/tracking pipeline or another external module.

  ![ELI5: Question: where do the agent inputs come from at test time?](visuals/conference/08_ask.png)

- Can the authors provide quantitative evidence for the claimed separation between the layout, agent, and interaction channels? In particular, reporting the cross-channel leakage diagnostic defined in the paper would directly support the central factorization claim.

  ![ELI5: Question: show numbers that the channels stay separate.](visuals/conference/09_ask.png)

- Is there any evaluation beyond the V-JEPA latent space that supports the broader claim of improved world modeling? For example, could the authors clarify the Cosmos-based future decoding experiment mentioned in the conclusion or provide another external predictive/downstream evaluation?

  ![ELI5: Question: is there any test outside the V-JEPA feature space?](visuals/conference/10_ask.png)

### 🎯 Rating and Confidence

- **Rating:** 5: Marginally below acceptance threshold

  ![ELI5: Score: 5, just below the bar.](visuals/conference/11_scores.png)

- **Confidence:** 3: The reviewer is fairly confident that the evaluation is correct

## 📝 Review 2: Review of FactorJEPA

Official Reviewby Program Committee E85629 Aug 2026, 05:20 (modified: 06 Oct 2026, 12:32)Program Chairs, Area Chairs, Senior Program Committee, Program Committee E856, Authors, Program Committee SubmittedRevisions

### 📋 Paper Summary:

This paper introduces FactorJEPA, an adaptation framework for video JEPA models in dense urban traffic environments. The proposed method decomposes the predicted future representation into three manually specified semantic components—layout, agents, and interactions—which are supervised using automatically generated targets. The paper also introduces a dataset referred to as DENSEWORLD and evaluates FactorJEPA against several frozen, full-finetuning, and parameter-efficient adaptation baselines using a collection of predictive, semantic, and temporal diagnostics.

### 💪 Strengths:

The paper targets a relevant problem: learning predictive video representations in dense and highly interactive traffic scenes that are insufficiently represented by commonly used autonomous-driving datasets. The authors also make an effort to evaluate several aspects of the learned representations rather than relying on a single downstream metric. The submitted supplementary package exposes a substantial amount of experimental code and intermediate analysis, which is useful for examining the implementation.

![ELI5: A relevant problem, tested from many angles, with code.](visuals/conference/12_strength.png)

### ⚠️ Weaknesses:

Despite the messy and unusual arrangement of the paragraph, I have the following concerns:

- The paper does not establish that factorization is necessary or responsible for the reported improvements. Its own raw-surgery ablation performs similarly to or better than the factorized variants, suggesting that the gains may come from predictor surgery or training choices rather than semantic factorization.

  ![ELI5: The paper's own control does just as well, so the factors may not be the reason.](visuals/conference/13_weakness.png)

- There are also serious inconsistencies between the paper and the supplementary material. “Causal L1” is described as measuring responses to controlled interventions, but the implementation appears to be ordinary prediction of the second half of a video from the first half. The main paper describes approximately 1,000 hours of professionally collected footage, whereas the supplementary package describes a 276-hour YouTube-derived corpus.

  ![ELI5: The paper and the supplement tell different stories.](visuals/conference/14_weakness.png)

- Finally, the manuscript appears unfinished, with unresolved references such as “Figure ??,” “Section,” and “Appendix ??.” The related-work discussion and positioning of the claimed V-JEPA 2.1 backbone are also insufficient.

  ![ELI5: It looks unfinished: broken references and thin related work.](visuals/conference/15_weakness.png)

### ⚖️ Justification of Recommendation:

I recommend rejection because the experiments do not isolate the paper’s central contribution, and key descriptions of the evaluation and dataset do not match the submitted implementation. These issues directly affect the interpretation and credibility of the main results and cannot be resolved through minor clarification. This paper seems to be a unfinished one.

### ❓ Specific Points of Feedback for Rebuttal:

- Why should the improvements be attributed to factorization when raw predictor surgery achieves comparable results?

  ![ELI5: Question: why credit the factors?](visuals/conference/16_ask.png)

- Please reconcile the intervention-based definition of Causal L1 with its apparent temporal-completion implementation.

  ![ELI5: Question: which Causal L1 is it?](visuals/conference/17_ask.png)

- Please clarify the relationship between the claimed professionally collected 1,000-hour dataset and the 276-hour YouTube-derived corpus.

  ![ELI5: Question: which dataset is it?](visuals/conference/18_ask.png)

- Please provide the exact provenance of V-JEPA 2.1 and explain the unresolved manuscript references.

  ![ELI5: Question: where is the backbone from, and why are references broken?](visuals/conference/19_ask.png)

### 🎯 Rating and Confidence

- **Rating:** 2: Strong rejection

  ![ELI5: Score: 2, a strong no.](visuals/conference/20_scores.png)

- **Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct

## 🤖 AI Review

AI Reviewby AI Reviewer ()27 Jul 2026, 04:59 (modified: 24 Sept 2026, 14:59)Program Chairs, AI Reviewer, Area Chairs, Senior Program Committee, Authors, Program Committee SubmittedRevisions

### Review:

Title: FactorJEPA: Factorizing Monolithic Futures into Layout–Agent–Interaction Channels for Crowded and Chaotic Global South Urban Worlds

### 📋 Synopsis of the paper

The paper introduces DENSEWORLD, an urban-video benchmark focused on crowded mixed traffic, heterogeneous agents, occlusion, and weak spatial structure. It also proposes FactorJEPA, which replaces a monolithic video-JEPA predictor with layout, agent, and interaction channels supervised by automatically generated structural targets. The evaluation examines future-latent prediction, intervention sensitivity, robustness to masking, and motion accessibility across two backbone scales.

### 🧾 Summary of Review

The benchmark addresses an underrepresented setting, and the city-disjoint audit design provides useful separation between pseudo-supervision and evaluation. However, Figure 7 shows that FactorJEPA-RAW or different specialized FactorJEPA variants supply several reported wins, so the results do not isolate a fixed, semantically supervised FactorJEPA model. The stated interaction sparsity objective is also scale-degenerate, and the normalized visibility gate does not provide the absolute attenuation claimed in the text. The benchmark characterization and predictor information boundary require stronger evidence before the central structured-forecasting claims can be assessed.

### 💪 Strengths

- The benchmark targets concrete challenges that conventional lane-structured driving data may underrepresent. The DENSEWORLD section identifies agent density, occupancy, occlusion, interaction pressure, and heterogeneity, while Figure 1 illustrates broad scene, infrastructure, and viewpoint coverage. This creates a potentially useful setting for studying prediction under mixed traffic and partial observability.

  ![ELI5: The benchmark targets hard street conditions that others under-cover.](visuals/conference/21_strength.png)

- The evaluation separates pseudo-label generation from principal testing signals. The “Evaluator Independence and Audit Split” section specifies a city-disjoint, independently annotated audit set excluded from training, model selection, threshold selection, and tuning, with separate frozen evaluators for future embeddings and motion. This reduces the risk that agreement with DINOv2-derived training targets is mistaken for improved prediction.

  ![ELI5: Training labels and test labels are kept apart.](visuals/conference/22_strength.png)

- The adaptation study controls several major experimental confounders. The “Protocol and Comparisons” section states that methods share clips, masking policies, optimization steps, evaluation splits, and metric implementations, and evaluates two V-JEPA scales. This makes the included adaptation comparisons more informative than comparisons based on separately tuned protocols.

  ![ELI5: All methods are compared on equal terms.](visuals/conference/23_strength.png)

### ⚠️ Weaknesses

- The headline evidence does not isolate improvement from the complete, semantically supervised FactorJEPA mechanism. The attribution chain defines FactorJEPA-RAW as architecture without factor supervision, yet Figure 7 reports RAW at
 Causal L1 versus
–
 for supervised variants; different specialized variants also lead the Future-frame and Mask-ratio panels. Figure 6 then reports singular “FactorJEPA” advantages without identifying a fixed variant, while its full-data panel provides only confidence-interval units rather than absolute scores.

  ![ELI5: The wins come from different variants, not one fixed model.](visuals/conference/24_weakness.png)

- The interaction sparsity objective admits a scale degeneracy. In the interaction and synthesis equations, replacing
 by
 while scaling
 and
 by
 preserves both
 and the interaction-head output but reduces
. Because the stated final objective imposes no dictionary-norm constraint, the weights need not encode sparse or meaningful interaction strength despite the paper’s rescaling claim.

![ELI5: The sparsity rule can be cheated by rescaling.](visuals/conference/25_weakness.png)

- The benchmark’s claimed operating regime is only partially demonstrated. The “How Dense is DENSEWORLD?” section defines five axes, but Figure 2 reports only count density and occupancy and represents the stated BDD100K/nuScenes comparison with one “Representative West” series. Those measurements do not establish the subsequent claims of quantitatively higher occlusion pressure, interaction pressure, and heterogeneity.

  ![ELI5: Only 2 of the 5 density axes are compared with other datasets.](visuals/conference/26_weakness.png)

- The normalized visibility aggregation does not provide the absolute suppression attributed to it. For
, uniformly reducing all
 approximately leaves
 unchanged when the denominator dominates
; with one such agent,
. Thus the equation primarily changes relative agent weighting and does not substantiate the stated mechanism of suppressing globally uncertain or occluded observations.

![ELI5: The visibility gate only reshuffles weights; it does not mute hidden agents.](visuals/conference/27_weakness.png)

- The novelty is under-positioned relative to structured predictive world models. SlotFormer already predicts object-centric futures through spatiotemporal relations, while DriveWorld separates static scene information from temporal latent dynamics; neither work appears in the manuscript’s body or references (Wu et al., 2023; Min et al., 2024). FactorJEPA may remain distinct through its JEPA-space dictionaries and dedicated interaction supervision, but those differences need to define the novelty rather than the broader idea of factorized future modeling.

  ![ELI5: Similar world models are not discussed.](visuals/conference/28_weakness.png)

- The predictor’s information boundary is not specified sufficiently to exclude future leakage. The prediction equations consume agent representations
 and edge sets
, but the main body does not state whether they are constructed solely from context frames, while the preceding DINOv2 pipeline associates regions over complete clips. Since these variables directly enter the future predictor, their context-only construction and inference-time availability are critical to the validity of the reported forecasting task.

![ELI5: The model might see the future through its inputs.](visuals/conference/29_weakness.png)

### 💡 Suggestions for Improvement

- The scope should distinguish evidence from India from claims about Global South urban environments generally. DENSEWORLD contains footage from 22 Indian cities, so the current title and framing extend beyond the geographic evidence presented. Positioning India as the studied instance and identifying cross-country validation as a separate generalization question would make the benchmark claim more precise.

  ![ELI5: The data is from India; the claim is about the whole Global South.](visuals/conference/30_ask.png)

- A linear contribution roadmap would make the two-part paper easier to assess. The benchmark evidence, canonical FactorJEPA configuration, training-only supervision, and experimental variants should be introduced before the detailed baseline equations and dense result figures. Consistent naming between the method and labels such as 3sDI, 3sDI·diH, and 3sDI·int would prevent readers from reconstructing the model identity from figure legends.

  ![ELI5: Tell the story in a straight line, with one name per model.](visuals/conference/31_ask.png)

- Failure analysis should connect model behavior to the benchmark’s motivating phenomena. Breakdowns by density, occlusion, rare actor type, interaction pressure, viewpoint, and city would show whether performance changes occur specifically in the difficult scenes motivating the architecture rather than reflecting a dataset-wide latent-fitting effect.

  ![ELI5: Show where the model fails, scene by scene.](visuals/conference/32_ask.png)

### 🔍 Additional Details and Minor Issues

- The manuscript contains unresolved references including “Figure ??,” “Section ,” and “Appendix ??”.

  ![ELI5: Broken references.](visuals/conference/33_weakness.png)

- The baseline objective encodes
, whereas the method encodes the full clip before applying
; these operations are not generally equivalent.

![ELI5: The baseline and the method do not encode the clip the same way.](visuals/conference/34_weakness.png)

- Figure 4 depicts unnormalized channel sums, while the equations use normalized agent and interaction aggregates.

  ![ELI5: Figure 4 and the equations disagree.](visuals/conference/35_weakness.png)

- The abstract reports an upper cross-scale correlation of
, while Figure 8 and the main text report
.

![ELI5: The abstract and Figure 8 give different correlations.](visuals/conference/36_weakness.png)

- The relationship between approximately 1,000 recorded hours and the full 115k-clip training corpus is not explained.

  ![ELI5: How do 1,000 recorded hours become the 115k training clips?](visuals/conference/37_weakness.png)

- The conclusion introduces a Cosmos decoder and oracle control that are not presented in the method or results.

  ![ELI5: New tools appear in the conclusion and nowhere else.](visuals/conference/38_weakness.png)

### 📚 References

- Min, C., Zhao, D., Xiao, L., Zhao, J., Xu, X., Zhu, Z., Jin, L., Li, J., Guo, Y., Xing, J., Jing, L., Nie, Y., & Dai, B. (2024). DriveWorld: 4D pre-trained scene understanding via world models for autonomous driving. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 15522–15533. (openaccess.thecvf.com)
- Wu, Z., Dvornik, N., Greff, K., Kipf, T., & Garg, A. (2023). SlotFormer: Unsupervised visual dynamics simulation with object-centric models. The Eleventh International Conference on Learning Representations. (openreview.net)
