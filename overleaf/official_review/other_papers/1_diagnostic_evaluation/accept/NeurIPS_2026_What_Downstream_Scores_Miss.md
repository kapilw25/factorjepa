# What Downstream Scores Miss in Point-Cloud Self-Supervised Learning

- Page: https://openreview.net/forum?id=l885Aav1TV
- Venue: NeurIPS 2026 Evaluations and Datasets Track spotlight
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Kohsuke Ide, Ryousuke Yamada, Yue Qiu, Yoshihiro Fukuhara, Hirokatsu Kataoka, Yuki M Asano, Yutaka Satoh

**TLDR:** Downstream gains in 3D SSL can arise from pretext side channels, redundant point-cloud support, or readout/reporting choices; we formalize and diagnose why scores alone do not identify representation progress.

**abstract:** Downstream scores are the standard evidence for progress in point-cloud self-supervised learning (SSL). But a score is not a mechanism: it does not explain why a representation improves. We ask three simple questions about the evaluation pipeline: what signal is learned, what geometry is visible, and what the score measures. These questions test whether a gain comes from the pretext objective, from the geometric support available in the input, or from the downstream readout itself.
Applied to cross-modal alignment, autoregressive prediction, and masked autoencoding, our diagnostics reveal that downstream scores often fail to identify the source of a gain. For Concerto, coordinate-only signals explain 28.9\% of the pretext-loss response but recover only 6.9\% of the downstream gain on ScanNet, separating pretext-loss explanation from representation transfer. For masked autoencoding, removing spatially coherent regions hurts much more than removing the same number of random points, showing that the visible geometry, not just the retained fraction, drives the score. For PointGPT, relaxing mask and order assumptions lowers downstream scores by at most 2.78 points on ScanObjectNN and 0.22 points on ShapeNetPart, showing that high scores can persist after weakening the intended autoregressive mechanism. These findings caution against treating downstream gains as self-evident representation progress in point-cloud SSL. We propose a diagnostic protocol that asks not only whether a score improves, but why it improves.

**review mode:** Double-blind (default; anonymized submission)

**primary area:** computer_vision

**contribution type:** data_centric_methods_and_empirical_analyses

**code URL:** https://github.com/KohsukeIde/WhatScoresMiss

**lay summary:** AI systems that understand 3D scenes, such as those used in robots, are often trained first on large amounts of unlabeled 3D data and then scored on standard benchmarks. A higher score is usually read as a sign that the system learned a better understanding of 3D shape. We show that a score alone does not reveal why it rose. It can rise because the system found a shortcut during training, because the test leaves enough of the shape visible to guess the answer, or because of how the score was computed. We design controlled tests that separate these explanations, for example removing whole regions of a shape instead of scattered points, and apply them to several recent methods. We find cases of all three. We propose a set of checks that researchers can report alongside scores, so that progress claims rest on what a model actually learned.

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (spotlight)

**metareview:** This paper investigates the origin of improvements downstream scores for self-supervised learning in point cloud analysis. The authors focus on three areas; pretext task, point cloud coverage, and reported score. Regarding the pretext task, it was demonstrated that a bypass task can circumvent pretext task, showing that lower pretext loss does not necessarily mean that the intended dependency was used to achieve the downstream score. Regarding point-cloud coverage, the experiments show that random point dropout has little effect on performance, whereas structured dropout leads to a substantial degradation. Finally, the analysis of reported scores reveals that aggregate performance can be strongly influenced by factors such as the composition of the candidate set and errors involving specific class pairs.

All reviewers agree that these analyses offer valuable insights into self-supervised learning for point clouds and contribute to making such methods more interpretable. The experiments are carefully designed and explained, providing evidence to the raised questions.The experimental scope is also viewed positively, as the analysis covers multiple datasets spanning object-based and scene-based point cloud data. 
There are some minor questions and concerns from the reviewers. For example, the explanation behind why the relative loss varies greatly among datasets, lack of formal demonstration for latter two areas, and the practical value of the analysis, as the downstream score is the main concern for the downstream users.

The AC agrees with the reviewers that the authors pose interesting questions regarding what contributes to downstream scores. They focus on three important aspects, and carefully design experiments to provide answers to them.
The authors could further strengthen the paper by addressing the questions from the reviewers for further clarification, including relation to Mechanistic Interpretability, further ablation using Concerto, etc.


## Final Meta-review

In the rebuttal, the authors addressed several questions from the reviewers, including formal demonstration for support reliance and score issues, the practical value of the provided analyses, the relation to mechanistic interpretability, and additional details about how the target swaps were constructed. The authors additionally corrected the inconsistency in the PointGPT robustness experiment identified by one of the reviewers, provided a practical checklist for interpreting the results of the downstream tasks, and provided additional experiments demonstrating sensitivity of the models to rotations, as well as an  analysis using Concerto as the backbone model. 

The reviewers were all satisfied by the response provided by the authors, with one reviewer following up with a question about the motivation for choosing point cloud as the target for this analysis. The authors responded by indicating that it is currently unclear what factors are improving the final outcome of certain training paradigms, and that 3D point clouds allow these factors to be analyzed separately.

**final justification:** The AC agrees with the reviewers that the paper raises interesting questions regarding what factors contribute to point cloud analysis in recent SSL methods, and recommends acceptance of the paper. At the same time, some reviewers initially found the practical implications of the proposed analyses and the interpretation of several results unclear. These concerns were substantially clarified in the rebuttal through additional explanations and the simplified practical checklist. The AC therefore encourages the authors to revise the manuscript to more clearly communicate the practical value of the analyses and help readers better understand the resulting insights.

## Meta Review, by Area Chair 3f7u, Jul 22 2026

**metareview:** This paper investigates the origin of improvements downstream scores for self-supervised learning in point cloud analysis. The authors focus on three areas; pretext task, point cloud coverage, and reported score. Regarding the pretext task, it was demonstrated that a bypass task can circumvent pretext task, showing that lower pretext loss does not necessarily mean that the intended dependency was used to achieve the downstream score. Regarding point-cloud coverage, the experiments show that random point dropout has little effect on performance, whereas structured dropout leads to a substantial degradation. Finally, the analysis of reported scores reveals that aggregate performance can be strongly influenced by factors such as the composition of the candidate set and errors involving specific class pairs.

All reviewers agree that these analyses offer valuable insights into self-supervised learning for point clouds and contribute to making such methods more interpretable. The experiments are carefully designed and explained, providing evidence to the raised questions.The experimental scope is also viewed positively, as the analysis covers multiple datasets spanning object-based and scene-based point cloud data. 
There are some minor questions and concerns from the reviewers. For example, the explanation behind why the relative loss varies greatly among datasets, lack of formal demonstration for latter two areas, and the practical value of the analysis, as the downstream score is the main concern for the downstream users.

The AC agrees with the reviewers that the authors pose interesting questions regarding what contributes to downstream scores. They focus on three important aspects, and carefully design experiments to provide answers to them.
The authors could further strengthen the paper by addressing the questions from the reviewers for further clarification, including relation to Mechanistic Interpretability, further ablation using Concerto, etc.


## Final Meta-review

In the rebuttal, the authors addressed several questions from the reviewers, including formal demonstration for support reliance and score issues, the practical value of the provided analyses, the relation to mechanistic interpretability, and additional details about how the target swaps were constructed. The authors additionally corrected the inconsistency in the PointGPT robustness experiment identified by one of the reviewers, provided a practical checklist for interpreting the results of the downstream tasks, and provided additional experiments demonstrating sensitivity of the models to rotations, as well as an  analysis using Concerto as the backbone model. 

The reviewers were all satisfied by the response provided by the authors, with one reviewer following up with a question about the motivation for choosing point cloud as the target for this analysis. The authors responded by indicating that it is currently unclear what factors are improving the final outcome of certain training paradigms, and that 3D point clouds allow these factors to be analyzed separately.

**final justification:** The AC agrees with the reviewers that the paper raises interesting questions regarding what factors contribute to point cloud analysis in recent SSL methods, and recommends acceptance of the paper. At the same time, some reviewers initially found the practical implications of the proposed analyses and the interpretation of several results unclear. These concerns were substantially clarified in the rebuttal through additional explanations and the simplified practical checklist. The AC therefore encourages the authors to revise the manuscript to more clearly communicate the practical value of the analyses and help readers better understand the resulting insights.

## Official Review, by Reviewer MXpK, Jun 25 2026

**title:** Controlled Diagnostics Protocol for Point-Cloud Self-Supervised Learning

**summary:** The paper presents a study on the limitations of downstream scores for the evaluation of point-cloud self-supervised learning (SSL). The paper’s central claim is straightforward: when applied to cross-modal alignment, autoregressive prediction, and masked autoencoding, downstream scores often fail to identify the source of improvement. The authors propose a diagnostic protocol that asks not only whether a score improves, but why it improves. The diagnostics for Concerto and PointGPT are specifically useful to show that pretext-loss improvements and downstream transfer gains do not necessarily reflect the same underlying mechanism.

**contribution type check:** Yes

**strengths:** The paper’s strengths lie in the diagnostics around three stages in the evaluation pipeline, in which three main questions are intended to be answered: (i) Was the intended pretext dependency needed?; (ii) Does missing-point robustness reflect task-relevant geometric support?; and (iii) Does a reported score depend only on the representation, or also on candidate sets, class-pair errors, post-hoc readout checks, and checkpoint reporting conventions? 

The paper proposes a diagnostic protocol based on pretext-side tests, support tests, and reported-scores tests to further analyze why such downstream scores improve. The formal formulation of pretext-side non-identifiability also strengthens the methodological contribution. Furthermore, figures are particularly helpful as they serve as visual cues to understand the followed procedure and the main findings, rather than just reporting things numerically.

I particularly value that the authors argue for a more diagnostic standard for point-cloud SSL: a downstream improvement should not be treated as a self-evident sign of representation progress, but as a claim whose mechanism must be tested.

**weaknesses:** While the empirical contribution is promising and the paper is well-structured and understandable, I would like to highlight the limitations mentioned in the paper. First, the formal demonstration and analysis are restricted to the pretext-side, leaving the support-reliance and reported-score issues not supported by an equivalent formal demonstration.

Second, the paper assesses cross-modal alignment and autoregressive prediction, connects masked autoencoding to prior PCP-MAE evidence, but leaves contrastive point-cloud SSL for future work. In addition, it is unclear whether the same diagnostic patterns would be useful on outdoor LiDAR, dynamic scenes, robotics, or other real-world 3D perception settings.

Finally, the reported score diagnostics are limited to specific readout families and checkpoint-reporting conventions.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** Section 4 of the main paper and the supplementary material describe the evaluated models, tasks, support perturbations, readout checks, and checkpoint-reporting protocols needed to interpret the main results. The authors further provide an anonymous GitHub repository link in which they describe the reproducibility settings of their main experiments, as well as the configurations, scripts, documentation, and results.

**dataset assessment:** NA - no dataset included

**limitations:** Yes

**questions:** - The paper argues that downstream scores are under-specified and that their mechanism must be tested; how do the authors see the relationship between this work and mechanistic interpretability? Mechanistic Interpretability (MI) usually aims to understand models from a more internal perspective, for example, analyzing circuits, features, attention patterns, or activation pathways. Please refer to [1] for related literature on MI. Do the authors consider their framework complementary to MI, or as a different form of interpretability for point cloud SSL?

- Could the authors comment on why rotation invariance or rotation sensitivity was not evaluated, particularly for the object-level evaluation?

- The paper claims that a downstream gain should be treated as a claim whose mechanism must be tested; could the authors provide a concise checklist or decision tree indicating when a downstream gain can reasonably be interpreted as representation progress?

[1] Shriyank Somvanshi, Md Monzurul Islam, Amir Rafe, Anannya Ghosh Tusti, Arka Chakraborty, Anika Baitullah, Tausif Islam Chowdhury, Nawaf Alnawmasi, Anandi Dutta, and Subasish Das. 2026. Bridging the Black Box: A Survey on Mechanistic Interpretability in AI. ACM Comput. Surv. 58, 8, Article 210 (June 2026), 35 pages. https://doi.org/10.1145/3787104

**rating:** 5

**confidence:** 5

**paper formatting concerns:** No paper formatting concerns to declare

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Thanks to authors for the rebuttal. I keep my score of Accept

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We appreciate the valuable and thoughtful feedback from the reviewer. We respond to the concrete questions and comments in detail below.

### W1. Formal coverage of Issues 2 and 3

We appreciate this observation. Proposition 1 covers only the pretext-side ambiguity. For Issues 2 and 3, we will add two short propositions that formalize the narrower conclusions used by the paper.

For Issue 2, consider an input with $N$ points whose label-relevant information is repeated across a local region containing $m$ points. Suppose the predictor remains correct whenever at least one point from this region is visible. If exactly $K$ points are retained uniformly at random and $K \leq N-m$, the probability that at least one point from the region remains is

$$
1 - \frac{\binom{N-m}{K}}{\binom{N}{K}}.
$$

This probability can be close to one when the relevant information is repeated across many nearby points. In contrast, a structured selection with the same budget can retain $K$ points outside the region and remove the region entirely. Therefore, robustness to random point dropout does not imply robustness to structured removal of geometric support.

For Issue 3, consider two predictors with identical top-1 predictions on every example. Their top-1 accuracy is identical, but on the misclassified examples one predictor may rank the ground-truth class second while the other ranks it below second. Their Oracle@2 values then differ despite the same top-1 score. Therefore, a top-1 score does not determine the candidate classes behind that score.

These propositions formalize the two conclusions needed by the diagnostics. We will not present them as a complete theory of support reliance or score formation.

### W2 and Q2. Scope beyond the current experiments and rotation sensitivity

We appreciate the reviewer's point about the scope of the experiments. The current evidence covers the objective families and benchmarks studied in the paper. The diagnostic questions themselves are not tied to these particular settings: when applied to a new objective or sensing domain, the intervention must be defined around the dependency or visible input support relevant to that setting. We will clarify this distinction between the scope of the current evidence and the scope of the diagnostic framework.

We also thank the reviewer for the suggestion on rotation experiments. Rotation asks a different question from missing-point robustness because it changes the coordinate frame without removing points. Its interpretation depends on the task. For object-centric data, the object orientation may be arbitrary, so robustness to 3D rotations can be desirable. For indoor scene benchmarks, the coordinate frame is typically aligned with gravity, so height and orientation relative to the up-axis provide useful cues for classes such as floor, ceiling, wall, and supporting surfaces. Utonia [9] reflects this distinction by applying full $\mathrm{SO}(3)$ rotations to object data while largely preserving the scene up-axis. LAM3C [34] provides complementary evidence for scene data, reporting that $z$-axis alignment improves ScanNet linear probing by 5.3 points. We therefore treat rotation sensitivity as a separate diagnostic whose interpretation depends on the task, rather than requiring full rotation invariance for every point-cloud benchmark.

To answer the object-level question directly, we evaluated rotation sensitivity on both classification and part segmentation. On ScanObjectNN, three PointGPT settings with two training seeds each decrease from about 89% on the original inputs to about 40% after rotations around the canonical $z$-axis and about 21% after random rotations sampled from $\mathrm{SO}(3)$. We then evaluated PointGPT and Point-MAE under the same ShapeNetPart rotation protocol. PointGPT decreases from 85.26 instance mIoU to 35.73 under $z$-axis rotations and 32.68 under $\mathrm{SO}(3)$ rotations. Using the  Point-MAE part-segmentation checkpoint, the corresponding values are 85.88, 35.17, and 32.53. The similar decreases show that, in this comparison, the rotation sensitivity is not limited to PointGPT or to autoregressive pretraining.

We will add these object-level results and distinguish rotation sensitivity from missing-point robustness in the discussion.

### W3. Scope of the readout and checkpoint diagnostics

We appreciate the reviewer's point that the readout and checkpoint checks cover a finite set of choices. Oracle@k is defined for a fixed model and segmentation head, so it measures the room for improvement among their top-k candidates rather than a property of the representation alone.

We tested three complementary readouts while keeping the representation fixed. Class-prior correction adjusts the class bias. Prototype and nearest-neighbor classification make predictions from distances in the frozen feature space. Constrained top-k reranking changes the ordering only among the classes already proposed by the original head.

None of these readouts materially closes the Oracle@2 gap. The improvements are +0.02 mIoU for Concerto, +0.17 for Sonata, +0.01 for Utonia, and +0.13 for PTv3, while their corresponding Oracle@2 gaps are 14.19, 16.61, 15.43, and 11.73 points. These results show that the tested readouts recover little of the available room for improvement. They do not imply that every possible readout would fail.

For checkpoint selection, we compared the common test-as-validation convention with held-out selection for all three models and all three ScanObjectNN splits. The held-out-selected accuracy is lower in all nine comparisons and differs by 0.1 to 3.9 points. The largest changes are PointGPT on `obj_only`, from 91.2% to 87.3%, and Point-MAE on `obj_bg`, from 89.3% to 85.9%. This shows that the reported score can depend materially on the checkpoint-selection convention.

We will make the scope of both diagnostics explicit and provide the optimization and selection details for these comparisons.

### Q1. Relation to mechanistic interpretability

We thank the reviewer for suggesting this connection and the accompanying survey. It provides a useful way to clarify the level of analysis in our work.

Mechanistic interpretability asks how a model realizes a behavior internally, for example through features, activations, or attention heads. Our work asks which part of the learning or evaluation setup matters for that behavior. We change the pretext dependency, the visible point support, or the readout procedure and observe whether the result changes.

We therefore view the two approaches as complementary. Our diagnostics can identify which dependency or evaluation stage warrants closer investigation, while mechanistic interpretability can study how that dependence is realized inside the model. We will cite the suggested survey and clarify this connection in the related-work and discussion sections.

### Q3. Checklist for interpreting a downstream gain

We appreciate this suggestion. We will add a claim-specific checklist rather than a single pass-or-fail rule.

1. **Attributing a gain to the intended pretraining dependency.** The evaluation should include an intervention that breaks that dependency and a control that isolates a plausible alternative signal.

2. **Claiming robustness to missing geometric support.** The evaluation should compare random and structured or semantic removal at the same retained fraction, state exactly which points are scored, and report multiple retained fractions when possible.

3. **Interpreting the score as evidence about the pretrained representation.** The evaluation should keep the representation fixed while comparing downstream readouts and check whether relevant classes are already present among the model's top-k candidates.

4. **Reporting an independent test estimate.** Checkpoint selection and model tuning should use data separate from the final test set, and the role of each split should be stated explicitly.

5. **Documenting data provenance.** The report should state whether downstream training, validation, or test data appear in pretraining or checkpoint selection.

For each model and claim, we will summarize the available evidence as supported under the tested controls, not supported under the tested controls, unresolved, or not evaluated. The checklist is claim-specific: evidence about one property, such as robustness to missing support, does not determine conclusions about unrelated properties of the representation.

## Official Review, by Reviewer fhVJ, Jun 26 2026

**title:** A comprehensive diagnostic study of point-cloud SSL evaluation, highlighting that improvements on downstream tasks should not be treated as the primary evidence of the representation quality of point cloud SSL methods.

**summary:** This paper designs a diagnostic analysis aimed at identifying the mechanisms responsible for improvements in downstream performance in point-cloud self-supervised learning. The authors formulate three key questions that should be evaluated before attributing downstream gains to improved representations learned by current point-cloud SSL methods:

1. To what extent does the intended pretext task contribute to improvements in downstream performance, and does a low pretext loss imply that the model relies on the intended pretext dependency?
2. Is the standard evaluation of robustness to missing points, that is typically based on random point dropout, sufficient to provide evidence that the representation captures task-relevant geometric structure?
3. To what extent do reported downstream scores depend on the backbone representation itself, and how are they affected by the choice of classifier, post-hoc readout, and checkpoint-selection protocol?

To investigate these questions, the authors evaluate several recent point-cloud SSL methods across standard scene-level and object-level benchmarks for semantic segmentation, part segmentation, and object classification.

For the first question, the paper performs controlled ablations of Concerto and PointGPT. For Concerto, the cross-modal pretext objective is modified by replacing the correctly paired image-derived targets with mismatched targets. In parallel, a coordinate-only two-layer MLP is trained to predict the same target features using only pooled XYZ coordinates and without access to image features. These experiments are designed to measure how strongly the 2D–3D alignment objective depends on the correct image–point pairing and whether coordinates can serve as a side-channel route for reducing the pretext loss. A complementary representation-level experiment continues pretraining the released Concerto backbone using either the original image-derived targets, coordinate-MLP targets, or no image encoder, and compares the resulting ScanNet linear-probe performance. For PointGPT, the authors introduce variants with randomized patch order, removed masking, or both, in order to test whether the relaxed objectives can still be optimized and whether weakening the intended autoregressive mechanism substantially affects downstream transfer.

Regarding missing-point robustness, the paper evaluates three different point dropout policies. Random retention keeps points uniformly at random. Structured retention changes the spatial support while preserving the same number of points, where for scene-level data, whole spatial cells are retained, while for object-level data, the points farthest from a randomly selected anchor are kept. Semantic retention, keeps the same fraction of points within each ground-truth semantic part. By comparing these perturbations at the same retained fraction, the authors test whether apparent robustness to random dropout reflects genuine robustness to changes in geometric or semantic support. 

Lastly, for the reported-score analysis, the paper uses Oracle@$k$, which replaces the top-1 prediction with the ground-truth class whenever that class is already present among the top-$k$ predictions. This provides an upper-bound for the candidate-set headroom. The authors further compare feature-probe and segmentation-head balanced accuracy for high-error class pairs, together with target-to-confusion error rates, to examine whether relevant class information is present in the frozen representation but not fully exploited by the standard prediction head. Several post-hoc readouts are also evaluated, including class-prior correction, prototype/kNN classification, and constrained top-$k$ reranking. Finally, the paper compares the standard test-as-validation checkpoint-selection convention with checkpoint selection based on a separate held-out split, in order to determine how strongly the reported downstream score depends on the evaluation and reporting protocol.

**contribution type check:** Yes

**strengths:** The issues formulated in this paper are important and timely, particularly in light of the recent progress in point cloud SSL. I agree with the authors’ observation that improvements on downstream tasks are often treated as the primary evidence that an SSL method has learned a better backbone representation. Carefully ablating the main components of this evaluation pipeline, including the specification of the pretext task, the protocol used to assess robustness to missing points, and the extent to which reported downstream scores reflect the representation rather than the readout or reporting procedure, could lead to more reliable evaluation practices and potentially motivate new advances in this area.

The most surprising results, in my view, are the masking and ordering relaxations applied to PointGPT pretraining. Although all relaxed variants substantially reduce their respective pretext losses, the final losses are way higher than the ones expected by the default setup (mask-on + casual order), as shown by the values reported in Appendix B. Nevertheless, their downstream performance on ScanObjectNN and ShapeNetPart remains relatively close to that of the default configuration, with the largest degradation occurring on the more challenging PB_T50_RS split of ScanObjectNN. The most counterintuitive result is obtained by the mask-off, randomized-order variant, whose downstream performance remains competitive with the other configurations, particularly on ShapeNetPart. Since masking and causal ordering are presented as defining components of the autoregressive pretext task, the limited downstream degradation raises an important question about how necessary these components actually are.

The missing-point robustness results are also important. They demonstrate that evaluations based only on uniform random point dropout can substantially underestimate a model’s sensitivity to changes in the visible geometric support. Across several retained thresholds, random retention often leaves downstream performance relatively stable, especially at or above the 50%, while structured retention produces much larger performance drops under the same point budget. These findings provide convincing evidence that robustness evaluations should move beyond random dropout and include structured-based dropouts, that more directly alter the spatial support available to the model.

Finally, the Oracle@$k$ analysis reveals substantial candidate-set headroom across several SSL methods. At the same time, the post-hoc readout methods evaluated in the paper recover only a very small fraction of this oracle headroom. This result is useful because it distinguishes the existence of information in the candidate set from the practical ability of a classifier or readout to exploit that information, and it further supports the paper’s broader argument that the reported top-1 score alone provides an incomplete characterization of the learned representation.

**weaknesses:** Two relatively minor limitations come to mind, both corresponding to additional experiments or analyses that would strengthen the paper. First, for the Concerto pretext-dependency diagnostics, the paper clearly shows that the cross-modal objective is sensitive to target swapping, but it provides limited discussion of why the relative loss increases vary substantially across datasets and across the global, cross-image, and cross-scene swapping strategies reported in Figure 3 and Table 7. 

Second, Concerto relies on a PTv3-based backbone, which uses point cloud serialization schemes such as Z-order and Hilbert curve ordering. It would therefore be useful to study whether changing or randomizing the serialization scheme affects the pretext objective and downstream transfer. Such an experiment could help determine whether part of Concerto’s performance depends on the spatial locality induced by the backbone’s serialization procedure.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The authors provide a detailed codebase and instructions for simple unit tests and reproduction of the results in the paper.

**dataset assessment:** NA - no dataset included

**limitations:** Yes

**questions:** 1. Can you provide additional details on how the global, cross-image, and cross-scene target swaps are constructed?
2. Regarding the PointGPT missing-point robustness experiments, could you clarify why its performance at the 80% retention level is substantially lower than at the 50% and 20% thresholds?

**rating:** 5

**confidence:** 4

**paper formatting concerns:** No formatting concerns.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Any minor concerns that I had were addressed by the authors' rebuttal. I am maintaining my pre-rebuttal positive rating.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We appreciate the valuable and thoughtful feedback from the reviewer. We respond to the concrete questions and comments in detail below.

### W1 and Q1. Target-swap construction and dataset-dependent loss responses

We thank the reviewer for asking us to clarify both how the target swaps are constructed and why their effects vary across datasets.

In all three conditions, the point cloud and the predicted point features are unchanged. Only the image-derived target used to compute the pretraining loss is replaced. The conditions differ in what is replaced together.

- **Global swap:** Individual target features are randomly reassigned without preserving which image they originally came from.

- **Cross-image swap:** All target features associated with one image are kept together and replaced with the complete target associated with another image. This preserves the structure within each image-derived target while breaking the original image-point correspondence.

- **Cross-scene swap:** All target features associated with one scene are replaced as a group using target features from another scene. This creates a mismatch at the scene level. When a batch contains only one scene, this condition uses the global swap instead.

In other words, the global swap operates on individual target features, the cross-image swap exchanges complete image-derived targets, and the cross-scene swap further requires the replacement target to come from another scene when another scene is available. If the two groups contain different numbers of target features, we sample from the replacement group as needed. We will add this explanation and pseudocode to the appendix.

To understand why the loss increase varies across datasets, we tested whether it can be explained simply by how different the replacement target is from the original paired target. Using the same swap procedures in separate diagnostic runs, we measured the mean target difference as

$$
1 - \cos\left(t_{\mathrm{paired}}, t_{\mathrm{swapped}}\right).
$$

On all six datasets, the cross-scene swap produces the largest target difference. It also produces the largest loss increase on five of the six datasets, with S3DIS as the exception. Across datasets, however, the measured target difference varies only from approximately 0.73 to 0.86, while the normalized loss increase varies from 6.6% to 48.0%. The target difference therefore helps explain some of the variation among swap types within a dataset, but it does not explain the roughly sevenfold variation across datasets.

We also evaluated a stricter cross-image variant in which the replacement image is required to come from the same scene. Its target difference is 0.02 to 0.05 lower than that of the original cross-image condition across the six datasets, but remains substantial at approximately 0.75 to 0.82. The conclusion from the target-difference analysis is therefore unchanged.

The remaining dataset variation may reflect differences in target redundancy, scene composition, coordinate conventions, or how predictable the image-derived targets are from the point coordinates. The current six-dataset analysis does not identify a single cause. S3DIS, which has both the smallest target difference and the smallest loss response, is consistent with these explanations but does not establish one of them. We will add the target-difference results and representative examples, and revise the discussion to state the supported conclusion precisely: coordinates explain only part of the target-swap response, and the difference between the paired and replacement targets does not by itself explain the variation across datasets.

### W2. Dependence on PTv3 serialization

We thank the reviewer for suggesting this experiment.

We evaluated the Concerto checkpoint with a fixed backbone and a linear segmentation head. This is a separate ScanNet probe from the continuation experiment in Table 3.

The default, Z-order-only, and Hilbert-only conditions give 77.71, 77.78, and 77.83 mIoU. Thus, the choice among these standard serialization schemes changes the result by at most 0.12 points. We also compared two conditions built from the same permutation and random seed. Reordering the points while keeping their local attention windows unchanged gives 77.42 mIoU. Changing which points share an attention window gives 77.00 mIoU. The difference between these two conditions is 0.42 points, and all five conditions lie within 0.83 points.

The locality-preserving condition is itself 0.29 points below the default condition. We therefore interpret the 0.42-point difference as a small sensitivity under this evaluation, rather than as a precise estimate of what mattered during pretraining. The Concerto checkpoint does not include the original pretraining head needed to evaluate the pretext loss under the same intervention. This experiment therefore addresses downstream transfer, and we will state that scope explicitly.

### Q2. PointGPT at 80% retention

Thank you for pointing out this inconsistency. The 80% value was a reporting error, not genuine model behavior.

During result aggregation, values from another experiment were inserted into the PointGPT retention row. We reran the full PointGPT retention experiment under one consistent setting. Clean instance mIoU is 85.53.

Each cell below reports the mean, followed by the two runs in parentheses.

| Retained fraction |               Random |           Structured |             Semantic |
| ----------------: | -------------------: | -------------------: | -------------------: |
|               80% | 85.54 (85.42, 85.65) | 85.16 (85.13, 85.18) | 85.33 (85.31, 85.34) |
|               50% | 84.42 (84.38, 84.46) | 82.12 (81.93, 82.32) | 84.20 (84.16, 84.23) |
|               20% | 68.03 (68.16, 67.90) | 69.83 (70.10, 69.56) | 67.40 (67.45, 67.35) |

The corrected results remove the anomalous 80% dip. At the $R=50$ setting used in the main figure, Structured50 remains 2.30 points below Random50, while Semantic50 remains close to Random50.

We will replace the affected PointGPT values throughout the paper.

#### Official Comment, by Reviewer fhVJ, Aug 03 2026

**comment:** Thanks to the authors for their detailed response. Please revise the final manuscript according to the rebuttal. I will maintain my original positive score.

## Official Review, by Reviewer 8a6G, Jun 26 2026

**title:** Review for Submission4032

**summary:** This submission is an analysis paper - it tackles subtle but currently over-looked issues regarding reliance on downstream scores in point cloud self-supervised learning. The context is within point clouds but I think the mentioned issues also exist in 2D SSL. Specially, this paper proposes a three-stage account of score under-specification in point-cloud SSL: pretext objective, retained input support, and reported score. To test these issues,  the paper designs controlled comparisons with various models with different objectives, including Concerto, PointGPT, Point-MAE, PCP-MAE, and supervised PTv3. The results reveal several interesting reporting recommendations for future 3D SSL studies.

**contribution type check:** Yes

**strengths:** - The tackled task is meaningful and the analysis is insightful, making point cloud SSL more interpretable. The findings make SSL less of a black-box and are likely to be of interest to the community.
- The empirical experiments are extensive, covering both object-centric and scene-centric 3D SSL baselines and datasets, making the findings more convincing and generalizable.
- The provided empirical analyses are grounded in rigorous methodology and careful experimentation.
-  Overall the paper is well structured and motivated.

**weaknesses:** - I like the overall idea of the paper; however, I question its practical value. The paper suggests beyond downstream scores, 3D SSL representations should also evaluate the proposed three issues. While these analyzes provide useful insights into the learned representations, from the perspective of downstream user, downstream scores remain the major concern. The interpretability is scientifically interesting but arguably less important in practical use cases.
- In the proposed second issue, the authors test random dropout and structured dropout and found random dropout is more robust. I am not clear how to connect this to SSL or get any useful indications for developing better SSL methodology. Almost all the evaluated methods use random masking, which is similar to structured dropout. Do the authors suggest to use random dropout as a improved masking strategy?

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The authors provide a code with well documented README.

**dataset assessment:** NA - no dataset included

**limitations:** Yes

**questions:** Please see Weaknesses for rebuttal.

**rating:** 5

**confidence:** 3

**paper formatting concerns:** None

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Thanks the authors for the rebuttal. My concerns have been addressed and I raise the rating to Accept.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We appreciate the valuable and thoughtful feedback from the reviewer. We respond to the concrete questions and comments in detail below.

### W1. Practical value

We thank the reviewer for raising the question of practical value. Downstream-task performance is important because these tasks are often closely connected to practical applications. Our diagnostics are intended to complement these scores, not replace them.

A benchmark score measures performance under a particular task, dataset, and evaluation protocol. Practical reliability also depends on what information the model uses and whether its advantage remains under conditions not captured by the clean benchmark. A model may benefit from a task-specific geometric cue, and that cue may be entirely useful when the deployment setting preserves it. The practical question is therefore not whether every such cue should be removed, but whether the evidence supports the broader claim being made about the representation.

Our tests are controlled diagnostics rather than complete simulations of deployment. Their practical role is to reveal when an apparent model advantage depends on the visible geometric support or on the checkpoint-selection procedure used to produce the reported score. This can change decisions in our results. On clean ScanNet inputs, supervised PTv3 scores 77.16 mIoU and SSL-pretrained Utonia scores 75.73. With Random50, their scores are nearly identical at 75.72 and 75.81. With Structured50, PTv3 scores 49.28 and Utonia scores 52.72. Thus, if the target setting includes spatially structured missing regions, the clean score alone does not preserve the model ranking. The purpose of this comparison is not to isolate the effect of SSL, but to show that the relevant support condition can change model selection.

The checkpoint analysis gives a second practical example. Across the nine model and split combinations on ScanObjectNN, the held-out-selected accuracy is lower in all nine comparisons and differs from test-as-validation selection by 0.1 to 3.9 points. The largest changes are PointGPT on `obj_only`, from 91.2% to 87.3%, and Point-MAE on `obj_bg`, from 89.3% to 85.9%. This affects whether the reported number can be interpreted as an independent test estimate.

The contribution is also scientific. By separating the intended pretraining dependency, the visible geometric support, and the reporting procedure, the analysis helps distinguish what current 3D SSL systems have learned from what a single aggregate score appears to show. We will revise the paper to make both the practical and scientific roles of the diagnostics clearer.

### W2. Random versus structured dropout

We thank the reviewer for asking how this result should inform SSL design. Random point dropout is a common baseline for missing-point robustness in point-cloud SSL, but it primarily tests robustness to random thinning. At moderate retained fractions, it tends to preserve coverage of the object or scene while reducing local sampling density. Since point-cloud backbones aggregate information from local neighborhoods, performance under this test can reflect how the model handles sparser neighborhoods without showing whether it remains robust when an entire geometric region is missing.

This motivates our matched comparison. Random50 and Structured50 retain exactly the same number of points. Random50 tends to distribute the retained points across the original support, whereas Structured50 removes coherent parts of that support. Their difference therefore tests whether performance depends on which geometric regions remain visible, rather than only on the number of retained points.

We would also like to clarify that we are not proposing random point dropout as a better masking strategy for pretraining. Pretraining masking determines what information the model must reconstruct during learning, whereas our experiment evaluates what support the trained model needs at evaluation time. Moreover, when masked patches are selected randomly, each removed patch is still a spatially grouped set of points, unlike point-wise random dropout.

Our recommendation concerns evaluation. Random point dropout should be reported together with at least one structured or semantic dropout condition using the same retained fraction. Real point clouds can have spatially structured missing regions because of occlusion, viewpoint, sensor range, trajectory, or reconstruction failure.

The difference is large in our results. For Point-MAE and PCP-MAE, Random50 changes instance mIoU by at most 0.15 points, whereas Structured50 reduces it by 7.13 and 8.02 points. Across the four scene models, Random50 remains within about 1.4 points of the clean result, whereas Structured50 reduces mIoU by about 23 to 28 points.

These results show that random point dropout is a useful test of robustness to random thinning, but is not sufficient by itself to establish robustness to missing geometric structure. We will make this motivation and distinction explicit in the revision.

### Official Comment, by Reviewer 8a6G, Aug 02 2026

**comment:** Thanks the authors for the detailed response. I have checked all the reviews and the authors' rebuttal. My concerns have been addressed and I am willing to increase the rating to Accept. 

As a more open discussion unrelated with my evaluation: SSL is a very broad area and is arguably more mature in 2D vision. It seems to me that the central idea of this work "going beyond downstream task scores and evaluating with controlled diagnostics" could also be applied to 2D vision. This raises a natural question to the authors: why did the authors choose point clouds as a testbed rather than images? Do similar diagnostic evaluation frameworks already exist for 2D vision, or do the authors see a particular advantage of studying this problem in the point cloud domain?

#### Official Comment, by Authors, Aug 03 2026

**comment:** We thank the reviewer for the follow-up and for raising this broader question.

The concern is not specific to point clouds, and we do not claim that it is. In 2D vision, shortcut features, view and augmentation choices, corruption robustness, feature probes, and downstream readouts have each been studied. Our contribution is to bring these questions together under one controlled protocol for point-cloud SSL.

We chose point clouds because several prominent 3D SSL methods adapt pretraining paradigms developed outside 3D, including masked autoencoding, cross-modal alignment, and autoregressive prediction. Their transfer to point clouds introduces additional factors that can affect what a downstream gain means: coordinates, patch centers, sampling density, spatial support, and token order. The adoption of these paradigms has left open which of these 3D-specific factors actually drive the reported gains. This is the gap our study addresses.

Point clouds also allow several of these factors to be isolated cleanly. For example, random and structured removal can hold the retained fraction fixed while changing only the spatial support. Coordinates, patch centers, masking, and token order can likewise be changed while the remaining evaluation is held fixed. These interventions have analogues in 2D, but they are especially relevant in 3D because sensing and reconstruction often produce spatially structured missing regions.

We therefore view point clouds as a particularly informative setting for this study, not the only domain where the protocol applies. A 2D version would be a valuable extension, with interventions tailored to image-specific shortcuts, augmentations, occlusions, and readout effects. 
We will make this broader positioning explicit in the paper.

##### Official Comment, by Reviewer 8a6G, Aug 03 2026

**comment:** Thanks the authors for the response, which I find reasonable.

## Official Comment, by Area Chair 3f7u, Aug 02 2026

**title:** Discussion Period

**comment:** Dear Reviewers,

as the authors have submitted their rebuttal, please go through them and engage in a discussion,
so that we all have a better understanding of the manuscript.

Best,
AC
