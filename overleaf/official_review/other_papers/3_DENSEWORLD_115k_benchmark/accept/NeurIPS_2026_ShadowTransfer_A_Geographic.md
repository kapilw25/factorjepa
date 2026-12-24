# ShadowTransfer: A Geographic Transfer Benchmark for Overhead Shadow Detection

- Page: https://openreview.net/forum?id=nsoesUF2ic
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Shagun Mittal, Raymond A. Yeh, Satish Ukkusuri

**TLDR:** A leave-one-city-out benchmark and three-probe diagnostic framework for overhead shadow detection, showing that geographic transfer failure is feature-level, class-asymmetric, and architecture-dependent in where it can be recovered.

**abstract:** Overhead aerial imagery feeds dense-prediction pipelines that are routinely trained in one geographic region and deployed in another, yet no benchmark measures how shadow detection models transfer across regions. Existing overhead shadow datasets either lack a geographic transfer protocol or rely on automatically generated labels. We introduce ShadowTransfer, a benchmark of $4{,}500$ human-verified shadow masks across three U.S. cities at two native resolutions, paired with a leave-one-city-out evaluation protocol. Under vanilla training, holding out the test city costs $3.5$ to $7.8$ mIoU across four architectures, the gap remains significant when the training set grows from $225$ to $900$ images, and six of eight adaptation methods degrade more than vanilla training on average. We propose a three-probe framework that diagnoses where and how the transfer breaks: the failure operates in feature space, beyond the reach of pixel-histogram matching, shows up as a confidence collapse on shadow pixels while background confidence stays intact, and is recoverable by retraining different architectural components depending on the model: encoder for some, decoder for others. These findings replicate on INRIA building footprints, suggesting they describe geographic transfer beyond shadows. Guided by the diagnosis, we build Spectral Information Bottleneck (SIB), a plug-in module with one component per finding. Across the $9$ (architecture, held-out city) cells, SIB has the smallest mean gap to the within-city upper bound of the ten methods we evaluate ($6.42$ mIoU), level with FDA. The benchmark, LOCO protocol, code, and trained models are released to support reproducible evaluation of geographic transfer in overhead dense prediction.

**review mode:** Double-blind (default; anonymized submission)

**dataset submission:** This submission includes a dataset.

**croissant file:** /attachment/c9df63a4879b67eb98caaa532c77d5c3b733fff3.json

**dataset URL:** https://huggingface.co/datasets/shagunmittal/ShadowTransfer

**code URL:** https://github.com/shagun8/shadowtransfer

**primary area:** computer_vision, generalization

**contribution type:** benchmark_design_and_benchmark_analysis

**lay summary:** Maps of where shadows fall in aerial photos help cities measure urban heat, estimate sunlight on surfaces, and outline buildings. The tasks that draw these maps are often trained on photos of one city and then used in another, but no one had a standard way to measure the accuracy lost in the move. We built ShadowTransfer, a collection of 4,500 aerial images of Chicago, Miami, and Phoenix in which people traced and checked every shadow. We train on two cities and test on the third. Every program we tested lost accuracy in the new city, the loss persisted with four times more training data, and most existing fixes did worse than standard training. Looking inside, we found the programs grow unsure about shadows while staying confident about everything else. Our public data and tools let anyone check whether a shadow map will hold up in a new city.

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** This paper proposes the ShadowTransfer dataset for evaluating how well shadow detection models transfer across regions. The framework goes beyond aggregate metrics and breaks the errors into three modes. They propose the Spectral Information Bottleneck (SIB) which shows consistent improvement in OOD performance. This seems like a high quality real-world benchmark with well-designed metrics and evaluation protocols. I have read the authors' response and agree with the two reviewers who engaged in the discussion that their concerns were addressed.

**final justification:** The authors addressed the main concerns raised by reviewers. They reframed their conclusions and results interpretation to avoid overstatements and address confounding factors, appropriately disentangling hypothesis from evidence. The authors also strengthened their contribution by including other baseline families. Two of three reviewers engaged in discussion and clearly stated that their concerns were addressed, voting to accept. I read the response to the reviewer who did not engage and felt their concerns were addressed.

## Meta Review, by Area Chair 1GiP, Jul 17 2026

**metareview:** This paper proposes the ShadowTransfer dataset for evaluating how well shadow detection models transfer across regions. The framework goes beyond aggregate metrics and breaks the errors into three modes. They propose the Spectral Information Bottleneck (SIB) which shows consistent improvement in OOD performance. This seems like a high quality real-world benchmark with well-designed metrics and evaluation protocols. I have read the authors' response and agree with the two reviewers who engaged in the discussion that their concerns were addressed.

**final justification:** The authors addressed the main concerns raised by reviewers. They reframed their conclusions and results interpretation to avoid overstatements and address confounding factors, appropriately disentangling hypothesis from evidence. The authors also strengthened their contribution by including other baseline families. Two of three reviewers engaged in discussion and clearly stated that their concerns were addressed, voting to accept. I read the response to the reviewer who did not engage and felt their concerns were addressed.

### Official Comment, by Authors, Aug 01 2026

**title:** The geographic gap persists under training-set scaling, encoder freezing and appearance augmentation

**comment:** We thank the AC for raising the confounders, the separation of hypotheses from observations, and the missing baseline families. Below is where each point stands, with the statistics.

**1. Avoid overstating the claims; acknowledge confounders, in particular dataset size, especially with large pretrained models.**

- Training-set size: trained at 225, 450 and 900 images per fold across 3 architectures x 3 cities x 3 seeds. The gap narrows from 6.48 to 5.50 mIoU; however, all 78 per-cell gaps remain significant after Holm correction at every training size.
- Large pretrained models: with the DINOv3 backbone fully frozen, the gap persists at 4.18 mIoU pooled against 4.15 under full fine-tuning, and decoder retraining recovers a comparable fraction. Fine-tuning a large encoder on 450 images is therefore excluded as the source of the gap.
- Appearance confounds: under colour, illumination and contrast augmentation strong enough to remove fixed low-level cues, the gap persists in 6 of 9 cells.
- A CNN under self-supervised pretraining and low-learning-rate fine-tuning is training now, which isolates the pretraining objective from encoder family in the §4.4 result.
- §6 states three US cities, one sensor and one season as the scope of the empirical claim.

**2. Hypotheses should be disentangled from observations made from evidence.**

Each diagnostic subsection now states the hypothesis and the alternative explanation, then the decision criterion fixed prior to the runs, then the statistic, and reports the interpretation separately.

- §4.2. Hypothesis: transfer failure is a pixel-statistics shortcut. Alternative explanation: the failure is in feature space. Statistic: aligning marginal per-channel statistics improves 0 of 26 cells at every training size, and appearance augmentation leaves the gap intact in 6 of 9 cells. What the features encode instead is labelled as untested.
- §4.3. Hypothesis: the degradation is a uniform loss of accuracy. Alternative explanation: it is class-asymmetric and recoverable under a confidence threshold. Statistic: the selective-prediction gap averages +0.136 on shadow pixels against +0.006 on background, with the foreground gap larger in 55 of 63 cells, and a threshold matching within-city quality exists in 59 of 63 cells.
- §4.4. Hypothesis: the recoverable component is a property of encoder family. Alternative explanation: it is a property of the fine-tuning regime. Statistic: which component recovers the gap in each configuration. The attribution to the ViT architecture is withdrawn, since DINOv3 differed in encoder family, pretraining objective and learning rate simultaneously; the frozen-backbone result isolates the fine-tuning regime, and the pretraining objective is separated by the run above.
- §5. SIB was designed from the diagnosis, so its performance establishes that the diagnosis is usable and constitutes dependent evidence for it. §5 now states this.

**3. Compare other domain-adaptation strategies that can serve as baselines to SIB.**

- Test-time adaptation: SAR [Niu et al., ICLR 2023] changes mIoU by -0.05 to +0.43 over 9 cells, with its configuration fixed on source-city validation.
- Remote-sensing foundation model: CrossEarth [Gong et al., TPAMI 2025] was trained as a fourth base architecture and reproduces the gap at 2.68, 5.54 and 1.00 mIoU; all three diagnostics were repeated on it.
- Recent domain generalisation: BSM, batch style mixing [Luo et al., JSTARS 2023] leaves a significant gap in 9 of 11 cells, from 3.92 to 16.16 mIoU.
- Table 2 is grouped by what held-out-city data each method reads, following an audit of every method, which also applies to SIB on the CNN architectures.
- SIB retains the best worst-case performance across the grid, and §5 states worst-case safety as its claim.

**Status across the three reviewer threads.**

| Reviewer | Addressed | In progress |
|---|---|---|
| v1UJ | Three new baseline families, each through Table 2 and the diagnostics; second independent test of the feature-space claim | Validation on an external dense-prediction dataset (SEO) |
| zNBu | Training-size sweep; frozen-backbone locus test; appearance augmentation; four minor points | Whether the locus result holds for a CNN with self-supervised pretraining; per-category failure visualisation |
| BxRx | Audit of what target data each method reads, with Table 2 regrouped; both errata; SIB reframed as a case study | Whether the gap holds on other cities and sensors, pending tests on external data (SEO) |

Two runs remain: the self-supervised CNN above, and external leave-one-city-out transfer on S-EO. Both will be posted in two days.

#### Official Comment, by Authors, Aug 03 2026

**title:** All experiments requested in the reviews and meta-review are complete

**comment:** Our previous comment listed two runs in progress. Both have completed, alongside the per-category failure analysis, and every point in the meta-review and the three reviews now has a posted answer with its statistics. This comment reports what the two final runs found and where each of the three points stands.

**1. Avoid overstating the claims; acknowledge confounders, in particular dataset size, especially with large pretrained models.**

The dataset-size confounder is now answered from two directions. Internally, the gap persists as training data grows from 225 to 900 images per fold, narrowing from 6.48 to 5.50 mIoU with all 78 per-architecture-city-seed gaps significant after Holm correction. Externally, we repeated the LOCO protocol on S-EO [Masquil et al., CVPRW 2025], an independently collected dataset with WorldView-3 imagery, labels derived from digital surface models, and roughly 8x our training budget per fold. The gap appears in all six combinations of two architectures and three held-out cities, pooled at +5.62 mIoU [5.24, 6.01] against +6.04 [5.00, 7.20] on ShadowTransfer. A dataset with a different sensor, an independent labelling process and 8x the data reproduces the sign and significance of the gap, which is consistent with geography rather than training-set scale as the driver.

The large-pretrained-model confounder closed in two steps reported previously: the gap persists with the DINOv3 backbone fully frozen (4.18 mIoU pooled against 4.15 fine-tuned), and the newly completed run adds a ResNet-50 crossing pretraining objective (supervised, self-supervised) with fine-tuning learning rate (high, low). Encoder retraining recovers the gap in all four configurations, at median recovery ratios of +0.80 to +0.87 against -0.13 for DINOv3, so neither the pretraining objective nor the learning rate reproduces the DINOv3 result, and the §4.4 locus claim separates by encoder family.

**2. Hypotheses should be disentangled from observations made from evidence.**

The structure reported previously stands: each diagnostic subsection states the hypothesis, the alternative explanation, the decision criterion fixed prior to the runs, then the statistic, with interpretation separate. The S-EO results strengthen its observational half: the pixel-statistics intervention improves none of the 32 combinations measurable across the two datasets, and the finding that transfer lowers predicted probability on true shadow pixels while leaving background unaffected holds in five of the six S-EO combinations. Agreement across two datasets sharing no imagery, sensor or labelling process indicates the diagnostics describe geographic transfer itself.

**3. Compare other domain-adaptation strategies that can serve as baselines to SIB.**

The three added families are as reported previously: SAR [Niu et al., ICLR 2023], CrossEarth [Gong et al., TPAMI 2025] as a fourth base architecture, and batch style mixing [Luo et al., JSTARS 2023]; none recovers the gap. The S-EO evaluation adds the external test of SIB itself, and it goes against us: SIB fails the worst-case criterion there, its worst combination sitting 0.42 mIoU below no-adaptation (95% CI [-0.80, -0.06]). §5 accordingly confines SIB's claim to worst-case safety on ShadowTransfer, with the S-EO grid stated as the bound on its portability. We report this result with the same prominence as those in our favour.

**Status across the three reviewer threads.** Every weakness now has a posted answer with its statistics and all items are resolved.

| Reviewer | Completed since our previous comment | Revised sections |
|---|---|---|
| v1UJ | S-EO evaluation of the benchmark, the diagnostics and SIB | §4 S-EO subsection with per-combination table; §5.2; §6 |
| zNBu | Four-configuration locus analysis; per-category failure analysis with figures | §4.4; §4.3 and a new appendix |
| BxRx | S-EO evaluation answering geographic and sensor scope; reviewer has confirmed their concerns are addressed and maintained their positive score | §4 S-EO subsection; §6 scope statement naming season, geography outside the United States and rural scenes as untested |

We are grateful to the AC and the reviewers for a process that has strengthened the paper in each area raised. The revision now answers the scale confounder from two directions, separates every hypothesis from its evidence, and sets SIB inside a field of baselines with its claim bounded by measurement. If there is anything further we can do to make the paper stronger, we would welcome the suggestion.

## Official Review, by Reviewer BxRx, Jun 05 2026

**title:** A useful geographic-transfer benchmark for shadow detection

**summary:** This paper introduces ShadowTransfer, a benchmark for evaluating geographic transfer in overhead shadow detection. The dataset contains 4,500 human-verified shadow masks from three U.S. cities, Chicago, Miami, and Phoenix, at two native NAIP resolutions. The benchmark uses a leave-one-city-out protocol. The authors then evaluate three architectures and seven adaptation methods. The results show that geographic transfer consistently degrades performance, and that existing adaptation methods are not uniformly safe across architectures. The paper further proposes a three-probe diagnostic framework to analyze where transfer failure occurs. Based on these findings, the authors introduce Spectral Information Bottleneck (SIB), a plug-in case-study module designed to improve worst-case transfer robustness.

**contribution type check:** Yes

**strengths:** Here are the strengths of the paper:

- **Clear benchmark motivation.**  
  The paper identifies a gap in shadow detection: existing datasets either lack a geographic transfer protocol or rely on automatically generated labels. ShadowTransfer addresses this gap with human-verified masks and a leave-one-city-out evaluation protocol.

- **Well-defined geographic transfer protocol.**  
  The protocol is simple and closely related to real deployment scenarios, where models trained in one geographic region may be used in another. This shows some generalization ability. The paper also provides a detailed annotation pipeline. This makes the human-verified label claim more credible.

- **Good benchmark analysis.**  
  The paper evaluates multiple architectures and adaptation methods, reports per-cell results, confidence intervals, and statistical significance. The results clearly show that geographic transfer can degrade performance and that some adaptation methods are not uniformly safe.

**weaknesses:** Here are the weaknesses of the paper:

- **Limited geographic and sensor scope.**  
  As the author mentioned, the benchmark only covers three U.S. cities, RGB-only NAIP imagery, and a single fall season. This limits how broadly the conclusions can generalize to other countries, seasons, sensors, or urban morphologies.

- **Task scope is relatively narrow.**  
  The main benchmark focuses on overhead shadow detection. Although the paper includes an INRIA building-footprint replication, this is still limited. The broader claim about geographic transfer in dense prediction should be interpreted carefully.

- **The role of SIB is less central than the benchmark.**  
  The dataset, LOCO protocol, and diagnostic analysis are the strongest parts of the paper. SIB is useful as a case study, but its improvement over the strongest baseline is modest. The paper should make clearer that the main contribution.

- **The adaptation settings could be clearer.**  
  Some methods appear to use unlabeled images from the held-out city, while others are source-only or deployment-time procedures. These are different settings, so the paper should separate them more clearly.

- **Some details need correction.**  
  Figure 6 and the appendix seem inconsistent about Phoenix shadow coverage. The metric appendix also contains an unfinished placeholder: “This case affects X.X% of test images.” These issues should be explained and fixed.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The only thing for reproducibility is that the authors should fix the few unfinished or inconsistent details, and clearly document which experiments require access to unlabeled held-out-city images.

**dataset assessment:** Yes

**dataset comments:** I acknowledge that I have reviewed the dataset and the corresponding automated dataset report. The datasheet and release plan are also detailed.

**limitations:** Yes.

**questions:** Here are several questions I would like to ask:

1. Which methods use unlabeled images from the held-out city, and which methods are strictly source-only?
2. How sensitive are the main conclusions to using only three cities? Do the authors expect similar transfer gaps with more cities, other seasons, or non-U.S. imagery?
3. Can the authors clarify the apparent inconsistency about Phoenix shadow coverage between Figure 6 and the appendix text? And can the authors fix the unfinished placeholder in the metric appendix: “This case affects X.X% of test images”?

**rating:** 4

**confidence:** 4

**paper formatting concerns:** No.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Most of my concerns have been addressed clearly. The broader geographic, seasonal, and sensor generalization remains untested, but I appreciate that the authors have appropriately narrowed the scope of the claims and acknowledged this limitation. I will maintain my positive score.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for the review, and particularly for point 4, which turned
out to apply to our own method. Responses follow the numbering of the weaknesses.

**1. Limited geographic and sensor scope: three US cities, RGB-only NAIP, single
fall season.**

We are running the same protocol on two external datasets: S-EO (~19,000
satellite images, three US cities) and AISD (514 human-verified aerial images,
five cities), using our metric implementation so the gaps are comparable to Table
2. Non-US geographies, non-grid morphologies, multispectral sensors, other
seasons, and rural scenes are outside the benchmark, and §6 now states that they
are outside every claim rather than leaving the scope implied.

**2. Task scope is narrow; the INRIA replication is limited; the broader
dense-prediction claim should be read carefully.**

We agree, and we are scoping the claim rather than adding a third task. The claim
now reads that the selective-prediction signature is a property of geographic
leave-one-city-out transfer, shown on two tasks with opposite foreground
definitions, illumination-defined and shape-defined, under one architecture and
0.3 m aerial imagery. We remove the phrasing that let this read as a claim about
dense prediction generally.

The main text now also reports which parts replicated and which did not.
Three transfer on all six cells and the logit erosion on five of six; the direction
of class-stratified calibration error flips between tasks, tracking which class is
the population majority, so we scope that one finding to shadow. Whether the
signature holds for multi-class segmentation or untested architectures is open.

**3. SIB is less central than the benchmark; the improvement over the strongest
baseline is modest; make the main contribution clearer.**

We agree and are restructuring accordingly. The abstract and introduction now lead
with the benchmark and the measurement it enables, and SIB is presented as a case
study. Its claim is worst-case safety: 7.18 mIoU largest single-cell gap to the
within-city upper bound, against at least 9 mIoU for every other method tested. We
state the mean margin over the strongest baseline as 1.22 mIoU and do not build on
it. §5 also now states that SIB was designed from the diagnostic findings, so its
performance shows the diagnosis is usable and does not independently confirm it.

**4. Adaptation settings are mixed: some methods use unlabeled held-out-city
images, others are source-only or deployment-time; separate them.**

Agreed, and applying this to SIB surfaced an omission. On MAMNet and OGLANet,
SIB's FDA component samples up to 100 unlabeled images from the held-out city's
train split (App. E.2, Table 15); on DINOv3 no FDA component is applied and SIB is
source-only. §5.1 stated that the coverage recipe uses no held-out labels, which is
true but says nothing about unlabeled held-out images. We correct §5.1, the
implementation appendix, and both SIB tables.

Table 2 now groups every method into one of four classes: source-only, unlabeled
target images, deployment-time fitting, and target labels. A method that mixes
classes is reported under the stricter one. The earlier table ranked source-only
methods against methods that see unlabeled target imagery in a single column,
which compares different problems. This is re-analysis of run configurations and
does not depend on the new experiments.

**5. Fig. 3 and the appendix disagree on Phoenix shadow coverage; App. E has an unfinished "X.X%" placeholder.**

Both confirmed. The Fig. 3(B) caption describes Phoenix as predominantly high-coverage; App. C.2 reports the opposite and is correct [49% of Phoenix high-resolution images in the 5-15% coverage band]. We correct the caption, and we also remove its attribution of a surface-albedo shortcut to that distribution, since the final version of the paper does not include the experiment.

The placeholder is the fraction of test images with no foreground on the valid evaluation region after the boundary band is edited (1.3%). It is filled in the revision.


We will post results for these in this thread by 31 July, so there is time for further discussion before the deadline; the individual responses do not repeat the date.

### Official Comment, by Authors, Aug 01 2026

**title:** Adaptation settings audited and Table 2 regrouped; both errata corrected

**comment:** We thank the reviewer for your insightful comments, for reading the benchmark as the central contribution and identifying the two errata.

| Weakness | What we did | Result |
|---|---|---|
| W4 mixed adaptation settings | Audited every method, including the two new baselines, against source and stored configs | FDA, SegDeSiC and SIB read unlabeled held-out-city images at training time and SAR adapts on them at test time; the other baselines are source-only; Table 2 now groups by target access |
| W5 caption and placeholder | Corrected both against the body text and the dumps | Phoenix is low-coverage, not high; empty-denominator rate is 1.30% |
| W3 SIB less central | Reframed SIB as a case study; added a fourth architecture and two baseline families | Benchmark and diagnostics now carry the abstract and §1 |
| W2 task scope | Reported which INRIA findings replicated and which moved | Claim is now presented as geographic transfer on two tasks with differently defined foregrounds |
| W1 geographic and sensor scope | External leave-one-city-out transfer in progress | Results in this thread within the next two days |

**W4. Adaptation settings are mixed.** Three of the seven benchmark methods read unlabeled held-out-city images during training: FDA, through its amplitude donor pool; SegDeSiC, through a per-epoch domain loss on the held-out city's training split; and our own SIB on the CNN branch, through the FDA preprocessing it inherits. The two baselines added in this revision fall on either side of that line. SAR adapts on each held-out-city test image at deployment, using no labels and no source data, which is a third setting distinct from both training-time access and source-only training. BSM is source-only: its style donors are a permutation of the same source batch, so no held-out-city image enters training. The remaining four baselines read no held-out-city data, and the within-city upper bound uses target labels by construction. Table 2 groups by that classification so comparisons stay inside an access class, and Section 3.4 states each method's class where the method is introduced. SIB on DINOv3 reads no target data, and an FDA-free SIB configuration in our ablations supplies the strict source-only comparison.

**W5. Figure and appendix disagree; App. E carries a placeholder.** The caption was corrected to match the body: Phoenix is predominantly low-coverage, with 49% of its images in the 5-15% shadow band and 9% above 30%, against 50% and 31% above 30% for Miami and Chicago. The caption also attributed a surface-albedo shortcut to that coverage number, and we removed the attribution with it; the albedo reading that stands rests on per-city intensity spread. The correction sharpens the diagnostic: Phoenix is the hardest city on every architecture we tested and it is the low-coverage one, so difficulty tracks small low-contrast shadows more than bright surfaces.

The App. E placeholder is filled. The empty-denominator case affects 1.30% of test images pooled over 900 at the ±2 px band, from 0.2% for Phoenix at mid-resolution to 2.5% for Miami at high resolution.

**W3. SIB is less central than the benchmark.** We agree. SIB is now a case study whose claim is worst-case safety across cells, and the abstract and introduction lead with the benchmark and the diagnostic framework. The revision adds a fourth architecture and two baseline families the submission omitted, which sets SIB inside a fuller field and shows a reader where it holds and where a baseline matches it. Per-architecture numbers are in our response to the area chair.

**W2. Task scope is narrow.** We state the claim at the scope the evidence supports: the transfer signature is a property of geographic leave-one-city-out evaluation, shown on two tasks whose foregrounds are defined differently, one by illumination and one by shape. Section 4.3 reports which of the five findings replicated on INRIA building footprints and which one moved in the other direction, and Section 6 names dense-prediction tasks beyond these two as open.

**W1. Geographic and sensor scope.** External leave-one-city-out transfer on a larger public dataset is running, and we will post results in this thread within the next two days. Two findings already bear on this: the gap holds on a fourth architecture built for domain-generalizable remote sensing, and it holds as source training data grows from 225 to 900 images per fold. Sensor and season remain untested, and Section 6 states three US cities, one sensor and one season as the scope of the empirical claim.

#### Official Comment, by Reviewer BxRx, Aug 03 2026

**comment:** Thank you for the detailed clarification. Most of my concerns have been addressed clearly. The broader geographic, seasonal, and sensor generalization remains untested, but I appreciate that the authors have appropriately narrowed the scope of the claims and acknowledged this limitation. I will maintain my positive score.

### Official Comment, by Authors, Aug 03 2026

**title:** External transfer on S-EO: the gap and diagnostics replicate on a second sensor expanding geographic and sensor scope

**comment:** We thank the reviewer for maintaining the positive assessment and for the note on scope. The external evaluation outstanding at our last post has since completed, and it addresses two of the three axes raised.

| Concern | Analysis | Result |
|---|---|---|
| Geographic and sensor scope | Leave-one-city-out transfer on S-EO [Masquil et al., CVPRW 2025]: WorldView-3 satellite imagery, labels derived from digital surface models, three cities absent from our benchmark, and roughly 8x the training budget per side | A model trained on the held-out city outperforms one trained on the other two in all six city-architecture pairs, by 3.22 to 7.70 mIoU, each statistically significant |

**Does the gap hold on other cities and another sensor?** The gap is present in all six city-architecture pairs, from 3.22 mIoU on DINOv3 at Omaha to 7.70 on MAMNet at Omaha, and is statistically significant in every one. The diagnostics also reproduce on the external dataset. Aligning the pixel statistics of each test image to the training cities improves no pair, matching the §4.2 finding that the failure lies beyond pixel statistics. Counting our benchmark and S-EO together, this intervention now fails on all 32 architecture-city pairs where it is measurable. The class asymmetry reported in §4.3 appears as well: the mean predicted probability on true shadow pixels is lower under transfer in every pair, significantly so in five of the six, and that reduction exceeds the corresponding change on background pixels by factors of 2.1 to 11.1.

Below are the takeaways and the sections each result changes.

**Geographic and sensor scope.** Takeaway: the gap is a property of geographic transfer rather than of our benchmark's imagery or annotation, and it persists at roughly 8x the internal training budget.

- A short final subsection of §4 reports the S-EO results, including the diagnostics that reproduce there, and states that the component-retraining diagnostic was measured on ShadowTransfer alone.
- §6 revises the scope statement. The geographic claim now rests on six cities across two sensors and two labelling processes, and the untested axes are named individually: season, since both datasets cover one; geography outside the United States; rural scenes; and sensors beyond RGB aerial and WorldView-3.
- §5 confines SIB's worst-case claim to the architectures and imagery where we measured it, since the property does not reproduce on S-EO.

**Changes in the final paper from the reviewer's other points.** §3.4 states, for each method, whether it reads images from the held-out city during training, and Table 2 groups the methods on that basis so every comparison sits within one setting. The Figure 6 caption is corrected against the body text, with the surface-albedo attribution removed, and the App. E placeholder is filled. §1 and §5 lead with the benchmark and the diagnostic framework, with SIB as a case study set inside a fuller field of baselines. §4.3 and §6 state the task-scope claim at the evidence: a property of geographic leave-one-city-out evaluation on two tasks with differently defined foregrounds, with dense-prediction tasks beyond these two named as open.

We are grateful for the reviewer's engagement throughout this process. The scope concern is now answered on geography and sensor, and stated plainly as a limitation on season and on the axes we could not test. If any further evaluation would be useful, we would welcome the suggestion; otherwise we would be grateful if the reviewer could reconsider the score given the completed revisions.

## Official Review, by Reviewer zNBu, Jun 21 2026

**title:** Valuable benchmarking/insights on geographic shift causes and mitigation options for aerial image analysis

**summary:** Paper introduces a benchmark for evaluating how well models trained for shadow detection from overhead imagery transfer across geographies.  Images are sourced from NAIP program, across 3 U.S. Cities (Phoenix, Chicago, Miami), at two aerial resolutions (0.3-0.6m). The evaluation is based on a so-called Leave-one-city-out protocol (LOCO): train/val on two non-holdout cities, test in held-out city. 

Moreover, it proposes a 3-probe diagnostic framework that reveals how: 1) failures arise in features space, not pixel-space (e.g., histogram matching doesn't fix); 2) the model loses confidence in foreground class, not background, with practical implication that thresholding adjustment is an effective way to recover performance under geographic shift, including for eval in INRIA (footprints, instead of shadows); 3) different architectures have different components as failure "culprits" (i.e., encoder, decoder, or both).

From these insights, it proposes a module called SIB to improve geographic transferability, and report that it achieves the best mean mIoU and the smallest worst-case gap across the nine architecture-by-held-out-city settings.

**contribution type check:** Yes

**strengths:** + Annotation protocol well designed and described. Phase 1) SAM-assisted from scratch; 2) Train a model on first batch of labeled data, use its predictions to semi-automated further labeling (human annotators edit/remove/add predictions); 3) final QC based on model/manual labels mismatches. This 3rd part is noteworthy since it benefits ensuring high-quality of labels and also provides information on disagreement across annotators. 
+ In addition to shadow masks, it provides labels in 6-categories that future works can build on for downstream applications
+ The contribution is scoped in a sensible way. The main contribution is the benchmark and diagnostic framework, while SIB is presented more as a case study than as the sole contribution. The benchmark and diagnostic setup are valuable.
+ The use of paired bootstrap tests, per-image deltas, significance reporting, and split diagnostics makes the empirical claims easier to trust. 
+ The 3-probe eval framework of geographic shift: it's nicely introduced at intuition level on 4.1, with subsequent subsections describing experiments and discussions/conclusions with actionable insights that are applicable beyond the shadow detection problem
+ Serious effort toward reproducibility: very detailed/complete supplementary material to ensure reproducibility of baselines, communicating splits, metadata, seeds, hyperparameters, distributions of the provided dataset (but see caveat below).

**weaknesses:** The volume of data per city is rather small (450x2 train samples per city), with following implications: 
1) For pretrained models like DINOv3, full finetuning in such small data pool can lead to overfitting and catastrophic forgetting of pretrained features (similar trend to observed in ExpB of Sec. 4.4.). Experiments should also be performed also with frozen backbone, particularly for Sec 4.4.
2) The reported LOCO gap may be due to geographic transfer creating a genuinely hard feature-space shift, but also may be due to the source training distribution being narrow, such that models learn appearance shortcuts. The Appendix C.2/Fig.6 describes data characteristics and aspects such as albedo shortcut, the discussion of results should connect to these. Alternatively, an empirical test could be an aggressive appearance-augmentation experiments, e.g. using geometry-preserving color, illumination, contrast, and shadow-style perturbations.
3) It is not clear whether the observed transfer gap is stable as training data increases. A data-scaling curve (e.g., using 225, 450, and 900 images per source city) would be very informative to characterize whether the issue is limited-data transfer issue vs geographic-shift caused. If the gap persists, the authors’ argument would become much stronger. 

- In general, more pointers to the Sup. Material are needed. It includes relevant discussion of dataset shift stats, metrics interpretation that currently read as a separate paper, considering how long/detailed it is but not sufficiently connected to the main manuscript. 

- On the architecture-locus analysis: the paper argues that the recoverable component is architecture-dependent, but this is based only on three models where: i) DINOv3 is heavily confounded with pretraining and fine-tuning regime, such that it is difficult to know whether the observed decoder-locus failure pattern is architecture-dependent or regime-dependent. Adding experiments with a CNN under stronger self-supervised pretraining and low-LR fine-tuning would help verifying that claim.

- The paper would benefit from more visualizations of the data and failure modes. There are some example images and probability maps, but not enough visual evidence to understand how the cities differ, what kinds of shadows dominate each city, or where models actually fail/succeed (e.g., grouped into false negatives and false positives, showing whether errors concentrate around trees, buildings, roads, thin shadows, low-contrast regions etc)

Minor:
- list the Six-category shadow taxonomy in main task, is a contribution that can be better highlighted
- L63-64: "indicating the in-domain benchmark has plateaued" this is great context/motivation, I encourage shifting to intro/abstract. 
- L28-29: medical imaging shifts are from way different reasons (sensors, protocols) than the ones faced for aerial imagery analysis (structures change, view angles change)
- L731 in supp: X.X% <-- missing value

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** + Very detailed/complete supplementary material detailing architectures, hyperparameters, schedulers, metrics that seem sufficient to ensure reproducibility of baselines and communicate details, distributions of the provided dataset.

**dataset assessment:** Yes

**dataset comments:** URL is accessible, and although synthetic-data field is reported as missing in auto-checklist, from paper description and HuggingFace it is obviously a "no"

**limitations:** Some discussion of limitations is present (last paragraph of Section 6), more could be added with regards to limited volume of data/cities

**questions:** See weaknesses

**rating:** 5

**confidence:** 4

**paper formatting concerns:** NA

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Authors have address all my concerns. By incorporating into main manuscript/appendix the additional experiments and discussions listed during the rebuttal phase, I'm confident it represents a relevant and sufficiently complete contribution to the community.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for the detailed reading and for suggesting two specific experiments, both of which we adopted. Responses below follow the numbering of the weaknesses and minor comments.

**1. Small training set per city; full fine-tuning of DINOv3 risks overfitting and forgetting; run a frozen backbone, especially for §4.4.**

We agree. We are training DINOv3 with a fully frozen backbone under the same protocol and re-running the §4.4 probes on those models. If the recoverable component is unchanged under freezing, §4.4 stands as written. If it changes, the claim becomes that the recoverable component depends on architecture and fine-tuning regime, and §4.4 is rewritten accordingly.

**2. Unclear whether the gap is stable as training data grows; a 225/450/900 scaling curve would settle it.**

We are running the curve as suggested: 225, 450, and 900 training images per fold, all three architectures, three seeds, with the validation set held at 150 images throughout to avoid confounding training scale with model-selection quality. At 900 the within-city upper bound remains a 450-image model, since 450 is all a held-out city provides at one resolution, so we report that comparison separately and label the asymmetry. We also re-run the §4.2-4.4 diagnostics on the 900-image models to test whether the framework is specific to small training sets.

**3. The locus claim rests on three models, and DINOv3 confounds architecture with pretraining and fine-tuning regime; a CNN with SSL pretraining and low-LR fine-tuning would separate them.**

The confound exists, and the earlier version conceded it rather than testing it. Two experiments now address it: the frozen-backbone DINOv3 above, and a CNN given the same regime (self-supervised pretrained weights, low learning-rate fine-tuning) put through the same §4.4 probes.

**4. The gap may come from a narrow source distribution and appearance shortcuts; connect the discussion to the per-city statistics, or run aggressive appearance augmentation.**

Both. We are training under aggressive appearance augmentation (color, illumination, contrast, shadow style) with geometry preserved, so an appearance effect is not confused with a geometry effect. If the gap closes, §4.2's feature-space claim weakens and we will say so. §4.2 will also cite the per-city coverage, morphology, and intensity statistics in App. C.2 directly.

Checking those statistics against Fig. 3(B) surfaced an error in our caption, which we correct: the caption described Phoenix as predominantly high-coverage, while App. C.2 reports the opposite. The appendix numbers are correct [49% of Phoenix high-resolution images in the 5-15% coverage band]. We also remove the caption's attribution of a surface-albedo shortcut, since the experiment is not included in the final version of the paper.

**5. Not enough visual evidence of how cities differ and where models fail.**

We are adding a per-category error breakdown (false negatives and positives by shadow category and city) and qualitative panels showing the same held-out scenes under the within-city model and under transfer. Both use the existing models.

**6. The supplement reads as a separate paper and needs more pointers from the main text.**

Agreed. Every main-text claim that depends on an appendix result now points to the specific subsection, in both directions.

**Minor comments.**

1. The six categories (building/canyon, under-structure, tree-canopy dapple,
   topography-cast, vehicle-cast, thin linear) are now named in §3.2 and listed
   among the released assets. They are also what the error analysis in point 5 is
   stratified by.
2. The in-domain saturation point now appears in the introduction and abstract as
   the motivation for a transfer benchmark.
3. Corrected. We now cite the cross-hospital result only as evidence that
   dense-prediction models degrade when the acquisition domain changes, name the
   different causal source in the aerial case (surface materials, morphology,
   illumination geometry), and draw no quantitative expectation from it.
4. Confirmed as an unfinished placeholder for the fraction of test images with no
   foreground on the valid evaluation region. The value is filled in the revision (1.3\%).


We will post results for these in this thread by 31 July, so there is time for further discussion before the deadline; the individual responses do not repeat the date.

### Official Comment, by Authors, Aug 01 2026

**title:** Gap persists at 900 images and with a frozen backbone; minor points committed

**comment:** We thank the reviewer for the insightful questions and the interesting confounds.

| Weakness | What we did | Result |
|---|---|---|
| W3 gap stability as data grows | Sweep at 225/450/900 images per fold, 3 archs x 3 cities x 3 seeds | Gap moves 6.48 to 5.50 mIoU; diagnostics hold at every size |
| W1 DINOv3 overfitting on 450 images | Retrained with the backbone frozen, locus tests repeated | Gap persists at 4.18 mIoU pooled, against 4.15 fine-tuned |
| W2 appearance shortcuts | Retrained all 9 cells under strong color, illumination and contrast augmentation | Gap survives in 6 of 9 cells; movement is on one city |
| W5 architecture vs pretraining regime | Frozen backbone and a fourth architecture; SSL CNN running | Partial; results in two days |
| W6 visual failure evidence | Per-category error analysis running | Figure in two days |
| M4 App. E placeholder | Computed the empty-denominator rate | 1.30% over 900 images |

**W3. Is the gap stable as training data grows?** We ran the sweep at the three sizes the reviewer named, holding validation at 150 images so model selection quality does not move with training size. The gap to the within-city upper bound is 6.48 mIoU at 225 images, 6.04 at 450 and 5.50 at 900. At 900 the comparator is still a 450-image within-city model, since a held-out city holds only 450 high-resolution training images. All 78 per-cell gaps remain significant after Holm correction.

**W1 and W5. Overfitting risk on 450 images; the locus claim confounds architecture with pretraining regime.** We retrained DINOv3 with the backbone fully frozen and repeated the §4.4 tests. The gap persists at 4.18 mIoU pooled over the three cities against 4.15 fine-tuned, every city significant after Holm correction. Decoder retraining on the frozen models recovers a median per-image ratio of 0.60 to 0.74, against 0.69 fine-tuned. Freezing removes the fine-tuning explanation for both the gap and the decoder locus.

The revision also adds a fourth architecture, CrossEarth [Gong et al., TPAMI 2025], trained through the same protocol; two of the three diagnostics replicate on it and the component-retraining result does not. The separation the reviewer asks for, a CNN under self-supervised pretraining and low-learning-rate fine-tuning, is training now.

**W2. The gap may come from a narrow source distribution and appearance shortcuts.** We retrained every cell under appearance-only augmentation strong enough that no fixed color, illumination or contrast statistic is a reliable cue, with geometry preserved so it cannot substitute spatial invariance. Both the LOCO model and its within-city upper bound are retrained under it, keeping the gap a matched comparison. The gap survives in 6 of 9 cells, and the three that changed sit on one city rather than one architecture: Phoenix rises on all three architectures (mean +4.29 mIoU), Chicago and Miami do not (+0.39 and -0.87).

The two tests intervene at different points and answer differently on Phoenix: correcting pixel statistics at test time recovers nothing anywhere, while training on appearance-diverse images recovers part of it. The movement tracks label composition, not surface intensity: shadow coverage and small-object fraction correlate at Spearman rho 0.95 (Holm p = 0.0012), mean intensity at 0.47. Phoenix is the low-coverage city in the App. C.2 statistics the reviewer cited, so augmentation there plausibly supplies exposure to small, low-contrast shadows rather than a wider color range.

We tested the small-shadow explanation on the augmented models. If augmentation worked by removing an appearance shortcut, those models should encode less city-specific information and should be less perturbed when test-image pixel statistics are altered. Neither holds: city-identity decoding moves by at most 0.12 accuracy and tracks architecture rather than city, and sensitivity to pixel-statistic correction shifts in both directions. §4.2 states the mechanism as open. The feature-space conclusion stands, since six of nine cells did not move.

**W6. Not enough visual evidence of where models fail.** We are testing whether false negatives and false positives concentrate in particular shadow categories and surface types. We will post the per-category breakdown and the failure panels in this thread in two days.

**M1-M4, all committed.** M1: the six categories are named in §3.2, with the taxonomy identified as a released contribution. M2: the saturation of in-domain AISD scores now appears in the introduction. M3: the introduction separates the two shift mechanisms, scanner hardware and protocol for medical imaging, solar geometry and surface materials for overhead. M4: the empty-denominator case affects 1.30% of test images at the ±2 px band, 0.20% to 2.5% by cell.

**W4. Linking the supplement to the main text.** We are adding cross-references from each main-text claim to the appendix section supporting it; that pass is in progress.

### Official Comment, by Reviewer zNBu, Aug 01 2026

**comment:** I would like to thank the authors for their detailed response and efforts in running many experiments over this short timeline. Provided results do satisfactorily address most my concerns (while i'm still curious to see results to be added for CNN under self-supervised pretraining and low-learning-rate fine-tuning). 

My main additional ask: how do you plan to update the paper with discussions/conclusions about each obtained new result? That is, beyond listing the results, summarize their takeaways and where do they change or complement sections, paragraphs of original submission. This is particularly the case for experiments targeting W3, W1 & W5. For W2, results are well discussed.

#### Official Comment, by Authors, Aug 03 2026

**title:** How each new result changes the paper + the completed pretraining-regime and failure-characterization analyses

**comment:** We thank the reviewer for the comment and for engaging closely with the work. Both items outstanding at our last post have completed.

| Weakness | Analysis | Result |
|---|---|---|
| W5 pretraining regime | ResNet-50 under four configurations crossing pretraining objective (supervised, self-supervised) with fine-tuning learning rate (high, low), 3 cities x 3 seeds each | Encoder retraining recovers the gap in all four, median recovery ratio +0.80 to +0.87 against -0.13 for DINOv3 |
| W6 failure characterization | Error decomposition by error type, shadow category, shadow width, image contrast, false-positive location and boundary proximity, over 3 architectures x 3 cities. Four figures | Transfer costs whole shadow interiors at a rate independent of shadow width |

**W5: does the locus follow encoder family, or the pretraining regime?** The four configurations separate the two factors DINOv3 confounded. Encoder retraining on the CNN recovers a median ratio of +0.80 [0.76, 0.83] to +0.87 [0.84, 0.90], against -0.13 [-0.27, -0.03] for DINOv3. Both confounders are measured now; the split follows encoder family.

**W6: where do the models fail?** Over the 9 architecture-by-city cells, false negatives increase by 9.2 pixels per 1000 scored pixels and false positives by 5.2, scoring outside the +/-2 px tolerant band the metric defines. 69\% of the pixels transfer adds to the error are shadow the model misses. The increase is close to uniform across ground-truth shadow width: +0.147, +0.138 and +0.145 for widths under 3 px, 3 to 8 px and above 8 px. The share of false negatives within 3 px of a shadow edge falls by 0.046, and false-positive blobs fall by 23.9 per image. By category, false negatives rise most on tree-canopies (+0.154), building shadows (+0.146) and vehicle shadows (+0.125); topography-cast shadow does not degrade (-0.044).

Each result adds to the earlier claims. Below are the takeaways and the sections they change.

**W3, training-set scale.** Takeaway: the gap narrows as source data grows, but remains statistically significant at every size.

- §3.3 reports the sweep as a property of the protocol: the gap measures 6.48, 6.04 and 5.50 mIoU at 225, 450 and 900 images per fold, all 78 per-cell gaps significant after Holm correction. The narrowing is reported as a tested contrast, paired over the 24 cells present at all three sizes: 0.80 mIoU [0.46, 1.14] from 225 to 900, with the 225-to-450 step unresolved.
- §4.2 to §4.4 each state the range of training budgets over which their finding holds, and §6 states that budgets beyond 900 images per fold are untested.

**W1 and W5, overfitting and the pretraining regime.** Takeaway: the recoverable component separates by encoder family, and the confounders of the DINOv3 result are measured and resolved.

- §4.4 now states the locus claim with its supporting measurement: decoder retraining recovers part of the gap on every CNN configuration tested and on no DINOv3 configuration, and encoder family is the factor separating them.
- Two controls are reported behind that claim: freezing the DINOv3 backbone leaves the gap at 4.18 mIoU pooled against 4.15 under full fine-tuning, and the four CNN configurations hold the recovery signature across both pretraining objectives and both learning rates. 

**W6, where models fail.** Takeaway: under transfer the models lose whole shadow interiors rather than boundary precision, which is the pixel-level form of confidence collapse §4.3 measures.

- §4.3 reports the decomposition alongside its selective-prediction result. The two describe one failure: confidence over true shadow degrades, the interiors of those regions are the pixels lost, and spurious shadow elsewhere becomes rarer. The uniform rate across width rules out thin-structure resolution as the mechanism, since a resolution limit would concentrate the increase in the narrowest bin.
- A new appendix section and four figures report the decomposition, and §3.2 presents the taxonomy as a released contribution with a use.
- §5 connects this to SIB's design, since an interior failure on the foreground class is what a confidence threshold acts on.

**A test on external data.** Leave-one-city-out transfer on S-EO (WorldView-3 imagery, DSM-derived labels, three US cities) gives a within-city upper bound above source-only LOCO in all six holdout-city by architecture cells, from 3.22 to 7.70 mIoU, each with an AOI-level 95% CI excluding zero. A short final subsection of §4 reports this, and states that the three diagnostics were measured on ShadowTransfer alone.

The figures are in the ~/.README_w6.md of the same code repository as the submission.

We are grateful for the reviewer's feedback throughout this process. This has improved the paper in each area raised. Every experiment requested has now been completed. If any further test would be useful, we welcome the suggestions. We would be grateful if the reviewer could reconsider the scores post-revisions.

## Official Review, by Reviewer v1UJ, Jul 03 2026

**title:** Review Comments for ShadowTransfer

**summary:** This manuscript proposes ShadowTransfer, a benchmark for evaluating geographic transfer in overhead shadow detection. The benchmark contains human-verified shadow masks across three U.S. cities and two NAIP resolutions, together with a leave-one-city-out protocol. The manuscript further analyzes several failure modes under geographic transfer and proposes a Spectral Information Bottleneck module to improve robustness.

**contribution type check:** Yes

**strengths:** 1. The benchmark is well motivated and targets an important problem in overhead imagery, where geographic transfer is underexplored.
2. The manuscript provides relatively comprehensive diagnostic experiments, and the proposed LOCO protocol is useful for evaluating robustness under city-level distribution shift.
3. The SIB module is reasonably motivated by the empirical findings and shows consistent improvement in the reported worst-case setting.

**weaknesses:** 1. The benchmark scale and diversity are still limited. It only includes three U.S. cities, RGB NAIP imagery, and two resolutions. It is unclear whether the conclusions generalize to other countries, sensors, seasons, or more diverse urban/rural scenes.
2. Since SIB is designed based on the observed failure modes in the proposed benchmark, it may be over-specialized to this specific setting. More external validation on different remote-sensing dense prediction datasets would strengthen the claim.
3. The comparison with existing methods may not be sufficiently comprehensive. Recent domain generalization, test-time adaptation, and remote-sensing foundation-model baselines are not fully considered.
4. Some diagnostic conclusions seem stronger than the evidence supports. For example, the claim that the failure operates in feature space rather than pixel space is mainly supported by histogram matching experiments, which may not rule out other low-level appearance or illumination factors.

**ethical concerns:** No or very minor ethics concerns only

**ethical comments:** /

**reproducibility:** Yes

**reproducibility comments:** The details provided in the main text and the appendix are sufficient to reproduce the corresponding benchmark construction and the overall pipeline.

**dataset assessment:** Yes

**dataset comments:** /

**limitations:** The main limitations are the restricted geographic/sensor diversity of the benchmark, the lack of broader external validation, and the possibility that the proposed SIB module is tailored to the specific benchmark setting. Please refer to the Weaknesses for detailed discussions.

**questions:** 1. Could the authors provide additional results on more cities, sensors, or seasons to verify the generality of the proposed benchmark findings?
2. Could the authors compare SIB with more recent domain generalization, test-time adaptation, or remote-sensing foundation-model baselines?
3. Could the authors provide more evidence that the observed failure is truly feature-space failure rather than low-level appearance or illumination shift?

**rating:** 3

**confidence:** 4

**paper formatting concerns:** /

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for the review. Responses follow the numbering of the weaknesses.

**1. Benchmark scale and diversity are limited: three US cities, RGB NAIP, two resolutions; unclear whether the conclusions hold for other countries, sensors, seasons, or rural scenes.**

We are running the same protocol on two external datasets: S-EO (~19,000 satellite images, three US cities) and AISD (514 human-verified aerial images, five cities). Both use our metric implementation and reporting, so the gaps are directly comparable to Table 2. AISD is small and may not have the power to resolve a gap; we will report that outcome if it occurs.

Non-US geographies, non-grid morphologies, multispectral sensors, other seasons, and rural scenes are outside the benchmark, and §6 now states that they are outside every claim in the paper rather than leaving the scope implied.

**2. SIB is designed from observed failure modes and may be over-specialized; external validation on other remote-sensing dense-prediction data would help.**

We agree, and SIB is included in the external runs above, at the cost of one additional configuration per fold. If it retains its worst-case property externally, the design generalises beyond the benchmark it came from; if not, we report that it is specialised to our setting.

We also correct an omission about SIB's own setting. On MAMNet and OGLANet, SIB's FDA component samples up to 100 unlabelled images from the held-out city's train split; on DINOv3 no FDA component is applied and SIB is source-only. §5.1 stated
that the coverage recipe uses no held-out labels, which is true but says nothing about unlabelled held-out images. Table 2 now groups every method by what held-out-city data it uses.

**3. Comparison with existing methods is not complete; recent DG, TTA, and RS foundation models are missing.**

The current seven configurations do include recent domain generalisation methods operating at the input, feature, and spectral levels (FDA, SegDeSiCNet, IIM, ISW, MRFP+, FADA), and we make that grouping explicit in §3.4 rather than presenting
them as an undifferentiated list. Test-time adaptation and remote-sensing foundation models are currently absent, and we are adding two methods to cover them, one from each family, chosen as the strongest recent representative of each.

SIB's claim in the revision is worst-case safety across all cells, so if either new baseline exceeds it on mean mIoU we report that and keep the claim.

**4. The feature-space claim rests mainly on histogram matching and does not rule out other low-level appearance or illumination factors.**

We agree. Histogram matching rules out the class of fixes that align marginal pixel statistics: across the 9 vanilla transfer cells it degrades mIoU by 0.45 (95% CI [-0.523, -0.380], p < 0.001), with no cell improving. It does not rule out illumination, contrast, or colour-cast mechanisms that survive that alignment, and §4.2 stated its conclusion more strongly than one probe supports.

We are adding a second probe: training under aggressive appearance augmentation (colour, illumination, contrast, shadow style) with geometry preserved, so an appearance effect is not confused with a geometry effect. If the gap closes, §4.2's claim weakens and we will report that. We are also removing a sentence in the Fig. 3(B) caption that attributed a surface-albedo shortcut to the coverage distribution, since no experiment in the paper tested it.

We will post results for these in this thread by 31 July, so there is time for further discussion before the deadline; the individual responses do not repeat the date.

### Official Comment, by Authors, Aug 01 2026

**title:** 3 baseline families added, second test for the feature-space claim

**comment:** We thank the reviewer for pointing out the missing baseline families, the need for external validation on other dense-prediction data, and the single test behind the feature-space claim.

| Weakness | What we did | Result |
|---|---|---|
| W3 baseline comparison incomplete | Added test-time adaptation, a remote-sensing foundation architecture and a recent style-mixing method | None recovers the transfer gap |
| W4 feature-space claim rests on one test | Retrained all 9 cells under strong color, illumination and contrast augmentation | Gap persists in 6 of 9 cells; the change is concentrated on one city |
| W1 benchmark scale and diversity | Scope stated in §6; external transfer on S-EO running | Gap persists at 900 images per fold and on the fourth architecture; S-EO results in two days |
| W2 SIB needs external validation | Reframed SIB as a case study for the diagnostic; S-EO covers SIB and the baselines | §5 confines the claim to worst-case safety; S-EO results in two days |

**W3. The comparison with existing methods is not comprehensive.** The submitted seven configurations covered input-level (FDA, IIM), feature-level (ISW, MRFP+, FADA) and spectral-level (SegDeSiC) domain generalization. We add one method from each family the reviewer named.

i. **Test-time adaptation.** We evaluate SAR [Niu et al., ICLR 2023] on all nine cells. Its learning rate and step count were selected on source-city validation images and then held fixed, so no held-out-city image informed the configuration. Adaptation changes mIoU by -0.05 to +0.43, and by -0.05 to +0.002 on the six cells that reproduce bit-exactly.

ii. **Remote-sensing foundation models.** We train CrossEarth [Gong et al., TPAMI 2025], a DINOv2-based architecture designed for domain-generalizable remote sensing, as a fourth base architecture under the full protocol. The gap is reproduced at 2.68 mIoU (Chicago), 5.54 (Miami) and 1.00 (Phoenix), the first two significant after Holm-Bonferroni correction. All three diagnostics were repeated on it. Matching pixel statistics at test time lowers mIoU in all three cells (§4.2), and the coverage threshold fitted on source-city validation reduces test error at every city (§4.3). Component retraining recovers none of the gap in either the decoder-only or the adapter-only experiment, where §4.4 found decoder retraining recovers the original DINOv3 architecture; §4.4 reports this.

iii. **Recent domain generalization.** We train batch style mixing [Luo et al., JSTARS 2023] on all four architectures. A significant gap to the within-city upper bound remains in 9 of the 11 cells measured, from 3.92 to 16.16 mIoU, and the method's mean over each architecture's cities is within 0.8 mIoU of no-adaptation. It redistributes performance across cities without reducing the transfer gap.

**W4. The feature-space claim rests mainly on histogram matching.** We agree, and §4.2 adds a second, independent test. Every cell is retrained under appearance-only augmentation strong enough that no fixed color, illumination or contrast statistic is a reliable cue. Geometry is preserved, so the augmentation cannot substitute spatial invariance, and both the LOCO model and its upper bound are retrained under it, keeping the gap a matched comparison.

The gap persists in 6 of 9 cells. The three that changed are concentrated on one city: Phoenix improves on all three architectures (mean +4.29 mIoU) while Chicago and Miami stay flat. The change correlates with label composition at Spearman rho 0.95 for shadow coverage and small-object fraction (Holm p = 0.0012), while mean intensity reaches 0.47. Removing fixed low-level appearance cues at training time leaves most of the gap in place, matching what the histogram-matching test found by a different route.

**W1. Benchmark scale and diversity are limited.** External leave-one-city-out transfer on S-EO, a larger public overhead shadow dataset, is running, and we will post results in this thread in two days. Two results already address part of the concern: the gap persists as source training data grows from 225 to 900 images per fold, moving from 6.48 to 5.50 mIoU with all 78 per-cell gaps significant, and on the fourth architecture above. Sensors, seasons, countries and rural scenes remain untested, and §6 states three US cities, one sensor and one season as the scope of the claim.

**W2. SIB may be over-specialized and needs external validation.** We understand the concern and agree that the evidence for SIB should not come only from the setting it was designed on. SIB's purpose in the paper is to show that the diagnostic framework yields a usable design, and §5 now states this and confines the claim to worst-case safety on the architectures where the diagnostic holds. Additionally, the S-EO evaluation covers SIB together with the baselines, testing the same relationship between diagnostic and design outside our benchmark.

### Official Comment, by Authors, Aug 03 2026

**comment:** The evaluation on a second dataset, outstanding at our last post, is complete and answers both scope questions raised.

| Weakness | Analysis | Result |
|---|---|---|
| W1 benchmark scale and diversity | LOCO protocol and diagnostics repeated on S-EO [Masquil et al., CVPRW 2025]: 667 independently collected sites, 3 cities, WorldView-3 imagery, labels from digital surface models, 3,500 training patches per fold against our 450 images | Gap in all 6 architecture and held-out-city combinations, pooled +5.62 mIoU [5.24, 6.01] against +6.04 [5.00, 7.20] on ShadowTransfer; diagnostic outcomes match across datasets |
| W2 SIB needs validation beyond its design setting | SIB and the FDA family evaluated on the same S-EO grid | SIB fails the worst-case criterion, its worst combination 0.42 mIoU below no-adaptation |

**Does the benchmark's scope limit the finding?** The gap appears in all six combinations of the two architectures (MAMNet, DINOv3) and three S-EO cities (Omaha, Jacksonville, San Diego), pooled at +5.62 mIoU [5.24, 6.01] with +6.90 on MAMNet and +4.35 on DINOv3, every combination statistically significant. The datasets differ in sensor, labelling process, patch unit and training budget, so the replicated quantities are the sign and significance of the gap. S-EO's labels are automatically generated, which the paired design accommodates: both sides of every gap use the same labels on the same patches.

**Do the diagnostic findings hold on S-EO?** They do; agreement across datasets sharing no imagery, sensor or labelling process indicates the diagnostics describe geographic transfer itself. Matching each test image's pixel statistics to the training cities improves none of the 32 combinations measurable across the two datasets: the 26 ShadowTransfer architecture-city combinations across three training sizes, and the 6 on S-EO. The §4.3 finding that transfer lowers the predicted probability on true shadow pixels while leaving background pixels unaffected also holds, in five of the six S-EO combinations.

**Does SIB hold outside the setting it was designed on?** SIB is a case study built to show that the diagnostic framework yields a usable design, and on the worst-case criterion it does not transfer: its worst combination sits 0.42 mIoU below the worst no-adaptation combination (95% CI [-0.80, -0.06]), and SIB is below no-adaptation in 4 of the 6. Two observations bear on why: every configuration in which FDA appears alone degrades transfer in every S-EO fold, and the low-frequency band FDA manipulates differs markedly between NAIP and WorldView-3. We characterise these without claiming the first is caused by the second, since the component grid does not support that attribution.

Below are the takeaways and sections changed.

**W1, benchmark scale and diversity.** Takeaway: the gap and the diagnostic outcomes are properties of geographic transfer rather than of our imagery, annotation or training budget; the gap persists at roughly 8x that budget.

- A new subsection of §4 reports the S-EO protocol with a per-combination table, the respects in which the datasets differ, and the diagnostics repeated there.
- §6 revises the scope statement: the geographic claim now rests on six cities across two sensors and two labelling processes, with the untested axes named: season, since both datasets cover one; geography outside the United States; and rural scenes.

**W4, the feature-space claim.** Takeaway: two independent tests leave the gap in place, one at test time and one during training.

- §4.2 keeps the augmentation experiment as the primary answer, with the pixel-statistics result as the second test rather than the sole one, and the §4 subsection carries its S-EO repetition.

**W2, SIB's specialisation.** Takeaway: SIB's worst-case property is specific to the benchmark it was designed on, bounding the case study rather than the diagnostic framework.

- §5.2 reports the S-EO failure and confines SIB's claim to worst-case safety on ShadowTransfer, with the S-EO grid as the bound on its portability; a new appendix reports the FDA-band observation as a candidate mechanism, with the absence of attribution stated there.

**W3, baseline comparison.** Unchanged from our previous comment. SAR [Niu et al., ICLR 2023] and batch style mixing [Luo et al., JSTARS 2023] were trained and evaluated across the full grid and are reported in Table 2 beside the methods reading the same held-out-city data; CrossEarth [Gong et al., TPAMI 2025] was trained through the complete protocol as a fourth base architecture, appears in every table beside the original three, with §4.2 to §4.4 each reporting its diagnostic result.

We are grateful for the reviewer's engagement. Every experiment raised is complete, with all results and their significance reported. If any further evaluation would be useful, we would welcome the suggestion; otherwise we would be grateful if the reviewer could reconsider the score given the revisions.

**title:** Results on S-EO: the gap and diagnostics replicate on a second dataset; SIB's worst-case property does not

#### Official Comment, by Authors, Aug 04 2026

**title:** Summary of responses to all four weaknesses, with section pointers

**comment:** All four points raised in the review are answered in this thread. A summary, with the evidence for each:

| Weakness | Answer | Where |
|---|---|---|
| W1 benchmark scale and diversity | The gap replicates on S-EO [Masquil et al., CVPRW 2025]: all 6 architecture and held-out-city combinations, pooled +5.62 mIoU [5.24, 6.01], at roughly 8x our training budget, on a different sensor and labelling process | §4 S-EO new subsection; §6 scope statement |
| W2 SIB needs validation beyond its design setting | Evaluated on S-EO, SIB fails the worst-case criterion, its worst combination 0.42 mIoU below no-adaptation; §5.2 confines the claim to ShadowTransfer | §5.2; mechanism appendix |
| W3 baseline comparison incomplete | SAR [Niu et al., ICLR 2023], CrossEarth [Gong et al., TPAMI 2025] as a fourth base architecture, and batch style mixing [Luo et al., JSTARS 2023], each through Table 2 and the diagnostics; none recovers the gap | Table 2; §3.4; §4.2 to §4.4 |
| W4 feature-space claim rests on one test | A second, independent test: the gap persists under appearance augmentation in 6 of 9 architecture-city combinations; pixel-statistics matching improves 0 of 32 combinations across both datasets | §4.2; §4 S-EO subsection |

The diagnostic outcomes match across the two datasets, which indicates they describe geographic transfer rather than our benchmark's imagery or annotation. Of the two external datasets named in our rebuttal, we ran S-EO; AISD's 514 images lack the per-fold power to resolve a gap of this size, as we noted might occur. Any further suggestion, through the AC or the final reviews, would be incorporated in the revision. 

We thank the reviewer for the review, whose four points each led to an experiment that strengthened the paper.
