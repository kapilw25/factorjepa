# What Drives Test-Time Adaptation for CLIP? A Controlled Empirical Study from an Update Perspective

- Page: https://openreview.net/forum?id=jUrzOPgzZq
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Jiazhen Huang, Xiao Chen, Zhiming Liu, Yaru Sun, Jingyan Jiang, Zhi Wang

**abstract:** Vision-Language Models (VLMs) such as CLIP have become a standard backbone for open-vocabulary recognition, yet their zero-shot predictions remain vulnerable to distribution shifts encountered at deployment. Test-Time Adaptation (TTA) has recently been extended to CLIP as a lightweight solution, leading to a rapidly growing body of TTA4CLIP methods. However, empirical progress in this area has largely outpaced our understanding of what truly drives adaptation, where their gains originate, and under which shifts they remain reliable. In this paper, we take a step back from the pursuit of state-of-the-art accuracy and conduct a systematic controlled study of TTA4CLIP. We first organize existing methods into three unified paradigms according to what is updated at test time. We then introduce TTABC, an open-source TTA Benchmark for CLIP, which standardizes evaluation protocols and integrates more than 20 representative methods. Our controlled empirical analysis focuses on three key areas. First, we determine the driving factors in parameter-based methods, revealing that adaptation gains are primarily driven by test-time evidence and reliable proxies rather than heavy optimization. Second, we explore evidence utilization beyond heavy parameter tuning, showing that competitive and efficient performance can be achieved through cross- or current-sample evidence and lightweight prototype updates. Finally, we demonstrate that there is no silver bullet for TTA; no single adaptation paradigm is universally optimal, and the preferred paradigm depends on the nature of shift. We hope our benchmark and study provide a clearer understanding of the current TTA4CLIP landscape and establish a foundation for further research. The project page is available at https://walawalagoose.github.io/TTABC.

**review mode:** Double-blind (default; anonymized submission)

**primary area:** generalization, LLMs

**contribution type:** data_centric_methods_and_empirical_analyses

**code URL:** https://github.com/walawalagoose/TTABC

**TLDR:** We systematically study test-time adaptation for CLIP through a unified benchmark TTABC, examining what drives parameter updates, how methods use test-time evidence, and how their performance varies across distribution shifts.

**lay summary:** AI systems that recognize images using language can struggle when they encounter unfamiliar conditions, such as blurry photographs or images drawn in a different style. One way to help is to let a system adjust as it encounters new images, but many approaches have been proposed and it is not always clear why they work. We created TTABC, a shared testing framework that compares these approaches under a range of conditions. Our study finds that using reliable information from the images often matters more than making extensive changes to the system, and that no single approach works best in every situation. These findings can help researchers build and evaluate image recognition systems that behave more reliably in unfamiliar settings.

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** - Summary. The paper is a controlled empirical study of test time adaptation for CLIP, introducing TTABC, an open benchmark organizing 20+ TTA4CLIP methods into three paradigms by what is updated at test time: parameter based, state based, and inference based. Across natural, fine grained, corruption, and label shift settings it argues that adaptation gains come mainly from reliable test time evidence and correctness aligned proxies rather than heavy optimization, that lightweight or training free updates can be competitive, and that no single paradigm is universally best, the right choice depends on the shift type.

- Strengths. All three reviewers agree the problem is timely and the contribution is a genuinely useful diagnostic: the "what is updated" taxonomy gives a clean common ground for a crowded field, the study is large and systematic across many methods and shift types, and the shift specific guidance (prototype/state based methods for natural and fine grained shifts, norm layer adaptation for corruptions; diminishing returns from more adaptation steps) is practical for future TTA research. The organization and writing are clear.

- Weaknesses. The main one, flagged by two reviewers, was the lack of error bars and significance tests in the main tables, which made the method rankings hard to trust. Secondary points: comparisons aren't fully controlled across methods (differing augmentations, memory structures, hyperparameters), and the framework emphasizes evidence acquisition more than evidence retention. Most of these were addressed in the rebuttal (multi seed variance, additional backbones, ordering and retention ablations), which the reviewers found satisfying.

- What still needs to land in the final version: add the rebuttal's multi seed statistics and error bars, add the additional backbone and ordering/retention results, frame the strongest paradigm conclusions as empirical trends rather than causal claims, and incorporate the TPT/TPS exposition.

**final justification:** - The authors addressed every concern with new experiments rather than promises. On the main weakness (no error bars or significance tests), they ran multi-seed experiments for representative methods across three seeds, showing accuracy varies only about 0.2 percent, and committed to full error bars in all main tables. On the backbone-generalization question they added two more CLIP backbones (ViT-B/32 and ResNet-101), confirming the method and paradigm rankings stay stable across architectures. They ran the requested deeper analyses: test-stream ordering (easy-to-hard vs hard-to-easy for state-based methods), evidence-retention ablations for TDA and DoTA, a noisy-evidence-induced forgetting study showing that incorrect evidence entering the optimization is what drives collapse, and a source-distribution robustness check. They clarified that correctness-aligned proxies improve evidence reliability but do not by themselves guarantee target coverage, reframed the paradigm conclusions as empirical trends rather than causal claims, expanded the TPT and TPS exposition, and added the Burns et al. CVPR 2021 citation.

- The discussion was uniformly positive. tkY9 kept a borderline accept and noted the added backbones significantly strengthen the benchmark claims. PvfS read the rebuttal and raised her score, satisfied on the statistical evidence and the retention and ordering analyses. Lptr maintained a clear Accept, having identified no major weaknesses and finding only minor presentational suggestions, all of which the authors accepted. No substantive concern remains open, and every fix is demonstrated rather than deferred.

## Meta Review, by Area Chair Po6c, Aug 01 2026

**metareview:** - Summary. The paper is a controlled empirical study of test time adaptation for CLIP, introducing TTABC, an open benchmark organizing 20+ TTA4CLIP methods into three paradigms by what is updated at test time: parameter based, state based, and inference based. Across natural, fine grained, corruption, and label shift settings it argues that adaptation gains come mainly from reliable test time evidence and correctness aligned proxies rather than heavy optimization, that lightweight or training free updates can be competitive, and that no single paradigm is universally best, the right choice depends on the shift type.

- Strengths. All three reviewers agree the problem is timely and the contribution is a genuinely useful diagnostic: the "what is updated" taxonomy gives a clean common ground for a crowded field, the study is large and systematic across many methods and shift types, and the shift specific guidance (prototype/state based methods for natural and fine grained shifts, norm layer adaptation for corruptions; diminishing returns from more adaptation steps) is practical for future TTA research. The organization and writing are clear.

- Weaknesses. The main one, flagged by two reviewers, was the lack of error bars and significance tests in the main tables, which made the method rankings hard to trust. Secondary points: comparisons aren't fully controlled across methods (differing augmentations, memory structures, hyperparameters), and the framework emphasizes evidence acquisition more than evidence retention. Most of these were addressed in the rebuttal (multi seed variance, additional backbones, ordering and retention ablations), which the reviewers found satisfying.

- What still needs to land in the final version: add the rebuttal's multi seed statistics and error bars, add the additional backbone and ordering/retention results, frame the strongest paradigm conclusions as empirical trends rather than causal claims, and incorporate the TPT/TPS exposition.

**final justification:** - The authors addressed every concern with new experiments rather than promises. On the main weakness (no error bars or significance tests), they ran multi-seed experiments for representative methods across three seeds, showing accuracy varies only about 0.2 percent, and committed to full error bars in all main tables. On the backbone-generalization question they added two more CLIP backbones (ViT-B/32 and ResNet-101), confirming the method and paradigm rankings stay stable across architectures. They ran the requested deeper analyses: test-stream ordering (easy-to-hard vs hard-to-easy for state-based methods), evidence-retention ablations for TDA and DoTA, a noisy-evidence-induced forgetting study showing that incorrect evidence entering the optimization is what drives collapse, and a source-distribution robustness check. They clarified that correctness-aligned proxies improve evidence reliability but do not by themselves guarantee target coverage, reframed the paradigm conclusions as empirical trends rather than causal claims, expanded the TPT and TPS exposition, and added the Burns et al. CVPR 2021 citation.

- The discussion was uniformly positive. tkY9 kept a borderline accept and noted the added backbones significantly strengthen the benchmark claims. PvfS read the rebuttal and raised her score, satisfied on the statistical evidence and the retention and ordering analyses. Lptr maintained a clear Accept, having identified no major weaknesses and finding only minor presentational suggestions, all of which the authors accepted. No substantive concern remains open, and every fix is demonstrated rather than deferred.

## Official Review, by Reviewer Lptr, Jun 22 2026

**title:** Excellent systematic study of TTA methods applied to CLIP models.

**summary:** This paper conducts a systematic study of test-time adaptation methods (TTA) for vision-language models (VLMs), specifically for CLIP, referred to as TTA4CLIP methods. The authors argue that empirical progress of these models moved much faster then the understanding of the individual algorithmic choices, and aim to remedy this circumstance with a new open-source benchmark, called TTABC. Using their benchmark, the authors empirically validate on 20 respective mechanisms proposed in literature and reveal a number of useful insights. For example they demonstrate how different TTA scenarios require different solutions.

**contribution type check:** Yes

**strengths:** I think this is a very well conducted systematic study, that is rigorous, and insightful. It establishes a common foundation for future TTA for VLM research. And I enjoyed reading it a lot.

I appreciate the authors for investigating fundamental drivers behind issues or success of various (20) TTA4CLIP methods in a structured manner.  Especially, I want to highlight the detail and nuance that is provided with respect to each studied aspect. The evidence showing that heavy parameter optimization offers diminishing returns, and that the quality of test-time evidence and reliable proxies are the fundamental grounds of adaptation, rendering in-context learning a very strong competitor baseline. 

Also, the authors demonstrate that the optimal adaptation strategy inherently depends on the nature of the distribution shift. Stating this in all clarity, to me, adds immense practical value to the field as it starts explaining *when* and *where*, *which* approach is expected to be useful and where and *how* it can be expected struggle.

**weaknesses:** I identified no major weaknesses and merely have some minor suggestions:

- The approaches “TPT” and “TPS” are heavily used in the investigation. Therefore I believe it can be useful to highlight them (even if only bolt font) more explicitly in Section 2.2, potentially even explain them in slightly more depth, so that the reader can anticipate that they will be important for the remainder of the text and pay extra attention, or quickly find them when going back to re-check details.
- There is a neat citation that is not yet included in the manuscript: *“Limitations of Post-Hoc Feature Alignment for Robustness - Burns et al. - CVPR2021”*, which studies the limits of normalization based TTA regarding homogeneous corruptions with respect to the entire input (where it works well) and in contrast, local shifts (where it tends to fail).

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** Code is provided, appears complete and well documented.

**dataset assessment:** NA - no dataset included

**limitations:** None

**questions:** None

**rating:** 5

**confidence:** 4

**paper formatting concerns:** None

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** I saw no major weakness with this contribution to begin with. During the rebuttal the authors engaged positively with my feedback. I will maintain my score.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** ## To Reviewer Lptr

Thank you very much for appreciating our work. Your positive feedback is incredibly encouraging to us!  In the following response, we would like to address your suggestions and provide some additional insights:

> Q1: Highlighting TPT and TPS methods (Weakness 1)

We agree that the importance of TPT and TPS should be communicated more clearly, since these two methods are representative works among parameter-based methods. We will revise Lines 116–118 and 124–125 as follows:

* **TPT-related (Lines 116–118):** TPT, **as a representative method of this category and a primary baseline in our analyses**, freezes both CLIP encoders, attaches learnable tokens to the text prompt, and minimizes marginal predicted entropy over filtered augmented views. Many subsequent methods follow this paradigm by enriching the view set, regularizing the optimization, or introducing auxiliary objectives.
* **TPS-related (Lines 124–125):** TPS **moves beyond the TPT-style prompt-tuning paradigm** by learning per-class shifts for text prototypes, which can be regarded as an $\mathbb{R}^{K \times d}$ residual matrix added to the collection of class prototypes $\{\mathbf{t}_y\}_{y=1}^{K}$. DPE further co-evolves textual and visual prototypes over the test stream. (Footnote: *Due to the performance and efficiency advantages of this paradigm, TPS is also selected as a representative baseline in our further analysis.*)

Meanwhile, we will **add a separate section to the appendix** to introduce the notation and pipeline details of the representative methods for each paradigm. We hope that these revisions will make the structure of the manuscript easier to anticipate and help readers quickly locate relevant details.

> Q2: Including a neat citation in the manuscript (Weakness 2)

Thank you for pointing us to this insightful work [1]! This paper shows that normalization-based feature-statistics alignment is particularly effective for distribution shifts involving changes in style and local image statistics, but does not substantially improve performance under shifts involving higher-level, abstract changes.

Their observations closely align with our empirical finding that norm-layer adaptation is particularly effective for corruptions (which directly perturb low-level visual statistics), while being considerably less competitive under natural shifts (e.g., ImageNet variants) and fine-grained shifts. Our study extends this perspective from classical vision models to VLMs (CLIP), and further compares norm-based parameter adaptation with other TTA4CLIP paradigms.

We will add this citation and discuss its connection to our findings in Sec. 5, paragraph 2. 


[1] *Limitations of Post-Hoc Feature Alignment for Robustness*, CVPR'21

#### Official Comment, by Reviewer Lptr, Jul 31 2026

**comment:** I appreciate the author's rebuttal. After reading the other reviews and responses I keep my score.

##### Official Comment, by Authors, Jul 31 2026

**comment:** Thanks for your inspiring feedback! We are pleased to know that you agree with our response. We sincerely thank you for your dedication and effort on our work, and your expertise will definitely motivate our future research!

## Official Review, by Reviewer PvfS, Jun 28 2026

**title:** Summary and review for TTA for CLIP, an empirical study

**summary:** The paper presents a systematic empirical study of Test-Time Adaptation (TTA) for CLIP models and introduces TTABC, a benchmark that evaluates more than 20 TTA methods across natural, fine-grained, corruption, and label-shift settings. They focus more on understanding what drives performance in these methods.

The authors argue that prior comparisons focused on online vs episodic adaptation, which misses the more important question on what is actually being updated at test time? They therefore unify TTA methods into three categories to provide a common ground to provide insights on TTA gains. This is one of key contributions. 

Using this framework, the authors conduct controlled experiments to investigate whether adaptation gains arise from stronger optimization. By varying learning rates and adaptation steps, they find that heavier optimization yields only limited and diminishing returns. Instead, performance improvements are largely driven by the availability of high-quality test-time evidence, such as multiple augmented views and confidence-filtered samples. The paper therefore argues that adaptation is fundamentally an evidence utilization problem rather than an optimization problem.

While optimization of parameters or optimization of states-space through gradient updates is one way, they find that the strategy of focussing on right proxy  over construction of different loss functions 

Finally, the benchmark analysis shows that there is no universally best TTA paradigm. For natural distribution shifts, lightweight prototype-based parameter adaptation methods such as TPS and DPE perform best. For fine-grained and domain-specific shifts, state-based methods are often superior because they accumulate cross-sample evidence and construct dataset-specific structure over time. For corruption shifts, normalization-layer adaptation is most effective because corruptions primarily alter low-level feature statistics. Overall, the authors conclude that successful test-time adaptation depends on matching the adaptation mechanism to the type of distribution shift being encountered.

**contribution type check:** Yes

**strengths:** Overall, this is a timely and valuable work that provides practical guidance on when to use parameter updates versus proxy-driven inference or state-based adaptation. In contrast to many recent methods that focus primarily on benchmark improvements, this paper offers a large-scale diagnostic study of how test-time evidence contributes to adaptation across different strategies. This makes the work useful for understanding existing methods and guiding future TTA research.

1. Clear organization and well written motivation and well documented results on study and factors of variations.  The motivation is clear, and the authors do a good job positioning the work as a diagnostic study. 

2. The paper provides a useful framework for understanding when test-time adaptation should rely on parameter updates versus when non-gradient evidence utilization and proxy-based selection may be sufficient. This is valuable because the current TTA4CLIP literature contains many methods with different update mechanisms, making direct comparison difficult.  This is a meaningful contribution because it allows the community to reason about what is actually being updated during adaptation, rather than comparing methods only by final accuracy

3. Its main contribution is its unification framework that seperates TTA into a) parameter-based methods b) state-based methods
c) inference-based methods. This taxonomy is beneficial to seperate what is changing during test time.

4.Separating gradient based optimization and proxy based updates to select the relavant test samples is critical to the framework. Experiments investigate strengths of using entropy over complex loss based gradients. 

5. The paper evaluates across a wide range of dataset types and distribution shifts, including natural shifts, fine-grained datasets, corruptions, and label-shift settings. This gives the empirical study more credibility than evaluations restricted to a small number of benchmarks. 

6.They mainly emphasizes when test-time evidence is useful, but it also identifies several scenarios where evidence becomes less reliable or less exploitable. While using MSP which is correlated with correct predictions and differentiating them from uninformative ones, they also show when accumulated evidence contain mistakes in early phase performance collapses under parameter updates.

**weaknesses:** 1. For state space based methods, A cache-based method (e.g., TDA, ECALP, DoTA) can build a very clean and confident representation of class A before seeing class B. This may make adaptation easier. Or if the  order of the test stream is more structured going from easy to hard state space based methods that utilize cross sample evidence might work better than going from hard to easy clustering of stream.  
Sensitivity to evidence across different time shifts can also contain different orderings. 

2. Cache/state methods like  DOTA maintain non static memory or distributions. The paper’s framework can expose forgetting, but it does not appear to explicitly quantify evidence retention or source-knowledge degradation.

3. The proposed framework primarily studies evidence acquisition (e.g., view generation, filtering, and proxy design) rather than evidence retention. For online and state-based adaptation methods, maintaining, updating, and forgetting evidence over time is equally important.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** Code is complete and usable. The released code base contains dataset construction, augmentations under different views, corruptions etc as motivated in the paper. In addition to supporting hyperparameter settings and all CLIP model variants. It appears user can run the main file to reproduce the benchmark accuracies reported in the paper.

**dataset assessment:** Yes

**dataset comments:** I have reviewed the code base and dataset.

**limitations:** Yes

**questions:** I have several questions and concerns regarding some of the interpretations and analyses, which I believe would benefit from further clarification, but the benchmark and empirical study themselves provide substantial value to the community

1. While the paper argues that correctness-aligned proxies are a key factor in successful adaptation, the presented analysis mainly evaluates a proxy's ability to rank or filter evidence according to prediction correctness. It remains unclear whether these proxies also encourage coverage of the target distribution.

2.It mainly studies target-domain adaptation gains. For state based methods  an additional diagnostic measuring performance on the original distribution after adaptation could help quantify the trade-off between adaptation and robustness.

3.  How important is evidence retention? For state-based methods, the ability to maintain and update useful evidence over time seems equally important as acquiring it initially. 

4. Can forgetting or instability be interpreted as a consequence of evidence-retention errors rather than optimization errors?

**rating:** 4

**confidence:** 3

**paper formatting concerns:** I do not see any major issues

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** ## To Reviewer PvfS

We are truly grateful for the time you have taken to review our paper and your insightful comments! Here we address your concerns in the following:

> Q1: The impact of test-time ordering (Weakness 1)

Thanks for suggestion. We further investigate how test-time input order affects the adaptation of state-based methods. 

Specifically, we performed offline preprocessing of each test stream, computing the entropy of zero-shot CLIP on every test sample and using it as a proxy for sample difficulty. Intuitively, lower-entropy samples are easier, whereas higher-entropy samples are harder. By sorting samples according to entropy, we constructed easy-to-hard and hard-to-easy streams. Compared with the default random ordering, the results of representative methods on I-A and Food101 are as follows:

|Dataset: I-A| Cache|| Distribution ||
|-|-|-|-|-|
|**Ordering**|TDA|Ecalp|DoTA|OnZeta|
|Random (default)|48.83|*49.12*|58.43|*48.55*|
|Easy-to-Hard|**49.51**|49.36|**58.78**|48.57|
|Hard-to-Easy|*48.11*|**49.85**|*58.26*|**48.79**|

|Dataset: Food101|Cache||Distribution||
|-|-|-|-|-|
|**Ordering**|TDA|Ecalp|DoTA|OnZeta|
|Random (default)|**85.64**|87.14|85.13|87.59|
|Easy-to-Hard|85.55|**87.34**|**85.21**|**87.60**|
|Hard-to-Easy|*85.22*|*85.65*|*84.92*|*87.57*|

(The best and worst results among the three orderings are marked in **bold** and *italic*, respectively.)

As shown:

- For state-based methods, going from easy to hard streams indeed works better than going from hard to easy streams. This may be because early high-confidence samples help build more reliable caches or class statistics. 
- Overall, the default random ordering remains relatively robust for TTA methods. In **tkY9@Q1**, we further provide results under different random seeds, which also induce different random stream orders, and further support this observation.

In the final version, we will report the mean and statistical error over three random orderings for all main results.

> Q2: The impact of evidence retention (Weakness 2, 3; Question 3)

Thank you very much for raising this interesting and insightful concern! We acknowledge that evidence acquisition is a primary focus of our work, as well as of most TTA4CLIP methods. Here, we study the impact of evidence retention in state-based methods from the perspectives of **evidence update and maintenance**. Please refer to **Q3** for our discussion of online parameter-based methods.

Actually, state-based methods use diverse, method-specific mechanisms to update and maintain cross-sample evidence. It's therefore also difficult to identify a specific metric that explicitly quantifies evidence retention. Therefore, we select two representative methods and study evidence-retention by ablating their specific mechanisms:

- Cache-based **TDA** uses positive and negative caches to collect high-confidence and negative predictions. Only samples within a specific range of entropy can be be admitted and update the caches, and each cache has its per-class capacity constraints.
- Distribution-based **DoTA** does not store individual samples. It instead continuously estimates a per-class Gaussian distribution $(\mu_k,\Sigma_k)$. Its core retention mechanism is therefore the update of $(\mu_k,\Sigma_k)$.

The ablation results on I-A are as follows:

|TDA|Evidence Update|Evidence Maintenance|
|-|-|-|
|Original|w/o entropy-based admission|w/o cache capacity|
|48.83|48.13|38.29|

|DoTA|Evidence Update||
|-|-|-|
|Original|w/o updating $\mu_k$|w/o updating $\Sigma_k$|
|58.43|57.25|56.66|

These results show that **evidence retention remains important**. For example, a cache with unlimited capacity allows noisy evidence to quickly accumulate and severely degrades performance. However, since implementations vary substantially across methods, an effective retention mechanism may depend closely on the shift type, model architecture, and specific method design.

> Q3: Does forgetting come from evidence-retention errors rather than optimization errors? (Weakness 3; Question 4)

Thanks again for the insightful concern, this question really motivates us a lot! We focus on online parameter-based methods here since this question involves parameter optimization.
Following the protocol in Fig. 4(d), we disable TPT's reset mechanism ($\tau=\inf$), allowing the model to update fully online. Because TPT cannot directly access cross-sample evidence, we construct a variant, TPT$^\star$, controlling the ratio of incorrect to correct current-sample evidence: $\xi=\frac{\\#\text{incorrect evidence}}{\\#\text{correct evidence}}.$

Specifically, we consider using the ground-truth target labels, dividing the augmented views according to whether their predicted pseudo-labels are correct. We first select all correctly predicted views as the evidence used for optimization ($\xi=0$), and then mix incorrectly predicted views into this set at a fixed ratio $\xi$. Note that the ground-truth labels are used only to construct the evidence set for optimization; TPT$^\star$ still optimizes through entropy minimization. This can be viewed as an implicit abstraction of evidence acquisition and retention mechanism where the evidence written into the model has a fixed noise ratio.
We also include HisTPT, as a baseline that uses cross-sample evidence with an explicit retention mechanism. 

We report the average accuracy within each 500-sample logging window on I-A:

|Method|$\xi$|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
|TPT|--|50.60|41.20|17.40|10.80|8.80|6.80|6.57|9.27|5.79|6.57|2.85|5.55|5.64|3.18|3.33|
|TPT$^\star$|0|64.10|66.70|61.40|61.40|59.80|64.40|61.80|58.80|59.40|60.00|65.40|63.80|61.80|62.80|65.80|
||0.1|63.80|64.00|60.40|59.80|59.20|61.00|60.00|57.00|58.00|59.40|64.20|63.60|61.20|60.40|64.80|
||0.2|64.20|62.60|59.40|58.40|56.40|59.60|59.60|57.00|56.60|58.40|61.80|62.80|60.40|59.60|63.60|
||0.5|29.40|1.80|2.00|1.60|1.20|1.60|2.20|1.60|0.60|4.00|3.20|1.80|2.60|1.00|2.60|
|HisTPT|--|49.80|49.40|46.80|46.00|45.80|49.00|48.40|44.40|47.20|48.20|46.80|47.80|46.40|47.60|51.80|

As shown：

- Fully correct evidence does not cause catastrophic forgetting. Instead, it supports stable continual adaptation and yields substantial performance gains.
- The model can still adapt continually with a limited proportion of incorrect evidence, but it rapidly collapses once the proportion reaches a certain level.
- An explicit retention mechanism for cross-sample evidence can support sustained evidence utilization while avoiding severe forgetting.

Therefore, our answer is: **forgetting is related to both evidence acquisition and retention, while the key reason lies in incorrect evidence entering the optimization.** 

Acquisition determines which evidence is used, and retention determines how long its influence persists. 
During online update, the model parameters themselves act as the retention medium. Incorrect evidence selected at one step is permanently written into the parameters, which gradually misleads the optimization process and even overwrites pretrained zero-shot knowledge. The model can tolerate a certain level of incorrect evidence, but inevitably collapses when the incorrect signal accumulates and finally overwhelms the correct signal.
In comparison, state-based methods do not update parameters and have explicit retention mechanisms. They can therefore filter and use evidence more flexibly without damaging much of model's zero-shot capability.

> Q4: Does proxies also encourage coverage of the target distribution? (Question 1)

Thank you for raising this important distinction. Our answer is: **not necessarily**. 

Recall that $N$ denotes the number of views and $\rho$ the confidence-filtering ratio. Increasing $N$ supplies more candidate evidence around each test image, whereas decreasing $\rho$ retains a smaller, more confident subset; neither ensures broader coverage of the target distribution. 

This is also supported by prior work. SHOT [1] similarly treats individual prediction certainty and global prediction diversity as separate objectives. More directly, DLAE [2] reports that entropy-based high-confidence selection can inherit class-wise prediction bias and yield insufficient coverage of the test distribution. 

Therefore, we would like to claim that: correctness-aligned proxies improve evidence reliability, but do not by themselves guarantee target-distribution coverage. They should be treated as a complementary design objective.


> Q5: Diagnostic on the ID distribution after adaptation on OOD distribution (Question 2)

Thank you for concern. For the representative state-based method TDA, we supplement a experiment to investigate this. 
Since this paradigm does not update model parameters, we first adapt TDA on the OOD ImageNet-A (I-A) dataset, extract its cache, and then evaluate it on the ID ImageNet (I-Net) dataset. Specifically, we construct two TDA variants:

- **TDA-A**:  Initializing TDA using the cache constructed on I-A, but the cache remains frozen. Here, all samples in the cache are OOD.
- **TDA-B**: Initializing TDA using the cache constructed on I-A, and TDA's cache update and maintenance proceed normally on I-Net.

The results are as follows:

|Dataset|CLIP|TDA|TDA-A|TDA-B|
|-|-|-|-|-|
|I-Net (Source, ID)|66.72|68.43|66.66|67.97|

The results show that: **the state adapted on the target distribution can indeed reduce the robustness of TTA methods on the source distribution to some extent**. However, the impact is limited: TDA-A is only 0.06% below zero-shot CLIP. In practice, continuously updating the state with ID samples, as in TDA-B, mitigates this issue to a certain degree.



[1] *Do We Really Need to Access the Source Data? Source Hypothesis Transfer for Unsupervised Domain Adaptation*, ICML’20

[2] *Dynamic Logits Adjustment and Exploration for Test-Time Adaptation in Vision Language Models*, CVPR’26

#### Official Comment, by Authors, Jul 28 2026

**title:** A correction for symbol definitions within rebuttal

**comment:** Dear Reviewer,

We would like to point out a typo in the previous rebuttal content: $\xi$ is actually defined as the ratio of incorrect evidence to all available evidence (correct and incorrect), that is: $\xi=\frac{\\#\text{ incorrect evidence}}{\\#\text{ correct evidence} + \\#\text{ incorrect evidence}}$.

We apologize for any potential confusion.

#### Official Comment, by Reviewer PvfS, Aug 01 2026

**title:** Response to rebuttal

**comment:** Thank you for your response to the questions. I read the rebuttal and raise my score.

### Official Comment, by Authors, Aug 01 2026

**comment:** Thank you very much for your positive feedback! We are pleased to know that we have solved your concerns and will further improve the paper by incorporating the rebuttal discussions into the final version. In the discussion, you mentioned possibly **raising the score**, and we would be very grateful if you could update it when convenient.

## Official Review, by Reviewer tkY9, Jul 07 2026

**title:** Useful TTA4CLIP Benchmark

**summary:** The paper studies test-time adaptation for CLIP-style vision-language models. It proposes TTABC, an open-source benchmark platform that organizes more than 20 TTA4CLIP methods into three update paradigms: parameter-based, state-based, and inference-based. Using this benchmark, the authors run a controlled empirical study across natural shifts, fine-grained classification datasets, image corruptions, and simulated label-shift streams. The main claims are that adaptation gains are driven more by reliable test-time evidence and proxy signals than by heavy optimization, that lightweight or training-free evidence use can be competitive, and that no single TTA paradigm works best across all shift types.

**contribution type check:** Yes

**strengths:** The paper addresses a useful and timely problem. TTA for CLIP has become crowded, and the proposed taxonomy by what is updated at test time is a clear way to organize the field. This makes the paper more useful than a pure leaderboard comparison.

The benchmark scope is strong. TTABC includes many representative methods, several kinds of distribution shift, and efficiency measurements such as inference time and memory. The paper also asks good questions: whether more optimization actually helps, whether confidence filtering matters, and whether different shifts favor different adaptation mechanisms.

The empirical findings are practical. The result that increasing adaptation steps gives diminishing returns, while evidence quantity and quality matter a lot, is useful for researchers designing future TTA methods. I also appreciated the shift-specific message: prototype or state-based methods can work well on natural/fine-grained shifts, while norm-layer adaptation is more appropriate for corruptions.

The authors are transparent in the checklist that the main tables do not systematically report error bars or significance tests. That honesty is helpful and makes the main weakness easy to identify.

**weaknesses:** The lack of systematic error bars or statistical tests is a significant weakness. Many differences between methods are only a few points, and some benchmark tables compare many methods across many datasets. Without uncertainty estimates, it is hard to know which rankings are robust and which are noise or implementation artifacts.

The comparisons may not be fully controlled across methods. Some methods use different augmentations, source assumptions, memory structures, batch settings, or original hyperparameters. The paper tries to standardize where possible, but the strongest conclusions about paradigms should be framed as empirical trends rather than definitive causal claims.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** NA - no dataset included

**dataset comments:** The submission does not introduce a new primary dataset. It uses existing public datasets and contributes TTABC, a benchmark/evaluation codebase with method implementations, configuration files, data preparation instructions, and evaluation scripts.

**limitations:** The paper includes a limitations section and broader impact discussion. It acknowledges that the study is limited to image classification and CLIP-style architectures, and that denser tasks, generative VLMs, broader downstream tasks, and automatic paradigm selection remain future work.

**questions:** 1. Can the authors add standard deviations, confidence intervals, or repeated-seed results for the main tables? This would make the method rankings much easier to trust.

2. How stable are the conclusions across CLIP backbones beyond ViT-B/16 and the ResNet-50 appendix? Even one additional CLIP variant would strengthen the benchmark claims.

**rating:** 4

**confidence:** 3

**paper formatting concerns:** NA

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** ## To Reviewer tkY9

Thanks for your time and effort, we really appreciate your recognition of our work! We are willing to take your valuable suggestions and address each of your concerns below to improve this paper:

> Q1: Statistical errors (Weakness 1; Question 1)

Thank you for pointing this out! We honestly acknowledge that we did not report statistical errors from repeated experiments in the main manuscript, because repeatedly evaluating all TTA methods on multiple benchmarks (especially parameter-based) is highly time-consuming. For example, TPT takes approximately 45 minutes on I-A and nearly 5 hours on I-S, and that would take days evaluating one method on all the datasets totally. 

To address your concern, we conduct experiments with two additional random seeds on I-A for several representative methods:

| Paradigm        | Method        | Seed 2022 (ours) | Seed 2023 | Seed 2024 |  Avg. | Std. |
| --------------- | ------------- | ---------------: | --------: | --------: | ----: | ---: |
|                 | CLIP ViT-B/16 |            47.87 |     47.87 |     47.87 | 47.87 | 0.00 |
| Parameter-based | TPT           |            52.12 |     52.51 |     52.39 | 52.34 | 0.20 |
|                 | TPS           |            58.44 |     58.71 |     58.96 | 58.70 | 0.26 |
| State-based     | TDA           |            48.83 |     49.13 |     48.63 | 48.86 | 0.25 |
|                 | DoTA          |            58.43 |     58.08 |     58.23 | 58.25 | 0.18 |
| Inference-based | ZERO          |            56.08 |     55.95 |     55.88 | 55.97 | 0.10 |
|                 | CALIP         |            50.03 |     50.03 |     50.03 | 50.03 | 0.00 |

As shown, TTA4CLIP methods remain statistically stable across various seeds, with an average accuracy variation around 0.2%. Since more experiments are still in progress, we promise to report complete results for all methods and datasets in the final version.

> Q2: More backbones (Question 2)

Thanks for suggestion. We additionally evaluate two CLIP backbones, ViT-B/32 and ResNet-101. The comparison results on I-A are listed below:

| Method         | CLIP  |  TPT  | DiffTPT | HisTPT | C-TPT | A-TPT | RTPT  |  TPS  |  DPE  | BATCLIP | RLCF  |  TDA  | BoostAdapter |  DMN  | ECALP | DoTA  |  OGA  |  BCA  | OnZeta | ZERO  |  MTA  | Panda | CALIP |
| -------------- | :---: | :---: | ------- | :----: | :---: | :---: | :---: | :---: | :---: | :-----: | :---: | :---: | :----------: | :---: | :---: | :---: | :---: | :---: | :----: | :---: | :---: | :---: | :---: |
| **ViT-B/32**   | 29.51 | 33.13 | 32.04   | 29.05  | 30.52 | 31.85 | 18.72 | 39.81 | 38.49 |  31.63  | 30.55 | 30.69 |    30.71     | 29.51 | 31.12 | 39.73 | 30.03 | 38.41 | 31.17  | 37.37 | 36.83 | 30.51 | 31.37 |
| **ResNet-101** | 28.33 | 31.40 | 31.89   | 28.40  | 28.52 | 30.19 | 15.99 | 35.80 | 34.71 |  12.21  | 29.61 | 29.47 |    29.19     | 28.33 | 29.11 | 36.68 | 28.85 | 35.05 | 29.77  | 34.43 | 33.67 | 13.77 |  --   |

(`--' means that the method does not support this architecture)

Based on these results, we draw the following conclusions:

- Compared with ViT-B/16 (Tab. 1) and ResNet-50 (Tab. 7) results in the main manuscript, the relative rankings of the methods and paradigms remain largely stable. For example, lightweight prototype updates such as TPS and DPE still maintain their advantages.
- Across different backbones, even with TTA, the overall performance remains ViT-B/16 > ViT-B/32 > ResNet-101 > ResNet-50.
- We surprisingly observe that, with nearly the same number of parameters, ViT-B/32 is clearly less capable than ViT-B/16 under distribution shifts. A possible reason is that, at an input resolution of $224 \times 224$, ViT-B/16 produces 196 $16\times16$ patches for each image, whereas ViT-B/32 only produces 49 $32\times32$ patches. Smaller and denser patches enables the model to perceive fine-grained, local visual details, which improve robustness to downstream distributions.

> Q3: Explanation for comparisons (Weakness 2)

We agree that methods from different paradigms inherently differ in some setting details, because settings such as data augmentation strategies and memory structures are indeed part of the methodological contributions. The novelty of these methods should not come only from model architectures.

TTABC aims to provide a standardized evaluation environment while preserving the essential mechanisms and recommended configurations of each method as much as possible. In our implementation, **we standardize data preprocessing, input pipelines, initialization of CLIP backbones and adaptable parameters (especially parameter-based methods), shared hyperparameters (e.,g learning rate), and performance evaluation**. Moreover, the TTA process is unified into two functions: `test_time_tuning()` for a single-step parameter update (when needed); `test_time_adapt_eval()` for the complete forward and backward pipeline.

Beyond the main benchmark, our controlled analyses like Sec. 3, **are conducted by rigorously varying only one variable at a time.** For example, in Fig. 4(a), we fix the loss function, learning rate, number of steps, reset interval $\tau$, and filtering ratio $\rho$, and vary only the number of augmentations $N$. 

To avoid overstating, we will add a clarification that certain differences across methods may jointly reflect their evidence construction, update mechanisms, and design details.

#### Official Comment, by Authors, Aug 02 2026

**comment:** Dear Reviewer tkY9,

Thanks for your valuable time and comments! We want to follow up regarding our response to your review. If there are any additional concerns or further clarifications needed, we’d be more than happy to provide additional information. We look forward to hearing from you. Thank you!

#### Official Comment, by Reviewer tkY9, Aug 03 2026

**comment:** Dear Authors,
Thank you for your detailed rebuttal and for the significant time and effort you invested in addressing my questions.
The inclusion of the ViT-B/32 and ResNet-101 backbones significantly strengthens your benchmark claims. It is very helpful to see that the relative rankings of the methods and paradigms remain largely stable across these different architectures.

##### Official Comment, by Authors, Aug 03 2026

**comment:** Thanks again for your positive comments! We are pleased that our responses have addresed your questions and reinforced the strengths for our benchmark, and we promise to include these contents in the final version as suggested. If you are satisfied with our rebuttal, we would greatly appreciate your consideration in adjusting the scores accordingly!

## Official Comment, by Authors, Aug 04 2026

**title:** Summary of the Rebuttal Period

**comment:** Dear Area Chair and Reviewers,

First, we would like to express our sincere gratitude for your great efforts, insightful comments, support and the constructive suggestions you have provided!

### Before Rebuttal

In summary, our paper has received **unanimous positive initial assessments from all three reviewers** (**Ratings: 4/4/5; Confidence: 3/3/4**). Reviewer tkY9 described the problem as **“useful and timely,”** recognizing the clear taxonomy, strong benchmark scope, and practical findings. Reviewer PvfS considered our work **“timely and valuable”** and the proposed unification framework a **“meaningful contribution.”** Reviewer Lptr described our work as a **“very well conducted systematic study”** **“rigorous and insightful”** and **“establishes a common foundation for future TTA for VLM research,”** with no major weaknesses or questions. The Area Chair similarly recognized TTABC as a **"genuinely useful diagnostic"**, highlighting its clean taxonomy, systematic evaluation, and practical shift-specific guidance.

### Our Efforts during Rebuttal

During the rebuttal period, we carefully addressed every concern through additional experiments and clarifications:

> - We provided **multi-seed statistics and standard deviations** for representative methods and committed to reporting complete error bars for all the main results in the manuscripts. (tkY9@Q1; PvfS@Q1)
> - We evaluated **two additional CLIP backbones, ViT-B/32 and ResNet-101**, confirming that the main method and paradigm rankings remain largely stable across architectures. (tkY9@Q2)
> - We clarified the standardized evaluation protocol of TTABC, explained why method-specific mechanisms must be preserved, and will state cross-paradigm conclusions as **empirical trends rather than strict causal claims**. (tkY9@Q3)
> - We conducted comprehensive experiments on **test-stream ordering, evidence update and maintenance, noisy-evidence-induced forgetting, and source-distribution robustness**, demonstrating the importance of evidence retention and explaining how incorrect evidence can cause performance degradation or collapse during online adaptation. (PvfS@Q1-Q3, Q5)
> - We clarified that correctness-aligned proxies improve **evidence reliability**, while target-distribution coverage is a complementary objective. (PvfS@Q4)
> - We expanded the explanations of **TPT and TPS**, and incorporated a suggested related work on feature-statistics alignment. (Lptr@Q1-Q2)

### Discssuions and Feedback

We are grateful that these responses **were positively received**. After reading our rebuttal, Reviewer PvfS **explicitly expressed the willingness to raise the score**. Reviewer tkY9 commented that the additional backbone results **“significantly strengthen”** our benchmark claims. Reviewer Lptr maintained the original **"5: Accept"** score. The Area Chair also noted that **most concerns were addressed in the rebuttal** and that the reviewers found the additional analyses **"satisfying"**.

We will ensure that all rebuttal results are incorporated into the final manuscript, including: **1)** the complete multi-seed statistics and error bars, **2)** additional backbone and ordering/retention analyses, **3)** more careful empirical phrasing, and **4)** expanded TPT/TPS exposition. We will also retain our commitment to **releasing the complete benchmark code and evaluation details**.

We believe that the reviews and additional evidence further reinforce TTABC’s central contribution: an open and systematic foundation for understanding *what is updated in TTA4CLIP, what actually drives adaptation, and which mechanisms are appropriate for different distribution shifts*. We hope that its unified taxonomy, controlled analyses, and practical guidance will support more reliable and interpretable future research in this rapidly growing field.

Once again, thank you for your time and effort. We greatly appreciate your assistance in improving our manuscript!

Best regards,

The Authors
