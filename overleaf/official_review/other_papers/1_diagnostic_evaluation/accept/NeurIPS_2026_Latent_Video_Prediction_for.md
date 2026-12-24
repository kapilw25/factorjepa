# Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence

- Page: https://openreview.net/forum?id=4wUOPsV59s
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Ali J Alrasheed, Aryan Yazdan Parast, Basim Azam, James Bailey, NAVEED AKHTAR

**TLDR:** A controlled multi-axis study of video foundation models shows that latent-prediction pretraining (V-JEPA) yields uniformly more robust world-model representations than pixel-reconstruction or contrastive alternatives.

**abstract:** Self-supervised video models are increasingly framed as world models, yet they
are still evaluated almost entirely on clean video and reported as a final task score,
obscuring how their representations behave under the degraded and ambiguous
conditions a deployed world model must handle. We present the first systematic
study of self-supervised video encoders, analyzing four matched-capacity frontier
learning models that are strong candidates for world-model encoders—V-JEPA 2.1,
V-JEPA 2, VideoPrism, and VideoMAEv2—across five robustness axes relevant to
their deployment as video world models: feature discriminability, corruption robust-
ness, fine-grained discrimination, occlusion robustness, and sensitivity to temporal
direction. We run the study on Something-Something v2 and repeat every axis that
ports on the egocentric EGTEA Gaze+, where the model ordering is unchanged.
Our results reveal a distinct and consistent profile for latent-prediction models
across all five axes. They degrade more gracefully under pixel corruption, preserve
usable class structure rather than mere geometric stability under occlusion, capture
fine-grained physical contact cues without reconstructing pixels, and uniquely
encode the arrow of time. We finally test whether these representation-level differ-
ences matter for downstream world modeling, pairing each frozen encoder with
an identical action-conditioned predictor and planner in a simulated manipulation
environment. Only latent prediction yields near-complete task success, remains
effective under degraded observations, and transfers to a manipulation task for
which the predictor was never trained. Our results provide concrete new evidence
that latent prediction is a promising foundation for robust world modeling.

**review mode:** Double-blind (default; anonymized submission)

**primary area:** computer_vision

**contribution type:** evaluation_methodology_and_metrics

**lay summary:** AI systems that are meant to understand and predict the physical world, called world models, depend on a scene-understanding module, called an encoder, that turns what a camera sees into an internal description. These modules are usually tested on clean, high-quality video, which says little about how they will cope in the real world. A robot camera picks up noise in low light, a person suddenly walks in front of the object being tracked, two actions such as pushing and pulling look almost the same, and the order of events matters. We tested four leading modules under each of these conditions. Those trained to predict missing content in their own internal description, rather than to redraw every pixel, held up best in every test and on two different video collections. When we used each module to control a simulated robot arm, only these models reliably completed the task, including when the camera view was degraded and on a task the robot had not been trained for.

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** Summary. The paper evaluates four frozen video encoders (V-JEPA 2.1, V-JEPA 2, VideoPrism, VideoMAEv2) on SSv2 across five axes: feature discriminability, corruption robustness, fine grained discrimination, occlusion robustness, and temporal direction sensitivity. It finds latent prediction (V-JEPA) models form a consistent, more robust profile, degrading gracefully and uniquely encoding the arrow of time, and that a frozen V-JEPA2 with an attentive probe beats a fine tuned VideoMAE and a supervised TimeSformer under corruption and occlusion.

Strengths. All three reviewers agree the motivation is important and the axes are useful, the writing and visualizations are clear, and the stability versus usability finding transfers beyond this paper as a caution against feature similarity as a robustness metric. The temporal reversal probe is a clean, falsifiable construction.

Weaknesses. The conclusions rest on a single dataset (SSv2), so the world modeling claims would be much stronger with a second domain (robotics, driving, egocentric). The compared models differ in pre training data, scale, and recipe, so the paper shows latent prediction models work better here but does not isolate the objective as the cause. And the evaluation is representation and probing only, with no downstream world modeling task (prediction, planning, control) to show the strengths translate.

What I'd want in the rebuttal, in priority order: add at least one dataset or domain beyond SSv2; soften or better support the causal "latent prediction is the decisive factor" claim, ideally with a more controlled comparison, and move the confounds into the limitations; temper the "single top 1 score" framing of existing evaluations; and give architecture and parameter details for the attentive probe.

**final justification:** - The authors ran the two experiments the reviews asked for rather than promising them. They re-evaluated all models on a second dataset (EGTEA Gaze+, 29 perturbation conditions) and every finding reproduced with the ranking unchanged. They added a fifth model (V-JEPA 1, matched to V-JEPA 2 but with eleven times less pretraining data): more data bought no robustness gain, and the largest-corpus model ranks last, turning the data-scale confound into a measurement pointing to the pretraining objective. They also ran an older SSL baseline (CoCLR, last on every axis), softened the causal wording, moved confounds to Limitations, and gave the attentive-probe details.

- Two of three scores rose to Accept. gxyo cited the second dataset and V-JEPA 1 as resolving the generalization and causal concerns; jKz8 was satisfied on the requested experiments and world-model definition. PeP7 kept a borderline accept, treating the not-fully-isolated objective and absence of a downstream task as acknowledged

## Meta Review, by Area Chair SUe2, Jul 23 2026

**metareview:** Summary. The paper evaluates four frozen video encoders (V-JEPA 2.1, V-JEPA 2, VideoPrism, VideoMAEv2) on SSv2 across five axes: feature discriminability, corruption robustness, fine grained discrimination, occlusion robustness, and temporal direction sensitivity. It finds latent prediction (V-JEPA) models form a consistent, more robust profile, degrading gracefully and uniquely encoding the arrow of time, and that a frozen V-JEPA2 with an attentive probe beats a fine tuned VideoMAE and a supervised TimeSformer under corruption and occlusion.

Strengths. All three reviewers agree the motivation is important and the axes are useful, the writing and visualizations are clear, and the stability versus usability finding transfers beyond this paper as a caution against feature similarity as a robustness metric. The temporal reversal probe is a clean, falsifiable construction.

Weaknesses. The conclusions rest on a single dataset (SSv2), so the world modeling claims would be much stronger with a second domain (robotics, driving, egocentric). The compared models differ in pre training data, scale, and recipe, so the paper shows latent prediction models work better here but does not isolate the objective as the cause. And the evaluation is representation and probing only, with no downstream world modeling task (prediction, planning, control) to show the strengths translate.

What I'd want in the rebuttal, in priority order: add at least one dataset or domain beyond SSv2; soften or better support the causal "latent prediction is the decisive factor" claim, ideally with a more controlled comparison, and move the confounds into the limitations; temper the "single top 1 score" framing of existing evaluations; and give architecture and parameter details for the attentive probe.

**final justification:** - The authors ran the two experiments the reviews asked for rather than promising them. They re-evaluated all models on a second dataset (EGTEA Gaze+, 29 perturbation conditions) and every finding reproduced with the ranking unchanged. They added a fifth model (V-JEPA 1, matched to V-JEPA 2 but with eleven times less pretraining data): more data bought no robustness gain, and the largest-corpus model ranks last, turning the data-scale confound into a measurement pointing to the pretraining objective. They also ran an older SSL baseline (CoCLR, last on every axis), softened the causal wording, moved confounds to Limitations, and gave the attentive-probe details.

- Two of three scores rose to Accept. gxyo cited the second dataset and V-JEPA 1 as resolving the generalization and causal concerns; jKz8 was satisfied on the requested experiments and world-model definition. PeP7 kept a borderline accept, treating the not-fully-isolated objective and absence of a downstream task as acknowledged

### Official Comment, by Authors, Jul 29 2026

**title:** Brief Summary for the AC

**comment:** We thank the AC for a meta-review that made the response easy to prioritise. The reviewers agree the motivation is important and the axes useful, that the stability versus usability finding "transfers beyond this paper", and that the reversal probe is "a clean, falsifiable construction". All four priorities are complete. Full tables are in the per-reviewer responses.

| priority | status |
|---|---|
| 1. A dataset or domain beyond SSv2 | **Completed.** EGTEA Gaze+, all five models, all axes (gxyo) |
| 2. Soften the causal claim, support it, confounds to Limitations | **Completed.** New V-JEPA 1 experiment, wording softened (PeP7) |
| 3. Temper the single top-1 framing | **Completed.** Sentence revised (gxyo) |
| 4. Attentive probe architecture and parameters | **Completed.** Below, with a pointer added to Section 3 |
| Third weakness: no downstream world modeling task | **Scope made explicit.** The paper evaluates the encoder component of world models |

**No priority remains open.** Each is summarised below; the numbers and full tables sit in the response to the reviewer named.

**P1. A dataset beyond SSv2**

- All five models re-evaluated on EGTEA Gaze+, egocentric kitchen activity: 106 classes, 1,653 test clips, the same frozen models, the same probe and the same perturbation code, over 29 conditions.
- Domain, viewpoint, label space and recording setup all differ from SSv2, and the ranking did not change on any axis.
- Clean accuracy, corruption robustness, occlusion robustness, stability versus usability, arrow of time and fine grained discrimination all reproduce, stability versus usability more clearly than on SSv2.
- Full results: response to gxyo. The protocol, the 29 condition suite and the probe code will be released with the camera-ready.

**P2. The causal claim, its support, and the confounds**

- New experiment: V-JEPA 1 added as a fifth model, on both datasets. It matches V-JEPA 2 in architecture, capacity, objective and probe, and saw eleven times less pretraining data. The extra data buys no robustness and no sensitivity to the direction of time, which is consistent with our analysis that the pretraining objective has the highest influence.
- Scale does not order the study either: VideoPrism has by far the largest corpus and places last on every axis.
- V-JEPA 1 and VideoMAEv2 are pretrained on overlapping distributions, so latent prediction against pixel reconstruction is not a comparison across unrelated corpora.
- Already controlled: capacity, probe design, evaluation data and protocol. Pretraining data scale is now measured. Resolution, clip length stay fixed inside the released checkpoints and will be named in the Limitations, which leaves the objective as the most significant difference between the model families.
- Wording softened: "our evaluations establish" becomes "our evaluations are consistent with".
- See full responses to PeP7 and gxyo.

**P3. The single top-1 framing**

- Benchmark variety in video understanding is real; the evaluation conditions are not. The video stays clean and the outcome is a final task score, neither of which shows how a representation behaves under noise, occlusion or reversed time.
- One abstract sentence is revised, with the same correction in the introduction and conclusion. Camera-ready wording: response to gxyo.

**P4. Attentive probe**

- Appendix A.1 gives the protocol and Table 6 the settings; we will add a pointer to both in Section 3.

**The third weakness, no downstream world modeling task**

- We evaluate the encoder, the perceptual component whose latents every downstream predictor and policy consumes, and what it discards cannot be recovered later.
- Our contribution is therefore a framework for choosing that component, not an evaluation of complete world models. We will slightly modify the Abstract and Introduction to make this explicit.
- See full response to gxyo (W3).

The camera-ready differs from the submission only by the added results and these wording changes. Added results further strengthen the original insights.

## Official Review, by Reviewer jKz8, Jun 24 2026

**title:** Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence

**summary:** This paper investigates four latest video world models (V-JEPA 2.1, V-JEPA 2, VideoPrism, and VideoMAEv2). These video world models are verified  on five datasets across benchmark procedure in terms of feature discriminability, corruption robustness, fine-grained discrimination, occlusion robustness, and sensitivity to temporal direction. The clear strategy leads to several findings regarding the multi-purpose tasks in video world models.

**contribution type check:** Yes

**strengths:** - First of all, the evaluation strategy is clearly presented, for example, in Sections 1, 3, and following experimental sections. Moreover, the results validated in this paper are also clearly picked them up in the tables and figures. This paper is well-deserved, organized, and motivated. 

- Visualisation is very good in the paper. For example, its easy to compare 4 video ssl methods + 1 video supervised method across 5 types of benchmarks in Figure 1.

**weaknesses:** - The reviewer believes that a clear definition of world model & relationship between world model and video self-supervised learning would serve a better understanding in the presented paper. Recently, the usage of world models is somewhat becoming diverse and multi-purpose in both visual and textual tasks. So, the description will be helpful for diverse readers.

- According to the papers, the difference between V-JEPA 2 and V-JEPA 2.1 is relatively small than the initially proposed V-JEPA. The reviewer thinks its better way to effectively understand from V-JEPA to V-JEPA 2 & 2.1 as an evaluation and benchmarks track. In other points, are the video ssl methods, VideoPrism & VideoMAE2, also world foundation models? This is not very clear, so it should be further clarified, and this connects to the first comment regarding the definition of world model. 

- For better understanding, the reviewer believes that one or more earlier video ssl methods should be implemented, listed, and evaluated in the empirical study. Could you consider to implement some earlier video ssl methods (e.g., Shuffle & Learn). Even it looks very weak, we can see the great gap and progress in the field of video ssl in the last decade. Not for world video models, we can better understand about video models trained on self-supervised with videos.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** NA - no dataset included

**dataset comments:** This is based on open-source benchmarks and methods.

**limitations:** yes

**questions:** - The reviewer would like to know how did the video ssl methods are selected in terms of model architecture, learning strategy, and trained dataset. This is good policy to effectively conduct such kind of evaluation and benchmarking. In particular, world foundation model is on-the-rise topic, therefore, there is a room to improve the paper itself.

- Here, according to Figure 1, what is the major difference between video sl (w/ TimeSformer) and video ssl (w/ V-JEPA 2 and 2.1) methods? Is it coming from only supervised labels or other points?

**rating:** 5

**confidence:** 3

**paper formatting concerns:** No paper formatting concerns.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** After the rebuttal phase, the authors have thoroughly treated the suggested experiments and addressed the reviewer's comments. Thank you so much, the reviewer leans to further improve the paper rating in the timing. Anyway this is a good direction toward the video ssl & video world model.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for a constructive review, and for finding the evaluation strategy
"clearly presented", the paper "well-deserved, organized, and motivated", and the visualisation
"very good". We ran both experiments the reviewer asked for, and we address each point below in
order.

### W1. A definition of a world model, and its relation to video SSL

We will address this by revising the Introduction slightly to make this framing explicit.

**Definition, and the link to video SSL.** A world model is a learned model of how the world
evolves over time. In this paper we define it as comprising an encoder, which maps video
observations into latent representations, and a predictor, which models the evolution of those
latent states; control systems additionally include a policy for action selection. Modern world
models commonly use self-supervised video encoders as their perceptual component, since learning
world dynamics relies primarily on unlabeled video. The pretraining objective of that encoder is
therefore a central design choice for world modeling, and it is the variable this paper studies.

**What we evaluate, and why the encoder.** Our work intentionally evaluates the encoder in
isolation. The encoder provides the representation on which both the predictor and the policy
operate, and neither has access to the original pixels. Consequently, information not captured
by the encoder cannot be recovered downstream, making representation quality and robustness
fundamental properties of any world model. Our evaluation is therefore designed to guide the selection of
self-supervised video encoders for world modeling by measuring the robustness of the learned
representations.

### W2. The V-JEPA progression, and VideoPrism and VideoMAEv2 

Per se the original authors did not present VideoPrism and VideoMAEv2 as world models.
However, since what we evaluate is the encoder, we selected the three self supervised objectives that are
most common and most promising for a world model encoder, whether or not the exact model is originally presented as a world model. We summarise the relevance of the selected models under the world modelling objectives below.

| objective | model here | prediction target | use in world models |
|---|---|---|---|
| Latent prediction | V-JEPA 1, 2, 2.1 | features of masked regions | V-JEPA 2, LeJEPA, the JEPA line generally |
| Pixel reconstruction | VideoMAEv2 | raw pixels | the Dreamer family, which learns latent dynamics with a pixel reconstruction loss |
| Contrastive plus masked prediction | VideoPrism | instance and text similarity | contrastive objectives are widely used for representation learning and are a natural candidate |

The non world model entries are therefore comparison conditions, present because their objective
is a realistic alternative choice for a world model encoder. 

**On the generational track.** We ran the official V-JEPA 1 checkpoint on both datasets, with the
same probe, clips and conditions as the other models.

| measure | V-JEPA 1 | V-JEPA 2 | V-JEPA 2.1 |
|---|---|---|---|
| SSv2 clean top-1 | 70.3 | 70.1 | 71.8 |
| EGTEA clean top-1 | 64.25 | 74.65 | 79.19 |
| SSv2 reversal cosine (lower means more direction sensitive) | 0.391 | 0.408 | 0.578 |
| SSv2 hard versus easy tier separability | 1.17 | 1.11 | 0.95 |
| EGTEA direction test (chance 50) | 67.8 | 66.0 | 63.1 |

Two things follow, and both support the paper's argument.

**Accuracy and temporal sensitivity do not improve together.** Semantic accuracy rises with each
generation. Sensitivity to the direction of time does not track scale: V-JEPA 1 saw about 2M
pretraining clips against V-JEPA 2's 22M, and the two behave almost identically on the temporal
measures. 

**The advantage of latent prediction holds at every generation**, which is the paper's main
argument. On the EGTEA direction test the weakest V-JEPA model still leads the strongest non-JEPA
model, 63.1 against 60.7.

### W3. An earlier video SSL baseline

We started with the suggested model. **Shuffle and Learn could not be run:** its only
distribution link is a dead personal file share, and no copy exists on the Wayback Machine,
HuggingFace, Zenodo or GitHub, so no pretrained weights are available to evaluate.

We used **CoCLR** (Han, Xie and Zisserman, NeurIPS 2020) instead, which is two generations older
than the models in the paper and has 7.9M parameters against about 305M. The outcome has two
halves and we report both:

| axis | CoCLR result | reading |
|---|---|---|
| Clean accuracy | last, about 8 points below the weakest large model | progress is real |
| Occlusion robustness | last on every paradigm | progress is real |
| Discriminability | last, about 10 points below the weakest large model | progress is real |
| Direction test | 61.75, comparable to VideoPrism at 60.68, above VideoMAEv2 at 56.84 | size and recency do not help here |

CoCLR results will be included in the camera-ready supplementary material as a reference model.

### Q1. How the models were selected

The primary criterion is the pretraining objective. We wanted encoders whose objective is either
already used for world modeling or is a promising candidate, and the three in the table above are
the most common and most promising: latent prediction, contrastive, and pixel reconstruction. For
each objective we took a strong, widely used public model. Two further criteria, both fixed
before the study began:

1. matched capacity and embedding width,
2. a public checkpoint so results can be reproduced.

Appendix A, Table 3 lists the parameters, pretraining data, objective and source of each model.
We will also mention the criteria more explicitly.

### Q2. Figure 1, what separates the supervised TimeSformer from the SSL models

The major difference is both supervision, and the overall training paradigm.

TimeSformer is trained for supervised action recognition. It is initialized from a ViT pretrained with ImageNet labels and then fine-tuned end-to-end on SSv2 using action labels, so its representation is optimized directly for SSv2 classification.

In contrast, V-JEPA 2 and V-JEPA 2.1 are trained using a self-supervised predictive objective on unlabeled video. Their encoders are not optimized for action classification and, in our evaluation, remain completely frozen. Only a lightweight attentive probe is trained on SSv2, allowing us to measure the quality of the learned representation rather than the effect of end-to-end task adaptation.

TimeSformer holds an advantage here since it is a specialist: its parameters have been tuned on the exact
distribution it is tested on. The self supervised encoders are generalists that never received a
single SSv2 gradient with labels. On clean video this is a considerable advantage, and TimeSformer stays
competitive. Under perturbation the advantage disappears: it degrades fastest as corruption
severity grows and falls furthest under the strongest occlusion. Fitting the clean training
distribution closely is what buys the clean accuracy, and it is also what makes the model brittle
once the input moves off that distribution. A frozen general representation gives up some clean
accuracy and keeps more of it when conditions change.

#### Official Comment, by Authors, Aug 03 2026

**comment:** We appreciate your valuable feedback. Your review helped strengthen our paper, and we have completed the additional experiment you suggested. We would appreciate it if you could review our rebuttal and consider increasing your rating.

#### Official Comment, by Reviewer jKz8, Aug 03 2026

**title:** Official Comment by Reviewer jKz8

**comment:** The reviewer appreciates the authors for the comprehensive trial and description. The previous official comment includes whole answers and evaluations in my first comments. Thanks again, and undoubtedly this paper has been improved from the previous revision.

## Official Review, by Reviewer PeP7, Jun 25 2026

**title:** Review: Latent Video Prediction for World Modeling

**summary:** The paper evaluates four frozen ViT-L video encoders (V-JEPA 2.1, V-JEPA 2, VideoPrism, VideoMAEv2) on SSv2 along five axes: feature discriminability, corruption robustness, fine-grained discrimination (pretend versus real actions), occlusion robustness, and sensitivity to the direction of time. The claim is that the latent-prediction models (V-JEPA) behave as a consistent group: they degrade more gradually, keep usable rather than merely geometrically stable features under occlusion, capture fine-grained contact cues without reconstructing pixels, and encode temporal direction. The paper also reports that a frozen V-JEPA2 with an attentive probe beats a fine-tuned VideoMAE and a supervised TimeSformer on corruption and occlusion.

**contribution type check:** Yes

**strengths:** - The stability-versus-usability result is the most useful finding and it transfers to other work. Under severe dropout, VideoPrism keeps cosine similarity around 0.98 while accuracy drops to about 2.7%. This is a clear warning that feature cosine similarity is a misleading robustness metric.
- The arrow-of-time probe (DSCS, measuring antonym-coherent prediction flips under reversal) is a creative and falsifiable construction.
- The rigor signals are good: Wilcoxon tests with p-values, error bars, slope fits with R²>0.82, reported compute (about 1,000 A100-hours), and public models and data, so the results are reproducible.

**weaknesses:** - The study relies on public checkpoints rather than training all models from scratch under a unified setup. Differences in pre-training data scale, distribution, and optimization recipes introduce confounding variables, making it difficult to definitively attribute performance gaps solely to the latent-prediction objective.
- Lack of Downstream Action and Planning Validation. The evaluation is mostly limited to static classification and probing tasks. It lacks direct validation in dynamic, closed-loop tasks (such as reinforcement learning, robotic control, or zero-shot planning) to prove that the observed representation strengths actually translate into effective downstream decision-making.

**ethical concerns:** No or very minor ethics concerns only

**ethical comments:** no

**reproducibility:** Yes

**dataset assessment:** NA - no dataset included

**limitations:** yes

**questions:** see weakness

**rating:** 4

**confidence:** 3

**paper formatting concerns:** no

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Thank you for the detailed rebuttal and added experiments. They address some concerns, so I will maintain my score.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for a precise reading, and in particular for identifying the stability
versus usability result as "the most useful finding" that "transfers to other work", for calling
the arrow of time probe "a creative and falsifiable construction", and for noting the rigor
signals. We address the two weaknesses below in order.

--- 

### W1. Public checkpoints and confounded comparison

**We ran a new experiment that addresses the data scale confound.** We added **V-JEPA 1** as a
fifth model on both datasets. It shares architecture, capacity, objective and probe with
V-JEPA 2 and saw eleven times less pretraining data. If the data scale were driving the results, the two models should
separate, but they do not.

| SSv2 | V-JEPA 1 | V-JEPA 2 |
|---|---|---|
| Pretraining clips | about 2M | 22M |
| Clean top-1 | 70.3 | 70.1 |
| Corruption retention | 0.881 | 0.793 |
| Occlusion retention | 0.707 | 0.631 |
| Reversal cosine (lower means more direction sensitive) | 0.391 | 0.408 |
| Hard versus easy tier separability | 1.17 | 1.11 |

What the two models share is the pretraining objective, and this experiment shows that eleven
times more data yields no gain in robustness or in sensitivity to the direction of time. 

**Data scale does not order the models across the study either.** VideoPrism is pretrained on
by far the largest corpus of the five, 36M captioned clips together with 582M clips carrying
noisy parallel text. It nonetheless
places last of the five on clean accuracy, corruption robustness, occlusion robustness and
discriminability. The two ends of the data range therefore contradict a scale explanation:
the largest corpus performs worst, and an eleven times reduction costs nothing.

**On distribution.** The corpora overlap substantially where it matters most. V-JEPA 1,
V-JEPA 2 and VideoMAEv2 are all pretrained on sources that include Kinetics and SSv2, so the
comparison that carries most of the paper's argument, latent prediction against pixel
reconstruction at matched ViT-L capacity, is made between models drawing on overlapping
distributions.

**On optimization recipes.** Every checkpoint is the original authors' own released model,
tuned through their own ablations and reported as their best configuration. 

What remains controlled by our construction:

| factor | status |
|---|---|
| Model capacity | Controlled. All five models are ViT-L, about 305M parameters, embedding width 1024 |
| Readout | Controlled. One probe design for all, searched per model |
| Evaluation data and protocol | Controlled. Identical clips, identical perturbations |
| Pretraining data scale | Measured, as above |
| Resolution, clip length, distillation | Fixed inside the released checkpoint. Stated in the Limitations |

We read this as evidence pointing to the
objective rather than as proof of it, and we will soften the wording accordingly and state the
factors that remain uncontrolled in the Limitations.

### W2. Downstream action or planning validation

Our intended framing is the use of self-supervised video models as the perceptual component of modern world models. A world model consists of an **encoder**, which maps video observations into latent representations, and a **predictor**, which models their evolution over time; control systems additionally include a **policy** for action selection. 

Our work intentionally isolates the encoder, since it provides the representation on which all downstream components operate. Information not captured by the encoder cannot be recovered downstream, making representation robustness a critical property for world modeling. Accordingly, our contribution is to guide the selection of self-supervised video encoders for world models, rather than to evaluate complete world-model systems.

We will revise the Abstract and Introduction slightly to make this scope explicit. Evaluation in reinforcement learning, robotic control, or closed-loop planning depends jointly on the encoder, predictor, and policy, and is therefore beyond the scope of this work. As future work, the robustness axes introduced here can be naturally extended to evaluate complete encoder-predictor systems and to study how representation degradation relates to downstream decision-making, and we thank the reviewer for pointing this out.

--- 

### Both highlighted findings reproduce on a second dataset

We also evaluated all models on EGTEA Gaze+, an egocentric physical interaction dataset, using
the same frozen models, the same probe and the same perturbation code. The two results the
reviewer highlighted both reproduce.

**Stability versus usability.** VideoPrism again holds the most stable features of all models
and again loses the most accuracy: under the strongest patch dropout it retains 4.2% top-1 while
V-JEPA 2.1 retains 61.1%.

**Arrow of time.** Every model lands within about 0.10 of its SSv2 reversal cosine, on a
different domain and label space.

| model | EGTEA | SSv2 |
|---|---|---|
| V-JEPA 2 | 0.366 | 0.408 |
| V-JEPA 1 (new) | 0.367 | 0.391 |
| V-JEPA 2.1 | 0.482 | 0.578 |
| VideoMAEv2 | 0.565 | 0.624 |
| VideoPrism | 0.851 | 0.848 |

Both results, on both datasets will appear in the camera-ready.

#### Official Comment, by Reviewer PeP7, Jul 31 2026

**title:** Response to author

**comment:** Thank you for the detailed rebuttal and added experiments. They address some concerns, so I will maintain my score.

## Official Review, by Reviewer gxyo, Jun 25 2026

**title:** Overall the domain could use such a benchmark, but the validity of it can improve mainly by another dataset / domain to be proved on.

**summary:** The paper evaluates video SSL models as possible world-model representations. It compares V-JEPA 2.1, V-JEPA 2, VideoPrism, and VideoMAEv2 on SSv2 dataset across a few axes: clean feature discriminability, corruption robustness, pretend-vs-real action discrimination, occlusion robustness, and temporal direction sensitivity. The main finding is that JEPA style latent prediction gives a stronger, more robust profile than the alternatives, especially under corruptions and occlusions, and also shows better behavior under video reversal.

I lean accept because the paper is useful, clear, and asks the right evaluation question. However, I would not score it higher because the claims about world modeling and about latent prediction as the decisive factor are stronger than the evidence supports, in addition to the fact that there is only one dataset.

**contribution type check:** Yes

**strengths:** 1. The motivation is clear and important. Clean top-1 accuracy (and similar-spirit metrics) are not enough to understand whether video representations are useful in more realistic settings, where noise / occlusion and similar phenomenon may occur.

2. The paper is easy to follow. It is written clearly, the figures are readable, and the experimental structure is well organized.

3. The evaluation covers several useful axes beyond standard classification accuracy, including corruption, occlusion, fine-grained physical contact cues, and temporal reversal.

4. The “stable features are not necessarily useful features” point is interesting and well supported. The paper shows that high feature similarity under perturbation does not necessarily mean the representation still supports correct decisions.

5. The temporal reversal result is particularly interesting. Reversing a video keeps the same frames but changes the event direction, so the fact that V-JEPA changes predictions more coherently suggests it captures temporal direction better than the other models.

**weaknesses:** 1. The paper overstates the claim that the field mostly evaluates world models using a single top-1 score on clean benchmarks. This is too simplified. There are already multiple metrics and benchmarks in video understanding, retrieval, localization, QA, anticipation, etc. That said, I agree that current evaluations are still not sufficient for world-model claims, and the proposed robustness axes are useful.

2. The causal claim about latent prediction is too strong. The models differ not only in objective, but also in pretraining data, scale, implementation details, and checkpoint choices. The results support that these V-JEPA models work better in this evaluation, but they do not fully isolate the pretraining objective as the cause. I realize this may be too resource intensive to really isolate the differences (because it means to pretrain those), but this should at least be more clear and added to the limitations.

3. The “world model” framing is stronger than what the experiments prove. The paper evaluates robustness and representation quality on SSv2, but not actual downstream world-modeling tasks such as prediction, planning, control, or interaction.

4. Perhaps the most important one: The evaluation is based on a single main dataset: SSv2 is a good choice for temporal action understanding, but the conclusions would be stronger with another domain, such as robotics, driving, or physical interaction data.

5. Minor: “Stable features are not the same as usable features for these model” should be “these models.” row 45.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** NA - no dataset included

**limitations:** The paper includes a limitations section, but it is too narrow. It mainly mentions adversarial robustness. The authors should also discuss the single-dataset setup, lack of downstream world-modeling tasks, differences between public checkpoints, possible metric sensitivity, and the fact that the experiments do not fully isolate the pretraining objective.

**questions:** 1. Can the authors soften or better support the claim that current practice reduces evaluation to a single clean top-1 score? A more balanced discussion of existing video metrics would make the motivation more accurate. Or simply do not claim that is the only metric.

2. Can the authors add another dataset or domain beyond SSv2? Similar trends on robotics, driving, egocentric video, or another physical-interaction benchmark would make the world-modeling claims much stronger. I realize this may be too much to ask, so for now i still give a weak accept. However, if a dataset were to be added with similar results, I would update to accept. At least this should be added to limitations.

3. Can the authors better separate “latent prediction is better” from confounds such as data, scale, architecture details, and training recipe? A controlled ablation would improve the paper (however, not realistic), but even clearer wording would help. This should probably be added to the limitations.

4. Can the authors provide more details on the attentive probe, including architecture and parameter count? This matters because “frozen backbone + attentive probe” is not the same as a simple linear probe.

**rating:** 5

**confidence:** 3

**paper formatting concerns:** no

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The rebuttal addressed my main concerns.

* The addition of a second dataset strengthens the paper and shows the findings generalize beyond SSv2.
* The new V-JEPA 1 experiments also add value.

Some limitations remain, such as that the pretraining objective is not fully isolated, but these are now acknowledged.

Hence, I am updating my recommendation to Accept.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for their careful and constructive feedback. We appreciate their positive assessment of the paper's motivation, clarity, experimental organization, and figures, as well as their recognition of the stability-versus-usability analysis and the temporal reversal findings. We address all the reviewer's concerns below, following the original numbering.

Two new experiments were run for this response:

* **A second dataset, EGTEA Gaze+**, an egocentric physical interaction dataset, as the reviewer
  requested. The findings remain consistent with those obtained on SSv2 across all applicable
  evaluation axes (W4, Q2).
* **A fifth model, V-JEPA 1**, on both datasets, which turns the pretraining data confound
  into a measurement rather than an argument (W2, Q3).

### W1 and Q1. The framing of current evaluation practice

Video understanding does have retrieval, localisation, question answering and anticipation benchmarks, and we do not dispute
that. The point we wanted to make is about evaluation *conditions* rather than benchmark
variety: across those benchmarks the video is clean, and the outcome is reported as a final task
score. When these models are used inside world models, the reported result is usually whether
the system reached its goal. Neither shows how the representation behaves under noise, occlusion
or reversed time.

We thank the reviewer for raising this point. We will reframe the claim in camera-ready by changing the abstract sentence
to: "yet they are still evaluated almost entirely on clean video, and reported as a final
task score, which does not show how their representations behave under the degraded and
ambiguous conditions a deployed world model has to handle." Similar minor edits to the introduction and conclusion will also be applied where we will also mention video metrics for a better context.

### W2 and Q3. Separating the objective from data, scale and recipe

**We ran a new experiment that addresses this concern.** We added **V-JEPA 1** as a
fifth model on both datasets. It shares architecture, capacity, objective and probe with
V-JEPA 2 and saw eleven times less pretraining data, which makes it the closest test of data
scale that public checkpoints allow. If data scale were driving our results, the two models
should separate. They do not.

| SSv2 | V-JEPA 1 | V-JEPA 2 |
|---|---|---|
| Pretraining clips | about 2M | 22M |
| Clean top-1 | 70.3 | 70.1 |
| Corruption retention | 0.881 | 0.793 |
| Occlusion retention | 0.707 | 0.631 |
| Reversal cosine (lower means more direction sensitive) | 0.391 | 0.408 |
| Hard versus easy tier separability | 1.17 | 1.11 |

What the two models share is the pretraining objective, and this experiment shows that more data yields no gain in robustness. 


The other confounds that the paper already addresses:

| factor | status |
|---|---|
| Model scale | Controlled. All five models are ViT-L, about 305M parameters, embedding width 1024 |
| Probe implementation | Controlled. One probe design for all models, searched per model so no model is penalised |
| Evaluation data and protocol | Controlled. Identical clips, identical perturbations |
| Pretraining data | Measured, as above |
| Checkpoint choice | Fixed and documented. Official public release of each model, at its released input setting |


As the reviewer notes, a fully controlled comparison is not realistic, since it would require
pretraining every model from scratch under a shared compute budget. The factors that remain fixed
inside the released checkpoints, namely input resolution, clip length and distillation, will be
stated in the Limitations, and we will still soften the claims, e.g., "our evaluations establish" to "our evaluations are
consistent with".

### W3. The scope of the world model argument

We thank the reviewer for this thoughtful comment. Our intended framing is directed at the use of self-supervised video models as the perceptual component of modern world models. These models consists of two main components: an encoder, which transforms video observations into latent representations, and a predictor, which models the evolution of those latent states over time. Our work focuses on isolating the encoder, as it provides the representation on which the predictor operates. Since the predictor receives only latent representations rather than pixels, information not captured by the encoder cannot be recovered downstream. Consequently, the robustness and quality of the learned representation are critical properties for any world model built upon it.

Our scope mainly covers isolating and evaluating the encoder. We will make this more explicit and clarify that our contribution focuses on self-supervised video encoders used within world models, rather than end-to-end world models.

The reviewer's comment inspires a natural direction for future work. The robustness axes introduced here are defined at the representation level and can be naturally extended to evaluate complete encoder–predictor systems in closed-loop settings. We will identify this as an important direction for future research. We are grateful to the reviewer for this inspiration.

### W4 and Q2. A second dataset

We have now also evaluated all models on **EGTEA Gaze+**, egocentric kitchen activity, which is the physical
interaction domain, as suggested by the reviewer : 106 action classes, 8,299 training clips, a balanced test
set of 1,653 clips, the same frozen models, the same probe and the same perturbation code as
the paper, over 29 conditions - 6 corruptions, 3 occlusion types and time reversal, each at three
severities.

The results on EGTEA Gaze+ are shown below, which are consistent with the findings reported on SSv2. We first provide an intuitive summary, then the quantitative results.

| finding in the paper | result on EGTEA Gaze+ |
|---|---|
| Model ranking on clean video | same order as on SSv2 |
| Corruption robustness | same order, V-JEPA 2.1 best |
| Occlusion robustness | same order, V-JEPA 2.1 best |
| Stable features are not usable features | reproduced, more clearly than on SSv2 |
| Arrow of time | reproduced, values very close to SSv2 |
| Fine grained discrimination | reproduced, under a stricter test |

| model | clean top-1 | corruption top-1 at severity 5 | occlusion retention | reversal cosine (EGTEA / SSv2) |
|---|---|---|---|---|
| V-JEPA 2.1 | 79.19 | 62.9 | 0.905 | 0.482 / 0.578 |
| V-JEPA 2 | 74.65 | 56.6 | 0.843 | 0.366 / 0.408 |
| V-JEPA 1 (new) | 64.25 | 48.9 | 0.774 | 0.367 / 0.391 |
| VideoMAEv2 | 53.96 | 37.0 | 0.759 | 0.565 / 0.624 |
| VideoPrism | 34.06 | 14.9 | 0.649 | 0.851 / 0.848 |

**Stability versus usability.** VideoPrism again holds the most stable features of all models
and again loses the most accuracy. Under the strongest patch dropout it retains 4.2% top-1,
while V-JEPA 2.1 retains 61.1%.

**Arrow of time.** Every model lands within about 0.10 of its SSv2 value, on a different domain
and label space.

**Fine grained discrimination, under a tighter control.** EGTEA has no pretend versus real
subset, so we built a stricter test. We selected 17 class pairs sharing an object but taking
opposite verbs, for example open fridge versus close fridge, and take plate versus put plate.
Object, scene and frame content are held constant, so the discriminating cue is the direction of
time. Chance is 50%.

| model | direction test accuracy (chance 50) |
|---|---|
| V-JEPA 1 | 67.8 |
| V-JEPA 2 | 66.0 |
| V-JEPA 2.1 | 63.1 |
| VideoPrism | 60.7 |
| VideoMAEv2 | 56.8 |

All three V-JEPA models lead, and the pixel reconstruction model sits closest to chance.

The domain, camera viewpoint, label space and recording conditions all differ from SSv2, and the
models ranking did not change on any axis. The stability and usability finding became clearer
on EGTEA Gaze+, which is consistent with the pattern not being specific to one benchmark. These
results will be included with the camera-ready paper.

### Q4. Attentive probe details

| item | value |
|---|---|
| Depth | 2 |
| Heads | 8 |
| MLP ratio | 2.0 |
| Embedding width | 1024 |
| Parameters | about 15.9M, close to 5% of the frozen backbone |
| Identical for every models | yes |

Appendix A.1 gives the training protocol and Table 6 in Appendix E.1 lists the settings.
To make this easier to locate, we will add a reference to the Appendix in Section 3 in the camera-ready.


### Limitations

The camera-ready Limitations section will name each point raised, accounting for the new results and analysis provided here. We thank the reviewer for the pointers.

### W5. Minor

Typo at line 45 will be corrected to "these models".  We will carefully proof-read the camera-ready for any other typos. Thank you.

#### Official Comment, by Reviewer gxyo, Jul 31 2026

**title:** Addressed my main concerns

**comment:** The rebuttal addressed my main concerns.

* The addition of a second dataset strengthens the paper and shows the findings generalize beyond SSv2.
* The new V-JEPA 1 experiments also add value.

Some limitations remain, such as that the pretraining objective is not fully isolated, but these are now acknowledged.

Hence, I am updating my recommendation to Accept.

## Official Comment, by Authors, Aug 04 2026

**title:** Concluding Remark

**comment:** We again thank the AC for helping us prioritize the rebuttal. We are also grateful to the reviewers for their constructive feedback, acknowledging the improvements in our rebuttal, and unanimously recommending acceptance. We also believe our contribution is highly timely and can significantly help shape the research direction of world models. Our rigorous evaluations provide new intriguing insights that are currently of high interest to the community. The results added in the rebuttal have further strengthened our original insights. We will carefully incorporate those results in the camera-ready as well.
