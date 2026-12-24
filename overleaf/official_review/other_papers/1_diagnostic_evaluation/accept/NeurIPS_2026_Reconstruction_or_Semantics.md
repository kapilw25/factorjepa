# Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models

- Page: https://openreview.net/forum?id=qHPOtzwRVy
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY-SA 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Nilaksh, Saurav Jha, Artem Zholus, Sarath Chandar

**TLDR:** Semantic latent spaces (V-JEPA 2.1, Web-DINO, SigLIP 2) outperform reconstruction-aligned VAE latents for action-conditioned latent diffusion world models on policy-relevant metrics, and are competitive on pixel fidelity metrics.

**abstract:** World model-based policy evaluation is a practical proxy for testing real-world robot control by rolling out candidate actions in action-conditioned video diffusion models. As these models increasingly adopt latent diffusion modeling (LDM), choosing the *right latent space* becomes critical. While the status quo uses autoencoding latent spaces like VAEs that are primarily trained for pixel *reconstruction*, recent work suggests benefits from pretrained  encoders with representation-aligned *semantic* latent spaces. We systematically evaluate these latent spaces for action-conditioned LDM by comparing six reconstruction and semantic encoders to train world model variants under a fixed protocol on BridgeV2 dataset, and show effective world model training in high-dimensional representation spaces with and without dimension compression. We then propose three axes to assess robotic world model performance: visual fidelity, planning and downstream policy performance, and latent representation quality. Our results show visual fidelity alone is insufficient for world model selection. While reconstruction encoders like VAE and Cosmos achieve strong pixel-level scores,  semantic encoders such as V-JEPA 2.1 (strongest overall on policy), Web-DINO, and SigLIP 2 generally excel across the other two axes at all model scales. Our study advocates semantic latent space as stronger foundation for policy-relevant robotics diffusion world models.

**review mode:** Double-blind (default; anonymized submission)

**code URL:** https://github.com/chandar-lab/semantic-wm

**primary area:** deep_learning

**contribution type:** evaluation_methodology_and_metrics

**lay summary:** Action conditioned world models are a kind of neural networks that let us predict what the future would look like given the present (and history) and the current action. These models are especially useful for robotics since they can effectively replace expensive robots for the purpose of evaluating control policies or even to learn policies in simulation. Recently latent diffusion is being increasingly used to learn these models due to its modeling capabilities, however the choice of this latent space has not been thoroughly evaluated. There are two main families of latents, those that were trained with just reconstructing back to images as the main objective, and those that were trained to capture semantic information about these images. In our work we trained world models on many representative latent spaces from both families and showed clear trends across them. The results suggested that semantic spaces are often better for robotics specific tasks and metrics.

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** This paper does not introduce a dataset but presents a study on the key question for robotics world models if action-conditioned latent diffusion models should operate in reconstruction-oriented latent spaces or semantic representation spaces. The experiments are conducted on a controlled setup for comparing six pretrained encoders while maintaining the rest of parts fixed. Then, the paper evaluates results on three complementary axes: 1) visual fidelity of predicted rollouts; 2) planning performance; 3) latent representation quality.

Reviewers highlight the insights of which latent spaces tend to work best on what task, which is very timely and relevant for the community

On the strengths, reviewers agree on the paper addressing an important and timely question for robotic world modeling. At the same time, they praise the controlled and comprehensive experimental design yielding clear and actionable empirical findings. They also seem to convey the paper is well written, well organized and reproducible. 

At the same time, reviewers raised two main concerns. First, regarding the fairness of the encoder comparison: The encoders differ not only in their learning objective, but also in latent dimensionality, architecture, pretraining datasets, use of image versus video data, and adaptation components. Reviewers do have a large number of questions that need to be addressed in that regard. 
Second, regarding the baselines and the analysis. 

In the light of these reviews, there are many points that need to be addressed during the rebuttal

**final justification:** Overall, the reviewers agree that this is a well-executed paper addressing a timely and relevant research question. All but one reviewer have maintained or increased their positive scores. The main remaining concern is that the experiments do not appear to provide definitive insights into this important research question. Nevertheless, the other reviewers acknowledge this limitation and suggest that it should be clearly discussed in the paper rather than treated as grounds for rejection.

The authors are therefore requested to carefully incorporate the relevant answers in the rebuttal into the camera-ready version, particularly the additional discussion and limitations identified during the review process.

## Meta Review, by Area Chair i8sz, Jul 22 2026

**metareview:** This paper does not introduce a dataset but presents a study on the key question for robotics world models if action-conditioned latent diffusion models should operate in reconstruction-oriented latent spaces or semantic representation spaces. The experiments are conducted on a controlled setup for comparing six pretrained encoders while maintaining the rest of parts fixed. Then, the paper evaluates results on three complementary axes: 1) visual fidelity of predicted rollouts; 2) planning performance; 3) latent representation quality.

Reviewers highlight the insights of which latent spaces tend to work best on what task, which is very timely and relevant for the community

On the strengths, reviewers agree on the paper addressing an important and timely question for robotic world modeling. At the same time, they praise the controlled and comprehensive experimental design yielding clear and actionable empirical findings. They also seem to convey the paper is well written, well organized and reproducible. 

At the same time, reviewers raised two main concerns. First, regarding the fairness of the encoder comparison: The encoders differ not only in their learning objective, but also in latent dimensionality, architecture, pretraining datasets, use of image versus video data, and adaptation components. Reviewers do have a large number of questions that need to be addressed in that regard. 
Second, regarding the baselines and the analysis. 

In the light of these reviews, there are many points that need to be addressed during the rebuttal

**final justification:** Overall, the reviewers agree that this is a well-executed paper addressing a timely and relevant research question. All but one reviewer have maintained or increased their positive scores. The main remaining concern is that the experiments do not appear to provide definitive insights into this important research question. Nevertheless, the other reviewers acknowledge this limitation and suggest that it should be clearly discussed in the paper rather than treated as grounds for rejection.

The authors are therefore requested to carefully incorporate the relevant answers in the rebuttal into the camera-ready version, particularly the additional discussion and limitations identified during the review process.

### Official Comment, by Authors, Jul 31 2026

**title:** Brief Summary of the Rebuttals

**comment:** We thank the AC for the clear summary and the reviewers for their reviews. We would like to highlight some of the strengths *emphasized by most of the reviewers*: that our work is a thorough study of a timely problem in robotics, that we did well controlled evaluations and proposed relevant metrics, and that our findings are clear and useful. The reviewer `u6RR` also raised the score after our rebuttal and stated our work is valuable to the NeurIPS community.

We have done our best to address the two main concerns identified in the meta-review in detail, along with the other questions, as part of our rebuttal response to the respective reviewers. We await any further questions or requests for clarifications. 


## Fairness and Confounds

**`R1RD` raised the concern that shared/pretrained DiT weights could confound the latent-space comparison.** : We clarify that this confound is absent as we use a newly initialized DiT trained from scratch for every encoder latent space, with no shared, pretrained, or transferred transition weights. (Addressed to `R1RD` in `[W3/Q2]`).

**`GG6m` raised a fairness concern: different dimensionality, presence of DDT heads, adapters, IDM capacity, and decoder training objectives may bias the comparison.** :  We explain that adapter and DDT variants are never combined; DDT only changes shallow input/output projection, with no improvement on their own; IDMs share the same Transformer and differ only in the input projection, with very little difference in parameter count; native semantic models outperform BridgeV2 adapters yet preserve the main trend; and reconstruction ceilings show that SSIM/LPIPS evaluation does not intrinsically favor semantic decoders. (Addressed to `GG6m` in `[W1a, W1b, W3, W4]`).

**`u6RR` and `M9xJ` raised the concern that pretraining data/modality may be an uncontrolled factor.** : We clarify that all encoders are applied framewise, and the observed trend is not explained by video pretraining alone: Web-DINO and SigLIP 2 are not video encoders but still follow the semantic-family advantage, while Cosmos is physical-AI/reconstruction-oriented and does not dominate. We will add a main-paper table documenting pretraining objective, modality, and corpus. (Addressed to `u6RR` in `[W2/Q3]` and to `M9xJ` in `[W3]`).

## Baselines and Analysis

**`R1RD` raised the concern that the policy evaluation may be small and statistically unstable.** : We clarify that “20” denotes tasks, not total episodes: the in-doman evaluation is 20 tasks × 8 rollouts = 160 rollouts/model, and each OOD setting is 10 tasks × 8 rollouts = 80 rollouts/model. We also summarize paired-bootstrap/sign-flip tests showing significant semantic-family gains on ID success, OOD success, and CEM controllability. (Addressed to `R1RD` in `[W2, Q1]`).

**`u6RR` raised the concern that stronger end-to-end or Dreamer-style baselines may be missing.** :  We explain that such systems answer a different question: “which jointly optimized world-modeling system performs best?”, whereas our study isolates “which frozen latent best supports world modelling for robotics tasks.” We will add this distinction to related work. (Addressed to `u6RR` in `[W1]`).

### Official Comment, by Authors, Aug 04 2026

**title:** Final Summary of Post-Rebuttal Discussion

**comment:** Dear Meta-Reviewer,

As the discussion period concludes, we would first like to express our sincere gratitude to all five reviewers for engaging in a constructive and insightful discussion with us. Below is a brief summary of the post-rebuttal outcomes:

1. Reviewer `R1RD` expressed satisfaction with our statistical tests and said it resolves their concerns about evaluation reliability.

2. `u6RR` raised their score and expressed that the paper is well executed, focusing on a very relevant question in the field, and is valuable to the NeurIPS community.

3. Reviewers `M9xJ` and `NS4x` stated that the rebuttals have addressed their concerns and the propose minor revisions will make the paper stronger. 

4. Reviewer `GG6m` said that the rebuttal provides important clarifications. They further ask clarifications on two points, which we summarize below:

**Distinction between "pretrained semantic encoders" and "semantic latent spaces"** : We clarify that the latent spaces are induced by freezing pretrained encoders, and as such are a practical object of study. Comparing *semantic pretraining objective in isolation* would require *pretraining all the encoders* themselves, which would be out of the scope of our study, as well render it incomparable to all other body of works based on using semantic encoders for diffusion.

Further, we have shown that the proposed confounds, DDT head and adapters, are *not a source of performance improvement by themselves*. They take very little compute and even degrade performance with reconstruction spaces. We have also provided sources to justify why these additions are essential for diffusion modelling in very high dimension semantic spaces, and without using them the performance degrades, as pointed out by `GG6m` themselves in their citation to "Nano World Models". 

**Visual Quality on BridgeV2**. We clarify that although our reported SSIM and LPIPS numbers are lower than WorldGym's, the comparison needs more nuance as our sampling training strategy differs, and we have only about half the number of gradient updates compared to them. 

Moreover, our PSNR, LPIPS and SSIM values *closely align with broader BridgeV2 literature* like RoboAlign-R1. We also point out that our study is a controlled comparison within our models.

We sincerely thank all reviewers once again for their valuable time and dedication.

## Official Review, by Reviewer GG6m, Jun 25 2026

**title:** Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models

**summary:** This paper compares action-conditioned video models trained in reconstruction-based latent spaces to those trained in semantic latent spaces, quantifying their visual fidelity, planning and policy evaluation consistency, and latent representation quality. The video models are trained on the Bridge dataset with six encoders, spanning both axes of the latent space. The paper demonstrates that semantic encoders, such as V-JEPA, Web-DINO, and SigLIP, outperform reconstruction encoders, such as VAE and Cosmos, in planning and policy evaluation alignment and latent representation quality, although they underperform reconstruction-based encoders in visual fidelity.

**contribution type check:** Yes

**strengths:** - The paper evaluates reconstruction encoders and semantic encoders across a broad range of questions.
- The paper provides valuable visualization of the models’ performance on the Bridge dataset, which aids understanding.
- The paper considers valuable downstream applications of video world models, to identify task-aligned design choices.

**weaknesses:** - Confounding variables: The paper does not control for confounding variables that could compromise its findings. For example, the 10 million additional parameters from the DDT head (although relatively few) could improve adaptation of the latent space to the video generation task, potentially undermining the validity of the results. Moreover, the dimension of the latents could confound the evaluation results. The semantic encoders map to high-dimensional latent spaces unlike the representation encoders, which could influence the performance of the video models. Additionally, the semantic encoders rely on adapters trained on the BridgeV2 dataset (the target dataset), potentially giving these encoders an edge over reconstruction encoders, which were not specifically trained on BridgeV2.
- Policy-in-the-loop performance: The paper assesses the physical correctness of generated trajectories and alignment of policy rollouts using VLMs; however, VLMs typically hallucinate in these tasks, which could undermine the significance of the evaluation results. Relevant prior work [1] generally do not rely on VLMs for higher-fidelity results.
- Action recoverability: The paper trains an inverse dynamics model (IDM) to estimate actions from a window of encoded latent frames and demonstrates that semantic encoders outperform reconstruction encoders. However, the effects of potential confounding variables are not carefully studied. Semantic encoders require IDMs with more parameters, which could influence the evaluation results. It seems that the paper does not provide any information on the size of the IDMs. Additionally, the semantic latent space is of significantly higher dimensionality, which influences the total dimension of input features. For example, V-JEPA has a latent dimension of 1024 compared to VA-VAE and Cosmos, which have dimensionalities of 32 and 16, respectively. It would be valuable to report the total input dimension for each IDM. Higher-dimensional latent spaces might preserve action distinctiveness, regardless of the latent training paradigm.
- Visual fidelity: The findings on visual fidelity are potentially misleading due to the presence of confounding effects. The semantic decoders were trained to optimize the SSIM and LPIPS objective functions, unlike the reconstruction encoders. The paper uses these metrics to evaluate all models, which essentially favors the semantic encoders. Consequently, the findings might not be due to the underlying structure of the different latent spaces. Further, the paper does not report PSNR in Table 3, although it is provided in the Appendix. Reporting these scores would be helpful. The PSNR, SSIM and LPIPS values are significantly lower than those of prior work [2]. It would be helpful to validate the perceptual scores.
- Appendix: Many important results in the Appendix are not provided in the main text. The paper relies heavily on cross-references to bridge the gap, which degrades the readability of the paper.
- Typo: “adapt” in Line 46, Page 2, might be “adopt”.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The code provides the training and evaluation code.

**dataset assessment:** NA - no dataset included

**limitations:** yes

**questions:** Please see the Weaknesses section.

**rating:** 3

**confidence:** 4

**paper formatting concerns:** n/a

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The authors' rebuttal was helpful. However, it does not address the fundamental concerns on the main claims made by the paper. Although the paper's title is "Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models?", the experiments do not seem to provide definitive insights to this critical research question, e.g., is it the reconstruction-aligned or the semantic-aligned loss function, and does reconstruction-aligned or the semantic-aligned encoders dominate across different levels of training data diversity, latent-space dimensionality, etc? As noted in the rebuttal, this submission successfully demonstrates that pretrained encoders achieve different levels of performance in video generation and planning, with differing prediction/planning accuracy based on implementation. However, the experiments do not isolate the foundational features of effective latent spaces; therefore, the paper does not address the central research questions. Despite this misalignment, the experiments and findings are still useful.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for the careful reading and constructive feedback. The main concern is the presence of multiple possible confounding factors, which we address below. Our experiments already include controls: native and compressed semantic spaces, a dimension-matched $d=16$ ablation, identical DiT backbones, reconstruction ceilings, native-space probes, and family-level statistical tests. 

## [W1a] DDT Head and Latent Dimensionality

We would like to clarify that DDT head and adapter variants are never used in tandem - it is one or the other trick aimed at improving the diffusibility of the semantic latents. Next, native semantic models do not use a deeper or wider transition backbone. The 24-layer DiT, hidden width, attention, token count, and action-conditioning are unchanged; only the shallow input/output maps change. At DiT-L, reconstruction and adapter variants use ~$910.0$M parameters, while native semantic variants use ~$921.5$M parameters. Thus, the head adds only $\approx 1.3$% parameters and $\approx 0.7$% compute, without changing backbone capacity.

The head is also **not a generic source of improvement**. RAE [1] ablations show that applying the DDT head to low-dimensional SD-VAE latents worsens FID from $7.13$ to $11.70$, despite extra compute, and matched high-dimensional raw-pixel representations remain worse than pretrained semantic features.

The $d=96$ (adapter) models do **not** use the DDT head and have essentially the same DiT parameter count and compute as reconstruction variants. Yet the DiT-S consensus success rate of the weakest encoder (Web-DINO), is 0.3 which is higher than the strongest reconstruction model, 0.244. Web-DINO’s one-step CEM error 0.090, is also below the best reconstruction result, $0.097$.

**Latent dimensionality.** Our claim is that encoder-defined semantic spaces, as deployed, provide better latent interfaces for this world-modeling protocol. We do not claim the pretraining loss is the only changing variable. Native **dimensionality is a real design property of semantic encoders** and therefore relevant to the practical question studied in the paper. The results also rule out “more dimensions is always better.” The Web-DINO sweep over $d \in \{16,64,96,256,1024\}$ is non-monotonic: $d=96$ performs best overall, while $d=256$ and native $D=1024$ are worse on several metrics. We will state this scope explicitly.


## [W1b] BridgeV2 Adapter Training

The BridgeV2 adapter learns only an unsupervised compression/decoding interface from frozen semantic features. The pixel branch is trained from detached adapter latents, so LPIPS/MS-SSIM loss does not update either the semantic encoder or the adapter representation used by the DiT. 

Target-domain adapter training **does not explain the semantic-family advantage**:

1. Native semantic models bypass the adapter in the transition model and still achieve the strongest native-space CEM, IDM, success-probe, and policy results.
2. IDM evaluations operate directly on native encoder features and never use the adapter.
3. Adapter compression is not uniformly beneficial: it can reduce CEM controllability, PCK coverage, and OOD robustness even when decoding or policy success improves.
4. Semantic encoder-decoder paths have lower PSNR/SSIM/LPIPS reconstruction ceilings than SD3 VAE, as shown in [W4].

The semantic features also come from large generic pretraining before BridgeV2 adapter training: V-JEPA 2.1 uses about $142$M images, Web-DINO uses MC-2B with roughly $2$B images, and SigLIP 2 uses WebLI-scale data with about $10$B images and $12$B text annotations, with training over $40$B examples. BridgeV2 learns a compact interface to these frozen representations; **it is not the source of the semantic features**. We will clarify the adapter supervision, freezing, and role.

## [W2] Reliability of VLM-based Policy Evaluation

All rollouts were scored by three open-source VLMs using the same prompt and the same 16 sampled frames. We report pairwise Cohen’s $\kappa$, then use InternVL 3.5-14B and Qwen 3.6-27B because they have the highest agreement. This criterion depends only on inter-rater consistency, not encoder family. A rollout counts as successful only if **both** selected judges mark it successful. We also report Borda ranks, which use ordinal rankings rather than absolute calibration. 

Related work also **supports VLM-based world-model policy scoring**: WorldGym [2] reports VLM reward correlation $r=0.78$ with real-world policy performance, Scalable Policy Evaluation [3] reports strong world-model/real-evaluation correlations, and World-Gymnast [4] uses VLM reward inside a world model and validates improvements on real robots.

More importantly, the VLM result is one of several independent axes. The same semantic-family trend appears without VLMs. VLM ratings corroborate statistically supported planning and latent-space measurements. 

## [W3] IDM Capacity and Action Recoverability

All IDMs use the same Transformer width, depth, attention, token count, CLS queries, and two-layer action head. Only the initial linear projection changes with encoder channel count. After projection, every encoder uses 256 tokens and 512-dimensional embeddings. The implementation uses width 512, six Transformer blocks, and eight heads.

| Encoder | Native latent/frame | Raw elements | Tokens | IDM params, $k=1$ | IDM params, $k=4$ |
|---|---:|---:|---:|---:|---:|
| SD3 VAE | $32\times32\times16,\ p=2$ | 16,384 | 256 | 19.347M | 19.351M |
| VA-VAE | $16\times16\times32$ | 8,192 | 256 | 19.331M | 19.334M |
| Cosmos | $16\times16\times16$ | 4,096 | 256 | 19.323M | 19.326M |
| V-JEPA 2.1 | $16\times16\times1024$ | 262,144 | 256 | 19.839M | 19.842M |
| Web-DINO | $16\times16\times1024$ | 262,144 | 256 | 19.839M | 19.842M |
| SigLIP 2 | $16\times16\times1152$ | 294,912 | 256 | 19.905M | 19.908M |

The largest semantic IDM is only $\approx 3.0$% larger than the smallest reconstruction IDM and $\approx 2.9$% larger than SD3 VAE. The difference is entirely one input projection.

We believe that, while an improvement due to an increased capacity comes from a 3% increase in the number of parameters, it alone cannot explain a significant improvement in the IDM score that we observe when switching from e.g. the VAE tokenizer to e.g. the SigLIP 2 tokenizer. This change leads the IDM score to increase from 45% to 75%. An additional evidence that the score difference is confounded by the latent vector itself is our CEM ablations where we compare semantic models at different sizes of latent space (compressed and uncompressed). While the latent space size is a confounding factor, it alone explains only a very small fraction of improvement and most of the improvement comes from the type of the latent space itself, as evidenced by our CEM results. 

We do not claim dimensionality is irrelevant. If a semantic encoder preserves more action-distinguishing information, that is useful for world modeling. But dimensionality alone is insufficient as discussed above. 

## [W4] Decoder Objectives and Visual-Fidelity Metrics

LPIPS/MS-SSIM decoder training does not explain the semantic advantage. Table 8 reports world-model values and gaps to the encoder-decoder reconstruction ceiling. The pure reconstruction ceilings, without DiT, are:

| Encoder-decoder path | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ |
|---|---:|---:|---:|
| SD3 VAE | 34.08 | 0.939 | 0.011 |
| VA-VAE | 30.22 | 0.889 | 0.025 |
| Cosmos | 27.03 | 0.818 | 0.048 |
| V-JEPA 2.1 decoder | 29.19 | 0.915 | 0.035 |
| Web-DINO decoder | 28.29 | 0.910 | 0.039 |
| SigLIP 2 decoder | 26.77 | 0.894 | 0.049 |

These values **contradict the idea that SSIM/LPIPS evaluation intrinsically favors semantic decoders**. SD3 VAE has the best pure-reconstruction ceiling on all three metrics, despite the semantic decoder’s LPIPS/MS-SSIM losses. Several semantic decoders are also worse than VA-VAE on PSNR or LPIPS. Semantic world models nevertheless have smaller generation gaps and often stronger rollout scores. **This is why we report ceiling gaps**: they separate decoder fidelity from the DiT’s ability to stay on the valid latent manifold.

The semantic decoder objective also cannot directly improve transition dynamics. Pixel loss is applied to detached adapter latents and updates only the pixel decoder. 

**Perceptual supervision is also not unique to the semantic decoder**. The Stable-Diffusion/LDM autoencoder lineage uses perceptual and patch-adversarial losses; VA-VAE follows LDM/VQGAN and aligns latents with vision-foundation features; Cosmos uses pixel, VGG perceptual, flow, Gram, and adversarial terms. Thus, this is not a comparison between perceptually trained semantic decoders and purely MSE-trained reconstruction baselines.

The visual conclusions are further supported by metrics not optimized by the semantic decoder: FID, FVD, temporal LPIPS, PCK coverage, JEPA similarity, depth error, dynamic degree, and optical flow. 

We do not claim state-of-the-art absolute video-generation metrics. PSNR, SSIM, and LPIPS are not directly comparable across datasets, resolutions, crops, horizons, conditioning, or teacher-forced versus autoregressive evaluation. Rather, our claims are within a controlled protocol with the same BridgeV2 episodes, action histories, rollout lengths, DiT backbone, and metric implementation.

## [W5] Appendix Organization and Typo

We thank the reviewer for noticing typos in our work. We will correct it in the camera-ready version of the paper. 

[1] Zheng, Boyang, et al. "Diffusion transformers with representation autoencoders."

[2] Quevedo, Julian, et al. "WorldGym: World Model as An Environment for Policy Evaluation."

[3] Tseng, Wei-Cheng, et al. "Scalable policy evaluation with video world models."

[4] Sharma, Ansh Kumar, et al. "World-Gymnast: Training Robots with Reinforcement Learning in a World Model."

### Official Comment, by Reviewer GG6m, Aug 02 2026

**comment:** Thank you for your valuable response, which provided important clarifications. A few points have not been fully addressed.

**Main Claims:** It appears that the experiments in your work better support the hypothesis that "pretrained semantic encoders enable higher-fidelity video generation and latent-space planning than pretrained reconstruction-based encoders." Although quite nuanced, this claim differs from the paper's main assertion that semantic latent spaces outperform reconstruction-based latent spaces — for clarity, the former compares different pretrained encoders while the latter compares different latent spaces. To establish definitive conclusions on the strengths of different latent spaces, it is important to carefully control for confounding variables, ideally via factor-based variations, keeping the model architecture, training dataset, and other core parameters constant across all methods. I appreciate the extensive scope of the experiments in this work; however, the paper does not appear to sufficiently mitigate the effects of confounding variables, which could limit the generality of the paper's findings beyond its evaluation settings. For example, the findings in recent work [1] contradict the claims made in this paper, specifically showing that SD-VAE models outperform Web-DINO and V-JEPA 2.1 models in action-conditioned dynamics prediction and planning. This divergence is likely due to the different experimental setups used in both papers. 

**Predictions on BridgeV2:** The visual realism quality results for DiT-L reported in Table 3 are significantly lower than those of prior work, even after accounting for differences in model architectures, parameter counts, and other hyperparameters. The rebuttal does not seem to address this question. For example, WorldGym [2] (referenced in your response) achieves higher perceptual scores with a smaller model (with 300 million fewer parameters) on the same BridgeV2 dataset. After considering differences in diffusion pipelines (e.g., with diffusion forcing), one would still expect higher visual accuracy for a 901M-parameter model given a training budget of 80 epochs on the BridgeV2 dataset — which is a relatively simple robotics dataset compared to DROID.

**References**

[1]  Huang, Siqiao, et al. "Nano World Models: A Minimalist Implementation of Future Video Prediction."

[2] Quevedo, Julian, et al. "WorldGym: World Model as An Environment for Policy Evaluation."

### Official Comment, by Authors, Aug 03 2026

**title:** Additional Clarifications

**comment:** We thank the reviewer for their comments and the additional questions. Although we are not able to see the comment on our side anymore, we did our best to reply based on the notification text.

## [R1] Scope of the latent-space claim

Our study does not identify the causal effect of a *semantic pretraining objective in isolation*, which would require matching encoder architecture, pretraining corpus, native dimensionality, and all other factors. Such a factorized experiment **would require pretraining otherwise identical encoders** on the same data under semantic and pixel-reconstruction objectives. This would be a valuable complementary study, but it is different from the question we address. 

Moreover, in an LDM the latent space is operationally the distribution defined by the frozen encoder, $z=f_\phi(o)$. **Comparing pretrained semantic encoders therefore compares the semantic latent spaces they define**. Our claim concerns **encoder-defined latent spaces**, not the pretraining loss alone. We argue that the former is a practical and reasonable object of study. We will make the distinction clear in the camera ready version.

Prior works [1,2,3,4] show why these spaces need representation-specific diffusion interfaces. As we pointed out in our earlier reply, RAE [1] showed that **the DDT head is not a generic capacity advantage**: it worsens SD-VAE FID from 7.13 to 11.70 despite extra compute, while improving DINOv2 from 4.28 to 2.16. S-VAE/PS-VAE [3] and SemanticGen [4] instead use compact semantic bottlenecks. 

We thank the reviewer for pointing us to Nano World Models. Its first arXiv version was posted on May 17, 2026, eleven days after the NeurIPS 2026 full-paper deadline of May 6, so it was not available when the submission was prepared. We will nevertheless include and discuss it in the revision. It evaluates raw (1024)-D semantic features with a common squared-cosine schedule and additive action injection, without the dimension-aware shift, DDT interface, or learned compression studied here. As we have pointed out above, and in the paper, **these tricks are necessary for diffusion modelling to work in high dimensional spaces, and are not by themselves the cause of improved performance**. Another world modelling work, RAE-NWM [5], reports success with semantic space diffusion.

## [R2] BridgeV2 visual quality

We agree that this point should have been answered more directly. WorldGym reports stronger BridgeV2 scores: SSIM 0.827 and LPIPS 0.073, versus our best DiT-L values of 0.743 and 0.165. 

This is not a controlled model-size comparison. WorldGym uses a 609M model trained for 300K steps, a 20-frame context, diffusion forcing, action dropout and classifier-free guidance; its primary model also uses nine Open-X datasets. Our study uses BridgeV2 alone, 10-frame rolling window history, one-frame autoregressive rollout, and one fixed recipe across six latent interfaces. Moreover our 80 epochs consisted of a batch size of 32, that would be about **150K gradient updates on BridgeV2, half of WorldGym’s 300K**.
These choices prioritize controlled comparison rather than optimizing one VAE checkpoint. WorldGym’s BridgeV2 ablation also does not fully specify the evaluation horizon, temporal sampling, or frame aggregation.

The broader BridgeV2 literature does not indicate that our values are generally anomalous. RoboAlign-R1 [6] reports full variable-length BridgeV2 rollout results for embodied world-model baselines ranging from PSNR 15.98–20.00, SSIM 0.558–0.731, and LPIPS 0.175–0.435. These values overlap closely with our DiT-L range of PSNR 17.72–18.65, SSIM 0.657–0.743, and LPIPS 0.165–0.192.

Therefore, our scores are below the strongest specialized BridgeV2 generation systems, but *we do not claim state-of-the-art absolute video fidelity*. Our scores are nevertheless **consistent with several action-conditioned or full-rollout BridgeV2 world-model baselines**.

[1] Zheng et al., Diffusion Transformers with Representation Autoencoders.

[2] Tong et al., Scaling Text-to-Image Diffusion Transformers with Representation Autoencoders.

[3] Zhang et al., Both Semantics and Reconstruction Matter: Making Representation Encoders Ready for Text-to-Image Generation and Editing.

[4] Bai et al., SemanticGen: Video Generation in Semantic Space.

[5] Zhang et al., RAE-NWM: Navigation World Model in Dense Visual Representation Space.

[6] Wu et al., RoboAlign-R1: Distilled Multimodal Reward Alignment for Robot Video World Models.

## Official Review, by Reviewer NS4x, Jun 25 2026

**title:** Interesting evaluation paper of robotics world models

**summary:** Summary :  world models for robotics require more than video planning, because planning requires predictions 
Preserve physics and dynamics. The authors argue that semantic spaces that are self-supervised and vision-language encoders are more useful than video-reconstruction based methods.

**contribution type check:** Yes

**strengths:** Strengths:
+What latent space to use in robotics, e.g. for planning, is a timely challenge. This paper is relevant and interesting. The evaluation of a large range of prediction models and the fundamental differences of the reconstruction-based models and the sementic based models will be of interest to the Neurips audience. 

+ The evaluations are thorough. Qualititive visualizations on pixel 12 for the pixel rollout are very interesting! The challenge of the task and the variations of performance are well illustrated in these figures. 

+ quantitative evaluations are very thorough for the models chosen. 

+ Figure 3 is very informative and well presented

**weaknesses:** Weaknesses:
- A semantic space still doesn’t preserve physics and dynamic; the motivation sentence may need tweaking

- The paper is dense and some of the take-aways are hard to parse. For example, what is the main point in Figure 10? Include what the reader should observe in the caption 

- Latent representation quality metrics need additional motivation. Connecting Section C.3 to the inspiration of a better latent space. The main concept is to get an action relevant latent geometry, but the connections of the proposed metric and this goal should be described in a clearer manner.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** NA - no dataset included

**limitations:** yes

**questions:** Were there other models that could have been included if there was more time/space?

**rating:** 5

**confidence:** 4

**paper formatting concerns:** There are a lot of pages after the references. Is it considered supplementary material? They do help  and are relevant to the the evaluation.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The authors have said they will address the key weaknesses in the review. Careful attention to these modifications should improve the paper.
Review gg6m has a point about the experiments that providing a final answer to the fundamental question stated in the title "Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models". The authors should address these limitations and emphasize that open research issues remain.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for recognizing the thoroughness of the evaluation and the value of the qualitative and quantitative comparisons. We address their questions and weaknesses below.

## [W1] Semantic Representations and Physics

We agree that the current motivation sentence can be read too strongly. A semantic encoder may make object identity, spatial relations, and task-relevant structure easier to access, but it does not guarantee physically correct dynamics. The action-conditioned transition model must still learn contact, motion, geometry, and temporal evolution from robot data.

The paper’s claim is therefore about action-relevant representation geometry, not about semantics serving as a substitute for learned physics. We will make a suitable tweak to the paper to make this more clear.

## [W2] Figure 10 Explanation

We appreciate this observation and will work on making the take-aways and results easier to infer, both in the main paper and the appendices.

Specifically, Figure 10 visualizes three random trajectories projected onto the two leading canonical-correlation directions between IDM features and ground-truth actions. They represent if the action-induced changes are more explicitly organized in the semantic feature spaces. The key observation is that for semantic encoders, the trajectories are smoother and temporally well organized in the action space. In contrast the trajectories are quite disjoint for the reconstruction encoders. This may be seen as an attempt to explain the better world modelling performance in semantic spaces.

## [W3] Motivation for the Latent-Quality Metrics

We will strengthen the connection between Section C.3 and the desired notion of an action-relevant latent geometry. The metrics form a sequence of increasingly demanding tests:

1. **Encoder IDM correlation**: Does the frozen representation expose enough change information to recover which action occurred? This measures the action-information ceiling of the latent space before world-model generation.

2. **World-model IDM correlation**: After the DiT generates future latents, does the same frozen IDM still recover the action? The real-to-generated drop isolates whether denoising and autoregressive rollout erase action-discriminative geometry.

3. **CEM controllability**: Can actions be searched to reach a target future latent? This moves beyond correlation and tests whether the learned transition geometry is useful for intervention and planning.

4. **Instruction-conditioned success classifier**: Does a full generated trajectory preserve enough long-horizon state and task information to distinguish success from failure under the language instruction? 

Together, these metrics test whether action effects are present in the representation, preserved by the transition model, exploitable for planning, and retained over a task-level rollout. 

## [Q1] Additional Model Experiments

Several extensions would be particularly informative, but they answer questions complementary to the current controlled latent-space comparison.

**Language-conditioned transition models.** Language conditioning could improve joint task-object modelling and responsiveness to OOD instructions. However, it creates an important evaluation hazard: a generative world model may use the instruction as a shortcut and render the intended outcome even when the supplied actions would not cause it. 

**World Action Models.** Recent World Action Models go further by coupling future prediction with action generation. For example, DreamZero [1] jointly models video and actions using a pretrained video-diffusion backbone; LaWAM [2] exposes compact latent visual subgoals directly to an action policy. 

A useful follow-up would be to evaluate reconstruction and semantic latents within the same World Action Model backbone.

**Video-mode and temporally compressed latent spaces.** All encoders in the present comparison operate framewise so that every model receives the same explicit history. A video-mode encoder would place temporal context inside the latent itself, potentially improving motion consistency and long-horizon efficiency. The possible cost is loss of temporal resolution around short contact events, gripper transitions, or precise action timing. 

[1] Ye, Seonghyeon, et al. "World action models are zero-shot policies."

[2] Chen, Jialei, et al. "Lawam: Latent world action models for efficient dynamics-aware robot policies."

### Official Comment, by Reviewer NS4x, Aug 02 2026

**title:** weaknesses will be addressed in camera ready

**comment:** The authors have said they will address the key weaknesses in the review. Careful attention to these modifications should improve the paper.

## Official Review, by Reviewer M9xJ, Jun 26 2026

**title:** Review

**summary:** There's currently two dominant approaches to world modeling: reconstruction-based models such as Genie, Cosmos, Dreamer, etc., and "semantic" representation-based models such as the DINO and V-JEPA series. This paper aims to answer a central question in light of this model landscape: what is the right latent space for world models in robotics? The authors aim to explore this question empirically through an experimental setup that keeps most variables constant, and only vary the pretrained representation (encoder) itself. Through a series of experiments, the authors explore this topic along several axes: downstream policy performance (planning / off-the-shelf VLA eval), visual fidelity, latent representation "quality" (which the authors define as "preserving action and task-relevant structure"). Key findings include: semantic latents tend to produce better VLA eval rollouts at small WM model sizes, they generally preserve actions and task progress better than reconstruction-based models, and they are able to match the visual quality of reconstruction-based models when the latent dynamics model capacity is kept small (DiT-S). The paper concludes with a small section that provides concrete takeaways and recommendations for future work in this area.

**contribution type check:** Yes

**strengths:** Overall, this is a solid contribution to the area of world modeling. I summarize what I perceive to be the paper's key strengths below.

- **Problem.** The paper considers an interesting and timely problem that I believe is highly relevant to ongoing research and discourse on world models. The key question (what is the right latent space for world models in robotics?) is explored empirically across different axes in an experimental setup that looks very reasonable to me, and the findings are interesting and non-trivial.
- **Writing.** The paper is very well written and easy to follow. The authors do a good job at motivating the problem and provide sufficient background for an unfamiliar reader to appreciate the contributions. The paper is well organized and figures 1+2 are especially helpful for understanding the model landscape. I appreciate the inclusion of Section 5 as a summary / practical recommendations.
- **Experiments.** As I alluded to above, the experimental setup looks very reasonable to me and aims to quantify the effect that different latent spaces have on various popular use cases for world models. The findings are interesting and presented in a way that is intuitive. I believe that there are sufficient experiment details to independently reproduce the main results.

**weaknesses:** I do not have any major concerns with the submission in its current form. However, there are still aspects of the paper that I believe could be improved:
- The model landscape is generally presented as a binary reconstruction vs. semantic categorization. While this might be a genuinely accurate representation of the current landscape of frontier models, I feel like it would be informative to include some discussion on whether the two paradigms can co-exist, e.g. via new representations deliberately trained to be a hybrid between the two, or by using a combination of existing representations. Since the authors seem to include that these model paradigms have different failure modes perhaps a hybrid or a combination approach would be worth exploring.
- I am not too familiar with the Bridge V2 dataset, but Section 3.1 makes it sound like this dataset contains exclusively successful demonstrations. If that is the case, this almost certainly has downstream effects on the dynamics models trained on this dataset, especially when evaluated on unsuccessful trajectories. It would be helpful if the authors can please elaborate on their choice of training data and its potential implications for world modeling and the conclusions made in this paper.
- In addition to the above, another potential confounding factor is the training data used to train the visual representations in the first place. If a non-trivial fraction of a representation's training data contains robot data then we can reasonably expect it to model Bridge V2 well too. The training data for the representations considered here might not be known to the authors, but perhaps there exists a proxy that could give a reasonable answer to this. Worst case, I feel that a brief mention of this potential confounding factor would be appropriate.
- It would be helpful if the authors could also explicitly state the approximate parameter counts when introducing the different encoders and DiT model sizes in the main paper. Not necessarily the specific parameter count of every model introduced like in Table 4, just 1-2 sentences that convey the rough scale of experiments. It is a bit inconvenient that readers currently have to dig up this information in the appendix if they are not familiar with some of the specific backbones used.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The authors provide extensive experimental details in the appendix, and all backbones used are publicly available.

**dataset assessment:** NA - no dataset included

**limitations:** Yes, limitations are discussed sufficiently in Section 7.

**questions:** I would appreciate if the authors can please address and respond to my comments in the "weaknesses" section above.

**rating:** 5

**confidence:** 4

**paper formatting concerns:** No major concerns

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** I believe that the author rebuttal addresses my remaining concerns and that the paper will be stronger and more well-contained once the promised changes are made. My initial assessment was 5 (accept) and I maintain my score.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for the detailed assessment and for recognizing the significance, clarity, and reproducibility of the controlled evaluation. We address some of the weaknesses below.

## [W1] Reconstruction and Semantic Representations

The reconstruction/semantic categorization is intended to describe the **dominant training objective** of the evaluated latent spaces, not to claim that the two objectives form mutually exclusive model classes. In fact, the paper already contains two hybrid points on this spectrum.

First, VA-VAE explicitly *aligns an autoencoding latent space with a pretrained vision foundation model*, combining reconstruction with representation alignment. Second, the 96-dimensional S-VAE adapters used with V-JEPA 2.1, Web-DINO, and SigLIP 2 are trained with both semantic-feature reconstruction for the autoencoder, and pixel reconstruction for the decoder, similar to RAE. Related work like SemanticGen [1], PS-VAE [2], and Latent Forcing [3] have also explored the combinations of reconstruction and semantics encoders.

Our adapter ablation provides evidence about how such hybrids should be designed. Compression generally improves diffusion ease, decoded quality, and VLA-in-the-loop performance, but native semantic features often retain better fine-grained CEM controllability. For example, the adapter can improve FVD and policy success while slightly worsening action-recovery error. This could indicate a pareto front between the two encoder types. We will add a discussion describing promising avenues for combining the two for world modelling.

## [W2] Bridge V2 Composition

Bridge V2 contains 50,365 teleoperated demonstrations and 9,731 trajectories from a heavily randomized scripted policy. The BridgeData V2 authors explicitly note that this *scripted policy fails frequently* and that the resulting suboptimal trajectories are useful for methods requiring broader behavioral coverage. 

More fundamentally, the action-conditioned world model is **not** trained to predict whether a policy is optimal or whether an instruction was satisfied. It *learns the observational consequence of the supplied action sequence*. For example, suppose the task *instruction* asks the robot to place a cup to the right, but the *supplied action* moves the cup to the left. The correct world-model prediction is the leftward motion, irrespective of whether that motion constitutes task success. World modelling and transition correctness are therefore distinct.

We additionally test outcome structure on SOAR, which contains both success and failure trajectories. At DiT-S, the success classifier probe evaluated on generated latents reaches 0.788–0.823 accuracy for the semantic encoders, compared with 0.716–0.744 for the reconstruction encoders. 

## [W3] Encoder Pretraining Data

Please see our response `[W2, Q3]` to reviewer `u6RR`. In short, to the best of our knowledge, all the encoders were trained on diverse internet scale data and modalities. Only Cosmos was trained with physical-AI in mind, nevertheless it does not show dominance over semantic encoders.
 
To make the comparison easier to audit, we will add a table summarizing the publicly documented pretraining modality, objective, corpus/domain, etc. for every encoder. 

## [W4] Approximate Parameter Scales

We agree that readers should not need to search the appendix to understand the experimental scale. We will add a summary to the main experimental section summarizing the parameter scales for the encoders and transition models.

[1] Bai, Jianhong, et al. "SemanticGen: Video Generation in Semantic Space."

[2] Zhang, Shilong, et al. "Both Semantics and Reconstruction Matter: Making Representation Encoders Ready for Text-to-Image Generation and Editing."

[3] Baade, Alan, et al. "Latent forcing: Reordering the diffusion trajectory for pixel-space image generation."

#### Official Comment, by Reviewer M9xJ, Aug 03 2026

**title:** Thank you

**comment:** Thank you for responding to my comments. I believe that the author rebuttal addresses my remaining concerns and that the paper will be stronger and more well-contained once the promised changes are made. My initial assessment was 5 (accept) and I maintain my score.

## Official Review, by Reviewer u6RR, Jun 26 2026

**title:** review

**summary:** This paper evaluates a variety of visual encoders under the lense of latent diffusion modeling for dynamics. The pre-trained encoders are used to obtain representations, which are then passed to a DiT model to predict latent dynamics. The paper selects a variety of encoder models, spannin greconstruction and SSL approaches, with models trained on image data only and video models. In the experiments, all methods are controlled to use the same overall DiT architecture. The experiments show that while perhaps unsurprisingly reconstruction based encoders excel at visual fidelity, SSL encoders excel in policy performance and representation quality.

**contribution type check:** Yes

**strengths:** - Paper is thorough and is clearly written
- The paper provides Interesting conclusions and guidelines for practitioners, I believe the findings are valuable to the NeurIPS community

**weaknesses:** - I'd love to see the topline performance for reference, which would amount to training everything end-to-end, without freezing the encoder, or maybe a comparison an already end-to-end trained diffusion model such as e.g. Dreamer 4 (if the setup there is comparable).
- The paper doesn't discuss the influence of the data distribution on the resulting representation. I wonder how models trained with robotics data would perform in this evaluation, and whether that would change the picture.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** NA - no dataset included

**limitations:** discussed

**questions:** 1. In figure 5 left, is FVD for single and multi view calculated with the same inputs dimension, or is FVD calculated over multiple views in multi-view setting? If latter, FVD may go up due to having more data to predict.
  2. How did you build figure 4? Is it one selected scenario? or are these averages over multiple? If average, how would you explain the bump at steps ~22-24?
  3. Different encoder models you used use very different training data. E.g. VJEPA2.1 and Cosmos use videos, while other models use images. The datasets also use different distributions. I wonder how much the underlying data affects the performance? For one, it looks like training with video data doesn't really change things much. Did you analyze how data affects performance? It's an important confounder in your experiments and is worth noting in the paper.

**rating:** 5

**confidence:** 4

**paper formatting concerns:** na

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Well executed paper, no major concerns.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for the positive assessment of the paper’s conclusions and practical value, and for their questions which we address below.

## [W1] End-to-End training and Dreamer v4

Freezing the encoder is the choice that makes the latent-space comparison possible. If the encoders were unfrozen, each representation would be allowed to move toward a different task-specific solution during world-model training. The resulting systems **would differ simultaneously in their initial representation, final learned representation, trainable parameter count, decoder, and optimization trajectory**. In particular, the encoders in our comparison range from approximately 28M to 428M parameters, so end-to-end training would also give substantially different adaptation capacities to different rows. **Such a comparison would answer the separate question**, “Which jointly optimized system performs best?”, rather than the paper’s question, “Which pretrained latent interface makes a transition model most useful?”


**Relation to Dreamer 4**. Dreamer 4 is relevant as a demonstration of imagination training, but it is not directly comparable to the present setup. It answers a different question:

- Dreamer 4 asks whether a jointly designed world-model system can support effective policy learning in imagination.

- Our work asks which frozen latent interface best supports action-conditioned diffusion dynamics when the transition architecture, action conditioning, training data, and evaluation policy are held fixed.

Dreamer 4 jointly develops an interactive world model and trains behavior through reinforcement learning inside the learned model. Any comparison would not be fair due to differences like transition architecture, objective and simultaneous policy learning.

We will add Dreamer 4 to the related-work discussion and make this distinction explicit.

## [W2, Q3] Encoder Pretraining Data and Objectives

We agree that pretrained encoders bundle together several factors: training objective, data modality, corpus, scale, and architecture. The current study compares the latent interfaces that these pretrained models expose; it does not claim to causally identify which individual pretraining ingredient produces the observed result.

There are nevertheless two important facts:

First, **all evaluated encoders are applied framewise in image mode**. In particular, the implementation uses the V-JEPA 2.1 ViT-L/16 image-mode encoder and the Cosmos CI16x16 continuous image tokenizer. None of the transition models receives a larger temporal receptive field through its encoder, so the comparison is not between a video-conditioned input and a single-image input.

Second, the **performance ordering isn’t correlated with pretraining modalities**:

- V-JEPA 2.1 inherits video-and-image self-supervised pretraining.

- Web-DINO uses language-free visual self-supervision on image data.

- SigLIP 2 uses image-text training augmented with captioning, self-distillation, and masked prediction.

- Cosmos is explicitly developed within a physical-AI world-model platform, but the component evaluated here is its reconstruction-oriented continuous image tokenizer.

Despite these very different data sources and modalities, the three semantic encoders generally perform strongly on action recovery and policy-facing metrics, while Cosmos behaves more similarly to the reconstruction family. Video pretraining is therefore **not necessary** for the semantic-family advantage, since Web-DINO and SigLIP 2 also exhibit it; conversely, physical-AI-oriented pretraining is **not sufficient**, since Cosmos does not dominate the semantic encoders. 

We will make an effort to report more information about the training data and modality used by each encoder in the main paper.

## [Q1] Multi-View FVD Dimensionality

The single-view and multi-view FVD values use the same FVD input format. In the multi-view case, each camera view is treated as an ordinary RGB video clip; the view axis is folded into the sample axis. Thus, both settings pass standard tensors of shape (N,T,H,W,3) to FVD, with matched generated and ground-truth clip sets. We also control the number of samples used to calculate FVD so that they are even for single view and multi-view.

The higher multi-view FVD therefore cannot be attributed to an increased per-sample input dimension. 

## [Q2] Figure 4 Clarifications

Figure 4 is not a selected scenario. Each point at rollout step $t$ is an average over **all held-out trajectories** that contain a valid frame at that step. Because the *evaluation trajectories have different lengths*, the number and composition of trajectories contributing to the mean change with $t$. Several shorter trajectories terminate around steps 22–24, which changes the denominator and produces the small local bump. It is not a sudden change in the model’s rollout procedure or a single anomalous trajectory.

We will revise the caption to state the aggregation rule and indicate the number of contributing trajectories $n_t$​ over the horizon. This will make clear both that the curve is an aggregate and why small non-monotonic changes can occur when the valid-trajectory set changes.

#### Official Comment, by Reviewer u6RR, Jul 31 2026

**comment:** Thank you for your response. I reconsidered my review, I raise the score to 5. I believe this is a well executed paper focusing on a very relevant question in the field, and is valuable to the NeurIPS community.

## Official Review, by Reviewer R1RD, Jun 26 2026

**title:** Official Review for Submission1153

**summary:** This paper systematically compares reconstruction and semantic latent spaces for action-conditioned diffusion world models in robotics. Using a controlled setup on Bridge V2, it shows that semantic latents are generally more useful for planning and policy evaluation, while reconstruction latents mainly improve visual fidelity.

**contribution type check:** Yes

**strengths:** - The paper studies an important and timely problem: how the choice of latent space affects action-conditioned diffusion world models for robotic policy evaluation.

- The evaluation is well controlled, comparing six reconstruction and semantic encoders under a fixed training protocol, DiT transition model, and action-conditioning scheme.

- The proposed three-axis evaluation framework—visual fidelity, planning/downstream policy performance, and latent quality—is more comprehensive than relying only on pixel-level reconstruction metrics.

- The main finding is clear and useful: semantic latent spaces can better preserve action-relevant structure for planning and policy evaluation, even when reconstruction latents achieve stronger visual fidelity.

**weaknesses:** - The experiments are mainly scoped to Bridge V2 / WidowX manipulation. This makes the broad claim that semantic latents are a better foundation for robotic world models less fully supported across robots, tasks, and domains.

- The policy-in-the-loop evaluation uses only 20 Bridge V2 test episodes, with OOD evaluation on a subset of 10 episodes, and success is judged by VLMs. This may introduce evaluator bias and statistical instability, especially when the main downstream claim relies on these success rates.

- Although the paper uses a fixed DiT architecture across encoders, the latent distribution changes substantially across pretrained encoders. It would be helpful to clarify whether any DiT weights are shared or pretrained, or whether all transition models are trained from scratch for each latent space. If pretrained/shared DiT weights are used, this could confound the comparison because the transition model may be better matched to some latent spaces than others.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** Yes

**limitations:** yes

**questions:** - How reliable are the policy-in-the-loop results given the relatively small evaluation set? The evaluation uses 20 Bridge V2 test episodes, with OOD results on only 10 episodes, and relies on VLM-based success judgments. Can the authors provide stronger statistical analysis, human validation, or additional episodes to reduce concerns about evaluator bias and instability?

- Can the authors clarify whether the DiT transition models are trained from scratch for each encoder, or whether any DiT weights are pretrained/shared across latent spaces? Since different pretrained encoders induce substantially different latent distributions, using shared or pretrained DiT weights could favor some latent spaces over others and confound the comparison.

**rating:** 4

**confidence:** 3

**paper formatting concerns:** none

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The clarified rollout counts, statistical tests, multiple VLM judges, and judge-independent metrics substantially address my concerns about evaluation reliability. So I maintain a possitive assesment.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for their thoughtful comments and address their questions and weaknesses below. 

## [W1] Bridge V2 Scope and Diversity.

Bridge V2 is **substantially broader than a single-environment or narrowly scripted manipulation benchmark**. It contains 60,096 trajectories across 24 environments, 13 skills, and more than 100 objects, and multiple camera positions (although not randomized). Its skills include pick-and-place, pushing, reorientation, opening and closing doors and drawers, wiping, stacking, deformable-cloth manipulation, and tool-mediated sweeping of granular media. Thus, although the embodiment is fixed, **the transition models must cover a substantial range** of rigid, articulated, deformable, and granular interactions. We believe that the initial, single embodiment study grounds the foundation for the future, embodiment-broad research in this direction. We acknowledge this limitation in the limitations section of our original submission. 

Lastly, the latent success evaluation also uses **SOAR** as a separate data distribution, rather than only Bridge V2. This does not constitute a new embodiment, but it does test transfer beyond the Bridge demonstration distribution and supports the same semantic-latent trend.

## [W2] Policy Evaluation Tasks

We agree that a  terminology ambiguity in the manuscript might make the policy evaluation appear much smaller than it is. The numbers 20 and 10 **refer to distinct task/instruction cases, not to the total number of rollout episodes**:

The in-distribution evaluation contains 20 tasks × 8 independent rollout trials per task = **160 closed-loop rollouts per world model**. Each OOD condition contains 10 tasks × 8 trials = 80 rollouts per world model per OOD perturbation. With the nine DiT-S latent-space variants in Table 1, the main evaluation therefore contains 1,440 in-distribution rollouts and 1,440 OOD rollouts, or 2,880 policy-in-the-loop rollouts for each  VLM scoring. Note that we use two such VLMs to judge.

The 20 tasks were deliberately selected to span *four difficulty levels*, reported individually in Table 11: basic single-step operations; relative and area-level placement; precise placement, orientation, and force control; and deformable-object manipulation or structural stacking. 

This evaluation scale is also consistent with established real-robot policy and world-model evaluations. Previous works like WorldGym [1] and BridgeData V2 [2] benchmark reports a similar or smaller number of tasks. Our 20-task, eight-trial suite therefore has **comparable or broader task coverage** than these widely used real-robot protocols.

We will replace “episode” with “task” wherever it denotes this selection and correct the typographical statement in Appendix C.1 from N=80 to N=160 for the 20-task in-distribution evaluation. 

## [Q1] Statistical Testing

Appendix D.3, Table 12 directly evaluates uncertainty in the main results. To summarize, the paired task-level analysis gives:

- Semantic minus reconstruction consensus VLA success: **+9.8 percentage points**, with a 95% paired-bootstrap interval of **[+2.5, +17.7] points** and a one-sided task-level sign-flip test of p=0.0129.
- Pooled OOD success: **+13.6 percentage points** for semantic encoders, with a 95% interval of **[+8.8, +18.4]** points and p< $5\times 10^{-5}$.
- One-step CEM controllability error: **−0.0266** for semantic, with a 95% interval of **[−0.0412, −0.0122]** and p=0.00015.

Thus, the family-level advantage is statistically supported on in-distribution policy success, OOD robustness, and a judge-independent planning metric. We will describe this analysis from Appendix D.3 into the main discussion of Table 1 so that the statistical evidence is emphasized.

**VLM judge**. We used three VLM raters to measure inter-judge agreement and report the full agreement matrix in the Appendix C.5. The primary result then uses a strict two-judge consensus: a rollout counts as successful only when both selected judges mark it as successful. We additionally report **Borda rank**, which depends on ordinal model rankings and is less sensitive to differences in absolute score calibration. We also report other metrics like CEM error, IDM accuracy, success classifier that do not depend on any VLM.

## [W3, Q2] Transition Model Training

There are **no pretrained or shared DiT transition weights** across latent spaces. For every encoder-adapter configuration, we instantiate a new, independently initialized DiT and train it from scratch on Bridge V2. The encoder, adapter, and decoder are frozen; only that configuration’s transition model is optimized. All variants use the same transition backbone, optimizer, training schedule, action conditioning, token count, and data. They also only vary in the DDT head (when not using adapter), increasing the number of parameters by ~1.7% and the compute by 0.9%

We will add the following sentence to Section 3.1 to emphasize their independence:

> For every encoder–adapter pair, we independently initialize and train a new DiT transition model from scratch; no DiT parameters are pretrained, shared, or transferred across latent spaces.

This removes the proposed confound completely: each transition model is trained specifically for its own frozen latent distribution under an otherwise matched protocol.


[1] Quevedo, Julian, et al. "WorldGym: World Model as An Environment for Policy Evaluation."

[2] Walke, Homer Rich, et al. "Bridgedata v2: A dataset for robot learning at scale." Conference on Robot Learning. PMLR, 2023.

#### Official Comment, by Reviewer R1RD, Aug 03 2026

**comment:** Thank you for the detailed response. The clarified rollout counts, statistical tests, multiple VLM judges, and judge-independent metrics substantially address my concerns about evaluation reliability. So I maintain a possitive assesment.
