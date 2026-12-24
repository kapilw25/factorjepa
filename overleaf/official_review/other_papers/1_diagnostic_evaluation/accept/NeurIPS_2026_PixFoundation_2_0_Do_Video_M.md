# PixFoundation 2.0: Do Video Multi-Modal LLMs Use Motion in Visual Grounding?

- Page: https://openreview.net/forum?id=k9wJGm2f4P
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Mennatullah Siam

**abstract:** Multi-modal large language models (MLLMs) have shown impressive generalization across tasks using images and text modalities. While their extension to video has enabled tasks such as video question answering and video captioning, their pixel-level visual grounding abilities are less studied. In this work, we raise the pertinent question of whether motion is used in pixel-level visual grounding and whether video MLLMs can segment objects based on natural language expressions describing their motion patterns. We identify the shortcomings in the current benchmarks, where we show that a single frame can often suffice for capturing the referring expression without any temporal reasoning. To address this, we introduce novel motion-centric probing, particularly designed for the visual grounding task, to study video MLLMs' ability to identify true motion from a fake one and their ability to grasp the ordering of motion. Consequently, we introduce MoCentric-Bench, a motion-centric benchmark designed to evaluate video MLLMs based on their ability to capture the interaction between motion and language, rather than relying primarily on static cues. We further establish strong single-image baselines that either match or surpass prior methods. Finally, we explore a simple motion-centric adaptation that provides state-of-the-art performance on our MoCentric-Bench. Code is available at https://msiam.github.io/PixFoundationSeries/.

**review mode:** Double-blind (default; anonymized submission)

**primary area:** computer_vision, LLMs

**contribution type:** benchmark_design_and_benchmark_analysis

**code URL:** https://msiam.github.io/PixFoundationSeries/

**lay summary:** This paper explores whether video Multi-modal Large Language Models (MLLMs) truly use motion when locating and segmenting objects in videos in relation to language descriptions. Key takeaways are that current benchmarks have shortcomings in evaluating motion grounding, and video MLLMs can easily be deceived when grounding motion. The solution provided is MoCentric-Bench and a corresponding motion-centric adaptation to improve video MLLMs' ability to capture motion.

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** ### **Summary**

This paper explores whether video LLMs actually use motion during visual grounding or whether models instead rely on cues from static frames. This work finds that many video benchmarks are actually solvable with a single frame, meaning models can be correct without temporal reasoning. Based on this finding, this work introduces MoCentric-Bench, a benchmark to distinguish and test true motion understanding from reliance on static images only.

### **Strengths**

Reviewers find that single image baseline **clearly supports the initial findings** that existing benchmarks do not require temporal reasoning. They all agree the work is **well motivated** and in addition, point out the **rigorous evaluation** and ablations and acknowledge of limitations.

### **Weaknesses**

On **dataset quality**, reviewers are concerned about noisy samples (~12% are graded low quality by humans), the lack of a human performance baseline and lack of details about the source datasets. There are also concerns about the dataset size. On the experimental side, reviewers feel the **analysis is narrow** because more models were not tested. It's also unclear why experiments testing forward and backward motion were performed / what information this provides. Lastly, some **conclusions are entangled.** For instance, reviewers feel the multi-video layout is potentially testing a different capability and that motion reasoning is not properly isolated from distribution shift.

### **Potential of Acceptance**

The primary concerns can be addressed by providing more details on the dataset construction and justification around the drawn conclusions. The weaknesses regarding the models run can be addressed in the rebuttal, though additional experiments will likely be beyond the scope.

### **[Final Meta-Review Update] Response to Weaknesses**

Nearly all weaknesses were addressed during the rebuttal. The primary concerns that were addressed are:
* **dataset quality:** The authors provided more details on the human annotations process and note that having a human baseline is not the norm for visual grounding benchmarks.
* **narrow analysis:** Initial concerns centered on the small number of models being tested. During rebuttal, they added Molmo2 and found the findings generalized.
* **entangled conclusions:** The authors gave context that supports their initial conclusions. For instance, multi-video occurs naturally in most training distributions and therefore should be a tested capability. They also believe they see limited distribution shift because their work uses natural images and videos.

### **[Final Meta-Review Update] Discussion Summary / Potential Remaining Issues**

The only remaining unresolved concerns are gains from motion-centric adaptation are only tested on a single architecture. However, one reviewer did note that this can be further explored after the camera ready, assuming the code is fully released.

**final justification:** I recommend acceptance. Every reviewer is optimistic about this work, particularly appreciative of the motivation of whether models are actually use motion cues, the design of the benchmark, the high quality annotations and the findings. There are not any outstanding concerns that reviewers feel should impact the acceptance.

## Meta Review, by Area Chair XDn1, Jul 22 2026

**metareview:** ### **Summary**

This paper explores whether video LLMs actually use motion during visual grounding or whether models instead rely on cues from static frames. This work finds that many video benchmarks are actually solvable with a single frame, meaning models can be correct without temporal reasoning. Based on this finding, this work introduces MoCentric-Bench, a benchmark to distinguish and test true motion understanding from reliance on static images only.

### **Strengths**

Reviewers find that single image baseline **clearly supports the initial findings** that existing benchmarks do not require temporal reasoning. They all agree the work is **well motivated** and in addition, point out the **rigorous evaluation** and ablations and acknowledge of limitations.

### **Weaknesses**

On **dataset quality**, reviewers are concerned about noisy samples (~12% are graded low quality by humans), the lack of a human performance baseline and lack of details about the source datasets. There are also concerns about the dataset size. On the experimental side, reviewers feel the **analysis is narrow** because more models were not tested. It's also unclear why experiments testing forward and backward motion were performed / what information this provides. Lastly, some **conclusions are entangled.** For instance, reviewers feel the multi-video layout is potentially testing a different capability and that motion reasoning is not properly isolated from distribution shift.

### **Potential of Acceptance**

The primary concerns can be addressed by providing more details on the dataset construction and justification around the drawn conclusions. The weaknesses regarding the models run can be addressed in the rebuttal, though additional experiments will likely be beyond the scope.

### **[Final Meta-Review Update] Response to Weaknesses**

Nearly all weaknesses were addressed during the rebuttal. The primary concerns that were addressed are:
* **dataset quality:** The authors provided more details on the human annotations process and note that having a human baseline is not the norm for visual grounding benchmarks.
* **narrow analysis:** Initial concerns centered on the small number of models being tested. During rebuttal, they added Molmo2 and found the findings generalized.
* **entangled conclusions:** The authors gave context that supports their initial conclusions. For instance, multi-video occurs naturally in most training distributions and therefore should be a tested capability. They also believe they see limited distribution shift because their work uses natural images and videos.

### **[Final Meta-Review Update] Discussion Summary / Potential Remaining Issues**

The only remaining unresolved concerns are gains from motion-centric adaptation are only tested on a single architecture. However, one reviewer did note that this can be further explored after the camera ready, assuming the code is fully released.

**final justification:** I recommend acceptance. Every reviewer is optimistic about this work, particularly appreciative of the motivation of whether models are actually use motion cues, the design of the benchmark, the high quality annotations and the findings. There are not any outstanding concerns that reviewers feel should impact the acceptance.

### Official Comment, by Authors, Aug 01 2026

**title:** AC Rebuttal

**comment:** We thank the Area Chair for their meta review and for commending the strengths of our work and its motivations and findings. 

We wanted to reiterate the benefits of our benchmark design while addressing the weaknesses: 

- it successfully discovered **failures in SOA benchmarks and deceived SOA video MLLMs**, e.g., RGA, Sa2VA, Molmo2, showing their inability to properly understand motion in relation to language (especially local motion). Considering this, and the fact that our proposed motion-centric probing is novel w.r.t the literature, we believe our work will be a valuable contribution to the NeurIPS ED track. 

- Our probing uses **natural images and videos**, avoiding severe distribution shift in the evaluation benchmarks w.r.t training ones, e.g., using synthetic random dot kinematograms will exhibit such severe shift. The multi-video layout, the repeated frames, and the reverse of a video are naturally occurring in videos scraped from the internet that drive current MLLMs' training data, e.g., InternVid. Split-screens are pervasively used in News, Social media videos, and so forth. Showing a static image part of a video is similarly widely existent. Reverse motion occurs in cinematic setups, social media, etc. We acknowledge there is a distribution shift from MeVIS training data and visual grounding ones, but the larger training data used in training video MLLMs naturally have that. We also confirm that our ablations should be sufficient to rule out other potential issues arising from resolution/spatial bias/... Reviewers have not clarified any further concerns.

- Our **dataset quality** is confirmed with additional details provided in the rebuttal below (inter-annotator agreement stats and filtration count). Our dataset size is larger than other previous benchmarks when considering our generated videos, and it is carefully designed to deceive MLLMs and to push the models towards a better understanding of motion in relation to language. 
| Evaluation Benchmark  | # Videos | Annot. Type |Venue | Local Motion Evaluation  |
|---|---|---|---|---|
| RefDAVIS  | 30  | Mask | CVPR16/17  | ❌ |
| MeVIS (valu - val)  | 190 (50 - 140)  | Mask | ICCV23  | ❌ |
| RefYTVOS  | 202  | Mask | ECCV20  | ❌ |
| ReasonVOS  | 91  | Mask | NeurIPS24  | ❌ |
| Molmo2Track (Concurrent) | 1386 (multi clips from same vid)  | Box | CVPR26  | ❌ |
| MoCentric-Bench  | 534 (346 - 188) | Mask - Box | Ours  | ✅ |

We also expand details on the benchmark sources and statistics in our rebuttal. We have noted earlier that Human performance is never reported on visual grounding benchmarks, and we believe it is not suitable for such a task. Nonetheless, we consider a semi-automatic approach coupled with human intervention for an upper bound. An annotator is requested to annotate the first frame of a video with a bounding box, and we use this to initialize SAM2. We specifically evaluate this Human-performance on valu & Reverse variant of our MoCentric-Bench, since it might entail greater difficulty for a human than differentiating a static keyframe from a video, which we believe can never be mistaken by a Human. Our results are at 80.5% J&F, which nevertheless confirms our benchmark quality. We also better motivate the valu & Reverse (reverse and forward motion video) in the rebuttal below.

- **Additional models were added**; specifically, we added Molmo2 results on full MoCentric-Bench, which is concurrent work to ours in CVPR 2026, yet it suffers from a similar issue to other video MLLMs.

- Our **adaptation gains are considerable at 2-5% gains**, leaving room for future research to improve this further. Our benchmark is not obsolete.

## Official Review, by Reviewer 7auo, Jun 25 2026

**title:** Review of PixFoundation 2.0

**summary:** The authors utilise LLMs to augment existing motion segmentation datasets into formats that show different pairings of motion direction and static frames in order to attempt to show that current models struggle greatly with actually using motion information in visual grounding.

**contribution type check:** Yes

**strengths:** The following points are considered to be strengths of the paper:
- The paper motivated the issue of single image being used by models to perform motion grounding well. This was backed up with good examples in figure 2, where motion can be inferred without actually witnessing it.
- The supplementary provides much needed detail on implementation and limitations.
- A wide range of extended ablations are also provided in the supplementary which are interesting and helpful to the reader.
- Human checking and grading is performed on automated textual and visual inversions. This is really good to see, as LLMs are known to hallucinate.

**weaknesses:** The following points are considered to be weaknesses of the paper:
- The paper is unfortunately quite hard to follow in a lot of places. This is down to labelling issues, talking of topics before properly explained and the lack of clear explanation between single-frame baselines, which models use the dataset proposed and why it is called a training dataset if it is evaluation.
- The authors admit that 12.2% of their dataset is graded as 2 and 3 (where 3 is the worst) by human annotators. There does not appear to be any statistics, experiments or ablations on these samples for the reader. This is important to see in order to understand the effect that these noisy samples have on models and results.
- The explanation of MoCentric-Bench is very vague. It is unclear which datasets are used to construct the evaluation dataset and whether they in any way overal with the synthetic training data used in the fine-tuning. By the time we get to the results section, it appears to be that MeVIS is used, but this is too later and should be explained and clarified sooner with references to any relevant work.
- There is mention of easily extending the settings twice but no mention of what this means, why it would be beneficial or whether it was attempted (e.g. line 130 and 162).
- There is little motivation as to why concatenated forward and backwards motion is a good method for evaluating the capabilities of these models. There either needs to be reference to prior works that set this precedent up or experiments that back the idea up. Furthermore, there is no mention of whether concatenating in this way could actually harm performance by introducing out-of-domain data. This is later brought up on oine 244 when authors claim that lower performance on "val^u & single frame" and "val^u & reverse" shows that MLLMs cannot handle motion. But this seems unconvincing as it could be due to the input style.
- The fine-tuning does not recover performance on the metrics mentioned above. They are still considerably lower than the original metrics. This makes the reader question the point of the fine-tuning and the hypothesis of concatenation again.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The authors provide detail on models and methods used to generate the data. Although exact statistics of the number of samples, different classes, etc. would be much appreciated for reproducibility.

**dataset assessment:** Partly

**dataset comments:** There does not appear to be a croissant file. However, the anonymous link provided seems to document the dataset and how to use it quite well.

**limitations:** There does not seem to be any discussion of the limitations of this work.

**questions:** 1. How noisy are the grade 2 and 3 samples that make up 12.2% of the data?
2. What does the mention of easily extending the settings on line 130 and 162 mean? And why was it not included if possible?
3. What motivation is there for concatenating the opposite motion streams to prove the models struggle? Is this grounded in previous works or by some experiment?

**rating:** 4

**confidence:** 4

**paper formatting concerns:** None

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** I would like to thank the authors for their thorough rebuttal to the reviews. They have offered a lot of insightful information and I would like to raise my review from 3 to 4 (borderline accept) to acknowledge the work they have put in.

More specifically, my concerns were addressed as follows:
- Difficulty following the paper at several places - Although I still think it is on the harder side to follow, I can see that the other reviewers appreciate the writing style and the explanations given by the authors have helped in understanding, so I am able to overlook this as simply a style difference. I appreciate the authors for taking the time to explain.
- Human annotation process - It is really nice to see more detail about the human annotation process in the rebuttal and I appreciate the reference to other works on understanding the quality metric of these annotations. I do still believe it would be nice to see the affect noisier samples has on training but I understand that this is a "nice to have" rather than essential, so I can consider this point addressed too.
- Extension to other settings - Twice in the paper, the authors mention that their setup can be extended to other scenarios. I appreciate the clarification on what this means and the examples (e.g. spatial probe, OOD layouts) that they offer. However, I think the general reader would still benefit from an explicit reference to this in the paper, as the sentence can be confusing and distract from the reading.
- OOD input concerns - I had concerns about the input format being a potential reason for falling performance. The authors have responded in detail with a number of experiments that offer insight into this. The spatial probe experiment and OOD layout experiments do go far in showing that layout is no the reason for lower performance. These seem sufficient for the paper.
- Fine-tuning does not recover performance - I noted that the fine-tuning did not seem to recover enough performance over the original model with the original data. The authors have given a good response and I do concede that it does not need to recover performance in order to be a contribution.

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** We thank the reviewer for their feedback. We start by reiterating the **benefits from our benchmark design**: (i) it successfully *deceived SOA video MLLMs*, e.g., RGA, Sa2VA, Molmo2, showing their inability to properly understand motion in relation to language (especially local motion). (ii) Our probing uses *natural images and videos*. The multi-video layout, the repeated frames, and the reverse of a video are naturally occurring in videos scraped from the internet, e.g., InternVid. Split-screens are used in News, Social media videos, etc. Showing a static image part of a video is pervasive. Reverse motion occurs in certain cinematic setups, social media, etc. We acknowledge there is a distribution shift from visual grounding ones, the larger training data used in training video MLLMs naturally have that. (iii) Our *dataset quality is confirmed* and detailed below. (iii) Our *adaptation gains are considerable at 2-5% gains*, leaving room for future research to improve this further. *Our benchmark is not obsolete.*

> hard to follow in a lot of places.

📌 Other reviewers agree on our writing clarity and paper quality, e.g., Reviewer JLLX *"The paper is clear and practically useful ref. Figures 1 and 3 make the benchmark construction easy to follow"*. Nonetheless, we address the reviewer’s specific questions.

> lack of clear explanation between single-frame baselines

L195-204 clearly detail the single-frame baselines. There is no training for these; it's only evaluating them as strong baselines.  Additional implementation details are described in App. B, e.g., prompts and decoding strategies for the MLLM that is selected as Qwen2.5-VL (L480-487).

> which models use the dataset proposed

L209 clarifies this: “we perform a motion-centric low-rank (LoRA) adaptation of the vision encoder and use **our supervised finetuning data** that is built with our motion-centric probing.” In the results section, we report Sa2Va* that underwent our motion-centric adaptation.

> why it is called a training dataset if it is evaluation

L172  clarifies this *“We use the aforementioned probing to construct synthetic training data, relying on the training subset of publicly available referring video segmentation datasets, and a motion-centric benchmark, MoCentric-Bench, using their validation/test subsets”*. Hence, it is used to construct both.

> 12.2% of their dataset is graded as 2 and 3 (where 3 is the worst) by human annotators. There do not appear to be any statistics, experiments or ablations on these samples for the reader. How noisy are the grade 2 and 3 samples that make up 12.2% of the data?

📌 The ranking of our benchmark in terms of expressions w.r.t videos requires a score 1-3. Score 3 is the lowest quality and is only at 4.1%. Considering both scores 1-2 best-to-interm. quality, our **annotation quality increases to 95.9%**. We also report **inter-annotator agreement of 83.7%** with absolute score agreement. Standard >80% in annotation quality and annotator agreement is good annotation quality w.r.t literature. Agreement approaches > 94% if measured on 2 categories (worst: 3 vs. good-to-interm.: 1-2). Finally, we report the *Cohen’s Kappa score at 0.43*, which is acceptable for a subjective 3-point scale ranking. Previous literature in similar complex visual tasks with low-point scale ranking, e.g., position/image generation [2], reports inter-annotator agreement of <=0.4 kappa. These provide sufficient details and stat. to ensure the quality of our benchmark w.r.t the literature, and the inter-annotator agreement answers the Qs on how noisy they are.

> It is unclear which datasets are used to construct the evaluation dataset and whether they in any way overlap with the synthetic training data used in the fine-tuning. 

We kept the method section general as it can be applied to any existing dataset for motion expressions. We clearly stated the **separation between training and test/val subsets for our benchmark; there is no overlap**- L172. We prefer to keep it general till the results section, since we indeed used the same probing on another dataset in Tab.4 Molmo2Track Animal & Single frame.

> easily extending the settings twice but no mention of what this means. What does the mention of easily extending the settings on lines 130 and 162 mean? And why was it not included if possible?

📌 L130 describes the potential to extend our formulation to other probes; this is attempted in App. B L536-551 the spatial bias probe. L162 describes the potential to extend the layouts, which again is attempted in Tab.4 OOD scenarios, where we extend to another layout in L265. We have also attempted extending the benchmark to another dataset in Tab.4 OOD scenarios, Molmo2Track Animal & Single frame variant. This is one of the advantages of our benchmarking design. Its extensibility allows us to thoroughly study and ablate these video MLLMs and previous benchmarks, which again perfectly fits the NeurIPS ED track.

> why concatenated forward and backwards motion is a good method for evaluating the capabilities of these models. There either needs to be reference to prior works that set this precedent up or experiments that back the idea up. What motivation is there for concatenating the opposite motion streams to prove the models struggle? Is this grounded in previous works or by some experiment?

📌 The use of the reverse/shuffle of the video standalone is widely used and is already referred to in Table 1 with the accompanying literature (AOT, TV-Bench, DynStat). These mostly focus on studying simpler tasks, e.g., Visual Question Answering or on studying older models that are not multimodal and do not use language. Our novelty is in introducing the multivideo layout that is specifically tailored for the visual grounding task, studying the motion interaction with language. Concatenating the opposite motions, with the referred expression only meant to ground the reverse motion, can deceive video MLLMs that mostly ground objects based on static cues that can tell about the motion without fully understanding the motion, e.g., an object's pose or location (refer to Fig. 1). Additionally, Table 2 results back up that design as it shows the drop in performance from a simple video reversal (Reverse) vs. trying to differentiate between the forward and reverse motion (valu & Reverse) across all SOA video MLLMs.

> Furthermore, there is no mention of whether concatenating in this way could actually harm performance by introducing out-of-domain data...authors claim that lower performance on "val^u & single frame" and "val^u & reverse" shows that MLLMs cannot handle motion. But this seems unconvincing as it could be due to the input style.

Tab.4 shows OOD scenario with a new layout that showed similar performance to other layouts that were seen during the motion-centric adaptation. Hence, the layout itself is not introducing sufficient distribution shifts to produce such degradation. 
We also believe App.B spatial bias ablation and Tab.8 clearly isolate the difference in the input style (resolution/spatial bias/...) vs. truly deceiving these MLLMs with fake motion.

> The fine-tuning does not recover performance on the metrics mentioned above … question the point of the fine-tuning.

It is important to clarify that 2-5% gains from our adaptation are sufficient to convey the benefit from any method; e.g., VISA showed similar gains (ECCV24)[1]. Our benchmark still provides an open venue for the literature to improve this further, which makes our benchmark more interesting. We do not need to provide a full solution to the problem we identify and highlight; we provide sufficient improvement and an initial solution to the video MLLMs' inability to understand local motion in relation to language. In fact, if the problem is fully resolved, it would drive our benchmark to be obsolete.

> Statistics of the number of samples, different classes, etc. would be much appreciated for reproducibility.

Since this is a visual grounding task, specifically a video referring segmentation one, we rather report here the number of videos, the respective probes and layouts and the video expression pairs since we do not have class annotations. Note that for MeVIS dataset source, we use 50 videos and 793 video-expression pairs from MeVIS valu. However, our probing mechanisms differ according to the setting and can increase this as detailed below, where the videos and expression pairs are sufficiently different to drive differences in models' performance. Hence, we report the total. Note that the main text had a typo for the total video-expression pairs at 20K, which should be at 50K. We plan to fix this in the main text and add this table to the appendix.

|  Dataset Source |  Variant  | #Videos  | Probe & Layout |  #Vid-Expression pairs |
|---|---|---|---|---|
| MeVIS | MoCentric Train  | 3,324 | P1, (l2, l3)  |  46,102 |  
| MeVIS  | valu & Single frame  |  150 | P1, (l2, l3, l4) |  2,379 |  
| MeVIS  | valu & Blank image  |  100 | P3, (l2, l3) |  1,586 |  
| MeVIS  | Reverse  | 32 | P2, (l1) |  152 |  
| MeVIS  |  valu & Reverse | 64 | P2, (l2, l3) |  304  |  
| Molmo2Track  |  Animal & Single frame  | 188  | P1, (l2) |  332 |  
| Total  |  - |  ~3,800  |  |  ~50,800 |  

> There does not appear to be a croissant file.

Our submission is under **“Benchmark design and benchmark analysis”**; we are not introducing a new dataset but synthesizing variants of existing ones. *Our code fully reproduces the generation of the benchmark files*. *Following the NeurIPS guidelines for this specific contribution type, when the generation can be performed through the code with preprocessing, we should not be evaluated under the datasets contribution type that requires Croissant metadata.*

> There does not seem to be any discussion of the limitations of this work.

Appendix D details the limitations.

[1] Yan, et al. Visa. ECCV 2024. [2] Ghosh, et al. GenEval. NeurIPS 2023,

## Official Review, by Reviewer Arfv, Jun 25 2026

**title:** Official review for paper 2138

**summary:** This paper investigates the question of whether video-based systems genuinely leverage temporal motion for pixel-level visual grounding or merely rely on static image cues. The authors uncover that current benchmarks are fundamentally flawed because models can often bypass temporal reasoning by using single-frame shortcuts to identify referring expressions. To address this evaluation gap, they introduce MoCentric-Bench, a framework designed to assess a model’s ability to distinguish genuine motion from deceptive static frames and comprehend complex motion ordering. Additionally, the study establishes robust single-image baselines and proposes a straightforward motion-centric adaptation.

**contribution type check:** Yes

**strengths:** - The paper explores an important question for the Evaluations and Datasets track. The observation that pixel-level "motion" benchmarks may be largely solvable from static cues is a meaningful benchmark-limitation finding.

- The single-image baselines are serving the argument very well. Showing that a frame-only MLLM + SAM 2.0 pipeline matches or surpasses most prior published methods (Table 3) is strong evidence that the conventional task does not require temporal reasoning.

**weaknesses:** - The benchmark scale is small. The Reverse variants contain only 32 videos and 152 expression pairs, while the Single-frame variants have 50 videos and 793 pairs. All these datasets are derived from a single source dataset (MeVIS) and a small Molmo2Track animal subset.

- The multi-video (side-by-side concatenation) layout is artificial and confuses several abilities. Asking a model to ground within a horizontally stitched original and modified pair is an unusual input distribution that may penalize models for reasons unrelated to motion understanding, such as spatial reasoning across a split screen, resolution loss, or camera-geometry assumptions. The authors acknowledge the geometry concern in Appendix D, but the core conclusion (“models do not use motion”) would be more convincing if it held in a more naturalistic single-video setting. The single-video Reverse probe (P2, l1) is more convincing in principle, but it is also the smallest split.

- The motion-centric adaptation gains are modest and somewhat overstated. On MoCentric-Bench the adaptation helps by ~2-5 J&F points and reduces the layout gap by only ~1%, while on conventional benchmarks (Table 3) gains are negligible or slightly negative. The paper itself states there is “significant potential for improvement,” so framing the contribution as a “state-of-the-art adaptation” is a bit strong.

- The study relies on auxiliary models and exhibits circularity. Keyframe selection uses Qwen2.5-VL and is reused for both the probe and the strongest baseline (MLLM + SAM 2.0†). Expression reversal relies on GPT-4o. Therefore, the probing inherits the biases of these models, and the claim that “a single frame suffices” is partly defined by what Qwen identifies as a sufficient keyframe. A discussion (or ablation) disentangling this would strengthen the claims.

- The base-model confound is a concern. Sa2VA is limited to the first five frames when identifying the motion expression (lines 573), and the authors attribute several failures to this architectural constraint. This makes it difficult to separate “the model does not understand motion” from “the model never sees the relevant frames.” This caveat deserves more prominence in the main text rather than the appendix.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** Yes

**limitations:** Appendix D candidly discusses the pixel-level-only scope, the multi-video-layout dependence, and the base-model frame limitation, which is appreciated. However, the small benchmark size, the lack of statistical significance reporting, and the degenerate-case issue in the Single-frame FPR protocol are not adequately surfaced in the main text and should be discussed more prominently.

**questions:** Please address the concerns raised in the Weaknesses section.

**rating:** 4

**confidence:** 4

**paper formatting concerns:** --

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** We thank the reviewer for their feedback. We start by reiterating the **benefits from our benchmark design**: (i) it successfully *deceived SOA video MLLMs*, e.g., RGA, Sa2VA, Molmo2, showing their inability to properly understand motion in relation to language (especially local motion). (ii) Our probing uses *natural images and videos, avoiding severe distribution shift* in the evaluation benchmarks w.r.t training ones, e.g., using synthetic random dot kinematograms will exhibit such severe shift. The multi-video layout, the repeated frames, and the reverse of a video are actually naturally occurring in videos scraped from the internet that drive current MLLMs' training data, e.g., InternVid. Split-screens are pervasively used in News, Social media videos, and so forth.  Showing a static image part of a video is pervasive. Reverse motion occurs in cinematic setups, social media, etc. We acknowledge there is a distribution shift from MeVIS training data and visual grounding ones, the larger training data used in training video MLLMs naturally have that. (iii) Our *dataset quality is confirmed* and detailed below. (iii) Our *adaptation gains are considerable at 2-5% gains*, leaving room for future research to improve this further. *Our benchmark is not obsolete.*

> The benchmark scale is small. 

📌 Our evaluation set is not small w.r.t. the literature. We synthetically generate 346 videos from MeVIS valu (Reverse - 32, valu & Reverse (l2,l3) - 64, valu & Single frame (l2,l3,l4) - 150, valu & Blank image (l2,l3) - 100). These are sufficiently different videos that result in different performance from the same video MLLM. Furthermore, we similarly synthesize a Molmo2Track Animal & Single frame, resulting in 188 videos. A concurrent work that was published in CVPR after our submission increased #videos[2]. *However, they only report #clips, and multiple clips can be sourced from one video, and they are providing Box annotations.* Finally, unlike previous literature that does not have a specific methodology to evaluate video MLLMs’ ability to capture local motion, ours is designed for that purpose. We can add this comparison to the Appendix.

| Evaluation Benchmark  | # Videos | Annot. Type |Venue | Local Motion Evaluation  |
|---|---|---|---|---|
| RefDAVIS  | 30  | Mask | CVPR16/17  | ❌ |
| MeVIS (valu - val)  | 190 (50 - 140)  | Mask | ICCV23  | ❌ |
| RefYTVOS  | 202  | Mask | ECCV20  | ❌ |
| ReasonVOS  | 91  | Mask | NeurIPS24  | ❌ |
| Molmo2Track (Concurrent) | 1386 (clips)  | Box | CVPR26  | ❌ |
| MoCentric-Bench  | 534 (346 - 188)  | Mask - Box | Ours  | ✅ |

We have a good quantity and annotation quality, and a significant, novel benefit from our benchmark to evaluate proper motion understanding and its interaction with language. We are not just adding more videos; it's our benchmarking design and analysis of failures which perfectly fit the NeurIPS ED track.

> The multi-video (side-by-side concatenation) layout is artificial…unusual input distribution that may penalize models for reasons unrelated to motion understanding, such as spatial reasoning across a split screen, resolution loss, or camera-geometry.

📌  **Multimodal video understanding training data, curated from the internet, have multi-video layouts naturally occurring (e.g., InternVid[1]).** The distribution shift is only occurring w.r.t MeVIS, which is a small training subset from what video MLLMs are trained on. It is standard in the literature to use input probing to identify the models’ weaknesses; refer to Tab.1. It is not clear to us why the reviewer is not convinced by Tab.8 results, factoring out any degradation arising from resolution/spatial biases. These are sufficiently convincing results that degradation is due to the inability to identify the right local motion in relation to language. Finally, for the camera geometry, the video MLLMs we evaluate are strictly trained for 2D video data and do not show geometry awareness. As such, we believe it has minimal impact on the current benchmark; we only refer to future additions of geometry-aware video MLLMs in App. D limitations. 

> single-video Reverse probe (P2, l1) is more convincing

We would like to clarify that the Reverse variant standalone does not evaluate on its own the models’ ability to capture motion. Models rely on static information such as pose/position to segment the expression, and *this setup will not penalize them similar to original valu* (refer to Fig 1 Left). Hence, the need for valu & Reverse. **To the best of our knowledge, our probing is the only means to properly evaluate motion understanding in visual grounding.**

> The motion-centric adaptation gains are modest. “state-of-the-art adaptation” is a bit strong

We believe 2-5% is not modest and validates the benefit of any proposed method, e.g., VISA showed similar gains (ECCV24)[3]. It's state-of-the-art results with respect to evaluations assessing the ability to comprehend local motion patterns in relation to language. Nonetheless, there remains an open gap for the community to contribute and improve this further. It makes our benchmark interesting. Our results on standard benchmarks are on par because these do not properly assess the models’ ability to capture local motion; hence our contribution. Yet our adaptation did not downgrade the models’ performance on these beyond a slight 0.1-0.3% diff. from randomness in training; it just made it better at capturing motion in MoCentricBench, which will only appear in evaluations that emphasize motion.

> The study relies on auxiliary models and exhibits circularity. Keyframe selection uses Qwen2.5-VL and is reused for both the probe and the strongest baseline (MLLM + SAM 2.0†). Expression reversal relies on GPT-4o. Therefore, the probing inherits the biases of these models, and the claim that “a single frame suffices” is partly defined by what Qwen identifies as a sufficient keyframe. 

📌  We believe it is standard and pervasively acceptable to rely on auxiliary models in MLLM research and benchmark construction (e.g., InternVid[1]). However, the human verification phase is an important stage to confirm the quality of the benchmark; we here provide more details on it.

We clarify that the ranking of the synthetic benchmark in terms of expressions w.r.t videos requires a score of 1-3. Score 3 is the lowest quality and is only at 4.1%. Considering both scores 1-2 best-to-intermediate quality, our **annotation quality increases to 95.9%**. We also report **inter-annotator agreement of 83.7%** with absolute score agreement. Standard >80% in annotation quality and annotator agreement is good annotation quality w.r.t literature. Agreement approaches > 94% if measured on 2 categories (worst: 3 vs. good-to-intermediate: 1-2). Finally, we report the *Cohen’s Kappa score at 0.43*, which is acceptable for a subjective 3-point scale ranking. Previous literature in similar complex visual tasks with low-point scale ranking, e.g., position/image generation [4], reports inter-annotator agreement of <=0.4 kappa. We plan to add the aforementioned to the Appendix.

With regards to the circularity, we report the single image baseline without keyframe selection which is far from any circularity concerns. As mentioned earlier, while some proprietary models, e.g., GPT are used in well known multimodal benchmark construction, they are still used as part of the benchmark evaluation. Since some of the benchmark construction can rely on manual filtration or additional stages/other auxiliary models and pipelines. Additionally, while the benchmark construction and MLLM+Sam2.0† uses the same keyframe selection, the former is fed the original video as input, while the latter is fed the modified multivideo layout as input. Hence, the expected output is different and is not circular.

> Sa2VA is limited to the first five frames …difficult to separate “the model does not understand motion” from “the model never sees the relevant frames.” 

📌  We agree Sa2VA is looking at the first 5 frames, but we clarify that we are focusing on studying local motion patterns. Five frames are sufficient to study local motion patterns, e.g., differentiating a static frame from real motion or differentiating two cars reversing vs. two cars moving forward. Additionally, we provide Molmo2[2] results, which are not limited to the 5 frames and take the full video as input.

**We add point (Molmo2) + SAM2** J&F performance on MoCentricBench in the Table below. It confirms that Molmo2 is still suffering from the same issues as other MLLMs and is deceived by our input probing. While tracking might improve motion understanding, *it can push the models for static frame-to-frame associations without a proper understanding of motion (especially local motion) and the language-motion interaction.* We can add this to the main text.
 
| Method | valu|  valu & Single fr. |  Reverse | valu & Reverse |
|---|---|---|---|---|
|Molmo2 + SAM2 | 70.8 | 40.0 | 62.9 | 34.1|

> the small benchmark size, the lack of statistical significance reporting, and the degenerate-case issue in the Single-frame FPR protocol are not adequately surfaced.

We clarify that our evaluation benchmark size is not small relative to the literature, while emphasizing that it's not just more #videos, it’s a well designed novel probing that pushes the limit on Video MLLMs’ understanding of motion, especially local motion. Statistical significance is rarely used in multimodal learning research with large multimodal large language models due to bottleneck in the computational resources. We refer to the literature, especially the latest work[2] to confirm it’s not a standard practice in this task. We can reiterate on the single frame FPR evaluation in Appendix D due to space limitations in the main text.

**Refs** [1] Wang, et al. Internvid. ICLR 2024, [2] Clark, et al. Molmo2. CVPR 2026, [3] Yan, et al. Visa. ECCV 2024. [4] Ghosh, et al. GenEval. NeurIPS 2023,

## Official Review, by Reviewer JLLX, Jul 02 2026

**title:** MoCentric-Bench is a well-motivated and novel diagnostic benchmark that exposes genuine motion-understanding failures in video MLLMs for pixel-level visual grounding, but the small evaluation scale, modest adaptation gains, and reliance on proprietary LLMs for annotation limit the strength of its conclusions.

**summary:** This paper asks a simple but important question: do video MLLMs actually use motion when grounding referring expressions at the pixel level, or do they just rely on static frames? The authors first show that existing benchmarks like MeVIS and RefDAVIS17 have a major weakness, most referring expressions can be resolved from a single frame. They demonstrate this by building single-image baselines (MLLM + SAM 2.0) that outperform all prior video methods on RefDAVIS17 (76.3 J&F) without using any temporal information.

To address this gap, the authors introduce MoCentric-Bench with two probing strategies. The first probe replaces the video with a repeated static keyframe, testing if the model can identify that the motion in the expression is absent. The second probe reverses the video and uses GPT-4o to rewrite the referring expression to match the reversed motion, testing if models understand motion direction. In both cases, the model is shown the original and the modified video side by side and must segment the right object in the right video. Keyframe selection is automated using Qwen2.5-VL and human-verified (87.8% rated high quality). The key finding is that all tested video MLLMs drop by roughly 50% on MoCentric-Bench. A control experiment replacing the modified video with a blank image confirms that less than 1% of this drop comes from the side-by-side layout, showing the failure is specifically in motion understanding.

The authors also propose a LoRA-based motion-centric adaptation of Sa2VA that achieves the best results on MoCentric-Bench and holds up in out-of-distribution settings. An analysis of MeVIS expressions further breaks them into motion-dependent vs. statically resolvable groups, which can guide future benchmark design.

**contribution type check:** Yes

**strengths:** - The core finding is well-supported. A single-image baseline (MLLM + SAM 2.0) outperforms all prior video methods on RefDAVIS17 (76.3 J&F), making the case that existing benchmarks do not require motion understanding. This is an original contribution since prior motion-probing work (Apollo, AOT, TV-Bench) only covers video QA, not pixel-level grounding.
- The probing design is rigorous. The two probes cover distinct failure modes (motion existence vs. ordering), and the spatial bias control, which replaces the modified video with a blank image, causes less than 1% performance drop vs. ~25-30% from the actual motion probe. This cleanly isolates the failure as a genuine motion understanding gap and not a layout artifact.
- The paper is clear and practically useful ref. Figures 1 and 3 make the benchmark construction easy to follow. The expression analysis in Section 4.4, which breaks MeVIS expressions into motion-dependent vs. statically resolvable groups, gives concrete guidance for future benchmark design.

**weaknesses:** - The benchmark relies on synthetic probing that may not cleanly isolate motion reasoning from distribution shift. Repeating keyframes, reversing videos, and concatenating them side by side (Sec. 3.2, Fig. 3) creates layouts that are substantially different from natural videos and may introduce confounds like split-screen reasoning or duplicated content. The spatial bias ablation with blank images (Table 8) helps but does not fully address this. Testing on naturally occurring motion ambiguities or alternative perturbation protocols would make the conclusions more robust.
- Key components depend on proprietary LLMs, leaving annotation quality undercharacterized. Keyframe selection uses Qwen2.5-VL, expression reversal uses GPT-4o, and GPT-4o is again used for the expression analysis in Sec. 4.4. The authors report 87.8% human verification but do not report inter-annotator agreement, the number of filtered pairs, or sensitivity to generation errors. Reporting these would strengthen confidence that the benchmark conclusions are not artifacts of the pipeline.
- The evaluation set is small and lacks a human performance upper bound. The motion existence probe covers 50 videos and the motion ordering probe only 32 (Sec. 4.1), despite MeVIS val^u having 140 videos total. At this scale, differences of 1-3 J&F between methods are hard to interpret. A human performance estimate would also clarify how far current models are from what the benchmark actually demands.
- The motion-centric adaptation yields modest gains, weakening the methodological contribution. Sa2VA* improves by roughly 2-5 J&F on MoCentric-Bench (Tables 2-4), and the paper acknowledges that "significant potential for improvement remains" (Sec. 4.2). Ablating different adapted modules or showing improvements across multiple architectures would make this contribution more convincing.
- The empirical scope is narrow for a benchmark paper. Most experiments are on MeVIS variants with a limited set of compared models, and the benchmark only covers pixel-level segmentation while many video MLLMs operate at the box or point level (Appendix D). Extending to additional datasets and grounding paradigms would broaden the paper's impact.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Partly

**reproducibility comments:** - The primary contribution is a benchmark suite, and the NeurIPS E&D policy requires code release at submission for such artifacts. While the abstract links a repository, the checklist confirms that the motion-centric adaptation weights will only be released upon acceptance, leaving it unclear whether the submitted artifact is complete enough to reproduce all main results.
- Benchmark construction depends on Qwen2.5-VL and GPT-4o, but exact model versions, decoding settings, and the full manual filtering protocol are not specified. Combined with the lack of inter-annotator agreement and detailed annotation instructions, exact regeneration of the benchmark is not guaranteed.

**dataset assessment:** Partly

**dataset comments:** The repository provides code for the benchmark probing pipeline and evaluation of three models, along with a README and LICENSE. However, several gaps remain. The motion-centric adaptation code is withheld until acceptance, leaving the artifact incomplete at submission time. No Croissant metadata file is provided, which is required by the NeurIPS E&D policy for dataset submissions. It is also unclear whether the generated benchmark files (~3,800 videos, ~20,600 pairs) are directly downloadable or only reproducible via the generation scripts, which themselves depend on proprietary LLM APIs (Qwen2.5-VL, GPT-4o) with unspecified model versions and decoding settings.

**limitations:** The authors address limitations in Appendix D, noting that the benchmark is restricted to pixel-level segmentation and short-to-medium length videos, and that the multi-video layout may be affected by camera motion and geometry. These are reasonable acknowledgments. However, a few points worth adding: the dependence on proprietary LLMs for benchmark construction is not discussed as a limitation, nor is the small evaluation set size. The societal impact statement in Appendix E is brief and mostly positive. A more candid discussion of potential failure modes in safety-critical applications (robotics, medical imaging) where motion understanding failures could have real consequences would strengthen this section.

**questions:** - Release / reproducibility clarity: The README says the adaptation code will be released only upon acceptance, while the checklist marks “New assets” as N/A despite MoCentric-Bench being a core contribution with ~3,800 videos and ~20,600 pairs. Could the authors clarify what is actually in the repo: final annotations, evaluation scripts, Croissant metadata, and benchmark files, or only generation code? A fixed, versioned benchmark available to reviewers would improve both reproducibility and dataset assessment.
- Table 8’s blank-image control is useful, but side-by-side concatenation of two related videos is still quite unnatural and may introduce split-screen reasoning or duplicated-object confounds. It would be helpful to show that the same failures hold under another perturbation, such as temporal shuffle/reversal without concatenation, or on a small natural motion-ambiguity subset.
- The benchmark relies on Qwen2.5-VL, GPT-4o, and manual filtering, but the exact model versions, decoding settings, filtering criteria, rejected-pair count, and inter-annotator agreement are not reported. The 87.8% verification score is encouraging, but more detail would make it easier to judge benchmark quality.
- Sa2VA* improves results, but the gains are modest relative to the large performance drop exposed by the benchmark. Could the authors clarify whether this is meant as a proof-of-concept baseline or a main method contribution? A small ablation on another module or model would help show whether the gains generalize.
Benchmark scope.
- The motion-existence probe uses 50 videos and the ordering probe only 32, while MeVIS val^u has 140 videos. A short explanation of the filtering/subset size would help. Since the benchmark is also pixel-mask-only, a plan for box/point-level grounding would make it more broadly useful to video MLLM researchers.

**rating:** 5

**confidence:** 3

**paper formatting concerns:** None.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Raising my score from 4 to 5.

Resolved:

Annotation quality, my main concern: authors reported 83.7% inter-annotator agreement, kappa 0.43, and 641 filtered pairs. Acceptable for a subjective 3-point scale.
Evaluation scale: I had misread the MeVIS splits. Only the 50-video valu subset has public ground truth, and the 534 total videos are in line with prior benchmarks.
Grounding scope: new Molmo2 + SAM2 point-based results during rebuttal show the same failures.
Layout confounds: the blank-image control, single-frame results, and standalone Reverse setting together make a reasonable case the failures are about motion, not layout.
LoRA weights were released.

Unresolved:

Adaptation gains stay modest (2-5 J&F), single architecture. I treat this as a proof of concept.
Adaptation code withheld until acceptance; exact LLM versions and decoding settings still unspecified.

The benchmark design, diagnostic findings, and verified annotation quality are the core ED track contributions and carry the most weight. The unresolved points concern a secondary contribution and do not affect the main conclusions.

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** We thank the reviewer for the detailed and constructive feedback. 

> isolate motion reasoning from dist. shift…different from natural videos. Duplicate object confound.

📌 Tab.8 isolates this by comparing motion vs. spatial bias. Tab.7, the single-frame scenario does not have a distr. shift from spatial arrangements, yet failures of video MLLMs are confirmed and attributed to confusing the deceiving region as foreground (FPR_ffg). **Multimodal video understanding training data, curated from the internet, have multi-video layouts naturally occurring (e.g., InternVid[1]).** The distribution shift is w.r.t MeVIS, which is a small subset from what video MLLMs are trained on. Duplicate objects are not a confound. They are duplicates in static properties; however, their motion is different and is the motivation behind our benchmark. 
 
> Tab.8 does not fully address this

The reviewer did not clarify why it doesn’t fully address this.

> Testing on naturally occurring motion ambiguities.

Multi-video layouts are naturally occurring as mentioned above. It is standard in the literature to use input probing to identify the models’ weaknesses; Tab.1. We are not aware of a better setup. For example, while camouflaged motion may seemingly be a better setup, previous literature [2, 3] has shown that it still requires appearance understanding. *It is impossible to decouple them from motion*; utilizing interpretability mechanisms is outside our scope and ED track. Our synthetic on MeVIS but naturally occurring multivideo layout decouples motion in visual grounding from any other factors, such as spatial biases, with the right ablations. 

> proprietary LLMs...unspecified model versions and decoding settings

These should not impact our ability to verify the annotation quality and are abundant in top venues' works[1]. **Appendix B** details these; we use similar versions and decoding for the benchmark construction and the strong baselines: Qwen2.5-VL-7B-Instruct. We use GPT-4o version and use the output expression as is, w/o post-processing; prompting details are in the main text L148;

> inter-annotator agreement, the number of filtered pairs, or sensitivity to generation errors. AC: ~12% are graded low quality.

📌 Score 3 is the lowest quality and is only at 4.1%. Considering 1-2 best-to-interm., our **annotation quality increases to 95.9%**. We also report **inter-annotator agreement of 83.7%** with abs. score agreement. Standard >80% in annotation quality and annotator agreement is good quality w.r.t literature. Agreement approaches > 94% if measured on 2 categories (worst: 3 vs. good-to-interm.: 1-2). Finally, we report the *Cohen’s Kappa score at 0.43*, which is acceptable for a subjective 3-point scale ranking. Previous literature in similar complex visual tasks with low-point scale ranking, e.g., position/image generation[4], reports inter-annotator agreement of <=0.4 kappa. The filtered ex. on the evaluation set for the motion ordering are 641 pairs. Their reverse expression could not be differentiated from the forward. In the motion existence probe, we did not filter out any since a static frame can always be differentiated from a human perspective. Sens. is an unusual request in annotation quality, and it is unclear what the reviewer wants.

> evaluation set is small 

📌 Our evaluation set is not small w.r.t. the literature. We synthesize 346 vids from MeVIS valu (Reverse - 32, valu & Reverse (l2,l3) - 64, valu & Single frame (l2,l3,l4) - 150, valu & Blank image (l2,l3) - 100). These are sufficiently different vids. Similarly, we synthesize a Molmo2Track Animal & Single frame, resulting in 188 vids. A concurrent work published in CVPR after our submission increased #vids[2]. *However, they only report #clips; multiple clips can be sourced from one video, and they are providing Box annotations.* Finally, unlike previous literature that does not have a specific methodology to evaluate MLLMs’ ability to capture local motion, ours is designed for that. valu and (valu & Single frame) use the same #vids. Similarly, the Reverse ones. As such, there is no diff. in the scale of J&F incurred.

| Evaluation Benchmark  | # Videos | Annot. Type |Venue | Local Motion Evaluation  |
|---|---|---|---|---|
| RefDAVIS  | 30  | Mask | CVPR16/17  | ❌ |
| MeVIS (valu - val)  | 190 (50 - 140)  | Mask | ICCV23  | ❌ |
| RefYTVOS  | 202  | Mask | ECCV20  | ❌ |
| ReasonVOS  | 91  | Mask | NeurIPS24  | ❌ |
| Molmo2Track (Concurrent) | 1386 (clips)  | Box | CVPR26  | ❌ |
| MoCentric-Bench  | 534 (346 - 188)  | Mask - Box | Ours  | ✅ |

We have good quantity and quality, and a significant, novel benefit from our benchmark to evaluate proper motion understanding and its interaction with language. We are not just adding more vids; it's our benchmarking design and analysis of failures which perfectly fit the NeurIPS ED track.

> lacks a human performance upper bound

Unlike VQA that report human performance, visual grounding benchmarks do not report it, including the latest work in CVPR26 [5]. It amounts to re-annotating the data; *the ground-truth masks themselves are the human performance*. It’s also expensive for evaluation. Our benchmark is focused on deceiving video MLLMs when differentiating between a static frame and real motion or forward vs. backward motion. **Humans can never mistake this**. Our human verification was conducted to evaluate the referring expression and the video, since some of these are automatically generated.

> MeVIS val^u 140 vids

We clarify the confusion between valu and val subsets. MeVIS valu has only 50 videos in the original dataset provided with annotations. MeVIS val has 140 videos without ground-truth annotations, which can be evaluated through their eval. server. As such, we only use the 50 videos. However, our total #vids are 346, as explained earlier.

> motion-centric adaptation yields modest gains

We believe 2-5% is not modest and validates the benefit of any proposed method, e.g., VISA showed similar gains (ECCV24)[6]. Nonetheless, there remains an open gap for the community to contribute and improve this further. It makes our benchmark interesting. Our results on standard benchmarks are on par because these do not properly assess the models’ ability to capture local motion; hence our contribution. Yet our adaptation did not downgrade the models’ performance on these; it just made it better at capturing motion, which will only appear in evaluations that emphasize motion.

> showing improvements across multiple architectures

Tab.4 confirms the benefit from our adaptation in OOD scenarios, which sufficiently confirms our contribution and its generality. Due to limited time, it does not allow for adding more results for the adaptation.

> additional datasets and grounding paradigms.

📌 We show different grounding paradigms: mask, box (Qwen2.5-VL) + SAM2. **We here add point (Molmo2) + SAM2**. Table below shows Molmo2 J&F performance on MoCentricBench. It confirms that Molmo2 is still suffering from the same issues as other MLLMs and is deceived by our input probing. While tracking might improve motion understanding, *it can push the models for static frame-to-frame associations without a proper understanding of motion (especially local motion) and the language-motion interaction.* We also show OOD datasets in Tab.4 for breadth.
 
| Method | valu|  valu & Single fr. |  Reverse | valu & Reverse |
|---|---|---|---|---|
|Molmo2 + SAM2 | 70.8 | 40.0 | 62.9 | 34.1|

> motion-centric adaptation weights

We release the LoRA-adapted weights for SaVa* at this link: https://drive.google.com/file/d/1Bt2IzvUlcJ9YfFE-OWXWf5mPmwwCBc79/view?usp=sharing; Sa2VA's public code can merge these weights.

> The motion-centric adaptation code is withheld ... No Croissant metadata. Generated benchmark files… what is in the repo

📌 Our submission is under **“Benchmark design and benchmark analysis”**; we are not introducing a new dataset but synthesizing variants of existing ones. *Our code fully reproduces the generation of the benchmark files*; no need for additional files or images. *Following the NeurIPS guidelines for this specific contribution type, when the generation can be performed through the code with preprocessing, we should not be evaluated under the datasets contribution type that requires Croissant metadata.* The code also clarifies which video-expression pairs were filtered out for the reverse variant. Considering our contribution type emphasizes benchmarking, our code and Sa2VA* weights can fully reproduce benchmarking. The adaptation code is an additional contribution which we prefer not to release yet, as part of protecting our work. It does not impact our artifacts assessment w.r.t our contribution type. *The code also includes the evaluation scripts to reproduce Tab.2 baselines and strong SOA.*

> potential failure modes in safety-critical applications

We can augment our societal impact with the requested.

> show the same failures hold under another perturbation … reversal without concatenation.

Reversal without concatenation is shown in Tab.2 (Reverse), yet it does not evaluate on its own the models’ ability to capture motion. Models rely on static information such as pose/position to segment the expression and *this setup will not penalize them similar to valu* (Fig 1 Left). Hence, the need for valu & Reverse

> whether this is meant as a proof-of-concept baseline or a main method?..whether the gains generalize. 

Our gains are not modest. It's SOA results w.r.t evaluations assessing the ability to comprehend local motion patterns in relation to language. It’s a main contribution, and we have sufficiently shown that the gains generalize in Tab.4 OOD scenarios.

**Refs** [1] Wang, et al. Internvid. ICLR 2024, [2] Karim, et al. MED-VT. CVPR 2023, [3] Karim, et al. MED-VT++. Arxiv 2023, [4] Ghosh, et al. GenEval. NeurIPS 2023, [5] Clark, et al. Molmo2. CVPR 2026, [6] Yan, et al. Visa. ECCV 2024.
