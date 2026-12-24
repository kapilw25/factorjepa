# Where Do We (Not) Need Temporal Context in Low-Resource Video Task Adaptation?

- Page: https://openreview.net/forum?id=8PgM1tQgBY
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Luc Sträter, Hazel Doughty

**abstract:** Parameter-efficient finetuning (PEFT) and probing enable adaptation of foundation models using only a small number of trainable parameters. This makes these techniques attractive for video understanding where annotation and computation are expensive. However, video PEFT has focused on adapting image-pretrained models, while standard PEFT methods can also be applied to video representations. These settings are rarely compared and both confine temporal reasoning to a single component of the model, leaving open how temporal context should be distributed across backbone, PEFT, and probe. In this work, we provide a systematic study of model adaptation strategies for video understanding. We evaluate methods across appearance-focused, motion-focused and spatially dense settings, with a particular emphasis on scenarios with limited data where parameter efficiency is most beneficial. Our results provide new insights into PEFT and probing across task types and demonstrate the importance of temporal context allocation for effective video adaptation.

**review mode:** Double-blind (default; anonymized submission)

**primary area:** computer_vision

**contribution type:** benchmark_design_and_benchmark_analysis

**TLDR:** We study where temporal modeling helps most when adapting video foundation models with limited data: in the backbone, the PEFT modules or the probe.

**lay summary:** Large video AI models are generalists, as they learn from huge amounts of internet videos. Yet many real-world uses need specialists, like recognizing nursing procedures or wildlife behavior. Turning a generalist into a specialist is expensive, especially with few labeled videos. A cheaper approach is to keep the large model fixed and train only small add-ons. What makes video special is time. To understand a video, you often need to follow how things change. We studied where in the model time should be handled, and found that this depends on the task. Our results help make specialized video AI cheaper, for example in healthcare, ecology and manufacturing.

**code URL:** https://github.com/LucStrater/video-peft

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** This paper presents a systematic study of parameter-efficient adaptation for low-resource video tasks. It compares image- and video-pretrained backbones, several PEFT methods, and different probing strategies across six datasets covering appearance, motion, and spatial tasks. The paper also studies how temporal context should be divided across the backbone, PEFT modules, and the probe. Its main findings provide task-specific recommendations, such as using LoRA for appearance and motion tasks and avoiding too much temporal aggregation in the probe for spatial tasks.

The paper is strong overall and fits the ED Track as a broad benchmark and analysis study. The experimental coverage is extensive, and the focus on genuinely low-resource and specialized domains is useful. A major strength is that the paper does not treat video understanding as a single task. Instead, it shows that appearance, motion, and spatial tasks can require different adaptation choices. The resulting recommendations are practical and may be useful to researchers working with limited data and computation.

The main concern is how broadly the temporal-context conclusions can be applied. Although several backbones are compared in part of the paper, the main PEFT and temporal-context studies rely mostly on InternVideo-Next, and some experiments use only ST-Adapter and one probe. The authors should explain why these choices were made and whether they expect the same trends to hold for other backbones, PEFT methods, and probes. The claims should be limited where the evidence comes from a single configuration.

A second concern is the lack of repeated runs and error bars. Some reported differences between PEFT methods are small, so it is difficult to know how much of the ranking may depend on random variation. Running every experiment again is not necessary for the rebuttal, but the authors should provide any available evidence on variance, explain whether the main conclusions depend on small numerical differences, and separate strong trends from more tentative ones.

The authors should also clarify the benchmark contribution and reproducibility plan. The paper uses existing datasets, which is acceptable for a benchmark analysis, but a unified codebase and evaluation protocol would make the contribution easier to reuse. The authors should state clearly what code, configurations, and scripts will be released. They should also clarify several design choices raised by the reviewers, including the use of ST-Adapter in the temporal-context experiments, the missing probe and PEFT combinations, and the interpretation of Figures 2 and 4.

The assessment would be strengthened if the rebuttal clarifies the scope of the conclusions, explains the main experimental choices, provides some evidence that the key findings are robust to variance, and gives a clear code-release plan. These concerns appear addressable and do not require a large new experimental study.

**final justification:** Taking into account the reviews, author response, and discussion, the AC recommends acceptance. This paper provides a broad and systematic study of parameter-efficient adaptation for low-resource video tasks, with a particular focus on how temporal context should be distributed across the backbone, PEFT modules, and probe. The study covers different task types, backbones, PEFT methods, and probing strategies, and provides useful practical guidance for adapting video models under limited data and computation. This type of careful benchmark analysis fits the scope of the ED Track well.

The authors addressed the main concerns raised during review. They extended the temporal-context experiments to V-JEPA-2 and DINOv3, providing stronger evidence that the main trends are not specific to a single backbone. They also repeated the main PEFT comparison over five random seeds and revised several claims where the observed differences were not robust to variance. In addition, they clarified the choice of ST-Adapter, the dataset-selection process, and the missing probe/PEFT combinations, and provided a unified codebase for reproducing and extending the benchmark.

Some limitations remain, including the use of only two datasets per task category, the focus on ViT-based architectures, and the fact that the full joint space of temporal-context choices is not explored. However, these limitations are clearly bounded and do not undermine the main empirical findings. Overall, the AC considers the breadth of the evaluation, the temporal-context analysis, the stronger cross-backbone and multi-seed evidence added during rebuttal, and the reusable evaluation framework sufficient to meet the scientific quality and scope expected of a NeurIPS ED publication.

## Meta Review, by Area Chair sAWU, Jul 22 2026

**metareview:** This paper presents a systematic study of parameter-efficient adaptation for low-resource video tasks. It compares image- and video-pretrained backbones, several PEFT methods, and different probing strategies across six datasets covering appearance, motion, and spatial tasks. The paper also studies how temporal context should be divided across the backbone, PEFT modules, and the probe. Its main findings provide task-specific recommendations, such as using LoRA for appearance and motion tasks and avoiding too much temporal aggregation in the probe for spatial tasks.

The paper is strong overall and fits the ED Track as a broad benchmark and analysis study. The experimental coverage is extensive, and the focus on genuinely low-resource and specialized domains is useful. A major strength is that the paper does not treat video understanding as a single task. Instead, it shows that appearance, motion, and spatial tasks can require different adaptation choices. The resulting recommendations are practical and may be useful to researchers working with limited data and computation.

The main concern is how broadly the temporal-context conclusions can be applied. Although several backbones are compared in part of the paper, the main PEFT and temporal-context studies rely mostly on InternVideo-Next, and some experiments use only ST-Adapter and one probe. The authors should explain why these choices were made and whether they expect the same trends to hold for other backbones, PEFT methods, and probes. The claims should be limited where the evidence comes from a single configuration.

A second concern is the lack of repeated runs and error bars. Some reported differences between PEFT methods are small, so it is difficult to know how much of the ranking may depend on random variation. Running every experiment again is not necessary for the rebuttal, but the authors should provide any available evidence on variance, explain whether the main conclusions depend on small numerical differences, and separate strong trends from more tentative ones.

The authors should also clarify the benchmark contribution and reproducibility plan. The paper uses existing datasets, which is acceptable for a benchmark analysis, but a unified codebase and evaluation protocol would make the contribution easier to reuse. The authors should state clearly what code, configurations, and scripts will be released. They should also clarify several design choices raised by the reviewers, including the use of ST-Adapter in the temporal-context experiments, the missing probe and PEFT combinations, and the interpretation of Figures 2 and 4.

The assessment would be strengthened if the rebuttal clarifies the scope of the conclusions, explains the main experimental choices, provides some evidence that the key findings are robust to variance, and gives a clear code-release plan. These concerns appear addressable and do not require a large new experimental study.

**final justification:** Taking into account the reviews, author response, and discussion, the AC recommends acceptance. This paper provides a broad and systematic study of parameter-efficient adaptation for low-resource video tasks, with a particular focus on how temporal context should be distributed across the backbone, PEFT modules, and probe. The study covers different task types, backbones, PEFT methods, and probing strategies, and provides useful practical guidance for adapting video models under limited data and computation. This type of careful benchmark analysis fits the scope of the ED Track well.

The authors addressed the main concerns raised during review. They extended the temporal-context experiments to V-JEPA-2 and DINOv3, providing stronger evidence that the main trends are not specific to a single backbone. They also repeated the main PEFT comparison over five random seeds and revised several claims where the observed differences were not robust to variance. In addition, they clarified the choice of ST-Adapter, the dataset-selection process, and the missing probe/PEFT combinations, and provided a unified codebase for reproducing and extending the benchmark.

Some limitations remain, including the use of only two datasets per task category, the focus on ViT-based architectures, and the fact that the full joint space of temporal-context choices is not explored. However, these limitations are clearly bounded and do not undermine the main empirical findings. Overall, the AC considers the breadth of the evaluation, the temporal-context analysis, the stronger cross-backbone and multi-seed evidence added during rebuttal, and the reusable evaluation framework sufficient to meet the scientific quality and scope expected of a NeurIPS ED publication.

### Official Comment, by Authors, Aug 03 2026

**comment:** We thank the AC and the reviewers once more for their engagement in the rebuttal period.

We list here the main concerns raised in the meta review and where we replied to each concern.

| Concern | Response |
|---|---|
| Scope of temporal context conclusions | QqrB W1, SNtL W1&Q1, Krpf W1, HqfG W1 |
| Variance / lack of error bars | SNtL W2&Q2&F2, vGha W2 |
| Benchmark contribution and code release | SNtL W3&Q3, vGha W3 |
| Specific design choices (ST-Adapter) | QqrB Q1, Krpf Q1 |

## Official Review, by Reviewer HqfG, Jun 19 2026

**title:** A Solid Empirical Study on Temporal Context Distribution for Low-Resource Video Adaptation

**summary:** This paper tackles the problem of parameter-efficient fine-tuning (PEFT) for video understanding, specifically focusing on the often-overlooked low-resource regime. This work addresses the central challenge of how to best distribute temporal context across the backbone, PEFT modules, and the probe (prediction head) when data is scarce. To this end, it constructs a diverse benchmark covering appearance, motion, and spatial tasks and conduct a comprehensive study comparing image-pretrained vs. video-pretrained backbones, various PEFT methods (LoRA, AdaptFormer, etc.), and probing strategies. Key findings include: 1) Standard PEFT on video backbones generally beats image-to-video transfer; 2) LoRA is best for motion and appearance, while AdaptFormer excels at spatial tasks; and 3) Temporal modeling should be allocated selectively—backbones need it for motion, but spatial tasks suffer if the probe tries to aggregate too much temporal context.

**contribution type check:** Yes

**strengths:** 1) The focus on low-resource settings is crucial. Most video PEFT papers focus on large-scale action recognition (like Kinetics), but real-world applications (medical, wildlife, surveillance, etc.) often lack data to perform full finetuning. This paper provides significant empirical evidences for these scenarios.

2) The idea of distributing temporal context is novel and interesting. The finding that spatial tasks actually degrade when the probe aggregates too much temporal context (Section 5.5) is counter-intuitive and valuable for adaption. It explains why simply "adding more frames" doesn't always help.

3) The incorporated benchmark is comprehensive. The selection of datasets (CAER, NurViD, IndustReal, etc.) is well-justified and covers a good spectrum of visual understanding capabilities. It moves beyond simple action classification.

4) The paper is well-written and the "Recommendations" section in the discussion is a great summary for practitioners. It clearly answers "When to use what."

**weaknesses:** 1) The investigated backbone is somewhat limited. It relies almost exclusively on InternVideo-Next (and briefly compares with DINOv3/SigLIP). While InternVideo is strong, the field is moving fast (e.g., V-JEPA, latest LLM-backed video models). I would have liked to see if these findings hold for a wider variety of foundation models, or at least a discussion on this point.

2) While I understand the limitations that they couldn't search the full joint space of temporal contexts due to compute, it leaves a bit of a gap. For example, we don't know if a "Long PEFT + Short Backbone" combination might yield unexpected results.

3) Minor point: Does Fig. 1b) ‌lack‌ a Probe block?

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** It includes implementation details for models and experiments, and makes a formal statement on code opensource (after acceptance). The used benchmark consists of existing research datasets.

**dataset assessment:** NA - no dataset included

**limitations:** Yes.

**questions:** 1) You found that the Attentive Probe is the most consistent. Is it possible that the failure of temporal context in spatial probes (like DPT/VDA) is due to a mismatch in how the positional embeddings are handled when temporal context is expanded, rather than the aggregation itself?

2) You discuss throughput (clips per sec), but what about memory footprint during inference? If we distribute context (e.g., long context in PEFT), does the KV-cache size become a bottleneck for edge deployment?

3) Beyond the low-resource scenarios, can the proposed adaption method be extended to low-quality cases (eg., the frame-rate and/or resolution are low)? Of course this is just a random question, and it does not affect my rating.

**rating:** 6

**confidence:** 4

**paper formatting concerns:** No.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** I would like to thank the authors for their detailed feedbacks. All my concerns are lifted now. Hence I am glad to upgrade my rating.

### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 1

**comment:** We thank the reviewer for their time and effort and are glad that the reviewer valued our focus on the low-resource regime and investigation of temporal context allocation.

**W1: Backbone coverage.** We agree that broader backbone coverage strengthens the generality of our findings. While V-JEPA-2 was already included in our backbone comparison in Section 5.1, our temporal context study (Sec. 5.4/5.5) previously used only InternVideo-Next. We have therefore repeated this study using V-JEPA-2 ViT-L under an identical protocol (see the two tables below).

Specifically, as in Section 5.4, the table below separates the effects of temporal modeling and input information. We compare a *reference* setting, which uses a temporal context of 16 frames in all components, with two reduced temporal context settings. *Matched* reduces both the input and temporal context to V-JEPA-2's minimum of 2 frames while *input-fixed* retains the input of 16 frames but processes them as independent two-frame segments in the backbone, PEFT, and probe. Max temporal-modeling drop is the loss from reducing only internal temporal context (Reference → Input-Fixed); max input-information drop is the additional loss from also reducing input frames (Input-Fixed → Matched). We show the results for V-JEPA-2 alongside our original InternVideo-Next results for comparison.

| | CAER | NurViD | IndustReal | MammAlps | ScanNet | VSPW |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| | top-1 ↑ | top-1 ↑ | top-1 ↑ | top-1 ↑ | AbsRel ↓ | mIoU ↑ |
| | *Appearance* | *Appearance* | *Motion* | *Motion* | *Spatial* | *Spatial* |
| **InternVideo-Next ViT-B** | | | | | | |
| Reference ($T_c=16$) | 62.4 | 85.7 | 68.8 | 72.9 | 0.140 | 49.5 |
| Matched ($T_c=2$) | 56.0 | 85.1 | 59.9 | 67.6 | 0.195 | 48.6 |
| Input-Fixed ($T_c=2$) | 60.3 | 85.2 | 60.3 | 68.5 | 0.143 | 50.5 |
| Max temporal-modeling drop | 2.1 (3.3%) | 0.5 (0.6%) | 8.5 (12.3%) | 4.4 (6.1%) | 0.003 (1.9%) | −1.0 (−2.0%) |
| Max input-information drop | 4.4 (7.0%) | 0.1 (0.1%) | 0.4 (0.7%) | 0.9 (1.2%) | 0.052 (37.1%) | 1.9 (3.7%) |
| **V-JEPA-2 ViT-L** | | | | | | |
| Reference ($T_c=16$) | 58.1 | 84.0 | 66.3 | 75.2 | 0.139 | 46.9 |
| Matched ($T_c=2$) | 50.4 | 82.2 | 52.8 | 71.0 | 0.150 | 43.6 |
| Input-Fixed ($T_c=2$) | 56.1 | 83.2 | 58.4 | 72.8 | 0.142 | 44.5 |
| Max temporal-modeling drop | 2.0 (3.5%) | 0.8 (1.0%) | 7.9 (12.0%) | 2.3 (3.1%) | 0.003 (2.0%) | 2.4 (5.2%) |
| Max input-information drop | 5.7 (9.8%) | 1.0 (1.2%) | 5.6 (8.5%) | 1.8 (2.5%) | 0.008 (6.1%) | 0.9 (1.9%) |


Similarly, as in Section 5.5, the table below examines where temporal context should be allocated. Starting from *input-fixed*, where all components process independent two-frame segments, we allow either the backbone, PEFT module, or probe to jointly process all 16 frames while keeping the remaining components at two frames. This isolates the benefit of long temporal context within each component. We again report the V-JEPA-2 results alongside our original InternVideo-Next results for comparison.

| | CAER | NurViD | IndustReal | MammAlps | ScanNet | VSPW |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| | top-1 ↑ | top-1 ↑ | top-1 ↑ | top-1 ↑ | AbsRel ↓ | mIoU ↑ |
| | *Appearance* | *Appearance* | *Motion* | *Motion* | *Spatial* | *Spatial* |
| **InternVideo-Next ViT-B** | | | | | | |
| Reference ($T=16$) | 62.4 | 85.7 | 68.8 | 72.9 | 0.140 | 49.5 |
| Input-Fixed ($T_c=2$) | 60.3 | 85.2 | 60.3 | 68.5 | 0.143 | 50.5 |
| + Backbone Fixed | 60.5 | 87.6 | 68.8 | 73.0 | 0.135 | 53.1 |
| + PEFT Fixed | 59.2 | 86.5 | 62.0 | 68.7 | 0.143 | 49.4 |
| + Probe Fixed | 60.3 | 86.1 | 61.2 | 68.1 | 0.151 | 43.8 |
| **V-JEPA-2 ViT-L** | | | | | | |
| Reference ($T=16$) | 58.1 | 84.0 | 66.3 | 75.2 | 0.139 | 46.9 |
| Input-Fixed ($T_c=2$) | 56.1 | 83.2 | 58.4 | 72.8 | 0.142 | 44.5 |
| + Backbone Fixed | 58.3 | 83.2 | 65.3 | 74.0 | 0.123 | 46.6 |
| + PEFT Fixed | 57.1 | 83.8 | 61.5 | 71.3 | 0.143 | 44.7 |
| + Probe Fixed | 57.0 | 81.7 | 58.7 | 73.5 | 0.150 | 41.3 |

Across both experiments V-JEPA-2 reproduces the trends observed with InternVideo-Next. From the first table above we see that appearance and spatial tasks benefit primarily from more input frames, while motion tasks depend on temporal modeling. The second table above again shows that temporal context should be allocated selectively to the backbone if needed. The main difference we observe between InternVideo-Next and V-JEPA-2 is on VSPW, where V-JEPA-2 shows a non-negligible temporal-modeling drop (5.2%), while for InternVideo-Next the spatial degradation came entirely from reduced input frames. This suggests V-JEPA-2 relies somewhat more on backbone temporal modeling for dense prediction. However, the resulting recommendation to allocate temporal context to the backbone and not to the probe is unchanged. We will add these results to the final version.

#### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 2

**comment:** **W2: Joint temporal context search space.** We agree that searching the full joint space may yield interesting configurations beyond those evaluated and will make this limitation more prominent. However, the specific example of "long PEFT + short backbone" is already included in Fig. 4: in *PEFT-fixed*, the PEFT module uses a temporal context of 16, while the backbone and probe use a temporal context of 2. This is generally less effective than allocating temporal context to the backbone, however on motion tasks the longer PEFT can somewhat compensate for the reduced backbone context. More broadly, Figure 4 evaluates fixing each component at $T=16$ while reducing the other two, allowing us to isolate the contribution of temporal context in each component.

**W3: Probe block in Fig. 1b.** The probe block is intentionally omitted in Figure 1b as prior work applying standard PEFT to video backbones does so in combination with a linear classifier (depicted in the figure) rather than a task-specific probe. We will clarify this distinction in the figure caption.

**Q1: Positional embeddings vs. aggregation.** Temporal positional encodings are introduced in the backbone before its tokens reach the probe and are therefore handled identically across probe designs. VDA additionally uses its own absolute positional encoding with its temporal self-attention, following its original design for full videos, therefore no mismatch is introduced by extending its context. DPT, in contrast, operates independently per-frame and does not take temporal context into account; we will make this explicit in the paper. We therefore attribute the effect to the aggregation itself rather than to a positional-encoding mismatch.

**Q2: Inference memory footprint.** The models studied are non-autoregressive encoders applied once per clip, and therefore do not store a KV cache during inference. We instead measure peak inference memory, which varies only modestly across PEFT methods (4.16–4.92 GB) and remains nearly constant across temporal context configurations, including long PEFT context. This is because input-fixed configurations process the same number of tokens regardless of where context is allocated. Memory decreases only when the input itself is shortened in the matched setting, at a substantial cost to accuracy. We will add these measurements to Table 3, as shown below.

| Method | Params | Peak Mem | Throughput |
|:--|:--:|:--:|:--:|
| | (M) ↓ | (GB) ↓ | Clips/s ↑ |
| SSF | **7.6** | 4.92 | 217.4 |
| BPT | 8.5 | 4.21 | 244.3 |
| AdaptFormer | 11.3 | 4.18 | **255.9** |
| ST-Adapter | 12.9 | 4.58 | 234.5 |
| LoRA | 11.7 | **4.16** | 244.4 |

**Q3: Low-quality settings.** For low frame rates, our results suggest that current foundation models lean heavily on strong per-frame appearance representations. For example, the image-pretrained DINOv3 already performs remarkably close to InternVideo-Next on several tasks (Table 2), even with very light temporal adaptation. We would therefore expect a low-frame-rate regime to shift the balance further in favor of image-pretrained backbones. For resolution we do not necessarily expect our overall conclusions to change, although we have not evaluated either setting and therefore cannot be certain.

## Official Review, by Reviewer vGha, Jun 21 2026

**title:** In-depth curated analyses of low-resource video adaptation

**summary:** The paper makes two main contributions: (i) it categorizes and analyzes PEFT strategies for video understanding, providing a clear overview of available methods and their behavior when adapted to videos; (ii) it runs extensive experiments across these strategies and multiple models, yielding useful and clearly presented findings. The supplementary material includes helpful reproduction details.

**contribution type check:** Yes

**strengths:** - The work is well motivated, offering actionable insights for future research on PEFT strategies in video understanding.
- The paper clearly distinguishes the different task types that "video understanding" covers. Interestingly, conclusions differ by task type, highlighting the importance of architectural choices in low-resource domains.
- Thorough evaluation covering all major PEFT strategies and multiple backbones. The key result is the trade-off between temporal reasoning (driven by attention heads) and spatial understanding. Temporal context allocation proves key for some tasks but not for others, implying different design choices per task.
- The paper is well written, with clear formalization of both strategies and design choices. The organization is logical and subsection conclusions are actionable, making this a solid foundation for future work.

**weaknesses:** - The paper targets low-resource, specialized domains. However, modern streaming benchmarks mix task types while lacking training data (*e.g.*, OVO-Bench, StreamingBench). An analysis extending these findings to such settings would strengthen the work.
- No error bars or statistical significance are reported. The authors acknowledge this in the checklist, citing the computational cost of repeating experiments. While results are already extensive and solid, running at least the most important configurations multiple times would help frame statistical errors.
- Minor: code is promised upon acceptance but not yet released.

**ethical concerns:** No or very minor ethics concerns only

**ethical comments:** Broader impacts are discussed in Section 6 and Appendix D, covering both positive aspects (*e.g.*, healthcare, scientific imaging, manufacturing) and negative ones (*e.g.*, surveillance and automated monitoring).

**reproducibility:** Partly

**reproducibility comments:** Code has not yet been released, but will be released upon acceptance. Considering the potential relevance of this work for the field, code release is important to allow future research to bootstrap quickly.
The paper describes well all the procedures, architectures, and experiments, so it should be possible to reproduce results by re-implementing everything. However, I believe that releasing code in this case is important, given the amount of models and architectures benchmarked.

**dataset assessment:** NA - no dataset included

**dataset comments:** No new dataset is released. The paper curates six existing datasets and explains the rationale for each, but contributes no new data or annotations.

**limitations:** - Extension to multi-task, streaming benchmarks (see weaknesses).
- No error bars or statistical significance.
- Only ViT architectures evaluated.
- Code not yet released.

**questions:** 1. Beyond the stated criteria, how were the six datasets selected? Were any datasets considered and later rejected?
2. How sensitive are the conclusions to the choice of backbone architecture? Does ViT play a significant / major role in the conclusions?
3. How would the findings change for multi-task or streaming benchmarks (such as OVO-Bench and StreamingBench)?

**rating:** 5

**confidence:** 4

**paper formatting concerns:** None

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** I am maintaining my score as an Accept. As detailed in my response to the rebuttal, the authors have thoroughly addressed all of my initial weaknesses and questions. The addition of error bars, the clarification on dataset selection, the code inspection, and the extra cross-backbone experiments (V-JEPA-2 and DINOv3) significantly strengthened the paper. It is a solid and rigorous contribution that is worth being published.

### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 1

**comment:** We thank the reviewer for their time and effort and are glad that the reviewer appreciated our actionable insights and thorough evaluation, and valued the distinction between the different task types within video understanding.

**W1 & Q3: Multi-task streaming benchmarks.** We agree that extending our findings to multi-task streaming benchmarks such as OVO-Bench and StreamingBench would be interesting. However, these benchmarks target online video question answering and are evaluation-only, without accompanying training data. They are therefore typically evaluated zero-shot with video-LLMs, whereas our study examines adaptation of encoder backbones to a downstream task with a small amount of training data. A direct extension is not possible and would require defining an adaptation protocol for these benchmarks, rather than directly applying our current experimental setup. As LLM-backed video models are typically built on encoders of the kind we analyze, we see our findings as complementary to this direction. In particular, our results suggest that the appropriate PEFT strategy and temporal context allocation may depend on whether a streaming question requires appearance, motion, or spatial information. We will discuss streaming benchmarks and LLM-backed video models in the related work and note this extension as future work.

**W2: Error bars and statistical significance.** Our original evaluation included an extensive hyperparameter search, meaning that each method was evaluated over multiple runs with different hyperparameter configurations rather than under a single potentially favorable or unfavorable setting. We agree that variance is equally important for an empirical study and have therefore rerun the PEFT comparison of Table 3 with 5 random seeds, using the selected hyperparameters. The table below reports mean ± standard deviation for representative methods per paradigm (selective: SSF, additive: BPT, adapter: AdaptFormer and ST-Adapter, low-rank: LoRA). We will update the paper with standard deviations for all methods in the final version.

| Method | Params | Peak Mem | CAER | NurViD | IndustReal | MammAlps | Clips/s ↑ | ScanNet | VSPW | Frames/s ↑ |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| | (M) ↓ | (GB) ↓ | top-1 ↑ | top-1 ↑ | top-1 ↑ | top-1 ↑ | | AbsRel ↓ | mIoU ↑ | |
| | | | *Appearance* | *Appearance* | *Motion* | *Motion* | | *Spatial* | *Spatial* | |
| SSF | **7.6** | 4.92 | 60.2±1.2 | 85.7±0.7 | 65.4±0.6 | 67.4±2.0 | 217.4 | **0.146**±0.003 | 47.0±0.2 | 1558.3 |
| BPT | 8.5 | 4.21 | 60.2±0.5 | 85.7±0.6 | 65.0±1.0 | 70.0±1.4 | 244.3 | 0.156±0.005 | 48.7±0.4 | 1554.2 |
| AdaptFormer | 11.3 | 4.18 | 60.2±1.3 | 86.0±0.6 | 66.7±0.3 | **71.1**±0.5 | **255.9** | 0.151±0.004 | **49.9**±0.5 | **1807.5** |
| ST-Adapter | 12.9 | 4.58 | **60.9**±0.8 | **86.2**±0.8 | *67.0*±0.3 | 69.9±1.5 | 234.5 | *0.148*±0.003 | *49.2*±0.5 | 1692.9 |
| LoRA | 11.7 | **4.16** | *60.7*±1.0 | *86.0*±0.6 | **68.1**±0.2 | *70.0*±2.5 | *244.4* | 0.163±0.010 | 47.3±0.6 | *1728.7* |

*Mean ± sample std over 5 seeds, using the best hyperparameters found in Table 3. **Best** and *second-best* are highlighted.*

The spatial task results are particularly stable: standard deviations are 0.2–0.5 mIoU on VSPW and 0.003–0.005 AbsRel on ScanNet for all methods except LoRA. Together with the corresponding trends across different backbones in Table 2 of the main paper, these results support our conclusion that MLP-adapting methods (AdaptFormer, ST-Adapter) outperform low-rank ones on spatial tasks. On motion tasks, our conclusion that LoRA works best remains clear on IndustReal, but the high standard deviation on MammAlps prevents the same conclusion there. We will accordingly nuance the claim that LoRA is best for motion tasks and include an explicit variance discussion with these error bars in the main text. On the appearance tasks, once variance is taken into account, most PEFT methods perform similarly in Top-1 accuracy. We will therefore revise our claims: the evaluated PEFT methods perform similarly on appearance tasks, while LoRA's advantage on motion tasks is dataset-dependent.

Importantly, the PEFT comparison is the part of our study where many of the relevant performance differences are smallest. The observed seed variability is substantially smaller than the effects supporting the paper's other main conclusions. In particular, the temporal context experiments show large changes, while the principal backbone and probe trends recur across multiple datasets or configurations. We will nevertheless soften interpretations based on narrow differences elsewhere and include explicit discussion of the variance throughout the paper.

#### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 2

**comment:** **W3: Code release.** To support reproduction and extension of this study, we will provide a unified, single-entry-point codebase in which all backbones, PEFT methods and probes are implemented under one training and evaluation protocol. Future PEFT methods can easily be added and evaluated under the exact benchmark setup. We share an anonymized preliminary version at this [ANONYMOUS_LINK](https://anonymous.4open.science/r/video-peft-AF31/README.md) and on paper acceptance will release the complete version with full documentation, deterministic configurations, scripts reproducing the main experiments, exact hyperparameter ranges and selected settings, and a system test with reference output. We would also welcome suggestions for improving the usability of the codebase for evaluating new methods, as this is important to us. The code will be released under an MIT license, while any incorporated third-party code will retain its original license, with all sources and licenses clearly documented in the repository.

**Q1: Dataset selection.** Beyond the stated criteria, we selected two complementary datasets for each task type (appearance, motion and spatial), while ensuring that all datasets supported the same RGB input, probe comparisons and temporal context experiments. We initially considered UCF101 [R1], HMDB51 [31] and Diving48 [R2] as these are the standard benchmarks used to evaluate PEFT methods for video understanding. These were excluded as they are relatively large and drawn from web-video distributions likely to resemble, and potentially overlap with, pretraining data. We also considered CholecTrack20 [R3], a low-resource surgical tracking dataset. However, this task requires initial object coordinates to be incorporated into the probe, preventing the evaluation of multiple probe designs as well as the temporal context experiments. For the same reason we excluded Waymo Open [R4] and video object segmentation tasks. We will summarize these additional selection considerations in the appendix.

**Q2: Sensitivity to backbone architecture.** We focus on ViTs as they underpin almost all current vision foundation models, and several of the evaluated PEFT methods are ViT-specific. Within this architectural family, our conclusions are not tied to a single backbone (see our response to W1 for reviewer Krpf). We cannot verify whether our conclusions transfer to other architectures such as state-space video models, and we will acknowledge this explicitly in the limitations section.

**References**

[R1] K. Soomro et al. UCF101: A dataset of 101 human action classes from videos in the wild. arXiv:1212.0402, 2012.

[R2] Y. Li et al. RESOUND: Towards action recognition without representation bias. In European Conference on Computer Vision (ECCV), 2018.

[R3] C. I. Nwoye et al. CholecTrack20: A multi-perspective tracking dataset for surgical tools. In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025.

[R4] P. Sun et al. Scalability in perception for autonomous driving: Waymo Open Dataset. In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020.

### Official Comment, by Reviewer vGha, Jul 31 2026

**comment:** Thank you for the detailed rebuttal. Below is my evaluation of your responses.

- Error bars and revised claims (W2): re-running Tab. 3 across five seeds and adjusting your claims accordingly is exactly what was needed. In my opinion, allowing the variance to nuance the appearance- and motion-task findings builds trust in the paper's conclusions.
- Streaming benchmarks (W1 and Q3): I accept that a direct extension to OVO-Bench or StreamingBench (or similar streaming-based benchmarks) is unfeasible given the difference between your training-based setup and their zero-shot evaluation protocol, especially in the constrained timeframe of the rebuttal. Addressing this contrast in the related work section and framing it as future work is a fair resolution.
-Dataset selection (Q1): thank you for the specific details regarding UCF101, HMDB51, Diving48, CholecTrack20, and Waymo. This resolves my question, and I recommend including a brief version of this explanation in the appendix as planned.
- Code release: I appreciate you sharing the anonymized repository. I've taken a look at the code and everything seems reasonable. Given the single entry point, I believe and hope that it will make future research rely on your work more easily. Your release plan seems concrete and fully addresses my initial concern.
- Backbone sensitivity (Q2): I would mark it as fully resolved. The additional V-JEPA-2 replication confirms your core takeaways on a second architecture. Moreover, the DINOv3 spot-check demonstrates that probe-aggregation degradation holds even without video pretraining. Together with the structural rationale for using ST-Adapter, I no longer consider the single backbone setup a limitation. Please ensure these cross-backbone results are included in the main text or a clearly signed appendix.

Summary: this rebuttal meaningfully strengthened the submission. I appreciated the rigor shown in updating claims based on experimental variance and expanding the temporal-context study across multiple backbones.

## Official Review, by Reviewer Krpf, Jul 19 2026

**title:** official review of reviewer Krpf

**summary:** This paper studies parameter-efficient adaptation for low-resource video understanding. It compares image- and video-pretrained backbones, different PEFT methods and probes on six datasets, and further analyzes how temporal context should be distributed across the backbone, PEFT modules and probe. The main findings are that video-pretrained models are generally better for appearance and motion tasks, LoRA performs best on appearance/motion while AdaptFormer is stronger on spatial tasks, and temporal modeling mainly relies on the backbone.

**contribution type check:** Yes

**strengths:** 1. The evaluation is comprehensive, covering multiple backbones, PEFT methods, probes and task types.
2. The temporal-context analysis is useful. Separating the number of input frames from internal temporal modeling provides some practical insights.
3. The paper is clearly written and easy to follow.

**weaknesses:** 1. The temporal-context study only uses one backbone, ST-Adapter and one probe, so the conclusions may not generalize.
2. Each task category contains only two datasets, making the appearance/motion/spatial conclusions somewhat less convincing..
3. Some explanations, such as LoRA favoring motion and AdaptFormer favoring spatial tasks, are intuitive but lack supporting evidence.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** No

**dataset assessment:** NA - no dataset included

**dataset comments:** NA - no new dataset included

**limitations:** Yes

**questions:** Why is ST-Adapter used for the temporal-context experiments instead of LoRA or AdaptFormer?

**rating:** 4

**confidence:** 4

**paper formatting concerns:** N/A

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** After carefully reading the rebuttal and other reviewers' comments, I decide to maintain my score.

### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 1

**comment:** We thank the reviewer for their time and effort and are glad that the reviewer found our evaluation comprehensive and our temporal context analysis useful.

**W1: Single setting in the temporal context study.** We agree that broader coverage strengthens the generality of our findings. We have therefore repeated this study using V-JEPA-2 ViT-L as a backbone under an identical protocol (see the two tables below).

Specifically, as in Section 5.4, the table below separates the effects of temporal modeling and input information. We compare a *reference* setting, which uses a temporal context of 16 frames in all components, with two reduced temporal context settings. *Matched* reduces both the input and temporal context to V-JEPA-2's minimum of 2 frames while *input-fixed* retains the input of 16 frames but processes them as independent two-frame segments in the backbone, PEFT, and probe. Max temporal-modeling drop is the loss from reducing only internal temporal context (Reference → Input-Fixed); max input-information drop is the additional loss from also reducing input frames (Input-Fixed → Matched). We show the results for V-JEPA-2 alongside our original InternVideo-Next results for comparison.

| | CAER | NurViD | IndustReal | MammAlps | ScanNet | VSPW |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| | top-1 ↑ | top-1 ↑ | top-1 ↑ | top-1 ↑ | AbsRel ↓ | mIoU ↑ |
| | *Appearance* | *Appearance* | *Motion* | *Motion* | *Spatial* | *Spatial* |
| **InternVideo-Next ViT-B** | | | | | | |
| Reference ($T_c=16$) | 62.4 | 85.7 | 68.8 | 72.9 | 0.140 | 49.5 |
| Matched ($T_c=2$) | 56.0 | 85.1 | 59.9 | 67.6 | 0.195 | 48.6 |
| Input-Fixed ($T_c=2$) | 60.3 | 85.2 | 60.3 | 68.5 | 0.143 | 50.5 |
| Max temporal-modeling drop | 2.1 (3.3%) | 0.5 (0.6%) | 8.5 (12.3%) | 4.4 (6.1%) | 0.003 (1.9%) | −1.0 (−2.0%) |
| Max input-information drop | 4.4 (7.0%) | 0.1 (0.1%) | 0.4 (0.7%) | 0.9 (1.2%) | 0.052 (37.1%) | 1.9 (3.7%) |
| **V-JEPA-2 ViT-L** | | | | | | |
| Reference ($T_c=16$) | 58.1 | 84.0 | 66.3 | 75.2 | 0.139 | 46.9 |
| Matched ($T_c=2$) | 50.4 | 82.2 | 52.8 | 71.0 | 0.150 | 43.6 |
| Input-Fixed ($T_c=2$) | 56.1 | 83.2 | 58.4 | 72.8 | 0.142 | 44.5 |
| Max temporal-modeling drop | 2.0 (3.5%) | 0.8 (1.0%) | 7.9 (12.0%) | 2.3 (3.1%) | 0.003 (2.0%) | 2.4 (5.2%) |
| Max input-information drop | 5.7 (9.8%) | 1.0 (1.2%) | 5.6 (8.5%) | 1.8 (2.5%) | 0.008 (6.1%) | 0.9 (1.9%) |


Similarly, as in Section 5.5, the table below examines where temporal context should be allocated. Starting from *input-fixed*, where all components process independent two-frame segments, we allow either the backbone, PEFT module, or probe to jointly process all 16 frames while keeping the remaining components at two frames. This isolates the benefit of long temporal context within each component. We again report the V-JEPA-2 results alongside our original InternVideo-Next results for comparison.

| | CAER | NurViD | IndustReal | MammAlps | ScanNet | VSPW |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| | top-1 ↑ | top-1 ↑ | top-1 ↑ | top-1 ↑ | AbsRel ↓ | mIoU ↑ |
| | *Appearance* | *Appearance* | *Motion* | *Motion* | *Spatial* | *Spatial* |
| **InternVideo-Next ViT-B** | | | | | | |
| Reference ($T=16$) | 62.4 | 85.7 | 68.8 | 72.9 | 0.140 | 49.5 |
| Input-Fixed ($T_c=2$) | 60.3 | 85.2 | 60.3 | 68.5 | 0.143 | 50.5 |
| + Backbone Fixed | 60.5 | 87.6 | 68.8 | 73.0 | 0.135 | 53.1 |
| + PEFT Fixed | 59.2 | 86.5 | 62.0 | 68.7 | 0.143 | 49.4 |
| + Probe Fixed | 60.3 | 86.1 | 61.2 | 68.1 | 0.151 | 43.8 |
| **V-JEPA-2 ViT-L** | | | | | | |
| Reference ($T=16$) | 58.1 | 84.0 | 66.3 | 75.2 | 0.139 | 46.9 |
| Input-Fixed ($T_c=2$) | 56.1 | 83.2 | 58.4 | 72.8 | 0.142 | 44.5 |
| + Backbone Fixed | 58.3 | 83.2 | 65.3 | 74.0 | 0.123 | 46.6 |
| + PEFT Fixed | 57.1 | 83.8 | 61.5 | 71.3 | 0.143 | 44.7 |
| + Probe Fixed | 57.0 | 81.7 | 58.7 | 73.5 | 0.150 | 41.3 |

Across both experiments V-JEPA-2 reproduces the trends observed with InternVideo-Next. From the first table above we see that appearance and spatial tasks benefit primarily from more input frames, while motion tasks depend on temporal modeling. The second table above again shows that temporal context should be allocated selectively to the backbone if needed. The main difference we observe between InternVideo-Next and V-JEPA-2 is on VSPW, where V-JEPA-2 shows a non-negligible temporal-modeling drop (5.2%), while for InternVideo-Next the spatial degradation came entirely from reduced input frames. This suggests V-JEPA-2 relies somewhat more on backbone temporal modeling for dense prediction. However, the resulting recommendation to allocate temporal context to the backbone and not to the probe is unchanged. We will add these results to the final version.

#### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 2

**comment:** **W2: Two datasets per task category.** We will be careful not to overstate category-level claims. While each category contains two datasets, these were chosen to differ substantially in domain, viewpoint, label space and annotation granularity. Despite these differences, the datasets within each category show common trends that often differ from those in other categories. These trends are also reproduced with a second backbone (W1). This provides evidence that the observed patterns relate to the capabilities required by each task type rather than being specific to a particular dataset. We agree that additional datasets would provide broader support and will note this in the limitations.

**W3: LoRA vs. AdaptFormer explanation.** Our experiments provide empirical evidence that LoRA performs better on motion tasks and AdaptFormer on spatial tasks, but do not directly establish the mechanisms underlying these differences. The architectural explanations offered in the discussion were intended as hypotheses. We will revise the wording to make this distinction clear and avoid implying that these explanations have been experimentally verified.

**Q1: Choice of ST-Adapter for the temporal context experiments.** The temporal context experiments ask how temporal context should be distributed across backbone, PEFT and probe. We thus require a PEFT method whose temporal context can be varied independently of the backbone. LoRA directly modifies the backbone's existing weight matrices and is therefore bounded by the backbone's temporal context. ST-Adapter instead includes an explicit depthwise temporal convolution, allowing it to integrate information across segments even when the backbone's temporal context is limited. It is thus the PEFT method that makes temporal context experiments possible. We will make this reasoning explicit in Section 5.4.

##### Official Comment, by Reviewer Krpf, Aug 03 2026

**comment:** Thank you for your detailed and sincere response. I will maintain my score.

## Official Review, by Reviewer SNtL, Jul 20 2026

**title:** Review of "Where Do We (Not) Need Temporal Context in Low-Resource Video Task Adaptation?"

**summary:** This paper presents a systematic diagnostic and benchmark study evaluating parameter-efficient fine-tuning (PEFT) and probing strategies for low-resource video understanding tasks. The authors point out that existing methods arbitrarily confine temporal reasoning to a single component (e.g., backbone, PEFT, or probe). To address this, they curate a benchmark of six low-resource datasets (CAER, NurViD, IndustReal, MammAlps, ScanNet, VSPW) that require appearance, motion, and spatial understanding. Key findings include: (1) pairing standard PEFT (e.g., LoRA, AdaptFormer) with an attentive probe on a video-pretrained backbone outperforms image-to-video PEFT approaches; (2) LoRA excels on motion and appearance tasks, while AdaptFormer is better suited for spatial tasks; (3) a simple attentive probe works consistently well across tasks when combined with PEFT; and (4) the necessity and optimal placement of temporal modeling vary heavily depending on the task type.

**contribution type check:** Yes

**strengths:** 1) Novel and Practical Analytical Perspective: Moving beyond simply asking "which PEFT is better," the authors introduce a highly original framework to analyze how "temporal context" should be distributed and controlled across the backbone, PEFT, and probe components (Matched vs. Distributed).
2) Focus on Genuine Low-Resource Environments: Instead of subsampling large web datasets, the authors thoughtfully curated datasets from specialized domains where data scarcity is structural, such as medical (NurViD), industrial assembly (IndustReal), and wildlife monitoring (MammAlps).
3) Actionable Guidelines: The paper provides empirical, immediately applicable insights, such as recommending standard PEFT on video backbones over image-to-video adapters, and demonstrating that low-capacity probes struggle to preserve spatial details while integrating temporal context, thus advising against temporal probes in spatially dense tasks.

**weaknesses:** 1) Over-reliance on a Single Backbone: While Section 5.1 compares multiple backbones (e.g., DINOv3, SigLIP2, InternVideo-Next), the core contributions—the PEFT comparison (Section 5.2) and the temporal context distribution experiments (Sections 5.4 and 5.5)—rely almost exclusively on a single model, `InternVideo-Next ViT-B`. It remains unproven whether these temporal distribution trends hold true across other architectures.
2) Lack of Statistical Significance: Despite being an empirical benchmark study, the core experiments lack multi-seed runs and error bars. The authors acknowledge in the checklist (Item 7) that they could not repeat experiments due to computational costs. Since performance differences between PEFT methods are often within a narrow 1-2% margin, the absence of statistical reliability is a critical weakness for the Evaluations and Datasets track.
3) Track Fit and Lack of Novel Assets: The paper repurposes six existing datasets but does not introduce a fundamentally new dataset. For a benchmark to be highly valuable in this track, a unified evaluation API or toolkit is typically expected. In its current form, this manuscript reads much more like a main-track empirical analysis paper than a dedicated dataset/benchmark paper.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** Yes

**limitations:** The authors adequately acknowledge their limitations in Section 6. They note that the joint search space across the backbone, per-layer PEFT, and probe temporal contexts is combinatorially large. Consequently, they only varied one or two components at a time while fixing the others. The possibility that optimal configurations exist within the unexplored joint interactions remains a clear limitation.

**questions:** 1) Backbone Generalizability: The author concluded that temporal modeling in the probe harms spatial tasks when using the InternVideo-Next backbone. Would this same degradation occur if a purely image-based backbone, such as DINOv3, were used instead?
2) Reliability of Results: Without error bars (as noted in Checklist Item 7), how can we be confident that the marginal superiorities of specific PEFT methods (e.g., LoRA outperforming BPT or AdaptFormer in Table 3) are not merely the result of random seed variance or noise?
3) Benchmark Contribution: Aside from curating six existing datasets, will there be a unified software framework or codebase provided so that future researchers can easily evaluate their own novel PEFT methods within this exact benchmark setup?

**rating:** 4

**confidence:** 4

**paper formatting concerns:** 1) Figures 3 and 4 present the core claims of the paper regarding temporal modeling, but they are quite cluttered because multiple task results are squeezed into small plots. For better readability, it would be highly effective to promote one key single-dataset plot from Appendix C to the main text as a larger representative example.
2) While the honest admission of lacking error bars in Checklist Item 7 is appreciated for academic integrity, it is concerning that an empirical benchmark paper does not offer any statistical defense or discussion of variance in the main text to compensate for this omission.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The authors thoroughly addressed all reviewers' concerns by providing extensive experiments on additional backbones (V-JEPA-2, DINOv3), adding 5-seed statistical reliability analysis, and promising a unified codebase for the benchmark. Since all reviewers' key technical doubts regarding generalizability and empirical rigor have been completely resolved, I am glad to maintain my initial score (4: Borderline Accept).

### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 1

**comment:** We thank the reviewer for their time and effort and are happy they found our temporal context analysis novel and appreciated our focus on low-resource settings.

**W1: Backbone coverage.** We agree that broader backbone coverage strengthens the generality of our findings and have repeated this study with V-JEPA-2 ViT-L under an identical protocol (two tables below).

As in Section 5.4, the first table separates the effects of temporal modeling and input information. We compare a *reference* setting (temporal context of 16 frames in all components) with two reduced settings. *Matched* reduces both input and temporal context to V-JEPA-2's minimum of 2 frames, while *input-fixed* keeps 16 input frames but processes them as independent two-frame segments in the backbone, PEFT, and probe. Max temporal-modeling drop is the loss from reducing only internal temporal context (Reference → Input-Fixed); max input-information drop is the additional loss from also reducing input frames (Input-Fixed → Matched). Original InternVideo-Next results are shown for comparison.

| | CAER | NurViD | IndustReal | MammAlps | ScanNet | VSPW |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| | top-1 ↑ | top-1 ↑ | top-1 ↑ | top-1 ↑ | AbsRel ↓ | mIoU ↑ |
| | *Appearance* | *Appearance* | *Motion* | *Motion* | *Spatial* | *Spatial* |
| **InternVideo-Next ViT-B** | | | | | | |
| Reference ($T_c=16$) | 62.4 | 85.7 | 68.8 | 72.9 | 0.140 | 49.5 |
| Matched ($T_c=2$) | 56.0 | 85.1 | 59.9 | 67.6 | 0.195 | 48.6 |
| Input-Fixed ($T_c=2$) | 60.3 | 85.2 | 60.3 | 68.5 | 0.143 | 50.5 |
| Max temporal-modeling drop | 2.1 (3.3%) | 0.5 (0.6%) | 8.5 (12.3%) | 4.4 (6.1%) | 0.003 (1.9%) | −1.0 (−2.0%) |
| Max input-information drop | 4.4 (7.0%) | 0.1 (0.1%) | 0.4 (0.7%) | 0.9 (1.2%) | 0.052 (37.1%) | 1.9 (3.7%) |
| **V-JEPA-2 ViT-L** | | | | | | |
| Reference ($T_c=16$) | 58.1 | 84.0 | 66.3 | 75.2 | 0.139 | 46.9 |
| Matched ($T_c=2$) | 50.4 | 82.2 | 52.8 | 71.0 | 0.150 | 43.6 |
| Input-Fixed ($T_c=2$) | 56.1 | 83.2 | 58.4 | 72.8 | 0.142 | 44.5 |
| Max temporal-modeling drop | 2.0 (3.5%) | 0.8 (1.0%) | 7.9 (12.0%) | 2.3 (3.1%) | 0.003 (2.0%) | 2.4 (5.2%) |
| Max input-information drop | 5.7 (9.8%) | 1.0 (1.2%) | 5.6 (8.5%) | 1.8 (2.5%) | 0.008 (6.1%) | 0.9 (1.9%) |

As in Section 5.5, the second table examines where temporal context should be allocated. Starting from *input-fixed*, we let either the backbone, PEFT module, or probe jointly process all 16 frames while the other components stay at two frames, isolating the benefit of long temporal context per component.

| | CAER | NurViD | IndustReal | MammAlps | ScanNet | VSPW |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| | top-1 ↑ | top-1 ↑ | top-1 ↑ | top-1 ↑ | AbsRel ↓ | mIoU ↑ |
| | *Appearance* | *Appearance* | *Motion* | *Motion* | *Spatial* | *Spatial* |
| **InternVideo-Next ViT-B** | | | | | | |
| Reference ($T=16$) | 62.4 | 85.7 | 68.8 | 72.9 | 0.140 | 49.5 |
| Input-Fixed ($T_c=2$) | 60.3 | 85.2 | 60.3 | 68.5 | 0.143 | 50.5 |
| + Backbone Fixed | 60.5 | 87.6 | 68.8 | 73.0 | 0.135 | 53.1 |
| + PEFT Fixed | 59.2 | 86.5 | 62.0 | 68.7 | 0.143 | 49.4 |
| + Probe Fixed | 60.3 | 86.1 | 61.2 | 68.1 | 0.151 | 43.8 |
| **V-JEPA-2 ViT-L** | | | | | | |
| Reference ($T=16$) | 58.1 | 84.0 | 66.3 | 75.2 | 0.139 | 46.9 |
| Input-Fixed ($T_c=2$) | 56.1 | 83.2 | 58.4 | 72.8 | 0.142 | 44.5 |
| + Backbone Fixed | 58.3 | 83.2 | 65.3 | 74.0 | 0.123 | 46.6 |
| + PEFT Fixed | 57.1 | 83.8 | 61.5 | 71.3 | 0.143 | 44.7 |
| + Probe Fixed | 57.0 | 81.7 | 58.7 | 73.5 | 0.150 | 41.3 |

V-JEPA-2 reproduces the trends of InternVideo-Next in both experiments: appearance and spatial tasks benefit primarily from more input frames, motion tasks depend on temporal modeling, and temporal context should be allocated selectively to the backbone if needed. The main difference is on VSPW, where V-JEPA-2 shows a temporal-modeling drop (5.2%) whereas InternVideo-Next's spatial degradation came entirely from reduced input frames. This suggests V-JEPA-2 relies somewhat more on backbone temporal modeling for dense prediction. However, the resulting recommendation to allocate temporal context to the backbone and not to the probe is unchanged. We will add these results to the final version.

### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 2

**comment:** **Q1: Backbone generalizability of the probe degradation.** To test whether temporal modeling in the probe also harms spatial tasks with an image-pretrained backbone, we repeated the temporal context distribution experiment with DINOv3 ViT-B (below, alongside the other backbones on the spatial tasks). DINOv3 encodes frames independently ($T_{backbone}=1$), thus "+Backbone Fixed" is not possible.

| | **IV-Next ViT-B** | **IV-Next ViT-B** | **V-JEPA-2 ViT-L** | **VJEPA-2 ViT-L** | **DINOv3 ViT-B** | **DINOv3 ViT-B** |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| | ScanNet (AbsRel ↓) | VSPW (mIoU ↑) | ScanNet (AbsRel ↓) | VSPW (mIoU ↑) | ScanNet (AbsRel ↓) | VSPW (mIoU ↑) |
| Reference ($T{=}16$) | 0.140 | 49.5 | 0.139 | 46.9 | 0.135 | 54.6 |
| Input-Fixed ($T_c{=}2$) | 0.143 | 50.5 | 0.142 | 44.5 | 0.133 | 55.0 |
| &nbsp;&nbsp;+ Backbone Fixed | 0.135 | 53.1 | 0.123 | 46.6 | – | – |
| &nbsp;&nbsp;+ PEFT Fixed | 0.143 | 49.4 | 0.143 | 44.7 | 0.134 | 54.8 |
| &nbsp;&nbsp;+ Probe Fixed | 0.151 | 43.8 | 0.150 | 41.3 | 0.145 | 54.6 |



The degradation indeed also occurs for image-pretrained DINOv3: +Probe Fixed is the worst configuration on ScanNet (0.145 vs. 0.133 for input-fixed) and provides no benefit on VSPW. Across all three backbones, long temporal context in the probe is consistently unhelpful for spatial prediction. We will add this experiment to the final version.

**W2, Q2 & F2: Reliability of Results.** Our original evaluation included an extensive hyperparameter search, so each method was evaluated over multiple runs rather than a single potentially (un)favorable setting. We agree variance is equally important and have rerun the PEFT comparison of Table 3 with 5 random seeds at the selected hyperparameters. The table below reports mean ± std for representative methods per paradigm (selective: SSF, additive: BPT, adapter: AdaptFormer, ST-Adapter, low-rank: LoRA). We will update the paper with standard deviations for all methods in the final version.

| Method | Params | Peak Mem | CAER | NurViD | IndustReal | MammAlps | Clips/s ↑ | ScanNet | VSPW | Frames/s ↑ |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| | (M) ↓ | (GB) ↓ | top-1 ↑ | top-1 ↑ | top-1 ↑ | top-1 ↑ | | AbsRel ↓ | mIoU ↑ | |
| | | | *Appearance* | *Appearance* | *Motion* | *Motion* | | *Spatial* | *Spatial* | |
| SSF | **7.6** | 4.92 | 60.2±1.2 | 85.7±0.7 | 65.4±0.6 | 67.4±2.0 | 217.4 | **0.146**±0.003 | 47.0±0.2 | 1558.3 |
| BPT | 8.5 | 4.21 | 60.2±0.5 | 85.7±0.6 | 65.0±1.0 | 70.0±1.4 | 244.3 | 0.156±0.005 | 48.7±0.4 | 1554.2 |
| AdaptFormer | 11.3 | 4.18 | 60.2±1.3 | 86.0±0.6 | 66.7±0.3 | **71.1**±0.5 | **255.9** | 0.151±0.004 | **49.9**±0.5 | **1807.5** |
| ST-Adapter | 12.9 | 4.58 | **60.9**±0.8 | **86.2**±0.8 | *67.0*±0.3 | 69.9±1.5 | 234.5 | *0.148*±0.003 | *49.2*±0.5 | 1692.9 |
| LoRA | 11.7 | **4.16** | *60.7*±1.0 | *86.0*±0.6 | **68.1**±0.2 | *70.0*±2.5 | *244.4* | 0.163±0.010 | 47.3±0.6 | *1728.7* |

*Mean ± sample std over 5 seeds, best hyperparameters from Table 3. **Best**, *second-best*.*

### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 3

**comment:** **W2, Q2 & F2: Reliability of Results (continued).** Spatial results are particularly stable (std 0.2-0.5 mIoU on VSPW, 0.003-0.005 AbsRel on ScanNet, except LoRA). Together with the corresponding trends across backbones in Table 2, this supports our conclusion that MLP-adapting methods (AdaptFormer, ST-Adapter) outperform low-rank ones on spatial tasks. On motion tasks, LoRA's advantage remains clear on IndustReal, but the high std on MammAlps prevents the same conclusion there. On appearance tasks, most PEFT methods perform similarly once variance is considered. We will therefore revise our claims: the evaluated PEFT methods perform similarly on appearance tasks, while LoRA's advantage on motion tasks is dataset-dependent.

Importantly, the PEFT comparison is the part of our study with the smallest relevant differences. The observed seed variability is substantially smaller than the effects supporting the paper's other main conclusions (the temporal context experiments show large changes, and the principal backbone and probe trends recur across multiple datasets or configurations). We will nevertheless soften interpretations based on narrow differences elsewhere and discuss variance throughout.

**W3 & Q3: Track fit.** Our submission is intended as a benchmark and analysis contribution rather than a new dataset contribution. Its central contribution is the controlled study of backbones, PEFT methods, probes, and temporal context allocation across six genuinely low-resource datasets, yielding practical conclusions for adapting video models. To support reproduction and extension, we provide a unified, single-entry-point codebase implementing all backbones, PEFT methods and probes under one training and evaluation protocol, so future PEFT methods can easily be added and evaluated under the exact benchmark setup.

An anonymized preliminary version is at [ANONYMOUS_LINK](https://anonymous.4open.science/r/video-peft-AF31/README.md), and on acceptance we will release the complete version with full documentation, deterministic configurations, scripts reproducing the main experiments, exact hyperparameter ranges and selected settings, and a system test with reference output. We welcome suggestions for improving usability for evaluating new methods. The code will be MIT-licensed, with third-party code retaining its original license, documented in the repository. We believe this combination of a systematic empirical study and a reusable evaluation framework aligns well with the Datasets & Benchmarks track.

**F1: Clarity of Figures 3 and 4.** We agree these figures are dense. In the final version we will use the additional page to enlarge both, label $T_c$ values on the plot nodes, and improve the legends.

#### Official Comment, by Reviewer SNtL, Jul 31 2026

**comment:** Thank you to the authors for their detailed and sincere response. All of my questions have been addressed, and I will maintain my score.

## Official Review, by Reviewer QqrB, Jul 21 2026

**title:** Good Evaluation Paper of Vision Foundation Models to Video Task Adaption for Low-resource Tasks

**summary:** This paper presents a comprehensive study on task adaption for vision (both image and video) foundation models for low resource tasks and datasets (niche and hard to annotate tasks, that are typically actively recorded and not scraped from internet data). The focus of this study is optimal adaption design with a wide variety of probing and parameter efficient finetuning methods. They work extends the current evaluation of the temporal model design space and evaluates it on appearance, motion and spatial oriented low-resource video tasks.
The results are clear recommendations for optimally efficient adaption of video models in a currently underrepresented setting in the literature.

**contribution type check:** Yes

**strengths:** - S1: The evaluation paper main strength is a extensive review of current video task adaption methods, a well motivated resulting evaluation gap and a clear presentation of the design space and the chosen path for the experimental design that concludes the final recommendations for the three distinct types of video tasks.

- S2:  the evaluation design covers the full rational combinations of PEFT and probing methods for video task adaption, the first time in literature.
- S3: Rigourous analysis of the impact of the input features vs temporal-modelling, see Figure 3
- S4: benchmark datasets are a good coverage of the aimed "low-resource" adaption task
- S5: covering well representative image and video foundation models including models with text feature alignment
- S6:

**weaknesses:** - W1: the gap between DinoV3 and the Video models (IV NEXT, and VJepa2) is not as big as the paper suggests, since the best DINOv3 standard adaption for DinoV3 is significantly better on Spatial and lags behind in Appearance and Motion by small amounts . doing the full study with DINOv3 as an image baseline could strengthen the claim that video models are clearly superior in low-resource video tasks.
- W2: minor: Its unclear to me what the effect of the pre-training data corpus has when comparing the Image and Video models for the low-resource tasks. does the distribution or scale differ dramatically between ViT-L based models for DINOv3 and IV-NEXT or can they be directly compared?
- W3:in Figure2: whats the reason that the efficient probe is missing in Spatial tasks? why only add PEFT to the attentive probe in Appearance? why not combine all probes with the best PEFT? this could be seen as specifically left out data.  i suppose this would strengthen the claim that attentive probe is the best general approach accross tasks.
- W4: in context of W3: can the benefits of an attentive probe diminish if weaker methods such as the efficient probe are combined with PEFT?

- W5: L284 why not use T_c = 1 for spatial tasks? 

- W6: Figure 4: the plot nodes are not labeled with T_c = 16,8,4... at least thats what assume is the case here. the same is true for the appendix figures. the +backbone fixed, + PEFT fixed + probe fixed labels seems misleading since the caption says: fixing one component while varying the other two at T_c. the part with "curves above input-fixed indicate that components improve with temporal context" is not clear to me. i thought we reduce T_c in this experiment, how does components improve with temporal context then in this case?

- W7: depth estimation (Spatial-ScanNet Benchmark dataset) is a very scalable (since recordable via RGB-D and Lidar, no human annotation) data-driven task, i suppose only the specific domain is low-resource.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** well documented experimental setup including extensive results reported in the appendix.
the metrics are standard, they do not introduce a withheld datataset.

code does not seem to published for easy reproduction of all the results.
with substantial effort it seems to be reproducable nontheless.

Update:

The authors shared an anonymous code repo, promising the release, thus increasing the chances of reproducing the results. 

I change this to a "Yes"

**dataset assessment:** NA - no dataset included

**limitations:** yes

**questions:** - Q1: whats the reason to use ST-Adapter when using a video model (i thought its used for image-->video temporal adaption) and not LoRa, when experiments suggest that LoRa performs better or comparable (Table 6 appendix)? is it required if support for temporal modeling in the PEFT blocks is wanted? 

- QW: consider substantial parts of my weaknesses as questions. either they are unclear in the paper or i misunderstood it.

**rating:** 5

**confidence:** 3

**paper formatting concerns:** no concerns

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The authors improved on the addressed weaknesses critized and offered clarification for questions raised by me.

I keep my score at accept / 5 with increased confidence in this score. Since I believe that the impact and scope of the temporal adaption  evaluation study and eval framework is too small for a strong accept /6 rating in my opinion.

### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 1

**comment:** We thank the reviewer for their time and effort and are glad that the reviewer found our evaluation comprehensive and our analysis of temporal modelling rigorous.

**W1: DINOv3 vs. video backbones.** We agree DINOv3 is competitive with video-pretrained backbones and that some of our wording overstates this gap. We will revise our conclusions to add this nuance and highlight that the strong performance of image-pretrained models with only lightweight temporal adaptation is an interesting finding in itself.

We additionally extend the temporal context distribution analysis of Section 5.5 to DINOv3 and V-JEPA-2 on the spatial tasks, as these are the tasks where DINOv3 outperforms the video backbones (see the table below). As in Section 5.5, *input-fixed* processes 16 input frames as independent two-frame segments in all components. Each "+X Fixed" variant instead keeps one component at the full context of 16 frames while the other two remain at two frames. DINOv3 encodes each frame independently ($T_{\text{backbone}}{=}1$ always), therefore no "+Backbone Fixed" variant exists for it. We find that temporal aggregation in the probe degrades performance for the image-pretrained DINOv3, indicating that this effect is not specific to video pretraining. Moreover, the gap between DINOv3 and InternVideo-Next on these spatial tasks narrows under InternVideo-Next's best setting (+Backbone Fixed). This highlights the importance of appropriate temporal context at every component for video models on dense tasks.

| | **IV-Next ViT-B** | **IV-Next ViT-B** | **V-JEPA-2 ViT-L** | **V-JEPA-2 ViT-L** | **DINOv3 ViT-B** | **DINOv3 ViT-B** |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| | ScanNet (AbsRel ↓) | VSPW (mIoU ↑) | ScanNet (AbsRel ↓) | VSPW (mIoU ↑) | ScanNet (AbsRel ↓) | VSPW (mIoU ↑) |
| Reference ($T{=}16$) | 0.140 | 49.5 | 0.139 | 46.9 | 0.135 | 54.6 |
| Input-Fixed ($T_c{=}2$) | 0.143 | 50.5 | 0.142 | 44.5 | 0.133 | 55.0 |
| &nbsp;&nbsp;+ Backbone Fixed | 0.135 | 53.1 | 0.123 | 46.6 | – | – |
| &nbsp;&nbsp;+ PEFT Fixed | 0.143 | 49.4 | 0.143 | 44.7 | 0.134 | 54.8 |
| &nbsp;&nbsp;+ Probe Fixed | 0.151 | 43.8 | 0.150 | 41.3 | 0.145 | 54.6 |

**W2: Effect of the pretraining corpus.** The pretraining corpora indeed differ substantially between models. InternVideo-Next is pretrained on 1.1M videos while DINOv3 is pretrained on 1.7B images, three orders of magnitude more samples. A direct comparison is further complicated by the fact that InternVideo-Next aligns its features to a frozen SigLIP2 teacher, which is itself trained on 10B images. Differences in their absolute performance therefore cannot be attributed to any single aspect of pretraining, as the data scale, distribution, objective, and supervision all differ. Thus, comparing backbones is not the primary focus of our study; instead, we investigate how to adapt whichever backbone one uses. We will add the pretraining scales to the paper to make this comparison explicit.

**W3 & W4: Missing probe/PEFT combinations in Figure 2.** The efficient probe [48] is not evaluated on the spatial tasks because its design does not transfer to dense prediction. For classification, it uses 32 learnable queries to aggregate the input features, allowing it to drop linear projections. The attentive probe instead uses a single learnable query for classification, extending this to one learnable query per $8{\times}8{\times}2$ output tubelet for dense tasks, giving $\frac{T}{2}\times\left(\frac{224}{8}\right)^2$ queries for a clip of $T$ frames. Extending the efficient probe in the same way would require each of the thousands of spatial query positions to have its own set of 32 queries. This vastly increases the attention cost and removes exactly what makes the probe efficient. We will explain this reasoning explicitly in the paper.

For the PEFT-probe combinations in Fig. 2, we combined PEFT with the best-performing probes per task to keep the figure readable. Consequently, for the appearance tasks PEFT is combined only with the attentive probe, as this is already the strongest probe. We agree that evaluating all combinations would be needed to claim that the attentive probe is the best, and would therefore like to clarify our conclusion. Rather than concluding that the attentive probe is best, our results suggest instead that combining PEFT with a generic attentive probe can remove the need to design a task-specific probe. This also directly relates to the reviewer's question in W4. Part of the benefit of the stronger probes indeed diminishes when PEFT is added, which is itself one of our findings. We will clarify this conclusion and the selection of combinations shown in Fig. 2.

#### Official Comment, by Authors, Jul 29 2026

**title:** Rebuttal part 2

**comment:** **W5: Why not $T_c{=}1$ for spatial tasks (L284).** In the spatial tasks, the learnable queries of the attentive probe are encoded as tubelets of size 2, following prior work [9,61]. We therefore use $T_c{=}2$ as the minimum for the spatial tasks and will clarify this in the paper.

**W6: Figure 4 labelling and caption.** The reviewer's interpretation of the nodes is correct. They correspond to decreasing $T_c$ values ($T_c{=}16, 8, 4, 2, 1$) with throughput increasing as $T_c$ decreases. We will label these explicitly in Figure 4 and the corresponding appendix figures.

We will also revise the caption to clarify the change in setting between Figs. 3 and 4. In Fig. 3, the temporal context of all components (PEFT, probe and backbone) varies jointly with $T_c$. In Figure 4, input-fixed follows the same setting while each "+X Fixed" curve instead keeps component X at the full context of $T{=}16$ while the other two components vary with $T_c$. At a given $T_c$, performance above input-fixed therefore indicates that keeping component X at full temporal context improves performance, i.e. that component benefits from temporal context.

**W7: ScanNet depth estimation as low-resource.** We agree that depth data itself is scalable in principle, as it can be recorded with RGB-D or LiDAR sensors without human annotation. For ScanNet the low-resource aspect is the specific domain and the available annotation, since collection requires specialized hardware in indoor scenes, which limits scale.

**Q1: Choice of ST-Adapter for the temporal context experiments.** The temporal context experiments ask how temporal context should be distributed across backbone, PEFT and probe. We thus require a PEFT method whose temporal context can be varied independently of the backbone. LoRA directly modifies the backbone's existing weight matrices and is therefore bounded by the backbone's temporal context. ST-Adapter instead includes an explicit depthwise temporal convolution, allowing it to integrate information across segments even when the backbone's temporal context is limited. It is thus the PEFT method that makes temporal context experiments possible. We will make this reasoning explicit in Section 5.4.

### Official Comment, by Reviewer QqrB, Aug 03 2026

**title:** Commenting on Rebuttal

**comment:** Thank you for addressing my mentioned Weaknesses and Questions as well as the points of other reviewers.

All significant points have been addressed and clarified from my point of view.

I also highly encourage to publish the codebase as planned in other rebuttals, as others noted this strengthens the fit to the eval/benchmark aspect of the track and allows for feasible reproduction of the study and results.

I keep my score and recommend for acceptance.
