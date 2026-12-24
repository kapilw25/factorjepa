# MMHU: A Massive-Scale Multimodal Benchmark for Human Behavior Understanding in Autonomous Driving

- Page: https://openreview.net/forum?id=KtUEMPCuTD
- Venue: Submitted to ICLR 2026
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Renjie Li, Ruijie Ye, Mingyang Wu, Yang Zhou, Hao Frank Yang, Zhiwen Fan, Hezhen Hu, Zhengzhong Tu

**keywords:** Human Behavior, Autonomous Driving

**abstract:** Humans are integral components of the transportation ecosystem, and understanding their behaviors is crucial to facilitating the development of safe driving systems. Although recent progress has explored various aspects of human behavior---such as motion, trajectories, and intention---a comprehensive benchmark for evaluating human behavior understanding in autonomous driving remains unavailable. In this work, we propose \textbf{MMHU}, a large-scale benchmark for human behavior analysis featuring rich annotations, such as human motion and trajectories, text description for human motions, human intention, and critical behavior labels relevant to driving safety. Our dataset encompasses 57k human motion clips and 1.73M frames gathered from diverse sources, including established driving datasets such as Waymo, in-the-wild videos from YouTube, and self-collected data. A human-in-the-loop annotation pipeline is developed to generate rich behavior captions. We provide a thorough dataset analysis and benchmark multiple tasks—ranging from motion prediction to motion generation and human behavior question answering—thereby offering a broad evaluation suite. Our dataset will be released to promote further human-centric research in this vital area of autonomous driving.

**primary area:** datasets and benchmarks

## Decision, by Program Chairs, Jan 26 2026

**title:** Paper Decision

**decision:** Reject

## Meta Review, by Area Chair EQRf, Jan 10 2026

**summary:** This work presents a novel large data set for human behavior understanding. Authors collect large amounts of data from multiple sources (Waymo, YT, others), and label it for several relevant tasks (such as motion prediction, intent prediction, and others. Authors evaluate baseline methods across three tasks (motion prediction, motion generation, and behavior VQA), demonstrating that existing models show limitations and can achieve improved performance when fine-tuned on MMHU benchmark.

**reviewer concerns:** This work is reviewed by four expert reviewers. Major concerns are summarized as follows:

- Many parts of the methodology and data details are not sufficiently explained.
- The evaluation, while extensive, is not discussed in too much detail.
- Method novelty: the text description and QA components rely primarily on VLM templates and prompting strategies.
- The 13 identified behaviors are obtained through simple VLM summarization, lacking justification.
- Annotation workflow
- The evaluation scope remains confined to human-centric tasks (motion prediction, motion generation, behavior VQA) **without** demonstrating impacts on autonomous driving systems.
- Lack of rigorous validation of data quality, by two reviewers
- The generalization capability of models trained only on MMHU
- Experiments on trajectory prediction.

**reviewer scores:** Authors did a comprehensive rebuttal to resolve most of the concerns. This is much appreciated. Still two major concerns still remains after rebuttal. AC read the paper, review comment, rebuttal in details.

- How does the MMHU data could benefit the specific autonomous driving, e.g. planning task, remains unclear. Although authors provide a response, "We show two examples in Appendix Fig. 9 in the revision". This example could not fully justify the usefulness of the proposed benchmark.

- The quality of the dataset is still underway. " We will keep conducting the second-round annotation until the whole MMHU-H + MMHU-T dataset is covered."

Authors are encouraged to polish the work in great extent and consider to submit at future venues.

## Official Review, by Reviewer Kuyk, Oct 24 2025

**summary:** This work presents MMHU, a video-motion-language annotation dataset on pedestrian in traffic scenario. The proposed MMLU is not only in very large scale, but also can and have been proved to support a variety of downstream tasks including motion prediction, motion generation and reasoning.

**soundness:** 3

**presentation:** 3

**contribution:** 3

**strengths:** 1. The pipeline is sound and nearly purely automatic. The video choice, the motion segmentation, the motion capture and language annotations processes are carefully designed and are basically sound for me.
2. The resultant dataset has clear applications and sufficient size. The authors have shown that the resultant dataset is (at least one of) the largest datasets in pedestrian's motion, which can be used for a variety of downstream safety-critical tasks autonomous driving.
3. The modalities contained in the dataset is diverse, across video, abstract motion and both low-level and high-level language annotations, which can support various downstream applications on research in this area.

**weaknesses:** 1. **Dataset Quality** Although each step of building MMHU is carefully designed, it is inevitable the errors can accumulate throughout the process. For example, human labeling for fine-tuning VLM labeling model cannot 100% eliminate wrong language annotations; also other SOTA models in video-motion translation etc. cannot guarantee 100% correctness. Since the dataset is in a safety-critical domain, I hope the authors to a) at least do human evaluations on the dataset quality to let readers know the rough quality of the dataset, or to b) do human verification and corrections if funding and time allows.
2. **Missing Citations** I notice that in Tab. 1, the authors compare MMHU to language datasets in general driving. In this case, it might help to further add datasets like BDD-X and Rank2Tell to make the comparison more complete. Furthermore for automatic labeling pipeline, it might help to analyze difference to WOMD-Reasoning to justify the novelty in the labeling pipeline's design.

**questions:** Please see the weaknesses for points I think could further improve the quality of the manuscript.

**flag for ethics review:** Yes, Legal compliance (e.g., GDPR, copyright, terms of use, web crawling policies)

**details of ethics concerns:** To protect the authors and the users of the annotated dataset, I hope the authors to confirm whether Waymo Open Dataset's contents can be released as part of the author's released dataset.

**rating:** 6

**confidence:** 5

**code of conduct:** Yes

### Official Comment, by Authors, Nov 24 2025

**title:** Authors' Response to Reviewer Kuyk

**comment:** Dear Reviewer FNqt:

We sincerely thank your constructive suggestions, which can help improve the paper a lot. Please find the responses below.

**Q1: Human evaluations on the dataset quality.**

We employed two more human annotators to independently re-label 3K samples randomly sampled from MMHU-H + MMHU-T dataset. We then calculated the consistency between the labels from previous annotators (the first batch) and the current annotators (the second batch). The agreement rate between the two batches of annotators is 98%. We will keep conducting the second-round annotation until the whole MMHU-H + MMHU-T dataset is covered. We will employ human annotators to validate and filter the motion and text labels before releasing the data.

**Q2: Missing References.**

We have added the BDD-X [1] and Rank2Tell [2] to both Tab. 1 and Sec. 2, for a more comprehensive comparison. We have also analyzed the difference between MMHU and WOMD-Reasoning [3] in Sec. 2  in the revised paper.

[1] Kim, J., Rohrbach, A., Darrell, T., Canny, J., & Akata, Z. (2018). Textual explanations for self-driving vehicles. In Proceedings of the European conference on computer vision (ECCV) (pp. 563-578).

[2] Sachdeva, E., Agarwal, N., Chundi, S., Roelofs, S., Li, J., Kochenderfer, M., ... & Dariush, B. (2024). Rank2tell: A multimodal driving dataset for joint importance ranking and reasoning. In Proceedings of the IEEE/CVF winter conference on applications of computer vision (pp. 7513-7522).

[3] ​​Li, Y., Fan, C., Ge, C., Zhao, Z., Li, C., Xu, C., ... & Zhan, W. (2024). WOMD-Reasoning: A Large-Scale Dataset for Interaction Reasoning in Driving. arXiv preprint arXiv:2407.04281.

**Q3: Whether Waymo Open Dataset's contents can be released as part of the author's released dataset?**

We will only provide the mappings from the video clips of MMHU to the original Waymo videos. The original video data will not be in our dataset.

#### Official Comment, by Reviewer Kuyk, Nov 24 2025

**comment:** I sincerely thank the authors for answering my questions, which solves most of my concerns. Therefore, considering the overall contribution of this work, I remain boarder-line accept.

## Official Review, by Reviewer FNqt, Oct 29 2025

**summary:** This work proposed a large-scale dataset (MMHU) focusing on human behavior understanding in Autonomous Driving scenarios. The data contains three sources (Waymo, YouTube driving videos, and self-collected data). The main contributions are the large data scale and the systematic annotation pipeline. Experiments on several different tasks also show that finetuning with MMHU can augment the performance on different tasks.

**soundness:** 3

**presentation:** 3

**contribution:** 2

**strengths:** 1. The large scale of the proposed data. MMHU aggregates ~1.73M frames and ~57K human instances from three sources, containing multiple types of labels: Motion, Trajectory, VQA, Text, and Behavior. 

2. The work proposes a systematic annotation pipeline, including human detection, tracking, SMPL reconstruction, frame interpolation, and the kinematic and behavioral text generation. It builds a systematic pipeline for large-scale, scalable annotation.

3. Experiments were conducted on multiple downstream tasks, including motion prediction, intention prediction, motion generation, and behavior VQA.

**weaknesses:** 1. The main issue of this work is the lack of rigorous validation of data quality. For example, the Waymo dataset also provided Ground Truth 3D human pose keypoints and Trajectory, so it would be helpful to provide the differences between MMHU's labels and Waymo's official GT. 

2. Although the author mentioned the trajectory a lot, they didn't conduct experiments on trajectory prediction. Adding an experiment in trajectory prediction, especially pose-based trajectory prediction (e.g., [1],[2]), potentially showing pose/motion labels can augment the trajectory prediction performance, which can further validate the robustness and consistency of collected motion/pose and trajectory labels. 

[1] Saadatnejad, Saeed, et al. "Social-Transmotion: Promptable Human Trajectory Prediction." The Twelfth International Conference on Learning Representations.

[2] Taketsugu, Hiromu, et al. "Physical plausibility-aware trajectory prediction via locomotion embodiment." Proceedings of the Computer Vision and Pattern Recognition Conference. 2025.

3. About data generalization, have you performed experiments to assess the generalization capability of models trained only on MMHU? For example, how does a model trained only on MMHU perform on the original test sets of 3DPW or JAAD for motion or intention prediction, without any fine-tuning on those datasets? This would be a much stronger test of your dataset's value.

**questions:** See weaknesses

**flag for ethics review:** No ethics review needed.

**rating:** 6

**confidence:** 3

**code of conduct:** Yes

### Official Comment, by Authors, Nov 24 2025

**title:** Authors' Response to Reviewer FNqt

**comment:** Dear Reviewer FNqt:

We appreciate your valuable comments. Please find the responses below.

**Q1:  Lack of Validation of Data Quality? Comparison with Waymo GT Keypoints?**

We used the Scene Flow Labels subset (released in 2021) of the Waymo dataset as our data source. We tried to use the official toolkit$^1$ to extract the GT motion, but the uuid of the human instance was not found for the dataset version we used. We also tried the Waymo Motion Dataset$^2$ and the Perception Dataset$^3$. We sampled several scenes from the validation subset of each dataset. We did not find the instance with the human keypoint label. We thus validate our motion annotation pipeline following the settings of the official tutorial^4. Due to the difference in human keypoint representation between the Waymo (9 points) and the SMPL (24 points), we conduct visual validation on the rendered keypoints. Specifically, we back-project and render the GT keypoints and our SMPL keypoints to the original image frames. As shown in Appendix Fig.10, the SMPL keypoints in MMHU are generally aligned with the GT keypoints and the human body in the image, showing the correctness of our motion labels.

For the human behavior annotations, we employed two more human annotators to independently re-label 3K samples randomly sampled from MMHU-H + MMHU-T dataset. We then calculated the consistency between the labels from previous annotators (the first batch) and the current annotators (the second batch). The agreement rate between the two batches of annotators is 98%. 

We will keep conducting human validation to cover the whole MMHU-H + MMHU-T subsets before releasing the data.


$^1$ https://github.com/waymo-research/waymo-open-dataset 

$^2$ https://console.cloud.google.com/storage/browser/waymo_open_dataset_motion_v_1_3_1

$^3$ https://console.cloud.google.com/storage/browser/waymo_open_dataset_v_1_4_3

$^4$ https://github.com/waymo-research/waymo-open-dataset/blob/master/tutorial/tutorial_keypoints.ipynb 

**Q2: Experiments for the trajectory.**

The task of Social-Transmotion [1] is multi-agent trajectory prediction, which requires the trajectories of multiple instances, and is different from the trajectory in MMHU, making it unsuitable for comparison. [2] did not provide the official conversion between the pose and SMPL representation, which makes the comparison hard.

That said, we agree that adding trajectory experiments can make the paper more complete. We thus employ trajectory recovery approaches [3,4], which are closer to our settings, as the baselines. We evaluated the pre-trained models on the MMHU-T test set. As listed in the table below, all of the models produced plausible results.

We have included [1,2] in Sec. 2 in the revision, and we have also included the table below in Appendix Sec. D.3.

| Method | MPJPE(mm) | PA-MPJPE(mm) |
| :-----: | :------:| :-------: |
| Shen et al. [3]|  24.24 |    45.44  |
|LEAP-VO [4] | 27.86 | 42.93     |

[1] Saadatnejad, S., Gao, Y., Messaoud, K., & Alahi, A. Social-Transmotion: Promptable Human Trajectory Prediction. In The Twelfth International Conference on Learning Representations.

[2] Taketsugu, H., Oba, T., Maeda, T., Nobuhara, S., & Ukita, N. (2025). Physical plausibility-aware trajectory prediction via locomotion embodiment. In Proceedings of the Computer Vision and Pattern Recognition Conference (pp. 12324-12334).

[3] Shen, Z., Pi, H., Xia, Y., Cen, Z., Peng, S., Hu, Z., ... & Zhou, X. (2024, December). World-grounded human motion recovery via gravity-view coordinates. In SIGGRAPH Asia 2024 Conference Papers (pp. 1-11).

[4] Chen, W., Chen, L., Wang, R., & Pollefeys, M. (2024). Leap-vo: Long-term effective any point tracking for visual odometry. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 19844-19853).

**Q3: How does the Model Trained only on MMHU Perform on the  Original Test Set of 3DPW for Motion Prediction?**

We extend Tab. 6 in the paper by adding the PhysMoP [5] model trained only on MMHU and evaluated on the original test set of 3DPW. The updated table is listed below, from which we observed that even when trained on MMHU alone, the baseline model still produces plausible results on 3DPW, demonstrating the generalizability of MMHU.

We have included the extra results in Appendix Sec. D.2 and Tab. 10 of the revision.

| Train Set | Test Set | MPJPE-avg $\downarrow$ | ACCL $\downarrow$ |
| :----: | :----: | :----: | :----: |
| 3DPW | 3DPW | 47.67 | 3.8|
|MMHU| 3DPW | 49.89| 2.4|
|3DPW + MMHU| 3DPW|38.18 |2.7|

[5] Zhang, Y., Kephart, J. O., & Ji, Q. (2024). Incorporating physics principles for precise human motion prediction. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (pp. 6164-6174).

## Official Review, by Reviewer g6tg, Oct 31 2025

**summary:** In this paper, the authors propose MMHU, a large-scale benchmark dataset for human behavior understanding in autonomous driving scenarios. The authors develop a human-in-the-loop annotation pipeline that generates rich annotations, including 3D human motion and trajectories, hierarchical text descriptions (low-level and high-level), and labels for 13 critical behaviors relevant to driving safety. Compared to prior works, MMHU provides a benchmark with comprehensive human-centric annotations at a substantially larger scale. The authors evaluate baseline methods across three tasks (motion prediction, motion generation, and behavior VQA), demonstrating that existing models show limitations and can achieve improved performance when fine-tuned on MMHU.

**soundness:** 2

**presentation:** 2

**contribution:** 2

**strengths:** 1. The authors construct a large-scale dataset for human behavior understanding in autonomous driving scenarios.
2. The authors design a meaningful annotation pipeline for data curation, especially in handling human motion and trajectory extraction from monocular videos.
3. Comprehensive evaluations reveal the limitations of existing models, and the experiments demonstrate performance improvements on established benchmarks (e.g., 3DPW for motion prediction, JAAD for intention prediction) when incorporating the MMHU data.

**weaknesses:** 1.  While substantial effort is devoted to human motion and trajectory processing, the text description and QA components rely primarily on VLM templates and prompting strategies. For example, the Behavior VQA portion consists of simple binary judgment questions (e.g., "Is the person crossing the street?"), which limits the methodological novelty.
2. The Critical Behavior Recognition (Section 3.4) does not adequately address the paper's own stated question: "What aspects of human behavior are critical to autonomous driving?" The 13 identified behaviors are obtained through simple VLM summarization, lacking justification for whether these specific behaviors comprehensively capture the critical aspects relevant to driving safety or if important behaviors are missing.

2. The critical behaviors annotation workflow raises methodological concerns: a subset receives human annotation for VLM fine-tuning, and then these VLM-generated labels serve as ground truth for fine-tuning other VLMs (Table 5). This remains confused. The paper should present comprehensive comparisons among: (1) the VLM used to generate labels, (2) VLMs without fine-tuning, (3) VLMs fine-tuned on VLM-generated labels, and (4) VLMs fine-tuned on human annotations only. 

4. The evaluation scope remains confined to human-centric tasks (motion prediction, motion generation, behavior VQA) without demonstrating impacts on autonomous driving systems. It remains unclear how these improvements benefit integrated driving models (e.g., planning, decision-making, or end-to-end driving frameworks).

5. Table ordering does not follow the narrative flow of the paper, affecting readability.

**questions:** Please see the weakenesses.

**flag for ethics review:** No ethics review needed.

**rating:** 4

**confidence:** 3

**code of conduct:** Yes

### Official Comment, by Authors, Nov 24 2025

**title:** Authors' Response to Reviewer g6tg -- Part 1

**comment:** Dear Reviewer g6tg:

We are thankful for your constructive comments. Please find the responses below.

**Q1: Text and VQA are generated by VLMs and lack of methodological novelty?**

We kindly point out that MMHU is a **first-of-its-kind** dataset that incorporates human motion, text description, and human behavior, which is specifically designed for autonomous driving. The experiments show that the novel dataset can facilitate multiple downstream tasks. Providing **new research assets** to the community.

To respond to the question that “the text description and QA components rely primarily on VLM templates and prompting strategies, hence lack of novelty”, leveraging LLMs / VLMs has been proven to be effective for creating scalable data [1, 2]. Besides the VLMs, we have **special designs** for both the text and behaviors.  (1) For text, we leveraged a rule-based low-level per-frame description generated from PoseScript to bridge the motion parameters to natural language, before they are aggregated over time and summarized by VLMs to serve as the final text description. (2) For QA, we designed the rollback-if-inconsistent strategy to reduce the randomness of the answers given by VLMs, as described in Appendix Sec. D.1.


[1] Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). Visual instruction tuning. Advances in neural information processing systems, 36, 34892-34916.

[2] Li, K., Wang, Y., He, Y., Li, Y., Wang, Y., Liu, Y., ... & Qiao, Y. (2024). Mvbench: A comprehensive multi-modal video understanding benchmark. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 22195-22206).

**Q2: Are the identified behaviors critical?**

The VLM went through the whole Waymo dataset to summarize the common critical behaviors, **covering a large number of driving scenarios**. Also, we have **human experts** in transportation involved during the research and validated the criticalness of the behaviors. Lastly, if additional human behaviors are further identified critical with extensive research by the community, we can **flexibly** add these behaviors to the dataset by using the semi-autonomous annotation pipeline.

**Q3: Confusion about the VLM-labeled Subset and the VLM Fine-tuning.**

As the VLM (2) without any fine-tuning performs moderately for predicting human behaviors. We employed human annotators to label a portion of the dataset (the MMHU-H+MMHU-T). We then fine-tuned the VLM (1 and 4) on the MMHU-H. We observed a significant performance improvement compared to the VLM (2), which is without any fine-tuning. We then leverage the VLM (1 and 4) to generate labels for MMHU-V. We did not fine-tune the VLM (3) on the VLM-generated MMHU-V subset alone; instead, we added the VLM-labeled MMHU-V subset to the training set and fine-tuned the VLM, which is the VLM reported as ``Finetuned” in Tab. 5 of the paper. This further improved the performance of VLM (4), showing the effectiveness of the dataset scaled by the autonomous annotation pipeline. The performances of the VLMs mentioned above are listed in the table below. 

| VLM Variant   | Training Set | ACC$\uparrow$ | F1$\uparrow$ |
|:----------:|:-------------:|:------:|:-----:|
| (2) VLM without Fine-tuning |  $\emptyset $ | 35.31 | 44.72|
| (1) VLM Used to Generate Labels and (4) VLM fine-tuned on human annotations only |    MMHU-H   |   66.01 | 68.01 |
| VLM Fine-tuned on All Data | MMHU-V + MMHU-H | 67.77  | 68.54 |

### Official Comment, by Authors, Nov 24 2025

**title:** Authors' Response to Reviewer g6tg -- Part 2

**comment:** **Q4: Evaluation scope remains confined to human-centric tasks, and the impact on integrated driving models is unknown.**

Understanding human behaviors and motions is **a critical step towards safe autonomous driving**. Wang et al. [3] argue that “understanding human behavior and intent is a critical step towards realistic simulation, which in turn is key to the safety of autonomous vehicles (AVs) in real-world settings.”; Pavone et al. [4] state that “Reasoning about human motion is an important prerequisite to safe and socially-aware robotic navigation.” As MMHU is oriented towards understanding humans in autonomous driving, we believe that the human-centric but also autonomous-driving-related tasks (motion prediction & generation, behavior VQA) can significantly and sufficiently show the benefits of MMHU to autonomous driving.

That said, we agree that incorporating experiments on integrated autonomous driving systems can better show the advantages of MMHU. To show this, we select LightEmma [5] as a representative. It is a VLM-based end-to-end autonomous model, which takes as input a front-view image and text prompt, and outputs the future plan of the driving trajectory.  Based on this, we further inject the human behavior information into the input prompt of the model in two ways: (1) we add general instructions to ask the model pay additional attention to the human behavior, and we provided the critical behavior list to the model; (2) we explicitly highlight the human objects in the input image, and then provide the specific behavior the human object holds in the input prompt of the model.
We show two examples in Appendix Fig. 9 in the revision, from which we observe that with both ways to inject the human behavior information into the text prompt, the baseline model can generate more plausible future trajectories. 

[3] Wang, J., Yuan, Y., Luo, Z., Xie, K., Lin, D., Iqbal, U., ... & Khamis, S. (2023). Learning human dynamics in autonomous driving scenarios. In Proceedings of the IEEE/CVF International Conference on Computer Vision (pp. 20796-20806).

[4] Salzmann, T., Ivanovic, B., Chakravarty, P., & Pavone, M. (2020, August). Trajectron++: Dynamically-feasible trajectory forecasting with heterogeneous data. In European Conference on Computer Vision (pp. 683-700). Cham: Springer International Publishing. 

[5] Qiao, Z., Li, H., Cao, Z., & Liu, H. X. (2025). Lightemma: Lightweight end-to-end multimodal model for autonomous driving. arXiv preprint arXiv:2505.00284.

**Q5: Table Ordering.**

Thank you for pointing this out. We have updated the tables, figures, and also the texts in the main paper, to make the order of Table/Figure reference consistent with the Table/Figure presence in the main text.

## Official Review, by Reviewer r1Aa, Nov 04 2025

**summary:** The authors present a novel large data set for human behavior understanding. They collect large amounts of data from multiple sources (Waymo, YT, others), and label it for several relevant tasks (such as motion prediction, intent prediction, and others. They describe how the data was labeled, and use it to evaluate several strong baselines on this data.

**soundness:** 2

**presentation:** 1

**contribution:** 2

**strengths:** - Novel large-scale data collected and to be open-sourced.
- Very relevant topic being targeted.
- Quite extensive evaluation provided.

**weaknesses:** - Poorly written paper, with many details missing.
- Many parts of the methodology and data details are not sufficiently explained.
- Explanations are, in large part, quite high-level and handwavy.
- The evaluation, while extensive, is not discussed in too much detail.

**questions:** - Figure 1 is not referenced in text, also Table 7.
- The authors say in the title that the data is massive-scale, but that doesn't seem to be the case really.
- The sources of data are not clearly described; it is not clear which YT videos were included, details around self-collected data are missing, and even Waymo data is not really clearly specified. The authors do mention some details in the Appendix, but the Appendix is referenced only once in line 194, for an unrelated topic.
- Also, the included sensor data is not well explained.
- The interpolation is not discussed sufficiently.
- The human detector is not explained at all.
- SMPL is a large part of their methodology, yet it is not really described sufficiently. Even the acronym is not properly introduced.
- Line 237, "we leverage the bounding boxes as a prior", how exactly? Unclear.
- The percentages in Figure 3b don't have to sum to 1, no? But the values given do sum up to exactly 1, which is strange.
- Line 276, "we utilize LLMs to aggregate ...", how exactly? The authors don't provide sufficient detail. Similarly, in "The VLM is then prompted ...", how exactly?
- nit: "As shown in 2", Figure 2?
- How was data split into V, H, and T? Unclear.
- Why is T data so small?
- "which should be", should be or it is? Unclear what the authors wanted to say here?
- In general, this entire paragraph is quite tough to parse.
- "a closed-ended question", what exactly is meant by this?
- In the baseline evaluation section (5.3) and below, the authors just mention the results, without discussing them in sufficient detail (or at all), and they do not provide any potential insights.
- Line 448, "and MMHU", which subset?
- Tables are not referenced in the order they are enumerated in.
- Tables 6-8 titles repeat the setup already mentioned in the text. This can be removed to retrieve an entire paragraph worth of space.
- The authors do not provide any qualitative analysis, which should help improve the evaluation section.

**flag for ethics review:** No ethics review needed.

**rating:** 2

**confidence:** 4

**code of conduct:** Yes

### Official Comment, by Authors, Nov 24 2025

**title:** Authors' Response to Reviewer r1Aa -- Part 1

**comment:** Dear Reviewer r1Aa:

We are thankful for your detailed comments. Please find the responses below.

**Q1,Q11,Q14,Q19, and Q20: Typos & Minor Adjustments:** 

We have updated all the typos mentioned in the review. Including (1) referring Fig. 1 and Tab.7 in the text; (2) revising “as shown in 2” in L 279 to “as shown in Fig. 2”; (3) revising “which should be” in L. 392 to “which is”; (4) Revise the paper to make the order of Table/Figure reference consistent with the Table/Figure presence. (5) Revising the caption of Tab. 6~8.

**Q2: The data should not be said “massive” in the title?**

We follow some of the previous works that are similar to ours regarding the dataset scale. PKU-DyMVHumans [1] “contains a massive scale of subjects (32), scene (45), sequences (2,668) and frames (8.2M).” (Sec. A.2 of [1]). The QA dataset WikiDT [2] is “a massive collection of 70,919 images paired with a diverse set of 159,905 tables, providing an extensive corpus for tackling question-answering tasks.” (abstract of [2]). Our data consists of 57K human instances and 1.73M frames, which is comparable in scale with the above datasets.

That said, we agree that there are different understandings of the standard for the massive scale. Thus, we have replaced the term “massive” with the more widely used term “large-scale” in the title.

[1] Zheng, X., Liao, L., Li, X., Jiao, J., Wang, R., Gao, F., ... & Wang, R. (2024). Pku-dymvhumans: A multi-view video benchmark for high-fidelity dynamic human modeling. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 22530-22540).

[2] Shi, H., Xie, Y., Goncalves, L., Gao, S., & Zhao, J. (2024, August). WikiDT: Visual-Based Table Recognition and Question Answering Dataset. In International Conference on Document Analysis and Recognition (pp. 406-437). Cham: Springer Nature Switzerland.

**Q3: The sources of data are not clearly described?**

We have listed the YouTube channels where the raw videos are collected from in Appendix Tab. 9. Following the previous web-sourced dataset [3,4], we did not provide the list of the specific videos that are used as the raw videos, to keep the paper compact. However, for the YouTube- and Waymo-sourced data, the mappings from each video clip to the original video that it sampled from will be provided upon release. For self-collected data, the video clips themselves will be released.

[3] Tang, Y., Ding, D., Rao, Y., Zheng, Y., Zhang, D., Zhao, L., ... & Zhou, J. (2019). Coin: A large-scale dataset for comprehensive instructional video analysis. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 1207-1216).

[4] Wei, D., Kharbanda, S., Arora, S., Roy, R., Jain, N., Palrecha, A., ... & Pfister, H. (2022). Youmvos: an actor-centric multi-shot video object segmentation dataset. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 21044-21053).

**Q4: Included sensor data?**

MMHU only included the RGB videos as the raw sensor data.


**Q5: The interpolation is not discussed sufficiently?**

As described in Sec. 3.2. The motion interpolation is used to complete the motion sequences with few not-detected frames caused by occlusion or failure of the human detection or reconstruction. The SMPL parameters of missing frames are completed using angle-based interpolation from the SMPL parameters of the first-existing previous and next frames, as shown in the equation in L. 269. 

We have updated the text of Sec. 3.2 to make the description more clear.

**Q6: Explanation of the human detector.**

We employed Yolo-v8 [5] as the human detector. The detected bounding boxes are used as a rough filtering of human presence. We have specified the model in Sec. 3.1 in the revision.

[5] Jocher, G., Chaurasia, A., & Qiu, J. (2023). YOLO by Ultralytics (Version 8.0.0) [Computer software]. https://github.com/ultralytics/ultralytics

**Q7: Explanation of SMPL.**

The SMPL [6] is a widely used human body and pose representation. It decomposes the human body into the pose and body shape. For a specific human body, it is represented as a compact feature. A neural network model is employed to transfer the compact feature to the offset of the body shape and pose. The offset is then applied to the template body shape and pose to get the final human body geometry. 
We have added the description of the SMPL parameters in the Appendix Sec. B.1. We have also updated Sec. 3.2 to make it clearer.

[6] Loper, M., Mahmood, N., Romero, J., Pons-Moll, G., & Black, M. J. (2023). SMPL: A skinned multi-person linear model. In Seminal Graphics Papers: Pushing the Boundaries, Volume 2 (pp. 851-866).

### Official Comment, by Authors, Nov 24 2025

**title:** Authors' Response to Reviewer r1Aa -- Part 2

**comment:** **Q8: How exactly are the bounding boxes used as prior in L. 237 ?**

To extract the video clip for each human instance for motion reconstruction. We apply human detection on each frame of the roughly filtered video fragments mentioned in Sec. 3.1. For the data sources that do not provide GT human bounding boxes (bboxes), we extract the 2D keypoints and track them from the human bboxes. For Waymo, it provides the labeling of the *GT human bounding boxes*. We leverage the GT bboxes to conduct 2D keypoint extraction and tracking, instead of the detected ones. As the *GT human bounding boxes* include human instances that are not visible in the video, we filtered those invisible bounding boxes by testing if they have at least 0.2 IoU overlap with any of the *detected human bounding boxes*. We have updated the related descriptions in Sec. 3.1, 3.2, and C.3 in the revision to make it clearer.

**Q9: Should the percentages sum to one in Fig. 3 (b)?**

Yes, they should sum up to one. We calculated the percentage of each behavior based on the total number of behaviors to show the distribution of different behaviors. For example, if Person 1 holds the behavior of [Crossing, Riding Bike], Person 2 holds the behavior of [Crossing, Walking Pet, Carrying Items ], Person 3 holds the behavior of [Crossing, Carrying Items], the percentage of the behavior Crossing, Carrying Items, Riding Bike and Walking Pet is 3/7, 2/7, 1/7, and 1/7 respectively, showing that Crossing is the most common behavior compared to the other behaviors. 

**Q10: How is the VLM leveraged to aggregate the low-level description of the person over time in L. 276?  How is the VLM prompted to summarize a high-level text description for the video clip in L. 286?** 

The pipeline to generate the final high-level text description is as follows: (1) We leverage PoseScript [7] to extract the low-level description for each human joint at each frame, from the SMPL parameters in a rule-based manner. An example of the per-frame low-level description for human joints is illustrated in Appendix Fig. 8 (left). (2) The per-frame descriptions for each joint are summarized by LLM to get the aggregated low-level description, as shown in Fig. 8 and Box 1 in the appendix. (3) The aggregated low-level description and the video clip are summarized as the final high-level description. The procedure is shown in Appendix Box 2.


[7] Delmas, G., Weinzaepfel, P., Lucas, T., Moreno-Noguer, F., & Rogez, G. (2022, October). Posescript: 3d human poses from natural language. In European Conference on Computer Vision (pp. 346-362). Cham: Springer Nature Switzerland.

**Q12: How are the V, H, T subsets sampled out?**

We first split the data into the VLM-labeled subset (the MMHU-V) and the Human-labeled subset (MMHU-H + MMHU-T) using the three strategies introduced in Sec. 5.1. We then similarly split the Human-labeled subset into the MMHU-H and MMHU-T subsets. We also added a figure to visually explain the three strategies in Appendix Fig. 6 in the revision. 

**Q13: Why is the T data so small?**

We employed human annotators to label 20% of all the human instances. We further reserved around 10% of the human-labeled data as the testing set. MMHU-T consists of 27k frames in a total of 2.7k seconds in duration. Following the previous datasets such as Drama [8], whose testset is roughly 5.4k seconds; JRDB [9] or JRDB-Pose [10], whose testset includes 29k frames / 2k seconds; 3DPW [11], which consists of 52k frames / 866 seconds testset, we believe that the quantity of our dataset is enough to provide a fair evaluation.


[8] Malla, S., Choi, C., Dwivedi, I., Choi, J. H., & Li, J. (2023). Drama: Joint risk localization and captioning in driving. In Proceedings of the IEEE/CVF winter conference on applications of computer vision (pp. 1043-1052).Malla, S., Choi, C., Dwivedi, I., Choi, J. H., & Li, J. (2023). Drama: Joint risk localization and captioning in driving. In Proceedings of the IEEE/CVF winter conference on applications of computer vision (pp. 1043-1052).

[9] Martin-Martin, R., Patel, M., Rezatofighi, H., Shenoi, A., Gwak, J., Frankel, E., ... & Savarese, S. (2021). Jrdb: A dataset and benchmark of egocentric robot visual perception of humans in built environments. IEEE transactions on pattern analysis and machine intelligence, 45(6), 6748-6765.

[10] Vendrow, E., Le, D. T., Cai, J., & Rezatofighi, H. (2023). Jrdb-pose: A large-scale dataset for multi-person pose estimation and tracking. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 4811-4820).

[11] Von Marcard, T., Henschel, R., Black, M. J., Rosenhahn, B., & Pons-Moll, G. (2018). Recovering accurate 3d human pose in the wild using imus and a moving camera. In Proceedings of the European conference on computer vision (ECCV) (pp. 601-617).

### Official Comment, by Authors, Nov 24 2025

**title:** Authors' Response to Reviewer r1Aa -- Part 3

**comment:** **Q15: The paragraph is tough to parse.**

We kindly ask which specific paragraph is hard to follow. We will improve the paragraph based on your suggestions.

**Q16:  What does the term “closed-ended question” mean?**

In the VQA task, the term “closed-ended” question generally means questions with limited possible answers. For example, multiple-choice questions are closed-ended questions. And a question asking “What do you think are the paper’s strengths and weaknesses?” is an open-ended question. We used this term consistently with several VQA papers [12,13]. The further explanation of the term can be found in [14]. We have also added the explanation of the term to the Appendix Sec. B.2 in the revision.

[12] Biten, A. F., Tito, R., Mafla, A., Gomez, L., Rusinol, M., Valveny, E., ... & Karatzas, D. (2019). Scene text visual question answering. In Proceedings of the IEEE/CVF international conference on computer vision (pp. 4291-4301).

[13] Ni, J., Xue, F., Yue, X., Deng, Y., Shah, M., Jain, K., ... & You, Y. (2024). Mixeval: Deriving wisdom of the crowd from llm benchmark mixtures. Advances in Neural Information Processing Systems, 37, 98180-98212. 

[14] Baburajan, V., e Silva, J. D. A., & Pereira, F. C. (2022). Open vs closed-ended questions in attitudinal surveys–Comparing, combining, and interpreting using natural language processing. Transportation research part C: emerging technologies, 137, 103589.

**Q17: No details/insights provided in the evaluation of baselines in Sec. 5.3?**

Due to the page limitation, we put some of the details in the Appendix Sec. D. We summarize the insights related to the evaluation section as follows: 
- Motion Prediction:  
    - The motion prediction approaches generalized to MMHU and produced plausible results (Tab. 4), which indicates there is no large domain gap between the human motions in MMHU and other outdoor human motion datasets. 
    - Adding MMHU to the training set of PhysMoP can help the model generalize better on the 3DPW data (Tab. 6), indicating that our large-scale motion data can be beneficial to the motion prediction task.
- Behavior VQA:
    - Most of the LLMs are not performing well on the VQA questions related to human behaviors, because they are not specifically trained on such tasks to understand human behavior in street scenes (Tab. 3). 
    - After being fine-tuned on the street-scene human behavior data of MMHU, the ability of the baseline model to answer the human behavior questions has been significantly improved, indicating that MMHU can be beneficial for LLMs to understand human behaviors in the driving scene.
- Motion Generation:
    - The motion generation baselines failed to generate proper motion sequences for street scenes (Tab. 2), because these models are usually trained on a general human motion dataset and struggle to understand the behaviors in the street scenes.
    - After fine-tuning on MMHU, the models’ abilities to generate human motion in the street scenarios have been significantly improved, as shown in Tab. 8, Fig. 4, and Sec. D.4.

**Q18: Which subset of MMHU in L. 448.**

It refers to MMHU-V + MMHU-H, which is the default training set of all experiments.

**Q21: Any qualitative analysis ?**

For Motion Generation, we provided some qualitative results in the main paper Fig. 4, Sec. D.4, and the .zip supplementary material, showing the fine-tuned motion generation model can better generate the human motions in driving scenes. For VQA, some qualitative examples are presented in appendix Box 3,4, and 5.

## Official Comment, by Authors, Dec 03 2025

**title:** Authors' Rebuttal Summary

**comment:** We sincerely thank the AC and all the reviewers for the time and effort put into the review process. We posted our rebuttal on Nov. 23, but did not receive feedback from three of the reviewers before the reviewers could post further comments (Nov. 28). To facilitate a quick understanding of the reviewers' comments and our responses, we hereby summarize the major questions raised by the reviewers and our responses to those questions as follows:

(1) As shown in the table below, the reviewers generally praise our work for its large scale, plausible annotation pipeline, and the comprehensive experiments to show the effectiveness of our dataset.



| Strengths		|				r1Aa |  g6tg | FNqt | Kuyk |
| :-------- |  :--------: |  :--------: |  :--------: |  :--------: |
| **Novel Large-Scale Data** 	|✓	|	✓	| 	✓ |	✓ |
| **Very Relevant Topic being Targeted**	|✓  		|	|	|	|
|**Extensive and Comprehensive Experiments**	| ✓	| ✓	|✓	|✓	|
| **Annotation Pipeline is Sound** |		| ✓	|✓	|✓	|
| **Diverse Modalities** | | | | ✓ |


(2) We summarize the main weaknesses brought up by the reviewers as follows 

(◯ : weakness brought up by the reviewer and no further response from the reviewer;  ✓: weakness that has been confirmed as addressed by the reviewer): 



| Weakness / Question		|	r1Aa |  g6tg | FNqt | Kuyk |	Summary of Response|
| :-------- |  :--------: |  :--------: |  :--------: |  :--------: | :----- |
|**Misuse of the Term ’Massive’ in Title** 	| ◯ 	|	|	|	| We clarified the reason to use the term and updated it with a more common term. |
|**The Sources of Data are not Clearly Described**	| ◯	|	|	|	| We clarified that we have described the general information of the datasources, following previous similar works. The detailed datasource will be included in the released dataset.|
|**The T Data is Small** | ◯	|	|	|	| We described how the T data is sampled. We also clarified that several previous works employed testing data of similar scale, thus we believe the current T data size can provide a fair evaluation. |
|**No Details/Insights Provided in the Evaluation** | ◯	|	|	|	| We have re-cap and summarized the  details and insights of the main experiments in the rebuttal. |
| **Lack of Qualitative Analysis** |  ◯	|	|	|	| We have specified the qualitative results in the rebuttal.  |
| **Limited Methodological Novelty** |  | ◯	|	|	| We have explained the general novelty of our dataset. We have also emphasized the novel designs of the annotation pipeline. |
| **Criticalness of the Recognized Behaviors** |  | ◯	|	|	| We have stated the specific actions we took to ensure wide-coverage and criticalness. |
| **Confusion about the VLM Fine-tuning**  | | ◯	|	|	| We have explained the settings and the corresponding experimental results in the rebuttal. |
| **Impact on Integrated Driving Models is Unknown** |  | ◯	|	|	| We have clarified that the current downstream tasks we employed are directly related to autonomous driving. We have also provided additional visual results to show how understanding human behaviors can benefit the end-to-end integrated driving models. |
|  **Lacking Validation of Data Quality** | |	|	◯|	✓|   We have employed some human validation for the data quality. We will keep conducting human validation to cover the whole MMHU-H + MMHU-T subsets before releasing the data.|
| **Experiments for the Trajectory / Motion are Incomplete** | |	|	◯|	|  We have provided additional experimental results.|
| **Missing Citations**  | |	|	|	✓| We have revised the paper to include the citations|
| **Rating**  |2 |	4|	6|	6| |

(3) We have also answered the questions raised by the reviewer r1Aa regarding some concepts and details, including (1) the explanation of the term ‘open-ended question’ and ‘SMPL’; (2) the included sensor data; (3) the interpolation procedure of the human motion; (4) the explanation of the human detector; (5) the filtering procedure using pre-obtained bounding boxes; (6) The calculation of the behavior percentages in Fig. 3 (b); (7) the details of the text description generation; (8) the principle to split the subsets; (9) the training subset of the motion prediction task in Sec. 5.4. 

(4) The manuscript has been updated based on the comments. Additional explanation and experimental results have been added.
