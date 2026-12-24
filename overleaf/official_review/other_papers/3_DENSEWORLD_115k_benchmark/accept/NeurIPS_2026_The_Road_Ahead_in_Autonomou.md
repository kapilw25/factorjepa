# ⁨⁨The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset⁩⁩

- Page: https://openreview.net/forum?id=ZAwMzlwtpb
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY-NC 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Richard Schwarzkopf, Fabian Immel, Alexander Blumberg, Jonas Merkert, Nils Alexander Rack, Kaiwen Wang, Fabian Konstantinidis, Julian Truetsch, Carlos Fernandez, Annika Bätz, Kevin Rösch, Marlon Steiner, Willi Poh, Yinzhe Shen, Royden Wagner, Felix Hauser, Dominik Strutz, Jaime Villa, Gleb Stepanov, Holger Caesar, Omer Sahin Tas, Frank Bieder, Jan-Hendrik Pauls, Christoph Stiller

**abstract:** Existing autonomous driving datasets have enabled major progress, but fall short in sensor fidelity, map completeness, or geographic diversity. We present KITScenes Multimodal, a European dataset built around high-fidelity sensors and maps. Our fully synchronized sensor suite combines high-resolution global-shutter cameras, long-range lidar beyond 400 m, 4D imaging radar, and redundant GNSS/INS localization. Our HD maps are, to our knowledge, the most complete of any sensor dataset, validated through autonomous driving trials on open-source software. For the first time in a public dataset, all driving-relevant traffic elements, such as traffic lights, are mapped in 3D to a reprojection-accurate level with full topological connectivity. Recorded in cities with irregular street layouts and mixed traffic modes, our dataset complements existing datasets by broadening the available geographic diversity. We also introduce four benchmarks, each advancing spatial learning for embodied AI: online HD map construction, long-range depth estimation, novel view synthesis, and end-to-end driving. Project page: https://kitscenes.com/multimodal/

**review mode:** Single-blind (allowed ONLY for dataset-centered submissions)

**dataset submission:** This submission includes a dataset.

**croissant file:** /attachment/f5944f8d3d9d8d372243f936d1be1bd7c802581c.json

**dataset URL:** https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal

**primary area:** robotics, computer_vision

**contribution type:** datasets_and_data_resources

**TLDR:** KITScenes Multimodal: high-fidelity sensors and complete 3D HD maps from European cities, with four benchmarks on map construction, long-range depth, novel view synthesis, and end-to-end driving.

**lay summary:** Self-driving cars learn from large collections of recorded driving data, but most public collections come from North America and Asia, and many lack detailed maps or high-quality sensor recordings. We present KITScenes Multimodal, a new collection recorded in three German cities: Karlsruhe, Frankfurt, and Sindelfingen. These cities have old, irregular street layouts and busy mixed traffic with cars, cyclists, and pedestrians. Our test vehicle carries very sharp cameras, laser scanners that can measure distances beyond 400 meters, radar, and precise satellite positioning, all recording at exactly the same moments. We also built highly detailed digital maps covering 60 square kilometers. They include every lane, road marking, traffic sign, and traffic light, and record which lane each sign or light applies to. To check that the maps are complete and accurate, a real car drove itself using them with freely available self-driving software. With this data, we set four challenges for today's AI methods: drawing a road map from what the car sees, judging distances to faraway objects, creating realistic images from viewpoints the car never visited, and planning where the car should drive next. Current methods struggle on all four, for example by underestimating distances beyond about 100 meters. These results show where research needs to improve before self-driving cars can be trusted in complex cities.

**code URL:** https://github.com/KIT-MRT/kitscenes

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** Summary:
The paper proposes a high-fidelity dataset based in Europe with the most complete public HD maps till date. The paper also covers 4 benchmarks showing SOTA methods fail on long-range perception.

Strengths:
(1) The dataset reports 72.5 Mpx synchronized global-shutter camera coverage, including 360° cameras, a high-resolution long-range camera, and a stereo setup. This is good for neural rendering.
(2) Rich HD map annotation and topology are supported, with Autoware compatibility available both online and in simulation.
(3) The dataset is captured with high-quality sensors, long-range lidar, synchronized cameras, and map detail including 3D traffic lights and topology.

Weakness:
(1) The major weakness is the scale. The current release contains only 5.7 hours and 162 km of data.
(2) The end-to-end driving benchmark reports camera-only baselines while noting that full multimodal tiers are released.
(3) The dataset does not currently contain dynamic 3D object labels (which the authors have noted and promised will be available in the future), which severely limits its applicability towards current autonomous vehicle-related research. 
(4) The paper states one of its major motivation to fill a European gap, but the data comes from three German cities only. 

Suggestion:
The reviewers gave different opinions. Please reply to the reviewers' comments carefully and make revisions to the paper.

**final justification:** After reading all reviews and authors' response, the paper finally got two accepts and one borderline accept ratings, and all reviewers agreed to accept the paper. During the rebuttal, most of the concerns have been resolved successfully, and all reviewers appreciate the clarification. Please consider to revise the following issues in the final camera ready version: 1) explain the real limitation about sharing scale and missing dynamic labels, 2) release the full data labels of 3D bounding boxes.

## Meta Review, by Area Chair iVFV, Jul 15 2026

**metareview:** Summary:
The paper proposes a high-fidelity dataset based in Europe with the most complete public HD maps till date. The paper also covers 4 benchmarks showing SOTA methods fail on long-range perception.

Strengths:
(1) The dataset reports 72.5 Mpx synchronized global-shutter camera coverage, including 360° cameras, a high-resolution long-range camera, and a stereo setup. This is good for neural rendering.
(2) Rich HD map annotation and topology are supported, with Autoware compatibility available both online and in simulation.
(3) The dataset is captured with high-quality sensors, long-range lidar, synchronized cameras, and map detail including 3D traffic lights and topology.

Weakness:
(1) The major weakness is the scale. The current release contains only 5.7 hours and 162 km of data.
(2) The end-to-end driving benchmark reports camera-only baselines while noting that full multimodal tiers are released.
(3) The dataset does not currently contain dynamic 3D object labels (which the authors have noted and promised will be available in the future), which severely limits its applicability towards current autonomous vehicle-related research. 
(4) The paper states one of its major motivation to fill a European gap, but the data comes from three German cities only. 

Suggestion:
The reviewers gave different opinions. Please reply to the reviewers' comments carefully and make revisions to the paper.

**final justification:** After reading all reviews and authors' response, the paper finally got two accepts and one borderline accept ratings, and all reviewers agreed to accept the paper. During the rebuttal, most of the concerns have been resolved successfully, and all reviewers appreciate the clarification. Please consider to revise the following issues in the final camera ready version: 1) explain the real limitation about sharing scale and missing dynamic labels, 2) release the full data labels of 3D bounding boxes.

### Official Comment, by Authors, Aug 02 2026

**title:** Reply to the Meta Review of AC iVFV and summary of our replies to all 3 reviews

**comment:** We thank the AC iVFV for the summary and for the opportunity to respond.
We have replied to all three reviewers in detail and briefly map the four weaknesses to those replies below.

**W1 (scale).**
Addressed in our reply to bv5P.
In driving duration, KITScenes Multimodal is comparable to nuScenes (5.5 h), Argoverse 2 Sensor (4.2 h), and the initial WOD Perception (6.4 h), i.e. the current landscape of human-annotated sensor datasets with HD maps.
The scale is a deliberate curation choice from ~25 h of driving, given ~100 TB of raw data at our sensor fidelity.
Still, an extension roughly doubling the dataset (2,065 scenes, 11.7 h, 336.75 km) will be released before the camera-ready deadline.

**W2 (camera-only e2e baselines).**
During the discussion period we added multimodal results (TransFuser C+L, DiffusionDrive C+L, and the camera-only LTF), posted in our replies to bv5P and 5p2K.
The architecturally similar TransFuser/LTF pair provides a controlled modality ablation and shows no benefit in trajectory accuracy from lidar, which agrees with the small in-domain delta reported on navtest in the literature.
Night scenarios hint otherwise, though on too few samples to draw a conclusion.
We therefore view effective multimodal fusion as an open modeling problem as much as a data problem:
current architectures extract little from lidar, even in-domain, and do not use radar at all, while the data needed to develop and test fusion across domains is limited.
KITScenes Multimodal addresses the latter by providing well-calibrated high-fidelity camera, lidar, and radar data.

**W3 (dynamic 3D object labels).**
Addressed in our replies to bv5P and KCGJ, including the full annotation ontology and plan:
human-verified labels on val/test from an external provider, bootstrapping an autolabeling pipeline for the train split, all targeted for a minor release in December.
We note that none of the four benchmarks in the current manuscript depend on these labels, so all reported numbers are reproducible from the released data as-is.

**W4 (European diversity).**
Addressed in our reply to 5p2K.
We would clarify that the paper does not claim broad European diversity; the claim is that KITScenes Multimodal broadens the geographic coverage of existing curated datasets, which are US- or Asia-centric, towards European urban layouts, driving behavior, and Vienna Convention regulatory elements.
We will make this framing more explicit in the camera-ready version.

We have responded to the concerns raised with results and concrete commitments during the discussion period, including multimodal e2e baselines that were not available at submission.
Reviewer 5p2K has since raised their score.
Beyond these points, we have committed to a number of revisions in response to points raised by the reviewers and are happy to answer any further questions.

### Official Comment, by Authors, Aug 03 2026

**title:** Requested Additional Experiments Update: Stereo Depth Results Are Available

**comment:** **Requested Additional Experiments Update: Stereo Depth Results Are Available**

We addressed Q3 of Reviewer KCGJ, who suggested adding a stereo depth estimation baseline to our benchmark section, complementing the monocular depth estimation benchmark. We conducted experiments with a recent baseline method and reported these results in a comment to Reviewer KCGJ.

## Official Review, by Reviewer 5p2K, Jun 17 2026

**title:** High-fidelity and Calibrated Multimodal dataset.

**summary:** The paper proposes a high-fidelity dataset based in Europe with the most complete public HD maps till date. The paper also covers 4 benchmarks showing SOTA methods fail on long-range perception.

**contribution type check:** Yes

**strengths:** 1. The paper proposes an European urban driving data with high-quality sensors and very complete HD maps. 
2. The dataset is captured with high quality sensors, long-range lidar, synchronized cameras, and map detail including 3D traffic lights and topology.
3. The four benchmarks are useful and show clear limits of current methods on hard tasks like full map prediction, long-range depth, novel view synthesis, and end-to-end driving. 
4. The paper is very clear and easy to follow. The structure is well organized, and the writing makes the dataset, maps, and benchmarks easy to understand.

**weaknesses:** 1. The paper states one of its major motivation to fill in a European gap, but data comes from three German cities only. That is useful, but narrower than "broad European diversity" and the maps would only follow German style sign classes.

2. Dynamic-object labels (3D boxes/tracks/instance segmentation) are not present in the public release, even though some e2e metrics use internal dynamic boxes, many standard perception would be unable to run.

3. The benchmarks run on KITScenes are mostly with models trained elsewhere and not in-domain training. They show existing methods struggle or transfer poorly, and not that training on the proposed dataset addresses the issues describe in the intro.

4. The multimodal sensor suite being one of the major contribution, although, the main e2e experiments are camera only zero-shot models trained on nuScenes or nuPlan. Without modality ablations on identical KITScenes scenes, it is hard to tell what values are added by lidar and radar other than the better ground truth for depth and maps. 

5. It would be nice to add total number of frame stats, along with pts in LIDAR just to cover all modalities.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** Yes

**limitations:** Authors clearly state the main limits about the dataset being smaller than large sets like nuPlan, and the dynamic-object labels being not in this release but planned for later, and about the e2e benchmark being open-loop even though maps were tested in closed-loop.

**questions:** 1. The paper says existing datasets are missing full maps and the right sensors. But it does not explain why a *new dataset* was needed. Could similar maps have been added to an existing dataset like nuScenes or nuPlan instead? What part of the work needs new recordings, and what could have been done with annotation only?
2. The cameras are very high resolution, but many models train on smaller images because of compute limits. Besides depth ground truth, calibration, and the NVS tests, what extra value does full resolution give for the main tasks (HD map, e2e driving)? Do you recommend a lower resolution for training, and when does full res actually matter?

**rating:** 5

**confidence:** 3

**paper formatting concerns:** The Table 3 appears before Table 4.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Thanks for the detailed rebuttal. The answers on why new recordings were needed vs annotating nuScenes/nuPlan were helpful, and I appreciated the clarification on full res vs downsampling for training. I also did not know the HD map baselines were trained in-domain, that addresses part of my zero-shot concern though e2e and depth are still intentionally out of domain which you explained.
Also, geographic framing makes more sense now if you tighten the europe claims in the revision. 

I read the other reviews and the AC meta review. I align with the accept side on sensor fidelity, HD maps, and benchmark value, while sharing scale and missing dynamic labels as real limits. The rebuttal addressed my main questions and therefore I find it appropriate to provide a final score to 5.

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** # Reply to 5p2K

We thank reviewer 5p2K for their positive assessment of the dataset's geographic novelty, high-fidelity sensing, benchmarks and for finding writing clear.
We address each point below in the order raised.

## Weakness 1: Geographic Limitations

It is correct that we only recorded in German cities, but we would like to clarify a point the reviewer's phrasing may have overstated:
we do not claim that KITScenes Multimodal offers "broad European diversity."

What we do claim is narrower:
KITScenes Multimodal broadens the geographic diversity of existing AD datasets (nuScenes, Argoverse 2, WOD), all of which are US- or Asia-centric, by adding European urban layouts and driving behavior.
A comparable gap has been identified for 3D object detection specifically [1].

Additionally, while there are national differences, the Vienna Convention forms a common/standardized "grammar" across European road signs.
And, many European city centers share structural traits largely absent from US grid cities.
This narrower framing is what the paper argues throughout and we are glad to make it more explicit in the camera-ready version if it helps avoid this reading.

[1] Wang et al., Train in Germany, Test in The USA: Making 3D Object Detectors Generalize, CVPR 2020

## Weakness 2: Dynamic Object Labels

We agree this is a real limitation and already list it as such.

In short:
we are working with an external provider on human-verified labels for validation/test, which will bootstrap an autolabeling pipeline (MS3D++) for the training set, targeted for a minor release in December parallel to NeurIPS.

For the E2E collision-free metric used in this submission, we do not rely on dynamic labels; we intersect the predicted ego trajectory with a lidar occupancy grid, covering both static and dynamic collisions.

Full details, including our annotation plan and ontology, are listed in our reply to reviewer bv5P.

## Weakness 3: In-domain Training

Thank you for raising this point.
We would like to clarify that this varies by benchmark:

Online HD map construction models (Table 3) were trained in-domain on KITScenes Multimodal.
We refer the reviewer to Appendix G.1 for data splits and Appendix H.1 for further details on our training setup.

Novel view synthesis and end-to-end driving:
Here we report zero-shot performance by design, not by omission.
Training or even fine-tuning these models would likely degrade results given the current lack of 3D object labels in our public release.
We view zero-shot evaluation as a more untainted measure under this constraint and plan to revisit in-domain training once dynamic object labels are available.

Long-range depth estimation:
We also intentionally report zero-shot performance here.
The evaluated depth estimation networks are pretrained on a multitude of datasets, a training regime requiring compute resources beyond our means.
Their strong generalization capabilities are shown by withholding entire datasets purely for evaluation.
Given this, we deemed fine-tuning on KITScenes unreasonable and instead treat KITScenes Multimodal as another such held-out evaluation dataset, consistent with how these models are evaluated in their original works.

We will make this distinction clearer in the camera-ready version so it is evident which benchmarks involve in-domain training and which are deliberately zero-shot.

## Weakness 4: Multimodal vs Camera-only E2E Driving

We agree that benchmarking only camera-only E2E baselines understates what our multimodal data supports.
We are evaluating Transfuser family models, which offer both camera and lidar as well as camera-only weights, and will report multimodal results as they become available.

Details are in our reply to reviewer bv5P, where we also address why the E2E benchmark is open-loop despite our deployment-grade HD maps:
closed-loop evaluation requires dynamic agent annotations we do not yet have.

## Weakness 5: Frame stats

Thank you for this suggestion.
We agree that aggregate statistics help communicate the scale of the dataset more clearly.
Across 1007 scenes and 5.7 h of driving, KITScenes Multimodal currently contains 203,756 frames with 1,833,804 camera images, approximately 185 B lidar points, and 226 M radar points.
We will add precise figures including the extended dataset size to the camera-ready version.

## Question 1: Why not annotate an existing dataset?

We considered this and it would indeed have been far less complex than recording an entirely novel dataset.
However, enhancing existing datasets by additional annotations cannot cure the following limitations:

1. Urban AD in Europe.
Existing datasets in Europe are either small (KITTI), focus on highway trucking (MAN TruckScenes) or lack the absolute geo-referencing necessary to create ground truth maps from aerial imagery (Nvidia PhysicalAI AV).
2. Sensor fidelity.
While the sensor setups of robotaxi companies (e.g., Waymo), autonomous trucking fleets (e.g., Torc, Waabi), and Chinese production vehicles are steadily advancing their camera, lidar, and radar capabilities, there is a saturation on public urban autonomous driving datasets, leaving a gap between research and production sensor fidelity.
Both raw resolution and our high fidelity image encoding (JPEGLI) can only be realized on newly recorded data.
3. Availability of up-to-date high-resolution aerial imagery.
Annotating HD maps at centimeter-level accuracy to the limits of perception range was only possible due to the use of high-resolution aerial imagery that is up-to-date with the vehicle recordings.
This constrained us to areas where such imagery existed, which is a new-recording decision as much as an annotation one.
For existing datasets, either no proper geo-referencing exists as in the case of nuScenes [2] (varying non-uniform offsets in the range of meters), or no official latitude/longitude city level map origins exist as in the case of Argoverse 2 [3]. KITScenes-Multimodal is, as a side effect of this, the first autonomous driving dataset with out-of-the-box geo-referenced poses that are accurate enough to potentially be aligned with aerial imagery without any further adjustment.

[2]: Lengerer, D., Pechinger, M., Bogenberger, K., & Markgraf, C. (2025). AID4AD: Aerial Image Data for Automated Driving Perception. arXiv [Cs.CV]
[3]: Zhao, H., Fan, L., Chen, Y., Wang, H., Yang, Y., Jin, X., … Zhang, Z. (2024). OpenSatMap: A Fine-grained High-resolution Satellite Dataset for Large-scale Map Construction. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, & C. Zhang (Eds), Advances in Neural Information Processing Systems (Vol. 37, pp. 59216–59235)

## Question 2: Additional value of high-resolution data.

It is true that for many mainstream computer vision tasks, image resolution is not the limiting factor.
We believe that this is different for autonomous driving where even tiny details carry outsized safety relevance:
text on distant traffic signs must be legible across large intersections, and small objects (children, animals, debris) must be identifiable at safe braking distance.
Hence, there is a growing trend to at least record very high resolution training data [4, 5], which can then be cropped on demand or processed with e.g. Foveated Tokenization (higher-resolution tokenization at areas of interest).

For HD map construction and E2E driving specifically, we recommend downsampling for training efficiency in most cases.
Our baselines for these tasks already use reduced resolutions and we do not observe full resolution as necessary for competitive performance on the current benchmark protocol.
Full resolution matters most at evaluation/inference time for safety-critical long-range perception and for tasks that directly consume pixel-level detail such as NVS and depth estimation.
We will clarify this recommendation in the camera-ready version.

[4] Satish Jeyachandran, Waymo Blog: Beginning fully autonomous operations with the 6th-generation Waymo Driver, 2026-02-12
[5] Ghilotti et al, TruckDrive: Long-Range Autonomous Highway Driving Dataset, arxiv 2603.02413

## Formatting

Thank you for catching this!
Table 3 will be reordered to appear after Table 4 in the camera-ready version.

## Closing

We thank the reviewer again for their constructive feedback and hope our clarifications address the core concerns.
We are happy to answer further questions during the discussion period.

### Official Comment, by Authors, Aug 02 2026

**title:** Adressing W4 of Reviewer 5p2K (update): multimodal e2e results are now available.

**comment:** **W4 (update): multimodal e2e results are now available.**

We thank the reviewer 5p2K for the updated assessment and for engaging with our responses.

We have posted full results and our interpretation in our reply to reviewer bv5P (W3) and summarize the outcome here, as it directly addresses the modality ablation you asked for.

| Model | Inputs | FDE ↓ | ADE avg. ↓ | ADE selec. ↓ | ADE constr. ↓ | ADE overt. ↓ | ADE inters. ↓ | ADE night ↓ | ADE nom. ↓ | Drv. surv. ↑ | Coll.-free ↑ | CL dist. ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DiffusionDrive | C+L | **2.071** | **0.962** | **0.992** | **0.844** | **1.255** | **1.042** | 1.147 | **0.789** | *86.7* | **98.8** | **0.438** |
| LTF | C | *2.126* | *1.004* | *1.062* | *1.316* | *1.311* | *1.055* | *1.015* | *0.858* | **87.9** | 96.5 | *0.463* |
| TransFuser | C+L | 2.213 | 1.040 | 1.156 | 1.333 | 1.339 | 1.106 | **0.964** | 0.884 | 80.9 | *97.1* | 0.541 |


In short:
There are only few multimodal e2e models available and they only use lidar, not radar.
TransFuser (camera + lidar) and its camera-only variant LTF show no difference in trajectory accuracy that we could attribute to lidar, except for a limited number of night time scenarios.
However, under a different training regime (OpenScene/NAVSIM vs nuScenes, auxiliary tasks, command conditioning), numbers improve substantially relative to Table 6 in the paper.

We read these results as evidence that effective multimodal fusion is an open modeling problem as much as a data problem:
current architectures extract little information from lidar and the data needed to develop and test fusion across domains is not yet widely available.
No publicly available e2e model consumes radar at all.
We see the release of well-calibrated high-fidelity multimodal data as one part of what is needed to change this.

## Official Review, by Reviewer KCGJ, Jun 24 2026

**title:** KITScenes Review

**summary:** The authors present a new dataset intended for autonomous vehicle development. Beyond the typical camera, lidar, and GNSS data, they include HD maps for developing and testing map-centric techniques. The authors demonstrate that their dataset is useful for testing monocular depth estimation techniques, HD map and map perception techniques, neural scene representation, and end-to-end driving. The authors also claim a contribution in providing more European-centric data towards the aggregate of publicly available autonomous vehicle data.

**contribution type check:** Yes

**strengths:** Quality: The authors demonstrate a technically sound dataset with experimental results justifying their application towards specific autonomous vehicle related applications. Authors disclosed perceived major and minor shortcomings. The dataset technically stands as-is for their target applications.

Clarity: The authors have taken care to address the major questions one would have when evaluating a proposed dataset. The authors are clear about what applications their dataset can currently be applied to (and most of the limitations). Figures and tables are informative and concise and contribute towards the cohesiveness of the manuscript. I found very few manuscript errors.

Significance: as an author on a previous dataset paper, I understand the massive amount of work it takes to plan, develop, calibrate, and synchronize a multimodal sensor suite for collecting data. Even processing the raw data and organizing it into a useful format is a monumentous task. The sum of expertise and expense required to assemble this kind of dataset is often out of reach of many research groups, and thus high quality, and as such high fidelity datasets like the one presented are crucial for the development of downstream autonomous vehicle applications.

Originality: The authors advance several potential novel applications that their dataset is uniquely positioned to address: first, long-range monocular depth estimation by comparing depth estimates from their long range lidar, map-based applications, and neural scene representation.

**weaknesses:** The dataset does not currently contain dynamic 3D object labels (which the authors have noted, and promised will be available in the future), which severely limits its applicability towards current autonomous vehicle related research. Applications such as trajectory prediction can in theory be significantly effected by incorporating HD map data, but without 3D bounding boxes and/or ground truth trajectories these applications can't be tested.

**ethical concerns:** Concerns that can be addressed directly with the authors

**ethical comments:** While the authors address privacy in the image domain by applying a state-of-the-art blurring algorithm on faces and license plates, I have some minor concerns regarding some potential privacy issues. I would like to see the authors address the following concerns:

1. To what extent could the lidar data be used to reconstruct faces and/or license plates? Can the license plate characters be distinguished through depth and/or reflectivity differences in the lidar data? Can facial features be distinguished in lidar data?

2. To what extent could the dataset be used for human tracking and re-identification, which are two common features prevalent in surveillance technology, even with facial features blurred?

**reproducibility:** Partly

**reproducibility comments:** While the authors describe the methods and software used to process the dataset and generate the initial benchmarks for their dataset, they do not provide their end-to-end code for inspection. Even though this concern is mitigated due to these methods being open source, there is still a non-trivial amount of work required to reproduce the benchmarks.

**dataset assessment:** Partly

**dataset comments:** Access to the dataset requires disclosure of the requestor's username and email via Huggingface's automated process. While I was interested in evaluating samples of the dataset for my review, I have concerns that providing my contact information would jeopardize the review blinding, and thus I declined to directly review the data samples for my review.

**limitations:** The authors address some major limitations, namely lack of 3D bounding boxes at current release. The authors should address whether they will eventually release 2D bounding boxes, as 3D bounding boxes often end up being much larger when projected into 2D space compared to purpose-labeled 2D bounding boxes, even on well-calibrated sensor setups.

The authors have not addressed whether their dataset has labels corresponding to time-of-day (day/night, or more granular), weather conditions, and seasons. While some of these could be inferred from the corresponding timestamps and potentially even gathered from historical records, I think that the authors should explicitly state what types of environmental conditions are present in their dataset, especially if only fair weather conditions are represented.

**questions:** Lines 48-50: I'm unsure if aggregating total number of camera pixels per frame into a single number is a useful summary metric. I would prefer to know total number of cameras including a brief summary of configuration (i.e., 360deg coverage including front stereo) at this point in the paper.

Line 117: What does "pixel-accurate" mean in terms of an HD map? This is not a term I am familiar with; I am more familiar with physical accuracy (i.e., "centimeter-level"). Consider clarifying the language, especially if this term isn't commonly used in other related works.

Figure 7 (Line 168): This figure clearly shows the limits of current monocular depth estimation algorithms. However, it would be nice to also show a stereo depth map to compare with the lidar and the monocular depth estimates, especially if it would demonstrate the limits of stereo depth estimation compared to lidar.

While the dataset includes radar (with technical specifications included on page 15), it is almost treated as an afterthought in the text portion of the manuscript. Consider incorporating some additional narratives surrounding your inclusion of radar, how 4D radar may differ from radar included in earlier datasets, and what kind of data fidelity to expect from the radar data (especially compared to lidar). Visual comparisons between radar and lidar data may be relatively straightforward to produce and include in the manuscript or in an appendix.

Line 211: Spelling of centimetre is inconsistent with other uses of (centi)meter used in the rest of the paper. Recommend "centimeter" here since (centi)meter is used more often throughout the rest of the paper.

**rating:** 5

**confidence:** 4

**paper formatting concerns:** No formatting concerns to note.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Based on the authors' engagement with the rebuttal process and their willingness to address the issues brought up by myself and other reviewers, I find that my original score of a 5 (which was influenced somewhat by instructions to avoid marginal reviews) remains well justified. The only real weakness (lack of 3D bounding box labels) mainly affects broader dataset applicability, not the core problem area the dataset is intended for, and the authors have stated their intention to release labels at a later date. I am confident that the final manuscript will be very strong, so long as the authors incorporate our comments and suggestions.

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** # Reply to KCGJ

We thank reviewer KCGJ for their thorough and constructive review, and for their positive assessment of the paper's significance and originality.
We address each point below, in the order raised.

## Weaknesses: Dynamic 3D Object Labels

The absence of dynamic object annotations as of today is a limitation we state openly.
We prioritized larger tasks (setup, recording, curation, HD map annotation, testing) first since 3D object annotation is a comparatively well-established task with limited novelty in Europe (KITTI, MAN TruckScenes).
For our concrete plan and current progress to eliminate this limitation, we refer to our reply to reviewer bv5P.

## Ethical Comment 1: Lidar Privacy

We inspected the raw lidar point clouds directly, including aggregation across multiple frames, and found that neither facial features nor license-plate characters can be recognized at any range represented in the data, only the existence of a license plate can be recognized.
The effective signal-to-noise/resolution in both distance and reflectivity, combined with a natural minimum distance in urban traffic, are well below the limits for recognition.

We initially shared the reviewer's concern to anonymize not only camera, but also lidar data and had planned to downsample lidar points as an extra precaution.
Based on our data inspection, we concluded that it would not meaningfully change privacy risk while it would alter the original point cloud characteristics, so we did not apply it.

Image anonymization (faces, license plates) uses Deep Natural Anonymization (DNAT) rather than blurring, developed with a specialized anonymization vendor as described in Appendix A.1; we rely on their documented evaluation for that component.

## Ethical Comment 2: Human Tracking and Re-Identification

Our anonymization solution fully masks out any face and license plate pixels which are then inpainted with temporally independent data, i.e. a novel face per frame and a novel license plate per scenario.
Combined with the anonymization of timestamps from the released data, we believe this rules out cross-scenario tracking or re-identification beyond the scenario-local object tracking that is necessary for autonomous driving.

## Reproducibility

We agree that reproducibility of the benchmarks is important for work building on the dataset.
The benchmark code is being cleaned up at the moment and made easier to use, and was already scheduled to be released alongside the camera-ready release.

## Dataset Assessment

We understand the reviewer's concern here.
Unfortunately, due to legal reasons regarding European data privacy laws, the current gated access flow requires a username/email address.
This is because we need to track access to notify users about legally required updates/deletions.
We recognize that these requirements, even with a large number of access requests already received, could create a potential conflict with single-blind review.
Regrettably though we would incur significant legal risk without such a process.

We would like to offer an alternative to resolve it directly:
If desired, we can arrange access to a representative sample via an alternative access link that isn't tied to a reviewer's personal account, coordinated confidentially under the same reviewing confidentiality terms as the rest of the process.

## Limitation: 2D Bounding Boxes

We agree that boxes reprojected from 3D typically overestimate 2D extent relative to purpose-labeled 2D boxes, even with well-calibrated sensors.
We do not plan to add manually labeled 2D boxes at this time, but if this becomes a recurring request, instance masks derived from the 3D boxes (e.g. via SAM3) are a lower-effort path we are happy to pursue.

## Limitations: Environmental Conditions

We agree we should be explicit here.
The statistics in terms of daytime are:
- 19.3% are at night
- 80.7% are at daytime

Recordings cover the following seasons:
- 25.2% are from winter (Dec-Feb)
- 20.8% are from spring (Mar-May)
- 54.0% are from summer (Jun-Aug)
- no recordings from autumn

We do not currently have explicit weather/precipitation annotations and want to be upfront that adverse weather coverage in the current release is limited to 3-4% of heavy rain.
We are happy to add day/night, season, and (inferred) weather/precipitation labels in a future release.


## Questions

Q1 (L48-50): Good suggestion!
We are happy to add the camera details (9 cameras, 360° coverage, one front-facing stereo pair) in the list of contributions.

Q2: (L117, "pixel-accurate"): Agreed, this might be not a common term.
We mean two distinct things:
(a) the map geometry itself is centimeter-level accurate, verified by human review both in the aerial imagery perspective as well as in sensor frames, and
(b) our 6-DoF localization is accurate enough that reprojecting the map into sensor imagery directly links the map elements to the respective pixels in the images, providing a strong training signal.
We will revise the text to state this explicitly rather than relying on "pixel-accurate" alone.

Q3: (Fig. 7/L168): We will add a stereo baseline to the depth comparison and are currently also working on video depth evaluation.
We will report the numbers as they roll in during Phase 2 or, at the latest, for the camera-ready version.

Q4 (Radar): We will expand this: our setup uses three 4D imaging radars (range/azimuth/Doppler velocity + elevation), a meaningful step up from earlier automotive radar that reports only range/azimuth/Doppler.
Additionally, we will add a radar vs lidar comparison to the appendix.

Q5 (spelling in line 211): Fixed: "centimeter."

## Conclusion

Thank you again for a careful, constructive review.
It has sharpened both the paper and our release plans.

We hope these clarifications address your concerns, and we would welcome the opportunity to discuss further if any points remain open.

#### Official Comment, by Reviewer KCGJ, Aug 02 2026

**title:** Response to Rebuttal KCGJ

**comment:** Thank you for reviewing and addressing my other questions/comments concerns. I appreciate the opportunity to provide constructive feedback to improve the dataset and the manuscript. I have a few points I would like to make in response to your rebuttal, but nothing that significantly affects my overall review.

## Ethics

Thank you for verifying that facial features and license plates were not discernable or reconstructable in your dataset. As lidar technology evolves, this may be an area we collectively as a research community should keep an eye on, especially if ranging accuracy, reflectivity sensitivity, and point density significantly improve on newer lidar sensors.

Regarding facial inpainting: have you reflected on potential ethical concerns regarding neural-based inpainting methods? For instance, are there concerns if there is a distribution shift between the inpainted faces and the original faces that reflects biases in the inpainting method?

## Data Availability

I understand that you (and likely your institution's legal counsel) are being cautious in order to comply with GDPR. Given the significant work present in the manuscript, the additional clarity provided from your rebuttal to my review as well as other reviews, and other reviewers indicating they have successfully verified dataset integrity, I find no need to personally inspect samples at this time.

If I may offer some potential suggestions for the future (addressing both the authors as well as the NeurIPS organizers), I would recommend releasing a small "vertical slice" of data that either has no personally identifiable information, or has additional anonymization protection incorporated that puts such a slice well within the exemption clause of GDPR Recital 26. This may have been what you have prepared under the KIT-MRT/KITScenes-Multimodal-Sample repository, but again as the sample is gated there is a small risk of unblinding. Ideally OpenReview would incorporate a means to host such data or have an official procedure in place for the future to avoid these kinds of issues cropping up again. I am aware that some groups have used Princeton DataSpace to share pre-release datasets, but GDPR may preclude using a service based in the United States, even if run by an academic institution.

## Reproducibility

Thank you for committing to release relevant code.

## Season and Weather

While I think your dataset is fine to release as is, I would strongly recommend incorporating season/time of day labels or adding them later, especially since you mentioned that timestamps are redacted/obscured (which would make it difficult to use historical records to reconstruct). Such labels would add additional value to your dataset, especially for those working on domain adaptation.

Adding season shouldn't be too hard, as that can be directly inferred from the timestamp.

Day/night might be a bit trickier, as each day has a different sunrise/sunset time (though this could be moot if data collection was not performed at sunrise/sunset). One could even argue that simple day/night labels are insufficient, and more granular (or even a continuous measure like sun position relative to horizon) relative time of day labels might be warranted. I wouldn't get too deep in the weeds on time of day labels for this release, but if you do add them in the future I would consider these thoughts carefully.

While weather labels would also be very nice to have, based on your rebuttal comment it looks like coverage of different weather conditions in your dataset is fairly limited, so I would not prioritize these labels for an initial release unless you have easy access to a databased of historical weather conditions at the time/place of each sample.

### Official Comment, by Authors, Aug 03 2026

**comment:** We would like to sincerely thank the reviewer KCGJ again for their time and valuable suggestions, which have improved the dataset and manuscript.

**Ethics:**  
Regarding facial inpainting, we agree that this is also an important problem to consider for anonymization. 
According to the anonymization provider, "age, gender, race, emotions, facing direction, and intention are retained" after inpainting [1].
However, this is only quantitatively evaluated publicly by comparing e.g. segmentation performance on trained models and not a dedicated study. We selected this provider as it is widely used in automotive industry and other context and offered the best commercially available anonymization to our knowledge.
As you also noted in your reply, GDPR compliance can cause tricky issues we had to solve for this release.

[1] brighter AI Technologies. Face off: Privacy v progress — how deep natural anonymization protects privacy in the age of machine learning. White paper, brighter AI Technologies GmbH, Berlin, Germany, 2022

**Season and Weather:** 
We agree with the recommendation and will provide at least day/night and season labels in a future release this year, extending the possible research fields for this dataset to include domain adaptation.

### Official Comment, by Authors, Aug 03 2026

**title:** Adressing Q3 of Reviewer KCGJ (update):  Stereo depth results are available

**comment:** **Stereo depth results are available**

As suggested, we evaluated DEFOM-Stereo [1] on our stereo setup:

| Range | AbsRel ↓ | $\delta_1$ ↑ [%] |
|---|---|---|
| 0 m - 100 m | 0.175 | 91.52 |
| 100 m - 200 m | 0.318 | 55.62 |
| >200 m | 0.447 | 25.26 |
| Overall | 0.177 | 90.79 |

The stereo results show the same qualitative trend as the monocular baselines:
accuracy degrades sharply with distance, with $\delta_1$ falling from 91.5% below 100 m to 25.3% beyond 200 m.
Long-range depth is therefore far from solved for stereo either, which supports the broader point of this benchmark.

Please note that these numbers are not directly comparable to the monocular depth estimation numbers reported in Tab. 4, as the two setups use different cameras:
the stereo pair has lower resolution (7.1 vs 16.2 MPix), is mounted in portrait orientation and tilted about 5° upwards (it is primarily intended for traffic light perception), and combines a color and a monochrome camera.
It therefore observes a different distribution of scene content, particularly at range.
We will include the stereo results with these caveats stated in the camera-ready version.

[1] Hualie Jiang et al., DEFOM-Stereo: Depth Foundation Model Based Stereo Matching, CVPR 2025

## Official Review, by Reviewer bv5P, Jun 28 2026

**title:** Review for 1659

**summary:** The submission presents a valuable dataset centered on high-fidelity sensing and unusually complete HD-map annotations, supported by direct comparisons against existing autonomous-driving datasets. The four benchmarks are well aligned with the dataset’s strengths and expose limitations not visible in standard settings, especially long-range depth degradation and complete HD-map prediction difficulty. The main concerns are that the current release is relatively small in hours, lacks dynamic-agent 3D boxes/tracks, and evaluates end-to-end driving only in open loop despite emphasizing deployment-grade maps.

**contribution type check:** Yes

**strengths:** 1. The dataset reports 72.5 Mpx synchronized global-shutter camera coverage, including 360° cameras, a high-resolution long-range camera, and stereo setup. This is good for neural rendering. 
2. 8 LiDARs, 3 4D radars, and redundant GNSS/INS modules constitute the high-fidelity multimodal perception suite.
3. Rich HD map annotation and topology are supported, with Autoware compatibility available both online and in simulation.

**weaknesses:** 1. The major weakness is the scale.  The current release contains only 5.7 hours and 162 km of data. 
2. The paper states that dynamic annotations, including 3D bounding boxes, tracks, or instance segmentation for dynamic agents, will be added in a future release. But the present manuscript evaluates the current release. 
3. The end-to-end driving benchmark reports camera-only baselines while noting that full multimodal tiers are released.

**ethical concerns:** No or very minor ethics concerns only

**ethical comments:** From an ethical perspective, I have no objections.

**reproducibility:** Yes

**reproducibility comments:** The collection and processing procedures of this dataset are relatively conventional, so reproducibility is not a concern.

**dataset assessment:** Yes

**dataset comments:** I have checked the files in huggingface, and it is good.

**limitations:** Yes.

**questions:** 1) The released dataset is small in volume, consisting of merely 5.7 hours and 162 km of driving data. Do the authors have any plans to expand the dataset with larger-scale data collection in the future?
2) Dynamic annotations are missing, yet they are essential to this dataset. I suggest completing the full set of annotations before submission.

**rating:** 4

**confidence:** 4

**paper formatting concerns:** None.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The rebuttal has partially addressed my concerns. Some of the improvements (e.g., expanding the dataset scale and adding dynamic object annotations) are future plans rather than contributions included in the current version. Nevertheless, the paper itself is of good quality and provides sufficient technical merit. Accordingly, I have raised my score.

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** # Reply to bv5P

First of all, we would like to thank reviewer bv5P for the encouraging assessment of KITScenes Multimodal's sensor fidelity, enabling further research in the direction of neural rendering, as well as for recognizing its contribution towards rich and ready-to-use HD maps.
We are also glad the four benchmarks were seen as well-aligned with the dataset's strengths, surfacing limitations, such as in long-range depth degradation and full HD-map prediction difficulty, that do not appear in previous settings.

We address the three raised weaknesses below.

## Scale (W1 + Q1)

We would like to clarify three points regarding scale.

First, in terms of driving duration, KITScenes Multimodal (5.7 h) is the same order of magnitude as nuScenes (5.5 h), Argoverse 2 Sensor (4.2 h), or the initial Waymo Open Dataset (WOD) Perception (6.4 h), i.e. the current landscape of fully human annotated **sensor** datasets that also supply HD maps.
Second in terms of geographic and map coverage KITScenes surpasses the widely used nuScenes, Argoverse 2 datasets by a substantial margin as shown in Table 2.
Furthermore, it enables comparable research in a novel geographic domain (e.g., in terms of driving behavior or city layouts) and expands the existing public dataset corpus with new high quality European data, paving the way towards more geographically generalizable models trained on public datasets.

KITScenes Multimodal is a curated dataset by design.
This conscious choice limits the overall scale by roughly a multiple of 5, but keeps the dataset tractable for the typical academic researcher:
At our sensor resolution and fidelity of sensor data, the full raw data spans around hundred TB, infeasible for many research groups to store or process.
Following the spirit of nuScenes & nuPlan, we curated the most challenging scenarios from about 25 h of total driving, balancing data volume (currently ~4.5 TB) against statistical significance.

Third, in direct answer to Q1:
Yes, **we are actively extending KITScenes Multimodal**, adding more than 1000 additional scenarios that will double the dataset in scale before the NeurIPS camera-ready deadline in september.
The next version release of the dataset will feature:

| **Scenes** | **2,065** |
|--------|------:|
| **Driving duration** | **11.70 h** |
| Distance | 336.75 km |
| Frames | 420,896 |
| Camera images | 3,788,064 |

Which will be followed by another version release planned for december during the NeurIPS conference, **adding missing dynamic object labels**, see next section for details.

More broadly, we see an emerging pattern in the field:
Models are increasingly pretrained on large un- or auto-labeled datasets (e.g., nuPlan, NVIDIA Physical AI AV) and then refined on smaller, curated datasets with high quality annotations such as nuScenes or Argoverse 2 for the US and now KITScenes Multimodal for Europe.
We designed our dataset specifically for this latter role, which also aligns with the Evaluations & Datasets Track's own scope:
Submissions are not required to maximize scale, but to demonstrate how they meaningfully support evaluation [1].
This is a fit we believe our curated data, labels and four benchmarks directly address.

[1] ED Track chairs: Konstantina Palla, Jessica Schrouff, Alexandre Drouin, Lijun Wu, Joaquin Vanschoren, Introducing the Evaluations & Datasets Track at NeurIPS 2026, 2026-03-23

## Dynamic Object Annotations (W2 + Q2)

We want to first clarify a possible misunderstanding:
none of the four benchmarks presented in the current manuscript depend on 3D dynamic-agent annotations.
The end-to-end collision-free metric uses a lidar-based occupancy grid (see below), not object annotations, so all reported numbers are fully reproducible from the released data as-is.

The lack of dynamic objects as of today is a limitation that we admit openly and already flagged as one of the current limitations.
While we cannot provide the labels within the rebuttal window, we can clarify our concrete plan and current progress.

At the current release we only feature camera-based instance segmentation masks for the front and back camera, including dynamic agents (37 Mapillary Vistas Dataset thing classes: cars, bikes, bus, truck, tram(on-rail), people, bicyclists, etc.).

We are working with an external annotation provider to produce high-quality, human-verified 3D bounding box and track labels for the validation and test splits.
The validation split will then be used to train an autolabeling framework (MS3D++), which annotates the training set.
This mirrors established practice for recent large-scale datasets used for (pre)training, such as nuPlan or NVIDIA Physical AI AV.

Annotations will follow the ontology below, with all objects labeled as oriented 3D bounding boxes and tracked through the scenario, plus extra flags for emergency vehicles and personnel:

1. vehicles  
1.1 car  
1.2 van  
1.3 bus  
1.4 articulated_bus  
1.5 truck  
1.6 trailer  
1.7 tram  
1.8 bicycle  
1.9 motorcycle  
1.10 scooter  
2. pedestrians  
2.1 adult  
2.2 child  
2.3 construction  
3. objects  
3.1 barrier  
3.2 traffic_cone  
3.3 beacon  
3.4 pushable_pullable  
3.5 wheelchair  
3.6 stroller  
3.7 cycle_without_rider  
3.8 debris (non-drivable)  
3.9 overunnable  

While it is unrealistic to have these labels at the camera-ready deadline, we plan to publish them with a new minor release in December during the NeurIPS conference.

We prioritized sensor setup, recording, curation, and HD map annotations first, since 3D object annotation is comparatively well-established even in Europe (KITTI, MAN TruckScenes) and offered less novelty for a first release.

For the end-to-end collision-free metric, we compared the intersection of the ego bounding box, moved along the predicted ego trajectory, with a lidar-based occupancy grid computed for each frame in the future horizon.
While this covers both dynamic and static collisions, it is nothing that would make sense to release as dynamic object labels.
We will clarify this in the paper, and release the code used to compute the collision checks and its metric with the dataset API.

## End-to-end Driving (W3)

We agree this is a gap:
we release full multimodal data but currently only benchmark camera-only e2e baselines, which understates what the dataset supports.
Currently, we are evaluating multiple members of the Transfuser family, one of the few modern approaches that provide weights that have been trained on lidar and camera data as well as on camera only.
We will report the numbers as soon as they roll in during Phase 2 or, at the latest, in the camera-ready version.

More generally speaking, we view the current focus on camera-only e2e models as lack of well-generalizing multimodal approaches and as an open research challenge that we hope to address by publishing our dataset.

We would also like to answer the question raised in the summary, i.e., the lack of closed-loop evaluation despite having deployment-grade HD maps.
While true digital twins, like in DriveE2E, are necessary to enable sensor-enabled closed-loop end-to-end driving, the missing dynamic agent annotations prevent even pseudo-simulation approaches, as in NAVSIM v2.
Once they are available, we view the creation of an according closed-loop benchmark, benefiting from our high resolution sensor data, as future work.

## Conclusion

We believe the responses above directly address W1-W3 and Q1 & Q2.
We thank reviewer bv5P again for a careful and constructive review, and hope the clarifications above address the raised concerns.
We are happy to answer any follow-up questions during the discussion period.

### Official Comment, by Authors, Aug 02 2026

**title:** Adressing W3 of Reviewer bv5P (update): Multimodal e2e baselines are now available.

**comment:** **W3 (update): Multimodal e2e baselines are now available.**

As committed in Phase 1, we evaluated TransFuser (camera + lidar), its camera-only variant LTF, and DiffusionDrive (C+L) zero-shot on identical scenes using a 3 s horizon for comparability with Table 6.
All three use the identical NAVSIM ego status.
LTF replaces TransFuser's lidar branch with a learned embedding and is otherwise identical, so this pair isolates the lidar contribution.
DiffusionDrive differs additionally in its trajectory decoder.

| Model | Inputs | FDE ↓ | ADE avg. ↓ | ADE selec. ↓ | ADE constr. ↓ | ADE overt. ↓ | ADE inters. ↓ | ADE night ↓ | ADE nom. ↓ | Drv. surv. ↑ | Coll.-free ↑ | CL dist. ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DiffusionDrive | C+L | **2.071** | **0.962** | **0.992** | **0.844** | **1.255** | **1.042** | 1.147 | **0.789** | *86.7* | **98.8** | **0.438** |
| LTF | C | *2.126* | *1.004* | *1.062* | *1.316* | *1.311* | *1.055* | *1.015* | *0.858* | **87.9** | 96.5 | *0.463* |
| TransFuser | C+L | 2.213 | 1.040 | 1.156 | 1.333 | 1.339 | 1.106 | **0.964** | 0.884 | 80.9 | *97.1* | 0.541 |

All three models roughly halve ADE and FDE relative to Table 6.
It is hard to attribute this to a single cause, as training corpus (~120 h OpenScene/NAVSIM vs 5.5 h nuScenes for UniAD/DMAD/SSR), auxiliary tasks, and command conditioning differ between approach families.
Moreover, Epona is monocular, command-free, and optimized jointly for image generation.
It is, however, consistent with the pretrain-large/refine-and-evaluate-on-curated pattern described in our reply on scale (W1), which is the role KITScenes Multimodal is designed for.

Regarding multimodality, the TransFuser-vs-LTF pair shows no benefit in overall trajectory accuracy from lidar.
This is, however, consistent with the in-domain literature rather than specific to our data:
TransFuser reaches 84.0 PDMS against 83.8 for LTF on navtest [1,2], a 0.2-point delta from adding lidar.

One thing is still worth noting.
TransFuser is worse than LTF overall (+0.036 m ADE) but leads at night (-0.051 m), a delta of 0.087 m in the one condition where camera input is weakest.
This is the direction one would expect if the lidar branch contributes illumination-invariant geometry, but the night subset is limited so we do not claim statistical significance.
DiffusionDrive does not follow this pattern, but differs from both models in its trajectory decoder, so we do not read its behavior as evidence about modality either way.
For our setup specifically, we additionally expect a domain gap between our lidar configuration and the 5-sensor merged point clouds used in navtrain.

In summary, we view these results as evidence that effective multimodal fusion is an open modeling problem as much as a data problem:
current architectures extract little information from lidar even in-domain and the data needed to develop and test fusion across domains is not yet widely available.
We see the release of well-calibrated high-fidelity multimodal data as one part of what is needed to change this.
A related gap is that no publicly available e2e model consumes radar, which our 4D radar data is intended to help close.

We will add these results to the paper, as an extension of Table 6 or as a separate table, and revise Sec. 4.4 accordingly.

[1] D. Dauner et al., NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and Benchmarking, NeurIPS 2024  
[2] B. Liao et al., DiffusionDrive: Truncated Diffusion Model for End-to-End Autonomous Driving, CVPR 2025

### Official Comment, by Authors, Aug 03 2026

**title:** Follow-up: Additional experiments and rebuttal now available

**comment:** Dear Reviewer bv5P, 

Thank you again for your helpful suggestions. We have completed the additional experiments you requested and addressed your weaknesses and questions. We would really appreciate it if you could take a look at our rebuttal and additional experiments and let us know whether your concerns have been addressed from your point of view as well.

With kind regards
