# 📋 TODOs from the reviews of other people's papers

What 15 rejected and 16 accepted papers close to ours were told, turned into work for our ICML 2027 draft. Same format as the
[TODOs from our own reviews](../TODOs.md). Read on Thu Dec 24 2026 from the decision, meta-review, weaknesses and questions of the
[31 saved papers](accept_reject.md). "Our draft" is the 21-page [draft PDF](../../v6_ICML_2027/draft/0_main.pdf) of Wed Dec 23 2026.

A point is a row only when two or more rejections name it. These are examples, not statistics. The sync-official-review skill's
todo_status.py recomputes the status dots from the task ids in each row and their status in the living [TODOs.md](../../TODOs.md).

**Status dots:** 🟢 done · 🟡 partly done or running · 🔵 queued · 🔴 open · ⚪ skipped. First dot: would our draft satisfy what those
reviewers asked. Second dot: the status of the tasks named in the cell. A cell with no task id shows 🔴 and ❔ untracked.

**Counts:** ❌ rejected papers told this · ✅ papers accepted anyway. Every counted paper has a quote below. **Same as O5** means our own
reviewers said it too, in row O5 of our own list. **Next to O5** means a related point, not the same one.

**Stage legend:** 🔬 diagnostic evaluation · 📐 mathematical characterization · 🧪 validated benchmark · 🎯 controlled training
interventions · ✍️ writing

**Parked tasks:** the script cannot read ⏸️ or 👤 in the living list, so the table leaves these ids out. G13: second model family (L6).
G14: more seeds at 2B (L5). G12: trajectories (L12). N23: 12 open datasheet questions (L11). T5: the Figure 1 caption, because plain
scores 52.8% on that motion probe and FactorJEPA 50.0% (L2).

## 🎯 Claims and novelty

![Do text, tables and claims say the same thing?](visuals/TODOs/01_claims.png)

| ❓ Issue | 🔧 Fix asked of those papers | 🧭 Fix for our draft | 🧰 Needs |
|---|---|---|---|
| **L1** The claim is wider than the evidence (❌ 7, ✅ 7; next to O6). Our abstract says every update predicts better than the frozen backbone. Each model is scored in its own feature space. On the shared skill score plain gets −0.004 and frozen −0.002, and both intervals include zero | 🔴 Narrow the claim to what was shown; write trends, not causes | 🔴 ✍️ Say in that sentence that each model is scored in its own feature space. Correct the Table 1 row that answers Yes for adapted models: RAW, FactorJEPA and LoRA pass, plain does not (no task yet) | ❔ untracked |
| **L2** Text and tables disagree (❌ 5, ✅ 2; next to O18). Our abstract says adapted encoders contract and lose motion structure. That is measured against other updates, not against frozen. Against frozen, Figure 1 shows motion class as the gain (50.0% against 44.3%), and RAW has the same feature spread (0.150) | 🔴 Make the abstract, the text and the tables say the same thing | 🔴 ✍️ Name the comparison in the abstract, the introduction and the discussion: against plain continued pretraining (no task yet) | ❔ untracked |
| **L3** Little is new (❌ 8, ✅ 4; new for us). Seed noise and feature collapse are known, and we cite them (Section 2). Our new part: three seeds predicted the width of the interval at five seeds, 0.0038 both times | 🟡 (implied) Say what the work adds to known results | 🟡 ✍️ The earlier seed and collapse papers are cited (N10). Add one line that says what was known and what is new (no task yet) | ✍️ CPU |
| **L4** The closest earlier work is missing (❌ 8, ✅ 4; same as O23). We compare 15 video suites (Appendix B). We do not cite Ibrahim et al. (2024) on continued pretraining, which two Midtraining reviewers named, nor the accepted paper that tests frozen V-JEPA 2.1 | 🟡 Compare with the nearest papers, do not only list them | 🟡 ✍️ Video suites (N4) and related work (N10) are in. Add Ibrahim, Latent Video Prediction, and Representation Dispersion, whose spread score is close to our D (no task yet) | ✍️ CPU |

## 🔬 Evidence and controls

![Does it hold for another model, and which part works?](visuals/TODOs/02_evidence.png)

| ❓ Issue | 🔧 Fix asked of those papers | 🧭 Fix for our draft | 🧰 Needs |
|---|---|---|---|
| **L5** One training run, no test (❌ 6, ✅ 5; same as O2). We have five seeds for the main gap and a corrected test on 70 comparisons. But Table 4, our main result table, is one run per cell and prints no interval | 🟡 Error bars over seeds, and a paired test | 🟡 📐 Five seeds (G2) and the test on every pair (N39) are done. In the writing pass (N10), mark Table 4 as one run per cell | ✍️ CPU |
| **L6** One model and one kind of data (❌ 10, ✅ 11; new for us). We adapt only V-JEPA 2.1, and only to Indian street video. Unseen cities, Western clips and Kinetics are test sets. Limitations never says that one model family was adapted | 🔴 A second model or data set, or a narrower claim | 🔴 🎯 Adapt a second model family on the same 10k clips; today this waits until after ICML. ✍️ Until then, one line in Limitations (no task yet) | ❔ untracked |
| **L7** Which part of the recipe makes the gain? (❌ 8, ✅ 8; same as O1). Stages and views are tested one by one. The frozen teacher, the partly frozen encoder and the pull toward the start weights are never switched off alone | 🔴 Change one part at a time, and rule out the other causes | 🔴 🎯 Rerun the one-stage raw update three ways, each with one of these parts off, three seeds each (no task yet) | ❔ untracked |
| **L8** Rivals are set up unequally (❌ 7, ✅ 4; new for us). All seven methods share clips, splits, masking and budget. The draft prints no learning rate and does not say how the settings of each rival were chosen | 🟡 Give every method the same chance, and show the settings | 🟡 ✍️ One appendix table per method: teacher, trained blocks, steps, learning rate (T3) | ✍️ CPU |
| **L9** No reason why (❌ 7, ✅ 5; next to O4). Our introduction promises why gains cost motion structure. Section 6 then calls contraction a correlate of the cost, not a cause. Eight of nine coherence rows of our fix are not scored | 🟡 Direct evidence for the cause, or call it a guess | 🟡 📐 The contraction tests are done (N5). Score the eight missing rows (G15). In the introduction, write what goes with the cost, not why (no task yet) | 🖥️ GPU |

## 🧪 Benchmark and scoring

![Who checked the labels, and who else sees the gain?](visuals/TODOs/03_benchmark.png)

| ❓ Issue | 🔧 Fix asked of those papers | 🧭 Fix for our draft | 🧰 Needs |
|---|---|---|---|
| **L10** Labels are weakly checked (❌ 7, ✅ 4; same as O10, next to O8). Grounding DINO and SAM 3 make our masks and pairs. People checked 100 pairs (κ 0.79) and confirmed 70% of the candidates. We give no error rate for the masks and no check of occlusion | 🟡 Rater rules, agreement, and a test of what label errors change | 🟡 🧪 300 clips with occlusion and a road user count (H1), then about 1,000 (H2). The same tools run on BDD100K and nuScenes (N35) | 👥 raters 👤 owner |
| **L11** Where do the videos come from? (❌ 4, ✅ 4; next to O16). Appendix A counts clips per city and mode: 60% are walks and 21.7% are from Kolkata. It does not say how the 714 videos were found or what was left out | 🟡 Source list, selection rules, known biases, consent | 🟡 🧪 The datasheet is written (N17), its hosted copy is open (N40). The search rules wait for the owner (see parked tasks) | ✍️ CPU |
| **L12** Scores of our own, no outside gain (❌ 6, ✅ 4; same as O5 and O7). Motion cosine and Mask-ratio slope are our own. On outside tasks no update wins: 0 of 14 forecasting models beat persistence at one second, and frozen has the top entry score (0.834) | 🟡 Tie the score to a real task or to what people see | 🟡 🔬 Forecasting head done (G16), trajectories after ICML (R2), yielding labels (R8). Repeat the contraction test with a second spread score, such as the Vendi score (no task yet) | 🖥️ GPU 👥 raters |

## ✍️ Use and readability

![Can a reader follow it, rerun it and use it?](visuals/TODOs/04_use.png)

| ❓ Issue | 🔧 Fix asked of those papers | 🧭 Fix for our draft | 🧰 Needs |
|---|---|---|---|
| **L13** No advice a reader can use (❌ 5, ✅ 5; new for us). Our discussion lists three things to report. It never says which update to run, though a one-stage raw update keeps 97% of the gain and the views lower Motion cosine in five of five seeds | 🔴 Concrete rules for someone who must choose | 🔴 ✍️ Two sentences in the discussion: run one more, partly frozen update on raw clips; skip the scene views until their gain is settled (no task yet) | ❔ untracked |
| **L14** Hard to read (❌ 10, ✅ 4; same as O24). Table 1 is on page 3 and uses RAW, D, C1 and C2. RAW gets half a line on page 5; D, C1 and C2 are explained on page 6 | 🟡 Explain terms first, larger fonts, less notation | 🟡 ✍️ Explain the four terms in the caption of Table 1, and keep one name per method (N10) | ✍️ CPU |
| **L15** Settings and code are missing (❌ 7, ✅ 6; new for us). In 21 pages we print no learning rate, no batch size, no step count, and no link to the code or the clip list. Training time is one sentence | 🟡 All settings, the hardware, the cost, and code that reviewers can open | 🟡 ✍️ The settings and hours table (T3), and an anonymous page with the clip list, the rebuild script and the scores (N40) | ✍️ CPU |

🧒 ELI5: we read why 15 other papers failed, then listed what to fix so ours does not fail the same way.

**Named by two or more rejections, but not a row** (to stay at 15):
- No failure examples (AccidentBench, MMHU, Frozen Visual Models). Our 43 scene bins answer most of it.
- Limitations missing or only in the appendix (CityRep, Random Scaling). Ours are in the body.
- Small models (Midtraining, Object-Centric Representations). We adapt at 1B and 2B, but only one seed at 2B.
- Choices without a reason (Random Scaling, Physical Reasoning). Our 70/30 and 70/15/15 clip mixes have none either; add it to the T3 table.

## 🔎 What separates the two piles

- The accepted papers had many of the same weaknesses. In at least 8 of the 16 the chair names new results added in the rebuttal.
- At least four of them added another model: Latent Video Prediction, PixFoundation 2.0, Test-Time Adaptation, Temporal Context.
  The chair of Latent Video Prediction says its authors "ran the two experiments the reviews asked for rather than promising them".
- Two added repeated seeds (Test-Time Adaptation three, Temporal Context five) and softened claims that did not hold. We have the seeds.
- ShadowTransfer (in) and CityRep (out) had the same scores: 3, 4, 5. ShadowTransfer tested every gap and repeated it on a second data set.
  A CityRep reviewer asked for a paired test, the reply gave rank agreement, and the chair still wrote that no test was provided.
- A promise is a gamble. MMHU promised to finish its label check later and was rejected; KITScenes promised labels for December and got in.
  Our 300 clips are "cut and blinded but not yet rated", so H1 should finish before the freeze on Sun Jan 10.
- The chair of New Domain Knowledge says the reply "did not cleanly breakdown which specific weakness was being responded to".
  In our rebuttal, answer weakness by weakness, by number.
- So L1, L2 and L13 come first: they need only writing. Then L7 and L6: they need the GPU, and no task or date before ICML covers them.

## 🗣️ The quotes

**L1, claim wider than the evidence**
- ❌ Do Post-Training Algorithms Differ: "The paper, however, over-claims relative to its evidence."
- ❌ Tabular Transfer Learning: "the negative conclusions drawn are not fully supported by the data"
- ❌ Object-Centric Representations: "the core claims remain only partially supported by the reported results"
- ❌ Large Pretraining Datasets: "the experiments remain insufficient to fully support the conclusions"
- ❌ AccidentBench: "the strength of evidence supporting some of the paper’s broader claims"
- ❌ Physical Reasoning: "the claim of "benchmarking physical reasoning" is very broad"
- ❌ New Domain Knowledge: "this claim is not supportable for LLMs in general"
- ✅ Latent Video Prediction: "The causal claim about latent prediction is too strong."
- ✅ Representation Dispersion: ""Predicting downstream performance without labeled data" is oversold"
- ✅ ShadowTransfer: "Some diagnostic conclusions seem stronger than the evidence supports."
- ✅ PixFoundation 2.0: "The motion-centric adaptation gains are modest and somewhat overstated."
- ✅ Test-Time Adaptation: "should be framed as empirical trends rather than definitive causal claims"
- ✅ Temporal Context: "The claims should be limited where the evidence comes from a single configuration."
- ✅ Reconstruction or Semantics: "This makes the broad claim that semantic latents are a better foundation for robotic world models less fully supported across robots, tasks, and domains."

**L2, text and tables disagree**
- ❌ Object-Centric Representations: "The statement does not match the table"
- ❌ AccidentBench: "There are discrepancies in the reported percentages for the distribution across the three domains in multiple sections of the paper."
- ❌ Do Post-Training Algorithms Differ: "the authors say SP-RFT leads at <= 1.5B, but the introduction states <=3B, which causes confusion"
- ❌ Tabular Transfer Learning: "contradicting the paper's claim that there are "limited performance benefits.""
- ❌ Large Pretraining Datasets: "claims “four-fold” but lists three bullet points"
- ✅ ShadowTransfer: "Figure 6 and the appendix seem inconsistent about Phoenix shadow coverage."
- ✅ Speech-Language Pretraining: "the fact that the author evaluates on SQA task contradicts their own point"

**L3, little is new**
- ❌ Object-Centric Representations: "the empirical analyses are considered incremental"
- ❌ Frozen Visual Models: "this is not surprising at all"
- ❌ Midtraining: "some conclusions (like finding 1) are expected"
- ❌ T2I-ConBench: "do not offer particularly novel or compelling insights"
- ❌ Large Pretraining Datasets: "ImageNet-RIB mainly aggregates existing ImageNet OOD datasets."
- ❌ AccidentBench: "The idea of developing vision reasoning datasets based on accidents is not new"
- ❌ CityRep: "the benchmark’s dataset contribution appears incremental within urban representation learning"
- ❌ MMHU: "which limits the methodological novelty"
- ✅ Validation Crisis: "the underlying effect is well known"
- ✅ Speech-Language Pretraining: "the answers to several questions are relatively straightforward"
- ✅ VUDG: "I did not gather what new, surprising insights this dataset would bring to the community"
- ✅ Temporal Context: "does not introduce a fundamentally new dataset"

**L4, the closest earlier work is missing**
- ❌ Midtraining: "The paper ignores prior work on injecting pretraining data during supervised fine tuning"
- ❌ AccidentBench: "The related work section overlooks several recent 2025 works on accident video reasoning"
- ❌ Large Pretraining Datasets: "The related work section reads more like a background rather than a critical positioning of this work"
- ❌ Physical Reasoning: "The comparison with the methods of predecessors is not sufficient."
- ❌ MMHU: "it might help to further add datasets like BDD-X and Rank2Tell to make the comparison more complete"
- ❌ Frozen Visual Models: "Adding a brief discussion situating this work within that line of research would improve clarity."
- ❌ New Domain Knowledge: "Could the author discuss the difference between this work and prior work [1, 2] on learning dynamics?"
- ❌ Object-Centric Representations: "How does the compositional generalization benchmark proposed in this paper fundamentally differ from existing compositional generalization tests?"
- ✅ Representation Dispersion: "The discussion of the most related work (Viswanathan et al., 2025) is not sufficient."
- ✅ Validation Crisis: "it seems worth mentioning that there is work on the replicability of significance tests"
- ✅ Benchmarks as Measurement Instruments: "engage with newer works on applying IRT-style frameworks to LLM benchmarks"
- ✅ Test-Time Adaptation: "There is a neat citation that is not yet included in the manuscript"

**L5, one training run, no test**
- ❌ T2I-ConBench: "No error bars, confidence intervals, or multiple runs with different seeds are reported."
- ❌ CityRep: "no statistical significance testing is provided, so the reported model rankings cannot be distinguished from noise"
- ❌ Large Pretraining Datasets: "there is no variance measure (e.g., standard deviation) for many of the main results"
- ❌ AccidentBench: "no statistical significance tests, confidence intervals, or variance analyses are provided"
- ❌ Do Post-Training Algorithms Differ: "single-seed comparisons in ablation conditions are insufficient"
- ❌ Random Scaling: "Could the authors more rigorously use a standard to test whether they are bimodal, for example statistical tests?"
- ✅ Test-Time Adaptation: "The lack of systematic error bars or statistical tests is a significant weakness."
- ✅ Temporal Context: "the core experiments lack multi-seed runs and error bars"
- ✅ PixFoundation 2.0: "the lack of statistical significance reporting"
- ✅ Reconstruction or Semantics: "This may introduce evaluator bias and statistical instability"
- ✅ Representation Dispersion: "Statistical significance of the correlation computed on a small number of data points."

**L6, one model and one kind of data**
- ❌ Do Post-Training Algorithms Differ: "two model families are not enough to support a strong architecture-level claim"
- ❌ Random Scaling: "All analyses on real-world tasks are with Qwen models, not models from other families."
- ❌ T2I-ConBench: "Benchmark scope remains limited with only 2 domains, PixArt-α + SD1.4"
- ❌ Large Pretraining Datasets: "it is difficult to definitively conclude that this observation is generalizable to other models or datasets"
- ❌ Intent Comprehension: "The evaluation only includes LLaMA and Gemma"
- ❌ Cer-Eval: "the testing databases are still limited"
- ❌ Object-Centric Representations: "The empirical results are restricted to synthetic environments."
- ❌ New Domain Knowledge: "the experiment relies on a single domain of research paper understanding"
- ❌ Physical Reasoning: "The benchmark only covers limited scenarios and has strong assumption of the environment."
- ❌ AccidentBench: "The dataset is relatively narrowly focused."
- ✅ Temporal Context: "the main PEFT and temporal-context studies rely mostly on InternVideo-Next"
- ✅ Test-Time Adaptation: "How stable are the conclusions across CLIP backbones beyond ViT-B/16 and the ResNet-50 appendix?"
- ✅ Latent Video Prediction: "The conclusions rest on a single dataset (SSv2)"
- ✅ ShadowTransfer: "the benchmark only covers three U.S. cities, RGB-only NAIP imagery, and a single fall season"
- ✅ Reconstruction or Semantics: "The experiments are mainly scoped to Bridge V2 / WidowX manipulation."
- ✅ Representation Dispersion: "it is limited to the GPT-2 architecture"
- ✅ PixFoundation 2.0: "gains from motion-centric adaptation are only tested on a single architecture"
- ✅ KITScenes: "the data comes from three German cities only"
- ✅ PINNBench: "The benchmark suite is overwhelmingly restricted to 1D problems."
- ✅ Speech-Language Pretraining: "the evaluation is limited to a spoken question-answering task"
- ✅ What Downstream Scores Miss: "it is unclear whether the same diagnostic patterns would be useful on outdoor LiDAR, dynamic scenes, robotics"

**L7, which part of the recipe makes the gain**
- ❌ Midtraining: "I think we miss more ablations to conclude this"
- ❌ Do Post-Training Algorithms Differ: "most of the current controls only examine one alternative explanation at a time and at a relatively limited scale"
- ❌ New Domain Knowledge: "Which components of the auxiliary bundle (textbook, blog, Q&A) contribute most to compositional gains"
- ❌ Frozen Visual Models: "is not primarily bounded by or biased towards this newly trained Diffusion Model"
- ❌ Object-Centric Representations: "To more cleanly isolate the effect of object-centric representations from domain adaptation effects"
- ❌ Large Pretraining Datasets: "might be artefacts of this intermediate step"
- ❌ Physical Reasoning: "It is unclear whether performance differences arise from physical reasoning capability or prompt quality."
- ❌ Intent Comprehension: "it is unclear whether the observed differences in intent comprehension reflect parameter scaling effects or model-family differences"
- ✅ ShadowTransfer: "DINOv3 is heavily confounded with pretraining and fine-tuning regime"
- ✅ Speech-Language Pretraining: "interact synergistically, or whether their gains are largely independent"
- ✅ Temporal Context: "the joint search space across the backbone, per-layer PEFT, and probe temporal contexts is combinatorially large"
- ✅ Latent Video Prediction: "does not isolate the objective as the cause"
- ✅ Validation Crisis: "The current experiments do not clearly separate the benefit of multiple training runs from the benefit of using multiple validation splits."
- ✅ PixFoundation 2.0: "motion reasoning is not properly isolated from distribution shift"
- ✅ Heads Collapse: "the influence of other hyperparameters and architectural choices remains unexplored"
- ✅ Reconstruction or Semantics: "The paper does not control for confounding variables that could compromise its findings."

**L8, rivals set up unequally**
- ❌ Tabular Transfer Learning: "the design choices seem to unfairly penalize the foundation models"
- ❌ Object-Centric Representations: "Potential unfairness in the comparison protocol"
- ❌ CityRep: "not shown to be fair across models with vastly different embedding dimensionalities"
- ❌ Intent Comprehension: "This discrepancy makes the comparison between the models seem unfair."
- ❌ Do Post-Training Algorithms Differ: "systematically disadvantages methods designed for different hyperparameter regimes"
- ❌ Physical Reasoning: "The fairness of cross-model comparisons (especially between keyframe interpolation vs. open-ended generation) also remains questionable."
- ❌ Frozen Visual Models: "The authors also do not control for resolution of feature spaces or model params or pre-training data volume in their analysis."
- ✅ Speech-Language Pretraining: "The experimental comparisons are not entirely fair."
- ✅ Test-Time Adaptation: "The comparisons may not be fully controlled across methods."
- ✅ ShadowTransfer: "Some methods appear to use unlabeled images from the held-out city, while others are source-only"
- ✅ Reconstruction or Semantics: "regarding the fairness of the encoder comparison"

**L9, no reason why**
- ❌ New Domain Knowledge: "The mechanistic understanding of why auxiliary views work remains limited."
- ❌ Object-Centric Representations: "What is the underlying mechanism by which OC representations improve compositional generalization?"
- ❌ Large Pretraining Datasets: "more causal or theoretical explanation on why and how large-scale pre-training amplifies forgetting would increase the significance of the work"
- ❌ Do Post-Training Algorithms Differ: "Mechanistic explanation remains speculative."
- ❌ Intent Comprehension: "there is no investigation into why this occurs or how to improve performance"
- ❌ Random Scaling: "My concerns are regarding the causality."
- ❌ Frozen Visual Models: "is not investigated in detail by the authors"
- ✅ Representation Dispersion: "The conclusion slightly lacks for causation."
- ✅ Temporal Context: "are intuitive but lack supporting evidence"
- ✅ Speech-Language Pretraining: "A deeper analysis of why certain methods contribute less or under which conditions they are more effective would strengthen the overall conclusions."
- ✅ What Downstream Scores Miss: "it provides limited discussion of why the relative loss increases vary substantially across datasets"
- ✅ Heads Collapse: "The explanation of why replay cannot strongly mitigate shallow forgetting is not convincing to me."

**L10, labels weakly checked**
- ❌ T2I-ConBench: "no annotation guidelines, inter-rater reliability measures, or screening criteria are provided"
- ❌ AccidentBench: "the paper provides no details on annotation guidelines, inter-annotator agreement rate, or validation steps"
- ❌ MMHU: "The main issue of this work is the lack of rigorous validation of data quality."
- ❌ Intent Comprehension: "a human validation would be necessary"
- ❌ CityRep: "the paper should provide a stronger label-quality analysis for this task"
- ❌ Physical Reasoning: "there is no sensitivity analysis showing metric robustness to visual noise or tracking failure"
- ❌ New Domain Knowledge: "materials are LLM-generated, which might introduce lexical overlap or bias"
- ✅ PixFoundation 2.0: "do not report inter-annotator agreement, the number of filtered pairs, or sensitivity to generation errors"
- ✅ VUDG: "The pipeline relies on LLMs for generation, screening, and even as an automated judge for open-ended scoring"
- ✅ DrivingGen: "How do you mitigate the impact of video artifacts on SLAM and depth estimation"
- ✅ Reconstruction or Semantics: "VLMs typically hallucinate in these tasks, which could undermine the significance of the evaluation results"

**L11, where the videos come from**
- ❌ MMHU: "The sources of data are not clearly described; it is not clear which YT videos were included"
- ❌ AccidentBench: "does not discuss potential biases (e.g., geographic, weather , camera perspective biases) within these sources"
- ❌ T2I-ConBench: "The 96% rejection rate is concerning and inadequately explained."
- ❌ Frozen Visual Models: "Effect of dataset bias during training may be highlighted."
- ✅ Speech-Language Pretraining: "The authors must include discussion of data provenance, consent, and compliance in the ethics statement and appendix"
- ✅ VUDG: "it is not clear how you get data for different domains"
- ✅ PixFoundation 2.0: "It is unclear which datasets are used to construct the evaluation dataset"
- ✅ KITScenes: "the authors should explicitly state what types of environmental conditions are present in their dataset"

**L12, scores of our own, no outside gain**
- ❌ MMHU: "without demonstrating impacts on autonomous driving systems"
- ❌ Intent Comprehension: "self-defined metrics lacking external validation and practical utility"
- ❌ Midtraining: "it is unclear why this metric makes sense"
- ❌ Physical Reasoning: "it does not provide any analysis of how the Morpheus scores correlate with human perception of physical plausibility"
- ❌ T2I-ConBench: "No human evaluation is conducted to validate automated metrics."
- ❌ Frozen Visual Models: "what is the theoretical or empirical justification for FFF being a reliable and essential proxy"
- ✅ Latent Video Prediction: "with no downstream world modeling task (prediction, planning, control) to show the strengths translate"
- ✅ DrivingGen: "It would be more convincing to incorporate downstream task's performance (detection, mapping, planning) into the evaluation system."
- ✅ Reconstruction or Semantics: "Latent representation quality metrics need additional motivation."
- ✅ Representation Dispersion: "The average cosine distance does not indicate the spread-out or diversity of the embedding."

**L13, no advice a reader can use**
- ❌ Random Scaling: "the implications of the specific claims made in the paper remain fuzzy and of questionable practical importance"
- ❌ Cer-Eval: "fails to offer clear takeaways"
- ❌ Tabular Transfer Learning: "it does not turn these observations into concrete design guidance"
- ❌ Object-Centric Representations: "what can we do with these findings?"
- ❌ Intent Comprehension: "how the proposed metric can be leveraged to help improve other tasks"
- ✅ What Downstream Scores Miss: "I question its practical value"
- ✅ Heads Collapse: "it provides limited actionable guidance for improving CL performance"
- ✅ PINNBench: "the practical guidance for users is somewhat implicit"
- ✅ Validation Crisis: "is a practical utility of the Sample Gain"
- ✅ Benchmarks as Measurement Instruments: "Knowing what makes those benchmarks different would make the finding much more useful to benchmark designers."

**L14, hard to read**
- ❌ MMHU: "Poorly written paper, with many details missing."
- ❌ Intent Comprehension: "Figure 1 is very tiny and the text is not readable."
- ❌ New Domain Knowledge: "the presentation in the paper makes it difficult to judge the voracity of the evidence"
- ❌ Cer-Eval: "Overly complicated formalization."
- ❌ CityRep: "the formal notation is largely unused and could be replaced with clear prose"
- ❌ Random Scaling: "I feel personally challenging to grasp the main take-away"
- ❌ Large Pretraining Datasets: "there are some unreadable tables (i.e., the font of the numbers are very small)"
- ❌ Midtraining: "the figures are not tall enough to be readable"
- ❌ Do Post-Training Algorithms Differ: "fix presentation issues like inconsistent scale claims and missing entries"
- ❌ Object-Centric Representations: "Missing description or description appeared after abbreviation"
- ✅ PixFoundation 2.0: "The paper is unfortunately quite hard to follow in a lot of places."
- ✅ Reconstruction or Semantics: "The paper is dense and some of the take-aways are hard to parse."
- ✅ PINNBench: "it is faster to browse, but harder to read"
- ✅ Temporal Context: "Figure 4: the plot nodes are not labeled"

**L15, settings and code missing**
- ❌ Frozen Visual Models: "The GPU architecture platform used for training/testing is also not mentioned."
- ❌ CityRep: "Without the code, I can't validate the dataset, and this makes review difficult."
- ❌ MMHU: "Many parts of the methodology and data details are not sufficiently explained."
- ❌ T2I-ConBench: "What are the computational requirements for the benchmark?"
- ❌ Cer-Eval: "No evaluation of the overhead of the algorithm, despite the focus on efficiency."
- ❌ Tabular Transfer Learning: "The paper has not examined the computational complexity of each method."
- ❌ Intent Comprehension: "The paper lacks details on the prompt generation and the validation"
- ✅ Speech-Language Pretraining: "a lack of some significant details that would affect the reproducibility"
- ✅ Temporal Context: "code is promised upon acceptance but not yet released"
- ✅ PixFoundation 2.0: "the adaptation code will be released only upon acceptance"
- ✅ Latent Video Prediction: "Can the authors provide more details on the attentive probe, including architecture and parameter count?"
- ✅ Benchmarks as Measurement Instruments: "the text lacks concrete engineering metrics regarding computational overhead"
- ✅ DrivingGen: "What is the approximate time and resource cost for evaluating 400 videos?"
