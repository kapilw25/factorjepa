# 📄 AAAI-27 Student Abstract, submission 30: official reviews

> 🔒 Copy of the release e-mail: names and personal details removed (owner pick); every other word as received.

## ✉️ Release e-mail

Dear [removed],

The reviews for AAAI-27 SA have been released.

Sincerely,
[removed]
AAAI-27 Student Abstract and Poster Program Co-Chairs

- **SUBMISSION:** 30
- **TITLE:** FactorJEPA on DENSEWORLD-115k: Can a World Model Predict Crowded, Chaotic South Asian Streets?

## 📝 REVIEW 1

- **SUBMISSION:** 30
- **TITLE:** FactorJEPA on DENSEWORLD-115k: Can a World Model Predict Crowded, Chaotic South Asian Streets?

### 🔢 Scores

- 📚 **Literature:** SCORE: 4 (good)
- 🔎 **Clarity:** SCORE: 4 (good)
- 🧪 **Soundness:** SCORE: 3 (fair)
- 📊 **Evaluation and Results:** SCORE: 3 (fair)
- ⚖️ **Overall evaluation:** SCORE: 1 (weak accept)

  ![ELI5: Review 1: weak accept.](visuals/student_abstract/01_scores.png)

### 💬 TEXT:

This paper introduces DENSEWORLD-115k, a dataset of crowded street scenes with heterogeneous agents and frequent occlusion, and proposes FactorJEPA, which decomposes future-feature prediction into layout, agent, and interaction channels. The problem is meaningful, and the method is well motivated by the characteristics of these scenes. The experiments identify both predictive gains and limitations in temporal consistency. However, inconsistencies in the evaluation definitions make some results difficult to interpret, and the comparisons provide limited support for conclusions about the effects of data scale and individual components.

### 💪 Strengths

#### S1. The dataset addresses a meaningful evaluation setting.

Dense traffic, persistent occlusion, diverse agents, and poorly defined spatial boundaries present relevant challenges for predictive world models. DENSEWORLD-115k covers multiple cities, viewpoints, and scene types. Comparisons with existing datasets using agent density and occupancy provide quantitative support for the motivation.

![ELI5: The dataset covers a meaningful, hard setting.](visuals/student_abstract/02_strength.png)

#### S2. The method has a clear design that reflects the challenges of the target setting.

The layout, agent, and interaction channels, together with visibility gating, sparse interactions, and factor supervision, form a coherent approach to representing spatial structure, observation reliability, and relationships between agents. The method retains the basic V-JEPA framework and, according to the main paper, does not require an external DINOv2 or tracking pipeline at inference.

![ELI5: A clear design that fits the problem.](visuals/student_abstract/03_strength.png)

#### S3. The evaluation examines several capabilities and openly reports limitations.

The experiments assess future-feature prediction, robustness to masking, motion readout, and temporal consistency. Comparisons across several adaptation methods and two backbone sizes provide useful context in the smaller-data setting. The reported weaknesses on some motion and temporal metrics also help clarify where the method improves performance and where it remains limited.

![ELI5: Many abilities tested, and the limits are shown.](visuals/student_abstract/04_strength.png)

### ⚠️ Weaknesses

#### W1. Inconsistent metric definitions and evaluation descriptions make the main results difficult to interpret.

The main paper describes future prediction error as L1, whereas pages 35–36 of the supplementary material explicitly define MSE and state that the scorecard reports this quantity. The main paper defines Causal L1 as the error when predicting the second half of a clip from the first, while the supplement defines it as the discrepancy between predicted and target feature changes under controlled input edits. These are different evaluation procedures, and it is unclear which definitions underlie the main results. The city-disjoint human-annotated audit set and the source-video-disjoint test set could coexist, but their respective roles in the reported evaluations are also insufficiently specified.

![ELI5: The paper and the supplement define the metrics differently.](visuals/student_abstract/05_weakness.png)

#### W2. The comparisons do not fully support attributing the prediction–motion trade-off to data scale.

In Table 1, full fine-tuning is the strongest comparator on Motion cosine in the smaller-data setting, whereas the 115k setting includes only LoRA and the frozen backbone. Outperforming these methods at the larger scale therefore does not establish that the disadvantage relative to full fine-tuning has disappeared. The results support an advantage over the evaluated baselines at 115k, but the stronger conclusion that the trade-off is a data effect rather than a property of the factorization is not established by the current comparisons.

![ELI5: The trade-off is not shown to be about data size.](visuals/student_abstract/06_weakness.png)

#### W3. The ablations provide partial attribution but do not fully separate architecture, regularization, and supervision.

Comparing FactorJEPA-RAW with the complete model helps identify the incremental contribution of factor and visibility supervision within the same architecture. However, RAW differs from the monolithic predictor in several respects, including its factorized structure, prediction pathways, and regularization. The supplement also acknowledges that a monolithic predictor with matched auxiliary supervision was not evaluated. The experiments therefore support the effectiveness of the combined approach more clearly than the independent benefit of factorization or the necessity of individual components.

![ELI5: The ablations do not show which part helps.](visuals/student_abstract/07_weakness.png)

#### W4. The visual decoding evaluation is incomplete, limiting the evidence for benefits beyond latent prediction.

The main results support improvements in latent-feature prediction, while several rollout and temporal-consistency metrics remain worse than the baselines. The supplement describes an evaluation using a shared decoder and a target-latent oracle, but the RGB results in Table 10 on page 40 remain placeholders. The current manuscript therefore does not provide complete evidence that the latent prediction gains translate into better visual reconstruction or preservation of agents and motion.

![ELI5: No proof yet that better features give better pictures.](visuals/student_abstract/08_weakness.png)

## 📝 REVIEW 2

- **SUBMISSION:** 30
- **TITLE:** FactorJEPA on DENSEWORLD-115k: Can a World Model Predict Crowded, Chaotic South Asian Streets?

### 🔢 Scores

- 📚 **Literature:** SCORE: 4 (good)
- 🔎 **Clarity:** SCORE: 3 (fair)
- 🧪 **Soundness:** SCORE: 4 (good)
- 📊 **Evaluation and Results:** SCORE: 3 (fair)
- ⚖️ **Overall evaluation:** SCORE: 0 (borderline paper)

  ![ELI5: Review 2: borderline.](visuals/student_abstract/09_scores.png)

### 💬 TEXT:

In this paper the major focus is on the adapted model, FactorJEPA from V-JEPA. The proposed approach is able to achieve competetive result. In most of the cases, the rival (as mentioned in the paper) is outperforming the pruposed model. The authors could have highlighted the reason behind such outcome with more details. Overall, this is a good work as student abstract. The work presents a novel idea and a dataset with convincing preliminary results.

![ELI5: The rival often beats our model; say why.](visuals/student_abstract/10_weakness.png)
