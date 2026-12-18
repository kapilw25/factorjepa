# 📄 Official reviews: AAAI-27 Bridge Cog2Soc, submission 14 (decision: Reject, Thu Dec 10 2026)

> 🔒 Copied from the OpenReview page; author names, affiliations, the logged-in user and site menus removed (owner pick, as in the earlier review copies); every other word as on the page. [math lost in copy] marks a symbol the copy from OpenReview dropped (owner pick Sat Dec 12 2026). Submitted PDF: [AAAI_2027_Bridge_workshop_Cog2Soc_submitted_frozen.pdf](AAAI_2027_Bridge_workshop_Cog2Soc_submitted_frozen.pdf) (overleaf/v4_AAAI_workshop/v3_Cog2Soc_fixes).

## 🗂️ Submission

- **Title:** Learning Representations of Collective Street Behaviour: A Behaviour-Structured Curriculum for Video World Models
- 30 Nov 2026 (modified: 02 Dec 2026)
- AAAI 2027 Bridge Cog2Soc Submission
- Cog2Soc, Reviewers, Authors
- Revisions
- CC BY 4.0
- **Keywords:** collective behaviour, world models, self-supervised video learning, V-JEPA, curriculum learning, agent-based modelling, dense mixed traffic, cross-cultural evaluation, human annotation, robustness to occlusion
- **TL;DR:** Training a video world model on layouts, then road users, then interactions, as agent-based models are built, makes its predictions more robust to hidden road users in dense Indian streets.

### 📜 Abstract:

We introduce FactorJEPA, a curriculum that adapts V-JEPA 2.1 to dense, mixed streets by structuring visual experience around layouts, road users and interactions, following agent-based modelling principles. We release DENSEWORLD-115k, comprising 115,687 street clips from Indian cities. Seven baseline configurations and the RAW ablation distinguish predictive gains from staged adaptation and masking robustness from structured views. At 2B, these views yield a 6.0% flatter Mask-ratio slope than matched staged training on raw clips. On unseen videos, reductions relative to RAW reach 1.7% in low-density and 4.7% in high-density scenes. Improvements occur in two of three matched-seed comparisons, leaving seed-level support limited. Competing methods retain strengths in temporal coherence, distinguishing incomplete-observation robustness from temporal consistency. Human evaluation of 100 sampled pairs supports candidate interaction labels (70% precision, 95% CI [58, 80]; Fleiss κ = 0.79). These findings motivate representation learning for collective-behaviour modelling under incomplete observations.

### 🏷️ Submission fields

- **Email Sharing:** We authorize the sharing of all author emails with Program Chairs.
- **Data Release:** We authorize the release of our submission and author names to the public in the event of acceptance.
- **Submission Number:** 14

## 🏁 Paper Decision

Decisionby Program Chairs10 Dec 2026, 18:25Program Chairs, Reviewers, Authors

- **Decision:** Reject

  ![ELI5: No: the paper does not fit this bridge well.](visuals/Cog2Soc/01_decision.png)

While this paper makes a contribution to self-supervised video representation learning, it aligns only weakly with the workshop’s focus.

![ELI5: Good video work, but the bridge is about human behaviour.](visuals/Cog2Soc/02_chair_concern.png)

## 📝 Review 1: Reviewer 62Pn

Official Reviewby Reviewer 62Pn08 Dec 2026, 01:50 (modified: 10 Dec 2026, 13:00)Program Chairs, Reviewers, AuthorsRevisions

### Review:

### 📋 Summary

This paper introduces FactorJEPA, a three-stage curriculum learning framework that adapts the self-supervised video world model V-JEPA 2.1 (1B and 2B parameters) to dense, mixed-traffic street scenes. Drawing conceptual inspiration from agent-based modeling (ABM) and social-force models, the curriculum structures visual training views into three progressive layers including environment layouts, individual road users, and candidate interacting pairs. Alongside the method, the authors release DENSEWORLD-115k, a 276-hour metadata-reconstructible video corpus spanning 22 Indian cities. Across 13 representation-level diagnostics, baseline comparisons, and ablations, the authors separate the gains of staged parameter adaptation from behaviour-structured views, finding that structured views primarily flatten the mask-ratio error slope while introducing trade-offs in motion alignment and temporal coherence.

### 💪 Strengths

- **Originality and Value of the Dataset:** DENSEWORLD-115k is a genuinely original and much-needed resource that directly addresses the Western, lane-structured bias of existing street-scene datasets (e.g., BDD100K, nuScenes). The metadata-only release with deterministic reconstruction scripts is also a thoughtful, ethically responsible design that respects creator copyright and participant privacy.

  ![ELI5: A new, much-needed dataset, released responsibly.](visuals/Cog2Soc/03_strength.png)

- **Rigorous Experimental Discipline:** The empirical evaluation is quite thorough. The use of paired 95% BCa bootstrap confidence intervals, video-disjoint ([math lost in copy]) and cross-regional ([math lost in copy]) evaluations, a "random views" control to isolate semantic structure from mask statistics, and external human validation of 100 candidate pairs (70% precision, Fleiss [math lost in copy]) all demonstrate strong methodological rigor.

  ![ELI5: Careful experiments and statistics.](visuals/Cog2Soc/04_strength.png)

### ⚠️ Main Concerns

- **Weak Relevance to the Bridge:** Although the Introduction and Section 5 frame the work around ABM, social-force models, and negotiated street coordination (e.g., yielding, gap acceptance), the connection to "Modeling and Simulating Human Behavior in the Age of AI: From Cognition to Society" is largely metaphorical rather than operational. The paper does not model human cognition, decision-making, or social norms, nor does it simulate collective behavior or multi-agent dynamics. All 13 evaluation metrics are intrinsic visual representation diagnostics (e.g., Future-frame L1, Mask-ratio slope, arrow-of-time, TCC). Without downstream behavioral tasks, it remains unproven whether these embeddings actually advance our ability to model or simulate human behavior. As written, this manuscript is a strong Computer Vision / Self-Supervised Learning paper lightly reframed for a human behavior venue.

  ![ELI5: The link to human behaviour is a metaphor, not a model.](visuals/Cog2Soc/05_weakness.png)

- **Modest, Mixed, and Somewhat Fragile Evidence for the Core Claim:** While the authors' statistical reporting is rigorous, the evidence supporting the value of behaviour-structured views is mixed. Table 3 shows that staged adaptation on raw video (RAW) accounts for the vast majority of predictive gains over plain continued pretraining. Adding structured views (Ours vs. RAW) flattens the mask-ratio slope (6.0% at 2B, 2.4% at 1B), but degrades Motion cosine at both scales, slightly worsens Future-frame and Forward L1 at 1B, and hurts temporal coherence metrics (arrow-of-time, exposure bias, TCC cycle). Moreover, the video-disjoint multi-seed check only improves in 2 of 3 seeds, leaving the robustness of the core finding somewhat uncertain.

  ![ELI5: The views help one test but cost others; most of the gain comes from staged training on raw clips.](visuals/Cog2Soc/06_weakness.png)

- **Missing Key Ablation at Full Scale (115k):** At the full 115k-clip scale, FactorJEPA is only compared against LoRA and the frozen backbone. Without a RAW staged-adaptation baseline at 115k, the evidence cannot confirm whether the benefit of behaviour-structured views persists or diminishes when data scales up by an order of magnitude.

  ![ELI5: No raw-clip control at the full 115k size.](visuals/Cog2Soc/07_weakness.png)

- **Reliance on Proxies for Interaction and Occlusion:** Candidate interactions are defined purely by 2D spatial proximity and relative motion heuristics (leaving ~30% noise, while "far" pairs still show 31% human-rated interaction). Similarly, random latent-space block masking is a weak proxy for physically grounded, naturally occurring occlusion in dense crowds.

  ![ELI5: Closeness and random masks only stand in for real interactions and real hiding.](visuals/Cog2Soc/08_weakness.png)

### 💡 Suggestions for Improvement

- **Add a Downstream Behavioral Evaluation:** To bridge the gap between visual representation learning and human behavior modeling, evaluate the frozen representations on at least one concrete behavioral task, such as yielding detection, pedestrian gap-acceptance prediction, or short-horizon multi-agent trajectory forecasting.

  ![ELI5: Test one real behaviour task.](visuals/Cog2Soc/09_ask.png)

- **Include the RAW Baseline at 115k:** Adding staged adaptation on raw clips at the 115k scale is essential to verify whether the structured curriculum continues to outperform raw staged adaptation at scale.

  ![ELI5: Run the raw-clip control at 115k too.](visuals/Cog2Soc/10_ask.png)

- **Strengthen Multi-Seed Evidence:** Expanding the video-disjoint comparison beyond three seeds would help clarify whether the mask-ratio slope gain is a consistent effect or sensitive to initialization.

  ![ELI5: Use more than three seeds.](visuals/Cog2Soc/11_ask.png)

- **Reconsider Venue Alignment:** If the authors prefer to keep the scope focused on self-supervised video representation diagnostics rather than downstream behavioral modeling or simulation, submitting to a Computer Vision or Representation Learning venue would allow the technical and dataset contributions to be evaluated on their primary merits.

  ![ELI5: Maybe send it to a vision venue.](visuals/Cog2Soc/12_ask.png)

### 🎯 Rating and Confidence

- **Rating:** 5: Marginally below acceptance threshold

  ![ELI5: Score: 5, just below the bar.](visuals/Cog2Soc/13_scores.png)

- **Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct

## 📝 Review 2: Structured street clips help when parts of the video are hidden

Official Reviewby Reviewer HtSd07 Dec 2026, 05:22 (modified: 10 Dec 2026, 13:00)Program Chairs, Reviewers, AuthorsRevisions

### Review:

The authors use footage from 22 Indian cities to train a video model in stages. The model sees the street layout, individual road users, and pairs that may be interacting. On videos held out from training, its prediction error generally grew more slowly as larger parts of the scene were hidden. The benefit was larger in crowded scenes, although it varied across training runs.

### 💪 Strengths -

- Table 3 provides the most relevant comparison. A second model was trained by the authors with a standard schedule of training using standard clip length; this was done to help identify where the benefits originate. Most of the reduction in prediction error was due to the schedule. The best results from the specialized clips were seen when more of the video was occluded.

  ![ELI5: The fair comparison in Table 3 shows where the gain comes from.](visuals/Cog2Soc/14_strength.png)

- In addition to the human evaluation of the selected pairs. Human evaluations were made of 70 percent of the potential pair candidates; however, only 46 percent of the pair candidate options which were nearly selected based upon the selection rules were evaluated. Therefore, we provide our readers with an understanding of what the model is able to observe while being trained. Our research on pedestrian and vehicle interactions on highly congested roads would be a very good candidate for the bridge.

  ![ELI5: People checked the pairs, and the topic suits the bridge.](visuals/Cog2Soc/15_strength.png)

### ⚠️ Concerns -

The results do not indicate if the model learns how to recognize street behaviors better. To predict the unviewable parts of a scene, is a much different type of task than to determine if a vehicle has slowed down to allow a person walking to cross. On unviewed videos, the masking result was improved in two of three matched runs and slightly decreased in the third. In addition to being the best comparison in the smaller experiment, the full-dataset experiment does not include the model which was trained using ordinary video clips at the same rate.

![ELI5: Filling in hidden parts is not the same as understanding behaviour.](visuals/Cog2Soc/16_weakness.png)

### 💡 Suggestions for Improvement

I will add a small test using video clips from different sources. This means I will take some video clips from Source A and some from Source B, etc. Then, I will have humans annotate them for "yielding" behavior among road users. After that, I will evaluate the performance of both models on recognizing this behavior. To illustrate whether the model recognizes the reaction of a road user to another road user's behavior, I will select some video clips showing two road users passing each other at close range and both continuing as if nothing happened. These video clips will serve as an example of when a road user does not react to another road user's behavior. I will also conduct a full-scale comparison of the ordinary-clip model versus the structured-clip model. Readers will be able to determine if the benefits of the structured clips hold up when there is more data available.

![ELI5: A test idea: label yielding by hand and score both models.](visuals/Cog2Soc/17_ask.png)

### 🎯 Rating and Confidence

- **Rating:** 7: Good paper, accept

  ![ELI5: Score: 7, accept.](visuals/Cog2Soc/18_scores.png)

- **Confidence:** 3: The reviewer is fairly confident that the evaluation is correct
