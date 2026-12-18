# 📄 Official reviews: AAAI-27 Bridge Continual Causality (Novel track), submission 13 (decision: Accept, Mon Dec 14 2026)

> 🔒 Copied from the OpenReview page; author names, affiliations, the logged-in user and site menus removed (owner pick, as in the earlier review copies); every other word as on the page. Submitted PDF: [AAAI_2027_Bridge_Continual_Causality_Novel_Submission_submitted_frozen.pdf](AAAI_2027_Bridge_Continual_Causality_Novel_Submission_submitted_frozen.pdf) (overleaf/v4_AAAI_workshop/v5_Continual_Causality/2_upload_main_plus_supplement.pdf at commit 354f0526, md5 789f48d5).

## 🗂️ Submission

- **Title:** What Continual Adaptation Gains and Costs in a Video World Model under Shift and Partial Observability
- 08 Dec 2026 (modified: 09 Dec 2026)
- AAAI 2027 Bridge Continual Causality Novel Submission
- Continual Causality Novel, Reviewers, Authors
- Revisions
- CC BY 4.0
- **Keywords:** continual pretraining, video world model, V-JEPA 2.1, self-supervised learning, distribution shift, partial observability, curriculum learning, forgetting, street video dataset
- **TL;DR:** We release DENSEWORLD-115k, dense Indian street video. Adapting a video world model to it improves prediction but costs temporal coherence, and a staged update carries most of the gain.

### 📜 Abstract:

We release DENSEWORLD-115k, 115,687 street clips from Indian cities with dense scenes, unfamiliar road users and partial visibility, and use it to measure separately what continued pretraining gains and what it costs in V-JEPA 2.1. Seven adaptation methods, plain continued pretraining among them, are scored on 13 diagnostics of prediction and temporal coherence, and one staged update (layout, road users, interactions) is varied under control: its views, stages, seeds, background and test domain. The staged recipe carries most of the predictive gain. Scene-structured views make the larger model's prediction error grow 6.0% more slowly as more of the scene is hidden, against the same stages on raw clips (one seed); on unseen videos the smaller model shows this in two of three seed pairs. The predictive gains come with lower temporal coherence, where the frozen backbone and plain continued pretraining keep the lead. On Kinetics-700, one of the backbone's pretraining sources, every unstaged update loses predictive skill against a constant per-clip prediction, while neither staged update shows an established loss.

### 🏷️ Submission fields

- **Email Sharing:** We authorize the sharing of all author emails with Program Chairs.
- **Data Release:** We authorize the release of our submission and author names to the public in the event of acceptance.
- **Submission Number:** 13

## 🏁 Paper Decision

Decisionby Program Chairs14 Dec 2026, 09:09Program Chairs, Reviewers, Authors

- **Decision:** Accept

  ![ELI5: Yes! The paper is in.](visuals/Continual_Causality_Novel_Submission/01_decision.png)

**Comment:**

The paper releases a new street video dataset and uses it to separate what a video world model gains from continued pretraining from what it loses. The ablations are well chosen and the reporting of negative results as well as seed variability is thorough. Although the connection to causality is empirical rather than conceptual, the reviewers found that the paper could lead to good discussions.

![ELI5: They liked the new dataset, the experiments and the honest reporting.](visuals/Continual_Causality_Novel_Submission/02_chair_liked.png)

For the camera-ready version, it is recommended that the authors include a discussion whether the staged views lead to representations that capture invariant mechanisms, and clarify how a single adaptation step relates to sequential continual learning.

![ELI5: For the final version, add two short discussions.](visuals/Continual_Causality_Novel_Submission/03_chair_ask.png)

A good empirical contribution to continual learning with interesting experimental interventions.

## 📝 Review 1: Reviewer yUCb

Official Reviewby Reviewer yUCb14 Dec 2026, 03:05Program Chairs, Reviewers, Authors

### 📋 Summary:

The authors investigate the gains and costs of adapting a pretrained video world model under distribution shift and partial observability. They introduce DENSEWORLD-115k and propose FactorJEPA, a staged adaptation procedure that separates training views into scene layout, road users, and interactions.

### 💪 Strengths:

- The underlying intuition seems close to causal representation learning: by selectively removing information about certain scene components, the learner is encouraged to acquire representations that are less dependent on those components. In essence, the paper intervenes on the observation process rather than on the underlying data-generating process.

  ![ELI5: Hiding parts of the scene is like a small causal experiment.](visuals/Continual_Causality_Novel_Submission/04_strength.png)

- From continual learning perspective the paper investigates the acquisition and retention of predictive capabilities beyond incremental classification.

  ![ELI5: It studies learning and keeping prediction skills, not just labels.](visuals/Continual_Causality_Novel_Submission/05_strength.png)

- The experimental evaluation is extensive across different diagnostics and transparent reporting of negative results and uncertainty across seeds is useful.

  ![ELI5: Many tests, and the bad results are shown too.](visuals/Continual_Causality_Novel_Submission/06_strength.png)

### ⚠️ Weaknesses:

- The link to causality is a not established conceptually therefore the manipulaitons in the experimental evaluations is empirical. A discussion on whether it leads representations that capture invariant mechanisms would be useful.

  ![ELI5: The bridge to causality is not built yet: it is shown only by experiments.](visuals/Continual_Causality_Novel_Submission/07_weakness.png)

### 💡 Comments:

- The empirical investigation and dataset are valuable contributions for a bridge paper, even though the proposed connection between continual learning and causality is not yet sufficiently established. The intersection of structured interventions on observations and the sequential acquisition of representations is intriguing and could be a new starting point of discussion for the bridge.

  ![ELI5: Good data and experiments for a bridge paper, and a new topic to discuss.](visuals/Continual_Causality_Novel_Submission/08_reason.png)

### 🎯 Rating and Confidence

- **Rating:** 3: Weak accept

  ![ELI5: Score: 3, weak accept.](visuals/Continual_Causality_Novel_Submission/09_scores.png)

- **Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct

## 📝 Review 2: What Continual Adaptation Gains and Costs in a Video World Model under Shift and Partial Observability

Official Reviewby Reviewer WdNp14 Dec 2026, 02:50Program Chairs, Reviewers, Authors

### 📋 Summary:

The paper releases DENSEWORLD-115k, a video dataset covering 22 Indian cities. Using V-JEPA 2.1, the authors compare multiple adaptation methods such as plain continued pretraining, LoRA, DoRA, LP-FT and Auto-RGN, against FactorJEPA. FactorJEPA is a staged training curriculum. They find that staging carries most of the predictive gain at the cost of temporal coherence.

### 💪 Strengths:

- A large, diverse collection of dense, heterogeneous, heavily occluded traffic videos from a region that standard driving benchmarks under-represent.

  ![ELI5: Lots of crowded, mixed, half-hidden street videos from a region others skip.](visuals/Continual_Causality_Novel_Submission/10_strength.png)

- Informative ablations. The raw-clip control answers how much of the gain survives when the training stages are kept but the structured views are removed. Random views separate mask statistics from content. The Kinetics evaluation particularly shows that an update can lower absolute prediction error as its latent targets contract, yet lose skill relative to a simple constant prediction.

  ![ELI5: The control experiments answer real questions.](visuals/Continual_Causality_Novel_Submission/11_strength.png)

### ⚠️ Weaknesses:

- The work studies Continual Learning in a limited sense. A single adaptation step from a pretrained checkpoint is more domain adaptation than CL. There is no sequence of shifts.

  ![ELI5: One update is closer to domain adaptation than to continual learning.](visuals/Continual_Causality_Novel_Submission/12_weakness.png)

- Artificial masking leaves open how adaptation might change predictions during natural occlusion.

  ![ELI5: Fake masks are not real hiding.](visuals/Continual_Causality_Novel_Submission/13_weakness.png)

### 💡 Comments:

- What would be evidence that a model learned a transferable interaction between road users? A test could perhaps compare prediction of a user's reappearance after natural occlusion with prediction after a synthetic mask of comparable duration.

  ![ELI5: A test idea: does the model know who comes back after being hidden?](visuals/Continual_Causality_Novel_Submission/14_ask.png)

### 🎯 Rating and Confidence

- **Rating:** 3: Weak accept

  ![ELI5: Score: 3, weak accept.](visuals/Continual_Causality_Novel_Submission/15_scores.png)

- **Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct

## 📝 Review 3: A closer look at what video models gain and lose during continual learning

Official Reviewby Reviewer sU5811 Dec 2026, 22:23 (modified: 13 Dec 2026, 03:00)Program Chairs, Reviewers, AuthorsRevisions

### 📋 Summary:

The authors are examining how the use of a pre trained video model trained using Indian streets with many people in them (crowded) influences the accuracy of the model's predictions and how well it understands movement over time. The authors have developed a new dataset named "DENSEWORLD-115k" and introduced a new three stage training method called FactorJEPA. FactorJEPA is based upon understanding scene layouts, road users, and how they interact with each other. The findings indicate that while the model has fewer prediction errors than before, it has lost some of its prior knowledge of understanding movement over time.

### 💪 Strengths:

- The authors use staged training of raw videos versus training using custom created videos as an explanation for most of the performance gains. In some instances, however, the adapted model performs less well than the unadapted model. An example of this is the adapted model's accuracy in determining if a video is being played forward or backwards drops from 96.5% to 93.5%. The authors have provided additional experiments with unseen videos and different training seeds, which will assist us in determining if the results we see are consistent.

  ![ELI5: The raw-clip control explains most of the gain, and the costs are shown.](visuals/Continual_Causality_Novel_Submission/16_strength.png)

### ⚠️ Weaknesses:

- The advantages of utilizing custom video data remain unknown. One of the single training runs for the larger model reported an increase in masking sensitivity of 6%. One of the three training runs for the smaller model reported the opposite.

  ![ELI5: The benefit of the custom clips is not proven yet.](visuals/Continual_Causality_Novel_Submission/17_weakness.png)

- An additional concern is that each model measures its own prediction errors in its own embedding space. Additionally, since the authors also noted that after adaptation, the learned features were less dispersed than before, some of the decrease in prediction error may be attributed to this change.

  ![ELI5: Lower error may come from features that shrink, not from better prediction.](visuals/Continual_Causality_Novel_Submission/18_weakness.png)

### 💡 Comments:

- I would like to see if the same type of comparison to the baseline (as was done in Table S11) is made for the Indian Street Videos. If so, then it will be clearer what portion of the reduction in prediction errors are due to improvements in the ability to predict, rather than just the improvement of other aspects of the system.

  ![ELI5: Do the same baseline check on the street videos.](visuals/Continual_Causality_Novel_Submission/19_ask.png)

- I also want to know if the system does a better job of predicting what happens when pedestrians or vehicles temporarily disappear behind vehicles in actual streets. This could lead to a great conversation during the bridge, particularly regarding how continuous learning allows us to continue improving performance in different environments without forgetting what we've already learned.

  ![ELI5: Can the model guess what happens when someone hides behind a bus?](visuals/Continual_Causality_Novel_Submission/20_ask.png)

### 🎯 Rating and Confidence

- **Rating:** 3: Weak accept

  ![ELI5: Score: 3, weak accept.](visuals/Continual_Causality_Novel_Submission/21_scores.png)

- **Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct
