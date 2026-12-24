# Crossing the Validation Crisis: Cross-Validation Reduces Benchmarking Variance Surprisingly Well

- Page: https://openreview.net/forum?id=fOqEGBqN5y
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Célestin Eve, Gaël Varoquaux, Thomas Moreau

**abstract:** Modern machine learning progresses through empirical work, benchmarking new methods to evaluate relative performance. However, the statistical variability inherent in evaluation, exacerbated by the stochastic nature of many algorithms, often makes performance estimation unreliable due to the limited test samples available, leading to a validation crisis in which genuine advances are difficult to discern. In this work, we show that cross-validation markedly improves confidence when evaluating and comparing learning algorithm performances. We introduce the concept of sample gain}, which quantifies the virtual data augmentation achieved by using multiple cross-validation splits to reduce benchmarking variance. Experiments on both synthetic and real-world datasets (histopathologic scans and NLP fine-tuning) demonstrate that multiple splits can substantially improve the reliability and stability of performance estimates, with diminishing returns often setting in later than expected. We also introduce a procedure to dynamically early-stop cross-validation by estimating from the first few splits whether further splits will bring large sample gains. Our findings highlight the value of pushing cross-validation on available samples to achieve robust and reliable benchmarking, and lead to a simple recommendation: split repeatedly. Our code is available at
https://github.com/soda-inria/crossing-the-validation-crisis.

**review mode:** Double-blind (default; anonymized submission)

**primary area:** general_ml

**contribution type:** evaluation_methodology_and_metrics

**code URL:** https://github.com/soda-inria/crossing-the-validation-crisis

**lay summary:** AI methods are judged on test examples they have never seen. In data-scarce fields such as medicine, tests use few examples, so results depend on which ones were chosen, and real progress is hard to tell from randomness. Cross-validation reduces this randomness by retraining and retesting on different splits of the data and averaging, but it is often skipped because each repetition costs computing time. We measure its benefit in an intuitive unit: how many times more test examples a single test would need to be as reliable. On simulated data, medical images and online reviews, twenty repetitions are worth up to eleven times more test data, and benefits keep growing beyond the usual five or ten. The first few repetitions also help predict whether more will pay off, making AI evaluations more trustworthy where data are precious.

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** This paper asked a question that how many test samples are needed to obtain a robust evaluation result and drew ideas from cross validation. The authors propose a concept called Sample Gain to compare the variance of error estimation from additional test samples with using K folds in cross validation, through which they designed an early stopping strategy for cross validation. The reviewers appreciated the significance of the problem and the idea, the interpretable results, and the extensive experiments. The main concerns are the practicality in low-sample regions and in deep learning practices, whether the underlying message is new or not, and the relation with significant test. I encourage authors clarify this questions and sharpen their message.

Final meta-review update: During the rebuttal, most concerns are resolved via additional results, and clarification on practical implications. Some minor concerns remain in the very low sample size cases, when cross validation itself is not not valid.

**final justification:** I am recommending accept as this paper provides a solid analysis and metric about the benefit of sample splitting in cross validation. The eventual message is not necessarily new but the analysis is. I think the community will benefit from reading this perspective as a complementary angle to view cross validation's properties.

## Meta Review, by Area Chair JBWn, Jul 22 2026

**metareview:** This paper asked a question that how many test samples are needed to obtain a robust evaluation result and drew ideas from cross validation. The authors propose a concept called Sample Gain to compare the variance of error estimation from additional test samples with using K folds in cross validation, through which they designed an early stopping strategy for cross validation. The reviewers appreciated the significance of the problem and the idea, the interpretable results, and the extensive experiments. The main concerns are the practicality in low-sample regions and in deep learning practices, whether the underlying message is new or not, and the relation with significant test. I encourage authors clarify this questions and sharpen their message.

Final meta-review update: During the rebuttal, most concerns are resolved via additional results, and clarification on practical implications. Some minor concerns remain in the very low sample size cases, when cross validation itself is not not valid.

**final justification:** I am recommending accept as this paper provides a solid analysis and metric about the benefit of sample splitting in cross validation. The eventual message is not necessarily new but the analysis is. I think the community will benefit from reading this perspective as a complementary angle to view cross validation's properties.

## Official Review, by Reviewer u9KA, Jun 02 2026

**title:** Useful variance-based analysis of CV

**summary:** This paper discusses the unreliable evaluation problem caused by randomness in machine learning benchmarking. Through a variance-driven analysis, the authors systematically show the effectiveness of cross-validation in reducing this problem. The paper further proposes the Sample Gain metric to measure the benefit of CV in reducing estimation variance, and introduce study-only redundancy to balance the benefit of CV with its computational cost.

**contribution type check:** Yes

**strengths:** 1. The paper studies a long-standing problem: the unreliable evaluation caused by unavoidable randomness in the training and evaluation process of machine learning methods.
2. The proposed Sample Gain metric is intuitive and clearly reflects the benefit of CV.
3. The paper combines theoretical analysis and empirical experiments, which basically support the main claims.

**weaknesses:** 1. In practice, many methods are evaluated on multiple datasets with multiple trials. Under the same computational cost, it is still hard to tell whether applying CV on a single dataset improves reliability more than running experiments on more datasets.
2. For deep learning methods, running the training process multiple times can already average out a large amount of instability caused by randomness. The current experiments do not clearly separate the benefit of multiple training runs from the benefit of using multiple validation splits.
3. In real applications, the lack of test samples often comes from the difficulty of obtaining accurate annotations. The applicability of the method would be stronger if it could also be studied in low-label or weakly supervised settings.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The paper is clearly written, and the authors provide code.

**dataset assessment:** NA - no dataset included

**limitations:** yes

**questions:** 1. Could the authors further separate the benefits brought by multiple runs, either across datasets or within the same dataset, from the benefits brought by CV itself?
2. Would it be feasible to adapt the proposed analysis to label-scarce scenarios, so as to yield more actionable insights?

**rating:** 4

**confidence:** 3

**paper formatting concerns:** N/A

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The authors have addressed my main concerns through additional clarification and experiments, particularly regarding the distinction between repeated training runs and cross-validation, as well as the behavior under label-scarce settings. The new results further support the main claims and clarify the practical applicability of the proposed recommendation. Some limitations remain, such as the reliability of the redundancy score under extremely small label budgets and its broader generalizability across different tasks. Overall, I believe the paper is technically solid, and the reasons for acceptance outweigh these remaining limitations. I therefore maintain my positive score.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for their encouraging review.

\
**(h) CV on one dataset, or experiments on different datasets?** 

We agree with the reviewer that multi-dataset benchmarking is an important question, and we would first clarify that the two options between multi- and single-dataset benchmarking are not one budget with two uses: they estimate different quantities. **Adding datasets does not make the estimate on any given dataset more precise: it changes the target to a task-distribution average.** Which one to prioritise therefore depends on the scientific claim being made, and our submission already scopes itself to the single-dataset case, noting that across-dataset benchmarking calls for different methodology (Section 2, Demšar 2006) and citing large multi-dataset benchmarks as a complementary direction. We do not claim CV is universally preferable to more datasets at fixed compute.

In fact, the two strategies are complementary: a multi-dataset benchmark whose per-dataset scores each come from a single split carries that per-dataset noise into its aggregate, so reducing it is useful regardless of how many datasets are used. This matters in domains such as medical imaging, where obtaining a reliable conclusion on one task is itself the scientific objective.

On the practical question of *when* extra splits stop being the best use of compute, our study-only redundancy score provides the stopping half of that decision: computed from the study set alone after only 2–3 splits, it signals whether further repetitions are still likely to pay off, so that a practitioner can stop early and reallocate the remaining budget (to additional datasets, for instance). We will make this "when to stop splitting and spend elsewhere" reading explicit in the revision.


\
**(i) Isolating the benefits brought by CV:** 

The reviewer is right that repeated training runs average out training instability. But **training instability and finite-test-set noise are two different problems, and repeated runs only address the first**. If the split is fixed, every run is scored on the same test set, so averaging converges to the score on that particular test set rather than to the generalization score, and the residual error cannot be reduced by running more. Only resampling the split targets generalization itself. Our sample gain is constructed to measure that second component, which is precisely why it separates what cross-validation contributes from what repeated runs contribute (Appendix B).

A new experiment run during the rebuttal shows how large the effect is, at matched compute. On simulated data over 1000 seeds, each seed performs 20 fits either way: 20 reshuffled splits, or 20 fits on one frozen split. The second is exactly the practice the reviewer describes. **At training size 100, reshuffling still reduces the variance by about 2× for the tree ensembles and by 14× for Ridge.** Spending the same budget on different splits rather than on repeated runs is what buys the reduction.

This run is on simulated data. For deep learning, PCam and Yelp are the settings where training instability is largest, and we measure substantial gains there too, net of it by construction (Figure 5). For the across-dataset part of the question, we refer to our answer (h). We will state explicitly in Section 3 that the sample gain measures a benefit that repeated training runs on a fixed split cannot provide.

\
**(j) Label-scarce scenarios:** 

We distinguish two regimes. **Label scarcity is our target setting**: our motivation is that datasets in medical imaging and medical NLP are small precisely because expert annotation is expensive. **Applying our recommendations requires no additional labels**, since the redundancy score is computed from the study set alone, with no outer or benchmarking set. The large benchmarking sets serve to validate the sample gain: they are not needed to use the guidance it produces. We expand on this in point (a) of our answer to reviewer AMvD.

On label quality, our simulated experiments already span several noise levels: the data process of Appendix E.1 varies the target noise across $\sigma \in$ {$0, 0.2, 0.5, 1$} and three signal structures, and the redundancy rule is calibrated across all of them rather than on a clean-label setting alone. Because the study set is drawn once and then split repeatedly, this noise is attached to specific observations and recurs whenever they reappear in a test fold, so its effect on the inter-fold covariance is already reflected in the observed gains.

#### Official Comment, by Reviewer u9KA, Jul 31 2026

**comment:** Thank you for the rebuttal. The response resolves my concern regarding the separation between the gains from repeated training runs and those from cross-validation. My remaining concern is the applicability to label-scarce scenarios. It would be helpful to evaluate the recommendation and redundancy score across small label budgets and identify the minimum label budget under which they remain reliable.

##### Official Comment, by Authors, Aug 02 2026

**comment:** We thank the reviewer. We agree that label-scarce settings are the important stress test, and we have evaluated both the recommendation and the redundancy score across small label budgets: training budgets from 5 to 100 on the simulated benchmark and PCam.

Results show that the variance-equivalent sample gain is largest at the smallest budgets and is still growing steeply as folds are added: from 5 to 20 repetitions it increases by roughly 1.7× to 4× for every algorithm and budget we tested.

**These results reinforce the paper’s recommendation at small-label budget: performing many splits of cross-validation, rather than a single train/test split, is in fact most valuable there.** Cross-validation delivers the biggest benefit precisely in the label-scarce regime, and the recommendation to use it does not degrade as the budget shrinks.

**The redundancy score's reliability is tied to the size of the held-out fold, since the score is estimated from it (Appendix D.3).** As a per-study diagnostic it is noisy below a few held-out examples: in our experiments it becomes a reliable per-study signal for clearly-separated algorithms above a budget of roughly 20 labels (a held-out fold of ~4–5 examples), and below that it is not reliable. At the very smallest budgets (held-out folds of one or two examples) the fold statistics are degenerate for cross-validation itself, independent of the score.

**Together, the sample gain and the redundancy score provide a clear recommendation at every label budget.** At the smallest budgets, the sample gain is large and still climbing steeply for every algorithm, so the recommendation is unambiguous on its own: additional resampled splits keep reducing variance across the board, with no need to distinguish between algorithms. At larger budgets, where algorithms begin to plateau at different points and telling them apart becomes useful, the redundancy score supplies exactly that distinction, and does so accurately, because the held-out folds are then large enough to estimate it precisely. The sample gain thus settles the label-scarce regime directly, while the redundancy score refines the guidance wherever finer distinctions matter, so a practitioner receives a reliable recommendation across the full range of budgets. We will add this small-budget sweep and the minimum-budget analysis to the appendix.

##### Official Comment, by Reviewer u9KA, Aug 02 2026

**comment:** Thank you for the authors' responses. They have addressed my main concerns. Although some practical limitations remain, I am still inclined to accept the paper and maintain my positive score.

## Official Review, by Reviewer 1MNV, Jun 12 2026

**title:** Review of "Crossing the Validation crisis: Cross-validation reduces benchmarking variance surprisingly well"

**summary:** The submission considers the effect of repeating runs of the hold-out method on the variance of the estimated score of a learning algorithm. More specifically, it considers the "variance-equivalent test sample gain", quantifying how much additional test data would be needed when performing a single hold-out split in order to achieve the same variance in the performance estimate as an application of the repeated hold-out. Empirical results show that this quantity can be large when the amount of data available for evaluation is small. The submission also provides a way to decide when to stop performing further repetitions of the hold-out method and briefly considers the effect of using repetitions of the hold-out method when using it to rank algorithms.

**contribution type check:** Yes

**strengths:** The submission systematically investigates the effect of repeating the hold-out method in terms of "variance-equivalent test sample gain".

The submission contributes a way to decide when to stop performing repetitions because further gains in variance reduction become marginal.

Any submission that advocates for repeated runs instead of a single split when labelled data is limited is valuable, as this message appears to have been somewhat lost in modern machine learning research.

**weaknesses:** Repeated stratified k-fold cross-validation (e.g., 10-times stratified 10-fold CV), based on the work of Kohavi and others, used to be the standard approach for evaluating machine learning algorithms. The submission provides a new point of view in terms of "variance-equivalent sample gain", but the underlying effect is well known.

Ultimately, estimates of variance are normally used in a significance test to decide when one algorithm is better than another one. The submission does not consider how the number of repetitions affects significance testing, which is arguably a more important effect to consider than the "sample gain". In this context, it seems worth mentioning that there is work on the replicability of significance tests that considers the number of repetitions used in a performance estimate, e.g.,

Bouckaert, R. R., & Frank, E. (2004, May). Evaluating the replicability of significance tests for comparing learning algorithms. In Pacific-Asia conference on knowledge discovery and data mining (pp. 3-12). Springer.

In terms of deciding when to perform further repetitions, the underlying idea seems quite close to the concept of "racing", considered first in the context of model selection using LOOCV:

Moore, A. W., & Lee, M. S. (1994). Efficient algorithms for minimizing cross validation error. In Machine Learning Proceedings 1994 (pp. 190-198). Morgan Kaufmann.

The submission does not appear to consider stratification of the class distribution, which is a standard approach to reduce the variance of estimates further (see Kohavi's work).

Typos:

"deducted", "gets lower to" - rephrase

"is defined as is defined as"

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The submission appears to provide enough detail to enable reproduction of the results.

**dataset assessment:** Yes

**dataset comments:** Data and code are available.

**limitations:** Yes, the authors provide an adequate discussion of limitations of their work.

**questions:** At this point, I am primarily concerned about the significance of the core message of the submission and do not have any specific questions.

**rating:** 5

**confidence:** 3

**paper formatting concerns:** In my view, this is a submission that would be better suited to a journal because of the huge size of the appendix, which has a substantial amount of material that would be better placed in the main text. It is unreasonable to expect a reviewer of conference papers to check all this material in the given amount of time.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** I have raised my score given that results on significance testing and stratification will be presented.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for their constructive review.

\
**(d) Significance of the core message:** 

We agree with the reviewer that CV is an important tool and that stratified 10-fold was long the standard. We would rest our claim to contribution on three points.

*The practice has lapsed.* The reviewer notes in the strengths that this message "appears to have been somewhat lost in modern machine learning research", and the data agree: Kolasa’s 2024 systematic review of 10,963 ML-for-healthcare studies reports that fewer than 14% performed any CV. The effect was well known but practitioners no longer take advantage of it.

But our paper brings new results: *how far the benefit extends was never quantified*. Stratified 10-fold fixes the number of evaluations at exactly $K = m$ ($1/m$ being the portion of held-out test data), following a coverage argument (every observation held out once) rather than any measurement of where variance stops falling. **We show variance keeps falling well past that point**: gains are still growing at $K = 80$ for Ridge and the MLP (Figure 4), with the same behaviour under repeated $K$-fold rather than MCCV (Appendix F). How much the twentieth or hundredth split buys is not answered by the coverage argument, and depends strongly on the algorithm.

*The result is actionable.* Knowing that repetitions help does not say how many to run. Measuring the benefit in units of test data lets us answer that, and what a practitioner takes away is the resulting guidance plus the redundancy score, which needs only the study set and indicates after two or three splits when to stop. We know of no prior per-run diagnostic of that kind, and we will make this positioning explicit in the revision.

\
**(e) Significance testing:** 

Variance estimates are indeed often used to compare the performances of two algorithms. While our work already studied the effects of pairwise ranking, significance testing allows us to strengthen our analysis. Following Bouckaert and Frank’s work, we performed Nadeau-Bengio corrected resampled t-tests on each pair of learning algorithms, reporting the power (how often the K-split significance decision matches the estimated oracle) against the number of splits K. In numerous setups, power rises with K: for instance, on PCam, at train size 800, the benchmark oracle-estimate between DenseNet121 and WideResNet101_2 is highly significant. Yet, a 2-split significance never recovers it, and with values of K of 2 / 5 / 10 / 20, power increases monotonically with values of 0.00 / 0.16 / 0.24 / 0.32. The absolute values are low because the Nadeau–Bengio correction is deliberately conservative, inflating the variance to account for the dependence between overlapping splits. **Power is still climbing at $K=20$**, matching in significance units what the sample gain shows in variance units, and reinforcing our message that diminishing returns arrive later than the usual heuristics assume.

\
**(f) Relation to racing:** 

We thank the reviewer for the pointer: the connection is real and we will discuss it in the related work. Racing tracks confidence statements on the LOOCV error of competing models and eliminates one once it is almost certainly worse than a rival, so that selection costs a fraction of exhaustive search.

The triggers differ, however. **Racing stops when a comparison is settled, and so needs at least two candidates, while our score is defined for a single algorithm and asks whether the estimator has stopped improving.** The regimes differ too: racing accumulates LOOCV errors on fresh datapoints, treated as independent, whereas ours is governed by the dependence from reusing study observations across splits. That correlation is what gives the CV variance its positive floor, and it is what our score measures.

\
**(g) Stratification:**

We thank the reviewer for raising this. Two reasons it did not feature in the original design. First, both of our classification datasets (PCam, Yelp Review Full) have perfectly balanced classes, which limits what stratification can do. Second, and more importantly, the sample gain is a within-protocol ratio: it compares a single split to $K$ splits under the same resampling scheme. **Stratifying both sides does not confound it, so the reported gains are not an artifact of an unstratified baseline.**

We have nonetheless re-run the experiments with stratification during the rebuttal. Variances and sample gains behave very closely to the unstratified case, so the headline results are robust to the protocol.

One case deserves reporting. On PCam with ViT-B/16, under Brier score and negative log-likelihood, stratification lowers the single-split variance substantially: enough that unstratified multi-split CV stays above the stratified single-split hold-out. We interpret this as follows: even with balanced classes, a small random test set fluctuates in class proportion, and calibration-sensitive metrics such as Brier and NLL are particularly exposed to that fluctuation, whereas accuracy is not. Stratification removes that component. Under matched protocols the picture is unchanged: stratified CV keeps reducing variance with K, with a sample gain around 12 at training size 500 and diminishing returns setting in at the same point as without stratification.

**The two are therefore complementary rather than competing: stratification is essentially free and should be used, and repeated splitting continues to pay on top of it.** We will accordingly refine our recommendation in the conclusion from "avoid single splits" to "stratify, and split repeatedly", and add this analysis to the revision.

\
We thank the reviewer for pointing out typos.

## Official Review, by Reviewer AMvD, Jun 25 2026

**title:** Paper studies Monte Carlo Cross-Validation and shows how it can optimally reduce the risk variance at a fixed training size.

**summary:** The authors start by establishing some known properties of Monte Carlo Cross-Validation as a tool to reduce variance of the risk estimator at a fixed training size. The estimator is unbiased and the variance decreases with the number of CV folds $K$ and reaches a strictly positive limit. The computational tradeoff makes it practically essential to choose an acceptable value of $K$, the authors provide an interpretable metric - the Sample Gain - that is essentially measuring how much the test size should be increased to give the same variance as we obtain with $K$ repeats. This quantity can be estimated given the access to a large labeled held out set and diminishing returns are reached at different values of $K$ depending on the model and dataset. Moreover the authors give an redundancy score that can early on indicate on how much improvement further repeats could give in terms of variance reduction.

**contribution type check:** Yes

**strengths:** The problem of estimating the population risk is an important practical and theoretical ML problem. In small data regimes this is a difficult task. The paper provides a highly interpretable new metric that relates the variance reduction obtained by MCCV to the size of the test set that would achieve the same variance. The conducted experiments span a wide variety of data and tasks and clearly show how the optimal value of $K$ could highly depend on the model and dataset.

**weaknesses:** The paper's main weakness, as rightfully pointed out by the authors, is a practical utility of the Sample Gain as it requires prohibitively large amount of held out labeled data. The practical use of a metric like this would be in the contrary in a scarce data regime where one is limited to a small amount of labeled data. In the regime where we have $n$ labeled data points,  estimating the population risk at a training size $n_{tr}<<n$ is not of a practical use.

Moreover there is a mismatch between the problem formulation described by the Figure 3 and the conducted experiments (appendix E.2) where in the experiment a validation set, that does not exist in problem formulation appears and is used for model selection.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**dataset assessment:** NA - no dataset included

**limitations:** Yes

**questions:** - How can the Sample Gain metric be used in a scarce data regime where we have only access to $n$ points and we want to estimate a population risk at the training size $n_{tr} \approx n$ ?
- How does the Sample Gain curves change if they are computed at a fixed model (no HP tuning or early stoping) vs at the optimal model (i.e validation set is used to select HP) ?
- How the Sample Gain curves change with different loss function, AUC-ROC, accuracy, NLL, ect)

**rating:** 4

**confidence:** 4

**paper formatting concerns:** No issues found

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The authors positively addressed my concerns, I think the paper provides valuable experiments showing results that somewhat contradict standard practices. Therefore I am in favor of a 'weak' accept.

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for their review and their pertinent questions.

\
**(a) Practical utility:** 

As the reviewer notes, computing the sample gain requires a large held-out benchmarking set. **But our recommendation is not to compute it: it is rather to apply its conclusion, and for that the practitioner needs no held-out data at all.** We carved benchmarking sets out of large public datasets in order to measure what additional splits actually buy. The sample gain is our evidence, not a practice we ask anyone to adopt.

The recommendation it supports costs no labels: split more often than current practice, which stops at $m$ splits when holding out $1/m$-th of the data, on the reasoning that every observation has then been held out once. We find that variance keeps falling well past that point: in our real-data experiments the sample gain is still growing at $K=20$, and in simulation it can keep growing up to $K=80$. This holds under both resampling schemes we tested, MCCV and repeated $K$-fold (Appendix F). The guidance is worth stating: as reviewer 1MNV notes, the case for repeated runs over a single split has been somewhat lost in modern machine learning research.

The reviewer rightly notes that the computational tradeoff is what makes the choice of $K$ practically essential. Our redundancy score is what helps the practitioner make that decision: computed on the very first splits of a single run, it indicates whether further repetitions will pay. **It too requires only the study set.**

We will make this distinction explicit at the start of Section 5.

\
**(b) Hyperparameter optimization (HPO):** 

We thank the reviewer for raising this important point. **The object we benchmark is the entire learning procedure, whatever it contains: fixed hyperparameters, hyperparameter tuning, an internal validation split, early stopping or checkpoint selection.** The sample gain is defined for any such procedure. The estimand is then the oracle score of the procedure as a whole, including any optimism from selecting on validation data, which is precisely the quantity one wants when comparing algorithms that tune, and is why no separate correction is needed.

To validate this further, we ran new experiments on the simulated data with algorithms performing HPO, using grid search and random search (ExtraTrees: `max_features`, `min_samples_leaf`, `max_depth`, the number of trees was fixed; MLP: `hidden_layer_sizes`, `alpha`, `learning_rate_init`). Grid search evaluated a 12-point grid, and random search drew a matched budget of 12 candidates from broader ranges, so the two differ only in search strategy and not compute. Each candidate was scored by 3-fold CV on the training set and the best configuration refit on the full set. Their sample gain curves follow the same increasing trend as the fixed-parameter counterparts. In the setup of Figure 5 (left) (simulated linear data, train size 1000) the gains at K=20 are approximately 8 / 9 / 13 (FixedParameters / GridSearch / RandomSearch) for the MLP, and 4 / 5 / 6 for ExtraTrees.

We read this ordering through the redundancy mechanism of the paper. Grid search selects nearly the same configuration on every split, so the split-specific predictors resemble one another and their fold errors remain correlated: the inter-fold covariance stays close to the fixed-parameter case. Random search draws a different configuration per split, yielding more diverse predictors, and hence a larger gain. Computing the redundancy scores confirms it, giving the ordering FixedParameters > GridSearch > RandomSearch, which is the reverse of the gain ordering, exactly as the rule predicts. **Tuning therefore does not weaken the case for additional splits: if anything it strengthens it.**

Our deep-learning runs already involve validation-based selection of the kind the reviewer describes: training proceeds for a fixed number of epochs and the checkpoint with the highest validation accuracy is retained for each fold (Appendix E.2). This is checkpoint selection rather than early termination of training, but it is a selection step performed on held-out validation data, and the gains reported for these architectures are therefore already measured for a procedure that includes it.

\
**(c) Different loss functions:** 

As the sample gain is metric-dependent, changing the loss function will indeed change the sample gain behavior. We have run the experiments on the simulated data with different metrics: R², MSE, MAE. The values of the sample gain at 20 splits with 1000 training samples range from 8 to 10 for the MLP. **A practitioner can then apply our early-stopping criterion independently of the metric**, as long as the metric is per-sample decomposable (otherwise, the correlation of a per-sample loss vector across folds would not make sense). In particular, this early-stopping criterion would not be applicable for AUC-ROC. We will add this precision to our revised manuscript. We have also run new metrics on the PCam dataset: the experiments now include accuracy, Brier score and NLL. The sample gains behave extremely closely for all three metrics.

\
We thank the reviewer for pointing out the mismatch between the problem formulation and the usage of a validation set in the real-data experiments. The “Train set” in Figure 3 is the union of the train set and the validation set for experiments using Deep Learning architectures. The validation set is carved from the non-test portion, so no test data is used for selection. We will correct this in our revised manuscript.

#### Official Comment, by Authors, Aug 02 2026

**comment:** Dear Reviewer AMvD,

As the discussion period is ending soon, we wanted to follow up on our response, and would value your view on it, in particular as we feel that the appreciation was related to a misunderstanding on the practical utility of our work in small sample regimes.

We clarified the point at the heart of this assessment: our recommendation is not that a practitioner compute the sample gain, which does indeed require a large held-out set, but that they apply its conclusion, for which no additional labelled data is needed.

We hope this, together with the new experiments we have run on hyperparameter optimisation and on the choice of metric, addresses the points you raised. If anything more would be useful, we would be glad to provide it while there is still time.

Thank you for your valuable time and for the care you have put into reviewing our work.

##### Official Comment, by Reviewer AMvD, Aug 04 2026

**comment:** I would like to thank the authors for the additional clarifications and experiments they provided. Those answered my concerns thus I will adjust my score in favor of a weak accept.

## Official Comment, by Authors, Aug 04 2026

**comment:** We thank the reviewers for their engagement, and the AC for the meta-review, whose four points we address below.

**Outcome.** All three reviewers responded to our rebuttal. Reviewer u9KA confirmed their main concerns were addressed and is inclined to accept, reviewer 1MNV raised their score from 4 to 5, reviewer AMvD from 2 to 4. The concerns proved resolvable, and addressing them strengthened the paper.

**The message.** Repeated splitting reduces benchmarking variance far more, and for far longer, than standard practice assumes. We quantify this in interpretable units, across three domains and two resampling schemes, and provide a diagnostic computable from the study set alone that tells a practitioner when further splits stop paying. Acting on it costs no additional labels.

**Low-sample regimes.** The sample gain is our measurement instrument, not a procedure practitioners run: the recommendation it supports requires no held-out data. Tested during the discussion at training budgets from 5 to 100 samples, the gain is largest at the smallest budgets and still growing steeply, increasing by 1.7× to 4× between 5 and 20 repetitions for every algorithm and budget tested. Cross-validation is most valuable precisely where labels are scarcest.

**Deep learning.** A new matched-compute experiment: with 20 fits per seed, either as 20 reshuffled splits or 20 fits on one frozen split, reshuffling reduces the variance by about 2× for tree ensembles and 14× for Ridge. Repeated training runs and repeated splits address different components of the variance, and only the latter targets generalization. Our PatchCamelyon and Yelp experiments follow standard deep-learning practice, including validation-based model selection.

**Novelty.** The effect is known qualitatively, how far it extends was not. Standard practice stops at $K = m$ on a coverage argument, whereas we measure gains still growing at $K = 80$, and we know of no prior per-run diagnostic that indicates when to stop.

**Significance testing.** New Nadeau–Bengio corrected resampled $t$-tests show power rising monotonically with $K$ and still climbing at $K = 20$, matching in significance units what the sample gain shows in variance units.

We also ran sample gains under hyperparameter optimisation, under six different metrics, and stratified re-runs of all classification experiments. In revision we will give the redundancy score more room in the main text, correct the labelling of Figure 3, refine our recommendation to "stratify, and split repeatedly", and add discussion of racing (Moore & Lee, 1994) and of replicability in significance testing (Bouckaert & Frank, 2004).

We thank the reviewers again for comments that materially improved the paper.
