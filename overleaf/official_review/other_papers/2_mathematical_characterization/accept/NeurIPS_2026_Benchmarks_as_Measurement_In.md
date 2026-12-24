# Benchmarks as Measurement Instruments: Quantifying Signal and Noise for More Efficient AI Evaluations Under Distribution Shift

- Page: https://openreview.net/forum?id=IrodEQg4Nj
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Michael Hardy, Anka Reuel, Jodi M. Casabianca, Hansol Lee, Ben Domingue, Sanmi Koyejo, Mykel Kochenderfer

**TLDR:** We formalize AI benchmark reliability as a signal-to-noise property, introduce a tractable high-dimensional proxy estimator for variance-informed item selection, and show that ranking stability is population-dependent but measurable and improvable.

**abstract:** AI evaluations increasingly inform model comparisons, deployment decisions, and governance, yet their scores are often interpreted without establishing how reliably they support those conclusions. We formulate evaluation reliability as a measurement problem and use Generalizability Theory to decompose variation into model signal and measurement error. We provide tooling to distinguish reliability for model comparisons from dependability of absolute performance on new, similar tasks, allowing practitioners to assess whether an evaluation can support an intended conclusion, how many tasks are needed, and whether additional effort should go toward more tasks, repeated runs, improved judging, or other evaluation conditions. Across 127 benchmarks, we find that reliability varies substantially with evaluation design and model population. In particular, reliability frequently declines as models improve and top-performing systems become more similar: among benchmarks with sufficient models, only 44\% achieve $G\geq0.9$ for comparisons among the top ten models. We also show that reliable aggregate rankings can provide much weaker evidence about performance over small numbers of future, similar tasks. Finally, we derive a signal-informed item selector for the many-item, few-model regime common in AI evaluation. When selecting only 10\% of benchmark items using weaker models and applying them to stronger ones, it improves relative reliability over random selection in 46 of 51 settings, showing how evaluation cost can be reduced while preserving more reliable model comparisons. Data and code are available at https://github.com/hardy-education/benchmark_reliability.

**review mode:** Double-blind (default; anonymized submission)

**primary area:** general_ml

**contribution type:** evaluation_methodology_and_metrics

**lay summary:** AI evaluations are widely used to compare AI models and inform decisions about which systems to use. But how much can we trust their results? A model that performs better on a benchmark may not consistently outperform another model on new tasks, especially when the models have similar capabilities or only a small number of tasks are considered. We develop methods to measure how reliable AI evaluations are, identify where uncertainty comes from, and determine how much testing is needed to support different conclusions. Analyzing more than 100 benchmarks, we find that many struggle to reliably distinguish leading AI models, even when they can clearly separate weaker ones. We also show how evaluation results can be made more reliable and testing costs reduced by focusing on the tasks and sources of uncertainty that matter most. Our work helps researchers, developers, and policymakers understand what AI evaluation results can and cannot tell them.

**code URL:** https://github.com/hardy-education/benchmark_reliability

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** The paper studies benchmark reliability and argues that reliability is a property of the benchmark–model-population pairing. It decomposes each model–item response into a stable model effect, an item-difficulty effect, and residual model–item interaction and evaluation noise. Stronger models saturating a benchmark are hard to distinguish from each other due to a reduction in between-model score variance. The paper establishes this first theoretically and then provides empirical evidence by comparing reliability between lower- and higher-performing subsets. 

A key contribution of the paper is the extension/modification of the Guttman’s λ_6 score. The original λ_6 is not directly applicable to the AI-benchmark setting because the number of models is much smaller than the number of benchmark samples. Moreover, the papers connects the Generalizability-Theory variance decomposition to expected rank agreement (concordance) through Kendall’s τ. 

Under a constrained budget scenario this extension λ*_6 outperforms random sampling. In addition to random sampling, the appendix also has comparisons against several classical item-quality heuristics (Figure 5-7). λ*_6 performs favorably in a number of settings, however, the appendix does not have a decisive quantitative synthesis and authors do not claim it is a universally best estimator. 

Overall, I find this submission makes a clearer case for a useful reliability framework than for the unique superiority of its proposed item-selection rule. The paper was favorably received by all reviewers, although it will benefit from the additional clarifications and discussions as requested by reviewers.

**final justification:** The paper makes got favorable reviews from all reviewers. Moreover, the productive discussion during the rebuttal period lead to an increase in one reviewer's score from borderline accept to accept.

## Meta Review, by Area Chair qEag, Jul 20 2026

**metareview:** The paper studies benchmark reliability and argues that reliability is a property of the benchmark–model-population pairing. It decomposes each model–item response into a stable model effect, an item-difficulty effect, and residual model–item interaction and evaluation noise. Stronger models saturating a benchmark are hard to distinguish from each other due to a reduction in between-model score variance. The paper establishes this first theoretically and then provides empirical evidence by comparing reliability between lower- and higher-performing subsets. 

A key contribution of the paper is the extension/modification of the Guttman’s λ_6 score. The original λ_6 is not directly applicable to the AI-benchmark setting because the number of models is much smaller than the number of benchmark samples. Moreover, the papers connects the Generalizability-Theory variance decomposition to expected rank agreement (concordance) through Kendall’s τ. 

Under a constrained budget scenario this extension λ*_6 outperforms random sampling. In addition to random sampling, the appendix also has comparisons against several classical item-quality heuristics (Figure 5-7). λ*_6 performs favorably in a number of settings, however, the appendix does not have a decisive quantitative synthesis and authors do not claim it is a universally best estimator. 

Overall, I find this submission makes a clearer case for a useful reliability framework than for the unique superiority of its proposed item-selection rule. The paper was favorably received by all reviewers, although it will benefit from the additional clarifications and discussions as requested by reviewers.

**final justification:** The paper makes got favorable reviews from all reviewers. Moreover, the productive discussion during the rebuttal period lead to an increase in one reviewer's score from borderline accept to accept.

### Official Comment, by Authors, Aug 03 2026

**title:** Meta-response

**comment:** We thank you for the careful reading of our work. We are especially grateful for the recognition that the paper "makes a clearer case for a useful reliability framework" and for the accurate summary of our core contributions. We view this framing as the primary and most durable contribution of the paper and as most useful to the broader evaluation community, and we are glad it came through. 

To ensure the paper's contributions are not overstated and align with your assessment, we propose the following concrete changes, in addition to those already committed from reviewer feedback:

1. **Explicit scoping statement.** We will add a sentence in both the introduction and the experimental section stating plainly that λ*₆ is a competitive, theoretically motivated estimator, and that our central contribution is the reliability framework rather than a claim of universal superiority for the selection rule.

2. **Quantitative synthesis of Figures 5–7.** We will add a summary aggregating the current appendix comparisons across heuristics and settings, reporting relative performance of λ*₆ among competing methods and adding discussion of relevant conditions. This directly responds to the observation that the appendix lacks a decisive synthesis, while remaining honest about the absence of universal dominance.

3. **Clarified takeaways.** We will revise the discussion to foreground the framework as the primary contribution, with λ*₆ positioned as a useful downstream application.

We are grateful that your meta-review identifies the reliability framework as a clear and useful contribution. We fully accept the framing that our strongest case is for the framework rather than for the unique superiority of the selection rule, and our proposed revisions make this scoping explicit while adding the quantitative synthesis requested. We believe these changes strengthen the paper without altering its substance, and we thank you and the reviewers for feedback that has sharpened the presentation of our claims.

## Official Review, by Reviewer inaZ, Jun 21 2026

**title:** Review for Submission 1355

**summary:** The paper models scores by benchmark by a crossed random-effects analysis. The analysis decompose each model-item response into model capability differences, item difficulty, and model-item interaction noise. In order to rank models, the key quantity is the between-model variance $\sigma_M^2$, while the main source of ranking noise comes from the residual model-item variance $\sigma_{MI,e}^2/I$. The paper therefore defines ranking reliability as the ratio between stable model-level signal and total ranking-relevant variance. The paper also connects this reliability measure to Kendall’s $\tau$, explaining why leaderboard rankings can change substantially when only a small subset of benchmark items is perturbed.

This theoretical analysis explains why a benchmark can be reliable for weaker models but may not be reliable for stronger models. As models improve and are closer to the ceiling performance, $\sigma_M^2$ can shrink but item noise and model-item interaction noise may not decrease proportionally. Empirically, the authors find that many benchmarks exhibit lower reliability when evaluated only on high-performing model subsets. To solve this issue, they propose $\lambda_6^\star$, a structured two-way fixed-effect proxy that measures whether each item carries shared model capability signal and can therefore be used to select more reliable benchmark subsets.

**contribution type check:** Yes

**strengths:** Please find the strengths below:
1. The paper tries to address an important and clear problem of whether benchmark rankings are reliable. The paper uses a crossed random-effects model to express ranking reliability as a signal-to-noise ratio, which is intuitive, and relatively novel.
2. The paper also proposes an item-level proxy, $\lambda_6^\star$. The empirical results on $\lambda_6^\star$ show that subsets selected by this proxy can achieve higher ranking stability than random subsampling.

**weaknesses:** Please find the weaknesses below:
1. The distribution-shift analysis could be stronger. The median split only shows that reliability differs between weaker and stronger model groups. It would be more convincing to use temporal cohorts, such as older versus newer models, or frontier-only model groups.
2. The framework makes a lot of assumptions such as item exchangeability, approximate Gaussian behavior, and weakly correlated item responses. The paper could be improved by discussing more clearly when these assumptions may fail in practice.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The work appears reasonably reproducible from the description in the paper. However, reproducibility would be stronger if the authors released code.

**dataset assessment:** NA - no dataset included

**limitations:** The paper could discuss more clearly when the statistical assumptions behind the crossed random-effects model and the Kendall’s $\tau$ mapping are expected to hold, and when they may fail in realistic benchmarks with correlated items, domain clusters, or shared model failure modes.

The paper also focuses mainly on ranking reliability, but it does not sufficiently discuss validity: whether the selected benchmark subsets still measure the intended capabilities, or how such validity can be checked or guaranteed after item selection.

**questions:** 1. Could the authors clarify when the assumptions behind the crossed random-effects model and Kendall’s $\tau$ mapping may fail?

2. Could the authors test temporal cohorts, such as older vs. newer models, instead of only using a median split?

3. Could the authors compare $\lambda_6^\star$ with more item-selection baselines, such as item discrimination or IRT-style item information?

4. Could the authors discuss whether the selected subsets preserve the validity and coverage of the original benchmark?

**rating:** 5

**confidence:** 3

**paper formatting concerns:** I find no issues.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The response looks good to me, so I maintain my positive feedback.

### Official Comment, by Authors, Jul 30 2026

**title:** Response, Part 1

**comment:** Thank you for your careful and constructive engagement with our work. We are grateful for your recognition of the core contributions: the crossed random-effects formulation of ranking reliability as a signal-to-noise ratio, its principled mapping to Kendall's τ, and the empirical demonstration that our item-level proxy $\lambda_6^\star$ yields more reliable subsets than random subsampling. Below we address the weaknesses and questions in turn.

## On the distribution-shift analysis (median split vs. temporal cohorts)

We appreciate your suggestion to use temporal cohorts and agree that this would provide an exciting, real-world perspective on distribution shift, and we plan to include a temporal cohort analysis in the final version of the paper. Additionally, this gives us an opportunity to clarify a key methodological property of the weakest-vs-strongest median split used in our analysis: it represents a conservative, lower-bound test of reliability metrics. By partitioning the evaluated model population into two halves (weakest vs. strongest), we artificially compress the range of capabilities within each subgroup. 
* Reliability ($\rho$) is fundamentally a ratio of signal to signal-plus-noise: $\rho = \frac{\sigma^2_{\text{model}}}{\sigma^2_{\text{model}} + \text{noise}}$.
* When we split the data into the weakest and strongest halves, the between-model variance ($\sigma^2_{\text{model}}$) within each group contracts significantly compared to the full cohort. 
* Consequently, because increasing the scoring breadth of admissible scores will naturally increase the overall variation available for decomposition, our split acts like a *lower-bound* on the reliability metrics between the two halves whereas a similar temporal analysis would result in higher reliability.  We will make this argument explicit in the text, and we will add temporal-cohort (older vs. newer release dates) and frontier-only analyses in the appendix.

## On comparison to additional item-selection baselines (item discrimination, IRT information)

We agree that these comparisons strengthen the paper. We have moved the head-to-head comparisons of item-selection strategies from Fig. 6 in Apx. D (where we compare $\lambda^\star_6$ against alternative item-level reliability metrics such as those you suggested) to the main body. Fig. 6, which measures the rank reliability under item sampling regimes, compares 2PL discrimination, attenuation-corrected CTT interitem correlation, Loevinger’s Hi from nonparametric Mokken scaling, $\lambda^\star_6$, CTT item difficulty, and random baselines across all 18 benchmarks. While we were unable to identify any item selection method that was uniformly best across the benchmark panel, we show in Fig. 6 that $\lambda^\star_6$ is consistently a top-tier item-selection criterion and consistently outperforms random baselines.  In addition to moving information from Fig. 6 into the main body we will improve the content of Apx. D to support reader understanding the meaning of the comparisons made. 

## On validity and coverage after item selection

This is an important point, and we agree that ranking reliability and construct validity are distinct. One challenge in measuring the effects of item selection on validity is establishing the validity of the full benchmark, which includes having knowledge of the deployment context (Salaudeen, 2025, arXiv:2505.10573): the important arguments for whether each benchmark is consistently measuring what it purports to measure are outside of our current scope. Our focus on defining reliability is only part of the problem as, reliability is a necessary but not sufficient condition for validity. 

## Reproducibility and Code Release

We fully agree that releasing code is essential for reproducibility and community adoption. We commit to open-sourcing our complete codebase upon publication.

### Official Comment, by Authors, Jul 30 2026

**title:** Response, Part 2

**comment:** ## Assumptions of the Random-Effects & Kendall’s $\tau$ Mapping

You rightly point out that our framework makes several statistical assumptions (approximate Gaussianity, item exchangeability, and weakly correlated item responses). We agree that clarifying when these assumptions may fail—and how to diagnose these failures—is crucial for practical application. We think this insightful question may deserve a short, practitioner-focused section or appendix. Currently, such violations are illustrated in Figs. 1B and 8, where deviations represent this measurement noise.  Below are excerpts from our proposed section to provide more actionable guidance when interpreting deviations from theoretical expectation:

> ## Deviations from SNR Mapping as Diagnostic
> When empirical τ² departs from the SNR-predicted value, the mismatch is informative—it signals that one or more assumptions behind the clean mapping are being violated. SNR is a second-moment (variance) statement about a particular random-effects model; rank-$R^2$ is about pairwise order stability, which is extremely sensitive to local features like ties, heavy tails, clusters, and item/model interactions. Those can break the one-parameter link. We discuss how some violations of assumptions can be used as a diagnostic below.

> ### Assumption: Item Exchangeability
> Exchangeability is an assumption on the *estimand* (a population of items from which the benchmark is a sample), rather than a claim that any two items are interchangeable in content. It is most defensible for benchmarks built by sampling from a large item pool with a shared generative process.

> **When assumption is violated:** prompt brittleness, hidden leakage for some models/items, format sensitivity, redundant items, adversarial pockets, multi-skill benchmarks where different models specialize. Importantly, our variance framework degrades gracefully here: clustering inflates the residual/interaction component, which *lowers* estimated reliability. Thus violations tend to make our reliability estimates conservative rather than optimistic.

> **Mechanism:** The SNR mapping assumes the residual looks like “nice” noise (independent-ish, similar across items/models). But if some items systematically favor certain models, then two different item subsets can induce different *relative* orderings. That destroys rank concordance more than it necessarily destroys a variance decomposition fit.

> **What you would observe in the data:** often **SNR “>” rank-$\(R^2\)$**, because the benchmark may show substantial between-model variance (signal), but the *identity of who wins* changes across item samples.

> ### Assumption: Gaussianity in Mapping
> If the model population contains hidden clusters (e.g., families with distinct capability profiles), the single-population Gaussian-copula assumption is violated, and rank concordance can either exceed or fall below the naive prediction depending on how subgroups separate. The true distribution of abilities might be bimodal or clustered, causing the observed rank concordance to be different from the theoretical prediction. 

> **When assumption is violated:** the model population is multi-modal (e.g., families of models), has strong ceiling effects, or strong outliers/skew.

> **Mechanism:** The step from replication correlation $\(\rho\)$ to expected Kendall $\(\tau\) $uses a Gaussian-copula style relationship. If the latent joint distribution of replicate scores is not close to elliptical/Gaussian-copula, the same $\(\rho\)$ can correspond to different $\(\tau\)$. Ranks are particularly sensitive to distribution shape. 

> **What you would observe in the data:**
> - Heavy tails / outliers can inflate rank agreement (extremes are stable) even if correlation is modest ⇒ **rank-$\(R^2\)$ higher than SNR-predicted**.
> - Strong discreteness/ceiling effects can create many ties and unstable ordering among the mass ⇒ **rank-$\(R^2\)$ lower**.

Thank you again for these high-quality questions and comments. They pushed us to be precise about where our assumptions bind and where they do not, which is a distinction our previous submission left implicit, and they helped us make the paper meaningfully stronger. We hope these revisions address your concerns, and would welcome any further suggestions you would like us to incorporate.

### Official Comment, by Area Chair qEag, Aug 01 2026

**title:** please respond to author's comments

**comment:** Dear Reviewer, please, respond to author's comments. Do they address your concerns? What would make you increase the score? Thank you!

#### Official Comment, by Reviewer inaZ, Aug 03 2026

**comment:** I thank the authors for their further clarifications and maintain my positive evaluation of the work.

## Official Review, by Reviewer RY7k, Jun 23 2026

**title:** Official Review

**summary:** This paper presents a systematic statistical and psychometric analysis addressing the reliability benchmarks. Moving beyond the traditional view of evaluation suites as static instruments, the authors reframe benchmarking as a dynamic measurement problem. By deriving the measurement signal-to-noise ratio from a crossed random-effects decomposition, the study establishes a direct mapping between variance components and the observable rank concordance of leaderboards, thereby providing a formalized modeling framework that connects theoretical reliability with empirical consistency.

Furthermore, to address the high-dimensional setting characteristic of modern AI evaluation—where test items are abundant but evaluated model samples are critically scarce ($M \ll I$)—the authors derive a lower bound for traditional item-level reliability and propose a novel alternative proxy, $\lambda_6^\star$. This metric successfully resolves the high-dimensional degeneracy issue while fully preserving the underlying variance structure, eliminating the need to alter the target estimand via sparsity constraints or dimensionality reduction techniques.

Empirical validation across multiple benchmarks demonstrates that, under a fixed evaluation budget, optimized item subsets selected via $\lambda_6^\star$ consistently yield superior ranking reliability compared to random subsampling. Finally, focusing on the pervasive scenario of positive distribution shift, the paper employs stratified comparative experiments to substantiate the population-dependent nature of benchmark reliability. The findings robustly demonstrate that when the true variance among high-performing models contracts due to ceiling effects, leaderboard orderings become highly susceptible to sampling noise, leading to a severe degradation in measurement reliability.

**contribution type check:** Yes

**strengths:** 1. This study exhibits exceptional originality by fundamentally shifting the conceptualization of AI benchmarking from a static property to a dynamic measurement problem. The authors seamlessly integrate Generalizability Theory into the LLM evaluation paradigm, delivering a highly innovative conceptual framework.
2. The paper’s narrative and logical progression are outstandingly clear. Through the formulation of a crossed random-effects decomposition, the authors rigorously disentangle the measurement "signal" from various sources of "noise." Crucially, this mathematical rigor extends far beyond abstract theory; the authors successfully derive an explicit, monotonic mapping between the theoretical signal-to-noise ratio and the observable rank concordance on leaderboards, providing the community with a robust, formalized lens to interpret leaderboard volatility.
3. Beyond its theoretical merits, the practical engineering utility of this work is substantial. The empirical results demonstrate that optimized item subsets selected via the proposed $\lambda_6^\star$ proxy consistently yield superior ranking stability compared to random subsampling under fixed, low-budget constraints. This offers a principled, zero-additional-cost optimization strategy for constructing affordable, high-precision "mini-benchmarks."

**weaknesses:** 1. The empirical evaluation (Sec. 4) relies on a critically small model sample size $M$, spanning only a dozen or a few dozen models. In practice, however, industrial-scale leaderboards (such as the LMSYS Chatbot Arena or OpenLLM Leaderboard) typically feature hundreds or thousands of models. The failure to validate the computational efficiency and rank-mapping accuracy of the framework on a larger model population (e.g., $M > 100$) weakens its generalizability to real-world, large-scale evaluation ecosystems.
2. Although the manuscript heavily promotes the proposed method as a "low-cost, high-efficiency" solution, the text lacks concrete engineering metrics regarding computational overhead (e.g., the actual CPU/GPU wall-clock time required for the matrix decomposition of $\lambda_6^\star$, or the empirical Token savings achieved post-item-selection). Without these quantitative cost-ablation data points, the core engineering claim of "high cost-effectiveness" lacks empirical substantiation. 
3. In the empirical validation (Sec. 4), the proposed $\lambda_6^\star$ proxy is benchmarked exclusively against a weak "random subsampling" baseline. Although the paper frequently mentions Item Response Theory and item-level diagnostics throughout its theoretical exposition, the authors fail to provide a rigorous, empirical cross-comparison against these mature psychometric selection rules (such as classical item discrimination indices $a_i$ or 2PL-IRT models). This critical omission weakens the persuasiveness regarding the true superiority and necessity of the proposed metric.
4. The current formulation of the framework (Sec. 3.3) remains heavily tethered to binary (correct/incorrect) scoring schemes, lacking adequate extension or discussion regarding continuous evaluation frameworks increasingly common in modern AI testing (e.g., scalar outputs from LLM-as-a-judge). Furthermore, the link establishing the mapping between variance-based reliability and rank stability (Equ. 6) hinges on a strict Gaussian copula approximation; its robustness remains unverified when applied to heavily skewed, multimodal, or highly non-linear empirical score distributions.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** This paper provides details for replication of the main results in the paper.

**dataset assessment:** NA - no dataset included

**limitations:** Yes

**questions:** 1. Scalability and validation on large-scale model populations.
2. Please provide a concrete quantitative breakdown of the computational overhead. It is highly recommended to report the actual CPU/GPU wall-clock time required to compute $\lambda_6^\star$ across the evaluated benchmarks in a concise summary table, alongside an empirical estimation of the Token savings (or annotation budget reductions) achieved by transitioning to the optimized "mini-benchmarks."
3. I highly encourage the authors to include a small-scale comparative experiment benchmarking the $\lambda_6^\star$-driven item selection strategy against at least one established psychometric methodology—such as a Classical Test Theory item discrimination index ($a_i$) or a standard 2PL-IRT model. This comparison should explicitly demonstrate which approach yields superior rank stability under a fixed item budget.

**rating:** 4

**confidence:** 3

**paper formatting concerns:** No

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Thank you to the authors for their detailed response. The rebuttal clarifies several aspects of the paper and addresses part of my concerns. However, I remain unconvinced by the evidence supporting the applicability and advantages of the proposed method on large-scale public leaderboards, which was my main concern. Consequently, my overall assessment remains unchanged, and I believe my current rating continues to appropriately reflect my evaluation of the paper.

### Official Comment, by Authors, Jul 29 2026

**title:** Response, Part 1

**comment:** We really appreciate the reviewer for their thorough and constructive engagement with our work. We are grateful for the recognition of the paper's originality in reframing benchmarking as a dynamic measurement problem, the helpfulness of the SNR–rank-concordance mapping, and the practical utility of variance-informed item selection. We have made revisions based on the concerns raised.

## Model sample size scalability and generalizability to leaderboards

We appreciate this concern as it highlights intended use cases, and we are grateful for the opportunity to clarify details of the datasets taken directly from public leaderboards. To make this concrete, we have added the following reference table:

| Benchmark | n_models | n_items | 
|---|---|---|
| air_bench_2024 | 41 | 5693 |
| arc_challenge | 212 | 1172 |
| bbh | 427 | 5761 |
| bbq | 42 | 1000 |
| boolq | 67 | 3316 |
| commonsense | 91 | 500 |
| gpqa | 428 | 1192 |
| ifeval | 429 | 541 |
| legalbench | 91 | 1997 |
| med_qa | 91 | 998 |
| mmlu_pro | 429 | 12032 |
| mmluclinic | 79 | 252 |
| mmlumath | 79 | 271 |
| mmlupromed | 79 | 261 |
| musr | 429 | 756 |
| openllm_math | 428 | 894 |
| thai_exam | 40 | 560 |
| wikifact | 67 | 5512 |

This range spans smaller leaderboard populations through populations of several hundred, so that we can characterize behavior across reported benchmarking regimes. For example, each of the six benchmarks from the Open LLM Leaderboard include 427-429 base LLM models, which is comparable to public leaderboards. 

Part of our theoretical contribution is explicitly designed for the regime the reviewer highlights. One central difficulty we address is the high-dimensional regime with many items and relatively few evaluated models (M ≪ I), where traditional item-level reliability estimators are ill-posed. The $\lambda_6^\star$ proxy was constructed to remain tractable and well-behaved in this regime. 


## Concrete computational savings

We love this helpful request and agree that quantifying the cost claims strengthens the engineering case. 

**Computability** A key benefit of our $\lambda_6^\star$ approach with respect to Guttman’s $\lambda_6$ is computational feasibility: the original metric would produce degenerate outputs in M ≪ I regimes due to the $\(X^{T}X\)$ matrix lacking full rank. $\lambda_6^\star$ makes meaningful proxy estimations possible.
 
**Downstream savings:** The primary saving is not in computing $\lambda_6^\star$ but in the reduced evaluation budgets arising from the static item selection criteria. For large benchmarks, this translates directly into proportional reductions in inference/token cost per model evaluated. 

We compare the mean CPU (no GPU) time costs across the panel of benchmarks for determining selection order of {250, 500} items by 2PL discrimination, Mokken scalability coefficients (Hi), attenuation-corrected interitem correlations (acIIC), and $\lambda_6^\star$ (baselines in Fig. 6). We will add a concise table reporting for wall-clock timing using $\lambda_6^\star$ and its comparisons against traditional methods: 

| method | time @250 (s) | time @500 (s) |
|---|---|---|
| $\lambda_6^\star$ | 5.2 | 18.5 | 
| 2PL | 8.6 | 15.8 |
| acIIC | 8.0 | 99.8 |
| Hi | 0.1 | 0.1 |

(2PL, which has a theoretical O(n_items x obs) using Gauss-Hermite Quadrature, failed to converge on a third of the benchmarks @500 items)

For camera-ready, we can include an estimated proportion of overall tokens saved for a given threshold based on average zero-shot tokens per item for each benchmark as an intuitive and direct translation of cost savings.

### Official Comment, by Authors, Jul 29 2026

**title:** Response, Part 2

**comment:** ## Comparison against established psychometric selection rules

We agree this comparison strengthens the paper, and commit to including in the main body the requested comparisons, currently found Figs. 5-7. In our experiments, Fig. 6, which explicitly compares rank reliabilities under fixed item budgets, shows $\lambda_6^\star$ is consistently top-tier versus various traditional item-selection heuristics considered (i.e., 2PL-IRT discrimination, item difficulty, Hi from nonparametric IRT, CTT attenuation-corrected interitem correlation) in regimes with positive distribution shift. 

We will preview the conceptual distinction that motivates $\lambda_6^\star$ and why it is not merely redundant with these methods:

- **2PL-IRT** requires estimating item difficulty and discrimination parameters, which is itself ill-posed and unstable in the M ≪ I regime that characterizes AI benchmarks — the very problem $\lambda_6^\star$ was designed to sidestep. IRT also imposes a latent-trait parametric model on the responses, whereas $\lambda_6^\star$ preserves the empirical variance structure without altering the estimand.
- **CTT discrimination indices** rank items by correlation with total score but do not directly target the model-attributable-to-residual variance ratio that governs rank concordance. $\lambda_6^\star$ is derived to respond monotonically to shared model signal versus idiosyncratic noise, which is a quantity that actually determines leaderboard stability under our SNR–concordance mapping.

We believe that our most important contribution is the reframing of reliability as an estimable property of signal and noise. And while we find $\lambda_6^\star$ promising, we hope that it does not eclipse our recommendations for standardizing benchmark reliability measurements. 


## Binary scoring and the Gaussian copula assumption

These are two thoughtful points and we address them separately.

**Continuous / scalar scores (LLM-as-judge).** Our variance decomposition and the definition of $\lambda_6^\star$ are not intrinsically restricted to binary responses. The crossed random-effects framework operates on the model×item response matrix and applies directly to continuous scores; binary scoring is simply the most common case in our benchmark suite. We have clarified this in Sec. 3.3 for scalar-valued outputs. The variance-component logic is arguably *cleaner* for continuous scores, since it avoids the ceiling/floor discretization effects of binary accuracy.

**Gaussian copula in the SNR–rank mapping (Eq. 6).** The reviewer is correct that the closed-form mapping in Eq. 6 uses a Gaussian copula approximation to obtain an analytic link between the SNR and expected rank concordance. Fortunately, our headline empirical claims — that $\lambda_6^\star$ subsets improve rank stability, and that reliability contracts under positive distribution shift — do not depend on the Gaussian copula. This approximation is used to derive a coherent and interpretable analytic mapping, but our empirical rank-stability results (Figs. 1B and 8) are computed via direct empirical resampling of items, which makes no distributional assumption. Fig. 1B and 8’s show the deviations in the relationship due to measurement error (including skewed/multimodal score distributions) in the link explicitly under random item sampling. We find the deviations illustrative of our key claim that weak/strong populations deviate from the reference differently, highlighting the importance of population-referenced reporting.

We have revised to state this decoupling explicitly, and to point directly to Fig 1B and 8, clarifying that they compare the analytic mapping against the empirical concordance on benchmarks and that the deviations away from the theoretical relationship highlights the error in measurement, including violation of assumptions.

We deeply appreciate the constructive feedback which has already improved our paper. We hope these revisions address your concerns, and would welcome any further suggestions you would like us to incorporate.

#### Official Comment, by Reviewer RY7k, Aug 04 2026

**comment:** Thank you to the authors for their detailed response. It addresses some of my concerns and helps clarify several aspects of the work. However, regarding my first point, I still do not see convincing evidence demonstrating the applicability and advantages of the proposed method on large-scale public leaderboards. I therefore remain unconvinced on this aspect. Overall, I believe my current score still accurately reflects my evaluation of the paper, so I will keep my rating unchanged.

### Official Comment, by Area Chair qEag, Aug 01 2026

**title:** please respond to author's comments

**comment:** Dear Reviewer, please, respond to author's comments. Do they address your concerns? What would make you increase the score? Thank you!

## Official Review, by Reviewer xoyv, Jul 11 2026

**title:** Reframing benchmark reliability via G-theory: a well-motivated, technically sound measurement framework.

**summary:** The paper reframes AI benchmark reliability as a formal measurement problem using Generalizability Theory's crossed random-effects decomposition. It splits a model's score into three parts: how good the model really is, how hard the specific question was, and leftover randomness. It further introduces a tractable item-level reliability proxy and shows that it improves reliability-per-item-budget over random selection. The paper uses multiple benchmarks for their evaluation such as MMLU Pro, BBH, GPQA, MUSR etc. The core evaluative claims are: 
1. Reliability varies substantially and measurably across real benchmarks
2. It is population-dependent and generally erodes near capability ceilings
3. Informed item selection beats random subsampling at fixed budgets.

**contribution type check:** Yes

**strengths:** I think that the idea of the paper is interesting and timely. Benchmark reliability as a measurement problem has not been formalized. Here’s the strengths of the paper:
1. Relevant Research Gap addressed: 
    - Formalizing small perturbations in evaluation pipelines can produce unstable scores and model rankings.
    - As AI models increasingly cluster near the top of older benchmarks, it becomes unclear whether leaderboard rankings carry much meaning, and this paper gives a mechanism to explain and quantify it.
2. Strong Evaluation: The paper uses several diverse benchmarks from Open LLM Leaderboard (such as MMLU Pro, BBH, GPQA, MUSR etc.), and also from HELM Leaderboard (such as Wikifact, AirBench, BBQ etc.)
3. The paper demonstrates good theoretical grounding by correctly applying G-theory, variance decomposition, reliability-as-SNR and Kendall's τ

**weaknesses:** I have two criticisms of the paper, one major followed by one minor criticism.
1. Even though IRT is mentioned and considered, how do we know that the assumptions of IRT are actually satisfied by all the benchmarks? There’s an assumption behind IRT, where items have both a difficulty parameter and a discrimination parameter, and well-behaved item sets are explicitly designed so that item difficulty forms a coherent, orderable scale (a model with higher latent ability should probabilistically succeed on all easier items too). What this means is that a well-designed harder benchmark should ideally subsume the discriminative power of easier ones. The intuition here is that difficulty should be cumulative/nested, not just "different". 
I would recommend the authors either:
    - Add a dimensionality diagnostic for at least one benchmark
    - Explicitly narrow their claims and the IRT recommendation to scope where this assumption is more plausible. 

Fixing or justifying this major concern could move the assessment to Accept or Strong Accept.

Additionally, I recommend the authors to read, cite (in Related Work), and engage with newer works on applying IRT-style frameworks to LLM benchmarks. 1. https://arxiv.org/html/2505.15055v2   and   2. https://arxiv.org/abs/2605.30504 
(**Noting that these are comparatively fresh/recent papers and may not have been publicly available as the authors were working on this paper**). These are relevant to the IRT assumptions on benchmarks. 

2. Drift in Benchmarks: Increased "difficulty" over benchmark generations (MMLU → MMLU-Pro → GPQA) might not be about models improving (positive distribution shift of the population). Rather, it might be that the item pool itself is drifting (benchmark curators deliberately introducing harder items while deprecating easy ones). As far as I can tell, the paper doesn't distinguish between these two scenarios.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The datasets used are publicly available.  Some parts of the code are provided. The mathematical formulations are provided (which can be converted to code). Hence, reproducibility appears reasonable.

**dataset assessment:** NA - no dataset included

**dataset comments:** No new dataset is contributed. The paper analyzes existing public AI benchmarks (Open LLM Leaderboard, HELM).

**limitations:** Mostly yes, the authors are upfront about the limitations of the paper: 
The one key limitation not mentioned is IRT assumptions not being satisfied by the benchmarks (details mentioned in the Weaknesses). Authors could add this to the limitations, unless the authors share some additional data or insights from their experiments.

**questions:** 1. The evaluation spans benchmarks from very different domains. The models could plausibly be strong in one of these domains and weak in another, which would undercut treating them as one scale. This is related to the unidimensionality assumption of IRT (as mentioned in the Weaknesses). This is important to test if benchmarks satisfy the IRT assumptions. Could you either clarify or check whether this assumption holds for the benchmarks?
2. If a model does very well on a newer, harder benchmark (like GPQA), does that mean it would also do well on an older, easier one it's meant to have superseded (like MMLU)? Could you clarify whether you're assuming this, and if so, whether it's been checked?
3. Can you say more about why some benchmarks are more reliable than others, in terms of items in the benchmark? What should be the "attributes" of a "good" item? Knowing what makes those benchmarks different would make the finding much more useful to benchmark designers.

Reasonable answers/insights/justification to these questions could move the assessment to Accept or Strong Accept. A thoughtful response to Question 3 would strengthen the paper's practical value, but on its own is not central to my assessment.

**rating:** 5

**confidence:** 4

**paper formatting concerns:** No major concerns with formatting

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The authors have provided a good rebuttal that addresses the concerns in my review, along with evidence for their claims.

### Official Comment, by Authors, Jul 29 2026

**title:** Response, Part 1

**comment:** Thank you for the careful and constructive review! We are encouraged that you found the measurement framing timely, the benchmark coverage strong, and the G-theory application correct. Our understanding is that your concerns focus on three themes: **a comparison to IRT & its assumptions**, **item-pool drift**, and **what makes a good item**. We revised the paper on all three and added both citations you recommended.


**1. Comparison to IRT & its assumptions. Revision: We narrowed the claim as you recommended for our item selection, and added evidence that IRT assumptions are violated in our data.**


Broadly, we see IRT and G-theory as complementary rather than competing. IRT is the tool when the question is about specific, conditional estimates of models (e.g., model capability given item properties) or items, (e.g., which are miscalibrated or uninformative at a given ability level). One use of IRT is that it estimates specific and interpretable item properties: the label errors documented by Land & Bikel (2026) and Truong et al. (2025, cited) are a concrete generator of the $\sigma^2_{MI,e}$ that suppresses reliability. It offers no simple route, however, when the problem lies elsewhere, e.g., in population compression or in grader and prompt facets. G-theory is the tool when the question is about the measurement procedure as a whole, i.e., how much of the observed ranking variation is stable and how a redesign would change it, which decision studies (which require G-theory analysis) make actionable. G-theory also extends beyond rank reliability to absolute reliability, via the dependability coefficient $\Phi$ (Eq. 35). The two can also be combined: where the IRT assumptions hold, IRT-derived item parameters can serve as the selection criterion inside a G-theory design, as we show for 2PL discrimination and Mokken scaling in Figs. 5-7. One caveat is that the 4PL item-parameter sets used by Zhou et al. (2025) and Land & Bikel (2026) are not fully identifiable (see Holland, 1990, “The Dutch Identity”), which is a reasonable trade for empirical mislabel detection but not a foundation for our estimand. We added this clarification and your two suggested citations to the main text, and an explicit comparison of the IRT and G-theory assumptions to the Appendix:


| IRT assumption | What it requires | Req. by us? | How violations of this assumption are treated in our approach |
|---|---|---|---|
| Unidimensionality | A single latent ability $\theta$ generates item responses | Only for $\lambda_6^\star$ item selection; not required for reliability estimation | Additional dimensions are captured by $\sigma^2_{MI,e}$, which our coefficient penalizes. A multidimensional benchmark would hence have lower reliability but, unlike in the IRT case, would not be an inapplicable case. |
| Local independence | Responses conditionally independent given $\theta$; residual inter-item correlation is a violation | No | Shared residual structure is absorbed into $\sigma^2_{MI,e}$, or reported explicitly if the relevant facet is modeled. |
| Monotonicity and parametric ICF | $P(\text{correct})$ increases in $\theta$, with a specified logistic form | No | Eq. (1) is additive in random effects; no response curve is specified or fitted. |
| Measurement invariance | model estimates, e.g., $a_i, b_i$,  stable across model families and over time | No | Our work helps to test this assumption, i.e., reliability is reported as $\rho(M, I)$, explicitly conditional on the evaluated population (Sec. 3.2). |
| Well-conditioned calibration | Enough models to estimate per-item parameters stably | No | Variance components use the full model-item array; $\lambda_6^\star$ identifiability explicitly rests on solve-graph connectivity (Prop. D.1), not on $M \geq I$. |


In our setup, Eq. (1) is a crossed random-effects decomposition, not a latent-trait model, so fortunately the IRT assumptions are largely not inherited by our reliability estimates. Prior work (Hardy et al., 2026, arXiv:2605.25272) applied confirmatory factor analysis to Open LLM Leaderboard models covering six of our benchmarks, found that the data are not unidimensional, and reported local dependence among items. We added this evidence showing that IRT assumptions are violated in our data to the main paper.


**The exception is item selection via $\lambda_6^\star$**, because its communality interpretation, and the monotonicity result in Thm. D.2, do lean on approximate unidimensionality. We agree that this should be clarified, and revised Sec. 3.3, Sec. 5.2, and App. A to scope that claim to benchmarks with meaningful shared model signal. Within that scope the efficiency results in Fig. 3 hold, and Tab. 1 and Figs. 1-2 are unaffected, since they do not use the assumption.

#### Official Comment, by Authors, Jul 29 2026

**title:** Response, Part 2

**comment:** **2. Benchmark drift. Revision: We clarified the example in the introduction, and added your ideas to future work.**
Our distribution-shift analysis is entirely within-benchmark. We hold the item set fixed and partition the model population at the median sum score (Eqs. 9-10), then re-estimate reliability on each subpopulation. Curator-driven item-pool drift across benchmark generations therefore cannot confound the result, since no cross-generation comparison enters the estimator. We agree the MMLU $\to$ MMLU-Pro $\to$ GPQA framing in the introduction invites the opposite reading, and revised it.

Your interesting question is in some sense the transpose of ours because we ask how reliability changes as the model population shifts under a fixed benchmark, while you ask how it changes as item composition shifts under a fixed population. That is a natural follow-on, since it asks whether harder and broader benchmarks as currently designed actually fix the reliability deficits we surface. We added it to our future work section. Relatedly, on your Q2, we do not assume that a newer benchmark subsumes an older one, as no result in our analysis pools items across benchmarks. We agree that testing this directly would be an interesting follow-up and added it to future work as well.
**3. What makes a good item: we state what our results support and scope the rest to future work.**
This is a great question, and it gets at a crux in measurement science: the link between reliability and validity. While not the core research question here, our results support three points for benchmark developers:
- 'Good' items contribute to the shared signal of the instrument. Better items contribute more model signal than noise.
- Item reliability is population-conditional, so difficulty and discrimination should be re-estimated on a target cohort (Eq. 46). An item informative for an earlier cohort can carry near-zero information for a more capable population.
- Reliability upper-bounds validity, as an unreliable instrument cannot be valid. Our item-selection tools give designers a way to prevent this.
- We further hypothesize that an item's signal is strongly influenced by its validity. Quantifying validity is an open research problem that we leave to future work, while agreeing it is an important and exciting direction, because measurement instruments need to be both valid and reliable to surface meaningful information.


Thank you again for these in-depth questions and comments. They pushed us to be precise about where our assumptions bind and where they do not, which is a distinction our previous submission left implicit, and they helped us make the paper meaningfully stronger. The central contribution is unchanged and now better scoped: ranking reliability is a measurable, population-dependent property of a benchmark-population pairing rather than an intrinsic one, and it can be improved at fixed evaluation cost. We hope these revisions address your concerns, and would welcome any further suggestions you would like us to incorporate.

##### Official Comment, by Reviewer xoyv, Aug 03 2026

**comment:** Thank you for the detailed rebuttal. Your response to the unidimensionality concern was useful. However, I am not yet able to raise my score, for the following reason: 
The same evidence you cite (Hardy et al., arXiv:2605.25272) also reports evidence of local dependence among leaderboard items, undermining uses of benchmarks as measurement instruments under current scoring systems on the same benchmarks you analyze. If items are locally dependent, e.g., clustered by shared domain or template, this independence assumption would not merely affect interpretation (as with unidimensionality), but reliability estimates as well. This could mean that reliability estimates may be overstated, since averaging over more items would not reduce noise as much (as assumed by your model).

I also understand this may not be resolvable within the rebuttal period. I'm not requesting a full sensitivity analysis at this stage. I will keep my score at borderline-accept for now, and remain open to revising it based on any further clarification you're able to provide.

### Official Comment, by Area Chair qEag, Aug 01 2026

**title:** please respond to author's comments

**comment:** Dear Reviewer, please, respond to author's comments. Do they address your concerns? What would make you increase the score? Thank you!

### Official Comment, by Authors, Aug 03 2026

**title:** Local Dependence discussion

**comment:** Thank you so much for engaging in what we find a very valuable discussion! This is an important point, and we agree that local dependence (LD) is a genuine failure mode for benchmarks-as-instruments.

### 1) Clarification: our reliability estimand does *not* require item independence. 
Our core reliability estimate is grounded in crossed random-effects/variance-component decomposition (G-theory). In G-theory, unlike IRT and Classical Test Theory, reliability is the fraction of observed score variance attributable to stable model differences (signal) versus residual model-item interaction and error/noise. Importantly, this does not rely on a psychometric “local independence given a latent trait” assumption, because we are not fitting a latent trait model. We see this precisely as one of the main improvements in our approach over prior methods such as IRT, because that assumption is violated in many benchmarks. 

Put differently: LD is a violation of *IRT’s* conditional-independence assumption, not in G-Theory, which we rely on in this paper. In G-theory it is best viewed as **additional covariance structure in the residual** (here absorbed in the interaction term $\sigma^2_{MI,e}$). If one were to leave that covariance unmodeled (a different modeling choice than ours), then some downstream implications (e.g., how noise scales with test length under naïve resampling) can be misestimated. 

### 2) What LD would change in practice: it can affect *D-study scaling* (Fig 2), not the core reliability estimates (Fig 3A & 6).
We agree with your key concern that if items are dependent in clusters (templates/domains), then the usual “more items ⇒ noise shrinks like 1/I” intuition of a Decision Study (D-study) can break, because the effective sample size can be closer to the number of *independent clusters* than items.

Two clarifications:
- **Our main claims about population-dependence / ceiling-induced reliability erosion remain**: the mechanism is between-model variance compression under capability shift. LD does not remove that mechanism; if anything, it can strengthen the takeaway that a high mean score can coincide with low ranking stability.
- The place LD matters most is when forecasting gains from adding items when constructing “mini-benchmarks.” If dependence is strong, then selecting 200 near-duplicate items won’t buy the same reliability as 200 diverse items. That is why we recommended reporting variance-based reliability and empirical rank stability rather than relying only on D-study scaling.

### 3) Why we don’t expect systematic overstatement of reliability in our reported numbers
Even if LD exists, overstatement is not automatic; it depends on which variance component the dependence inflates. For example:
- If LD manifests as shared difficulty/content that affects all models similarly, it is largely absorbed by item effects, which do not inflate the model signal numerator.
- If LD creates correlated residuals that look like “consistent advantages for certain model families on certain clusters,” that shows up as model-item interaction, which *reduces* reliability (i.e., it is counted as noise for ranking generalization). In our case, these dependencies are absorbed in the interaction term $\sigma^2_{MI,e}$. Thus, they would contribute “noise” to the estimation, decreasing the reliability in the presence of LD, rather than overestimating. 

So the main risk is less “reliability must be too high,” and more: **the theoretical forecast mapping from item count to reliability can be too optimistic if dependence reduces effective test length**.

### 4) Concrete revision we will make
To address your concern directly, we will add to the paper:
1. An explicit limitation: *LD can reduce effective test length*, weakening 1/I scaling and potentially affecting theoretical D-study extrapolations (Fig. 2), thus pointing to empirical results (Fig 6).
2. More explicit recommendation for diagnostic/reporting of reliability-at-length (e.g. Fig 6/3A).  In Fig 6, we show these behaviors directly. For each item selection criteria, we plot individual reliability point estimates at each additional item selected (both loess-smoothed and raw). These trajectories deviate away from the clean theoretical projections displayed in Fig. 2, highlighting the importance of the primary claim of reliability as a measurable property of the benchmark–population pairing.
3. A recommendation extension: recommend modeling an additional “cluster/template” facet when metadata exist (a standard G-theory move; see Brennan, 2001), so LD is represented explicitly rather than treated as iid residual in those scenarios.

We appreciate your push as it strengthens the measurement message. Benchmarks can fail not only by saturating, but also by becoming LD-redundant (many items, few independent degrees of freedom). Our framework is intended to make such failure modes visible and quantifiable, and we’ll revise to state this more explicitly.

#### Official Comment, by Reviewer xoyv, Aug 04 2026

**comment:** Thank you for the active engagement during the rebuttal period. Importantly, the rebuttal provides evidence and rationale to address the concerns in my review. Based on this, I have **increased the Rating to Accept.**
