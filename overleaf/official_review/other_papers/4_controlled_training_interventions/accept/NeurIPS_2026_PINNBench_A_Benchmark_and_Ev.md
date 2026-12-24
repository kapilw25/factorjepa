# PINNBench: A Benchmark and Evaluation Study of Training Policy Selection in Hybrid PINN-Operator Solvers

- Page: https://openreview.net/forum?id=tV0S5T2Cz8
- Venue: NeurIPS 2026 Evaluations and Datasets Track poster
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Suan Lee, Namhyeon Kim, Dongmin Jin

**TLDR:** PINNBench: a 3,545-run benchmark for training-policy selection in hybrid PINN-operator PDE solvers—no policy dominates, accuracy and regret dissociate 77x under L2 routing, and the causal-loss gain comes from extra training, not reweighting.

**abstract:** We introduce PINNBench, a benchmark and evaluation study for training-policy selection in hybrid PINN-operator PDE solvers. Headline evidence uses analytical reference solutions; a 720-run noise $\times$ sparsity sweep and $d=3$ and multi-scale configurations test how far the main effect survives outside that regime, and we make no claim about real-data deployment. PINNBench comprises 3,545 recorded training runs across 13 PDE configurations drawn from 8 equation families, 3–5 training policies per PDE, and 10 seeds per core condition, with seven standardized metrics, Wilcoxon signed-rank tests, paired bootstrap 95% confidence intervals, Cohen's $d$, and Benjamini–Hochberg FDR correction. Baseline evaluation of 5 routing methods and a $2\times2$ stage ablation establish three findings that bear directly on how PDE solvers should be evaluated. (i) No single policy dominates: under PDE residual, hybrid_full wins 7/13, hybrid_no_gate 4/13, pinn_only 2/13. (ii) Accuracy and regret dissociate: under relative $L_2$, the physics-loss heuristic matches Random Forest and Gradient Boosting in top-1 accuracy (5/8 PDEs each)—Ridge regression reaches 75% on this objective and is not matched by the heuristic—but the heuristic suffers mean regret 0.0850 versus 0.0011 for Random Forest—a $77\times$ gap (0.0850/0.0011 at the four decimals of Table 7; $77.6\times$ unrounded). Evaluation by accuracy alone is misleading for PDE policy routing. (iii) Causal-loss effects are stage-mediated, but not through reweighting: after pretraining the causal-calibration stage lowers the PDE residual (+5.9%, 6/9 significant), yet an epoch-matched stage with uniform weights does the same (+6.0%); the causal weights themselves are negligible after pretraining (−0.2%) and harmful without it (−3.9%, 9/9 significant). A leave-one-family-out evaluation shows that the PDE-aware routers' 84.6% leave-one-PDE-out accuracy falls to 61.5–69.2% when a PDE's whole family is held out of training, at or below a training-free physics-loss heuristic (69.2%): part of that accuracy comes from same-family configurations. pinn_only shares the hybrid's reference data, so it isolates architecture, not data regime. All result JSONs, PDE implementations, policy configurations, statistical pipeline, and routing infrastructure are released as open-source artifacts.

**review mode:** Double-blind (default; anonymized submission)

**dataset submission:** This submission includes a dataset.

**croissant file:** /attachment/0dc1435893c1fe8b7f52bab58561fc2e938fed95.json

**dataset URL:** https://huggingface.co/datasets/suanlab/PINNBench

**code URL:** https://github.com/suanlab/PINNBench

**primary area:** ai_4_physical_sciences, generalization

**contribution type:** benchmark_design_and_benchmark_analysis

**lay summary:** Computers can solve the equations behind heat flow, fluid motion and waves faster with help from neural networks, but there are several competing recipes for training such networks, and the choice for a new equation is usually made by trial and error. We built PINNBench, an open record of 3,545 training runs on 13 equation setups, each repeated ten times, so these choices can be compared fairly. Three lessons stand out. No recipe wins everywhere. A rule for picking recipes can be right as often as another yet lose far more accuracy when it is wrong, so counting correct picks alone is misleading. And a popular trick that tells the network to learn earlier moments first helped only because it added training time; the trick itself did not help. All runs, code and analysis are public, so others can check our results and test new ideas.

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Accept (poster)

**metareview:** This paper introduces PINNBench, a benchmark across 1539 runs for training policy selection for PDE solvers. Unlike related work, the paper is explicit about it's scope: it's about policy selection and not comparing architectures. Findings from the paper show that there's no single "winner" policy across PDEs, depending on routing, accuracy and regret might not be associated (a critical insight, as noted by one reviewer) and causal loss is effective when combined with pretraining. 

Reviewers find the paper well formulated, and explicit about what it is and is not trying to do. The diversity of use cases and the statistical rigor considered allows for a very strong benchmark. The work is also complementary to other architecture-oriented benchmarks in the wild. Overall this paper is a good fit for the ED track. 

There are a few concerns which would be worth addressing by the authors (noted across multiple reviews)

1. The work is in an idealized setting: clean data and exact solutions. Both of these are almost never met in real life. How might the authors address how performance on this benchmark generalizes to real world use cases? 

2. Reviewer bLHR notes that the methodology is skewed towards 1D cases and a couple of 2D cases. Are there higher dimensional cases that the authors may consider?

3. The paper's written quality can be improved. Please refer to the detailed reviews for explicit guidance.

[final metareview]
The broad points made in the original metareview stand. Some of the writing can and should be improved by the final submission. The authors point the deliberate reason to pick 1D cases. While this is still a weakness of the paper, it does not warrant a rejection per this metareviewer.

**final justification:** see metareview

## Meta Review, by Area Chair 9ccF, Jul 18 2026

**metareview:** This paper introduces PINNBench, a benchmark across 1539 runs for training policy selection for PDE solvers. Unlike related work, the paper is explicit about it's scope: it's about policy selection and not comparing architectures. Findings from the paper show that there's no single "winner" policy across PDEs, depending on routing, accuracy and regret might not be associated (a critical insight, as noted by one reviewer) and causal loss is effective when combined with pretraining. 

Reviewers find the paper well formulated, and explicit about what it is and is not trying to do. The diversity of use cases and the statistical rigor considered allows for a very strong benchmark. The work is also complementary to other architecture-oriented benchmarks in the wild. Overall this paper is a good fit for the ED track. 

There are a few concerns which would be worth addressing by the authors (noted across multiple reviews)

1. The work is in an idealized setting: clean data and exact solutions. Both of these are almost never met in real life. How might the authors address how performance on this benchmark generalizes to real world use cases? 

2. Reviewer bLHR notes that the methodology is skewed towards 1D cases and a couple of 2D cases. Are there higher dimensional cases that the authors may consider?

3. The paper's written quality can be improved. Please refer to the detailed reviews for explicit guidance.

[final metareview]
The broad points made in the original metareview stand. Some of the writing can and should be improved by the final submission. The authors point the deliberate reason to pick 1D cases. While this is still a weakness of the paper, it does not warrant a rejection per this metareviewer.

**final justification:** see metareview

## Official Review, by Reviewer bLHR, Jun 25 2026

**title:** Review of PINNBENCH: A Benchmark for Training Policy Selection

**summary:** The paper introduces PINNBENCH, a benchmark designed to evaluate training-policy selection (e.g., PINN-only, hybrid with/without gating) in hybrid PINN-operator PDE solvers. It evaluates 5 routing methods over 13 PDE configurations across 8 equation families. Key evaluative claims include: (1) evaluating PDE solvers by accuracy alone is misleading due to a massive 77× dissociation between top-1 accuracy and mean regret; (2) causal-loss effectiveness is heavily dependent on the presence of pretraining; and (3) effective PDE routing can generalize across families without memorizing specific PDE identities via a leave-one-PDE-family-out (LOPO-F) protocol.

**contribution type check:** Yes

**strengths:** Quality & Rigor: The experimental design and statistical pipeline are exceptionally rigorous. The authors test 10 seeds per condition and apply strict statistical hygiene, including exact Wilcoxon signed-rank tests, paired bootstrap 95% confidence intervals, and Benjamini–Hochberg FDR correction across 1,539 recorded runs.

Significance: The discovery of the accuracy-regret dissociation (where two routers have identical 62% top-1 accuracy but differ by 77× in realized error) is a critical insight. This observation exposes a severe limitation in how the scientific machine learning community currently evaluates policy routing, fulfilling the E&D track's mandate to advance evaluation methodologies.

Originality: The benchmark shifts focus from simple architecture comparison to training-policy selection. Furthermore, the leave-one-PDE-family-out (LOPO-F) evaluation is a highly original and stringent way to prove that PDE-aware routing does not merely memorize PDE identities.

Clarity: The paper is exceptionally transparent about its scope, dedicating explicit sections to outline exactly what the benchmark does not cover.

**weaknesses:** Heavily Skewed Towards Low-Dimensionality: The benchmark suite is overwhelmingly restricted to 1D problems. 11 out of the 13 PDE configurations are 1D, with only Wave2D and Navier-Stokes representing 2D cases. High-dimensional (d≥3), multi-scale, and coupled PDEs are entirely untested, making it difficult to trust these routing heuristics for complex, real-world physics problems.

Strictly Synthetic, Exact-Solution Regime: The entire benchmark operates under the assumption of a synthetic exact-solution regime with readily available pretraining data . It makes no attempt to evaluate the policies in noisy, sparse-measurement, or real-world data regimes, critically limiting the benchmark's immediate applicability to practical engineering workflows.

Weak Baseline Integration: External state-of-the-art hybrid methods (such as HyPINO and causal PINN) are only used for "contextual probes" rather than broad reproduction. Only the internal PINO implementation is used as a direct same-pipeline baseline, weakening the benchmark's comparative power against modern architectures.

Failure Modes of Proposed Heuristics: The diagnostic regret heuristic proposed by the authors has explicit and universal failure modes. It fails entirely at k=20 and on shock dynamics (e.g., Burgers1D), limiting its reliability as a general diagnostic tool.

Editing Oversights and Lack of Polish: The authors failed to properly proofread their manuscript before submission. They inadvertently left an internal drafting placeholder reading "[HUMAN ACTION: generate the actual report and replace this placeholder before submission.]" in the validation report section of Appendix L.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The authors provide an anonymous repository containing all code, model configs, training histories, and statistical scripts. They detail exact hardware requirements (4×NVIDIA TITAN Xp) and runtime constraints.

**dataset assessment:** Yes

**dataset comments:** The artifacts and JSONs are hosted properly via a Hugging Face dataset. The authors correctly provided a croissant.json file authored using the NeurIPS RAI metadata editor. It passes all structural and technical compliance checks, with required RAI fields populated and an Apache-2.0 license.

**limitations:** Yes. The authors are extremely forthcoming about the limitations of their work, explicitly enumerating five major limitations in Section 8 (e.g., synthetic regime, 1D dominance, small policy library).

**questions:** 1. Dimensionality: Given that 11 of the 13 configurations are 1D, do you have any preliminary evidence indicating whether the 77× accuracy-regret dissociation holds for high-dimensional PDE environments?
2. OOD Degradation: The paper establishes that hybridization results in worse proportional OOD degradation than pinn_only. Given this, in what practical deployment scenarios would you actually recommend a hybrid approach if OOD brittleness is virtually guaranteed?
3. Heuristic Failure: Could you elaborate on why the diagnostic regret heuristic systematically fails at k=20? Are there plans to develop a more robust heuristic that doesn't produce NaN values at lower epoch checks?
4. Baseline Depth: Why were external baselines like HyPINO strictly limited to contextual probes rather than fully integrated into the 1,539-run pipeline, especially considering they are state-of-the-art?

**rating:** 4

**confidence:** 4

**paper formatting concerns:** As noted in the Weaknesses section, there is a placeholder left in the Validation Report section of Appendix L reading: [HUMAN ACTION: generate the actual report and replace this placeholder before submission.]. While not a strict formatting violation, it is a significant proofreading oversight that bypasses the final submission checks.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** This paper is good-written and tackles an area that lacks evaluation. The rebuttal is solid and answered all the questions clearly. However, whether the authors can include 2D and 3D samples in the evaluation after the rebuttal is not guaranteed. Therefore, I would remain my rating for a 4.

### Rebuttal, by Authors, Jul 26 2026

**rebuttal:** Thank you for the thorough review; the specificity is genuinely useful. We go through the points below, and to be clear up front, nothing in the submission is being changed during the response period.

The Appendix L placeholder was an editing slip on our side, and we apologize for it. The report it should contain is generated by the `verify_claims.py` script that ships with the submission, and every headline claim recomputes from the released JSONs. We will drop the generated report in place of the placeholder in the final version; no claim in the main text ever relied on that missing paragraph.

On the synthetic-regime worry, which the meta-review also raises: during the discussion window we ran a noise experiment. With relative Gaussian noise up to σ = 0.2 on the Stage-1 reference (Heat1D, ten seeds), the pretraining advantage holds at roughly eight to one, with-pretraining error rising only from 0.113 to 0.123 while the no-pretrain branch sits near 0.97. So the main effect is not a clean-data artifact. And the reason we work with exact solutions at all is that regret needs an oracle to be defined; the clean regime is what makes the central analysis possible. We will bring this into the final version and extend it toward sparse data.

On dimensionality, the 1D focus is a deliberate control: fixing dimensionality, geometry, and boundary type is what lets training policy be the only thing that varies. The suite is not purely 1D either, since Wave2D and Navier-Stokes 2D are in it and the same effects show up there (on Wave2D the in-domain hybrid advantage is 41%, see below). As for whether the 77× dissociation carries to d ≥ 3, we have not run it and will not claim it, but the mechanism behind it, accuracy as a hit and regret as the severity of a miss, has nothing dimension-specific about it, so we would be surprised if it disappeared. We will report the 2D-only routing regret on its own and commit to a Wave3D / coupled extension, which the harness is built to accept.

On baselines: pulling external architectures like HyPINO into the full 1,539-run grid would mix architecture and policy together and undo the control that makes the statistics clean, which is why we used them as contextual probes. That said, HyPINO is compared on the same metric through a target-PINN adaptation run (3 seeds) already in our artifacts: relative L2 of 0.0115 on Heat1D and 0.0043 on AdvDiff1D, but at 161 to 922 seconds per PDE, which is 3–15× our per-run cost. Crossing that with every policy and seed would be both confounded and very expensive; we will surface these matched-metric numbers more prominently in the final version.

The k = 20 behavior is worth explaining carefully, because the NaN is misleading. The bound itself is well-defined at k = 20 (the probe-vs-final rank correlation is around 0.90 there); what is missing is the observed regret to compare it against. Our routing-selector evaluation was only run at windows k ∈ {10, 50, 100}, so at k = 20 there is simply no measured regret, the check has nothing to validate against, and it returns NaN, which then counts as "not valid". We will add the k = 20 fold and report whether the bound holds once the observed side exists, and have the check return an explicit "not evaluated" value rather than NaN. This is a separate matter from the real failure on shocks: at k = 10, Burgers1D and Burgers1D-lowν genuinely violate the bound (observed regret 0.091 and 0.110 against bounds of 0.069 and 0.026), because a shock breaks the smooth-early-dynamics assumption the heuristic leans on. We would rather keep that failure visible, since knowing where a cheap diagnostic breaks is part of what the benchmark is for, and our advice is explicit: stay in {10, 50, 100} and use the learned router on shock problems.

Last, on when a hybrid is actually worth using given the OOD story. The degradation is proportional, not absolute. On the Wave2D IC-shift study (five seeds), hybrid_full starts 41% ahead in-domain (0.419 vs 0.706) and closes to a near-tie under shift (0.791 vs 0.804), but it never ends up worse than pinn_only. So the case for a hybrid is any setting at or near the training regime, which is the common engineering situation of solving the same family repeatedly under fixed geometry and parameters: you get a large in-domain gain and, in our data, no OOD penalty for it. We will write this up as an explicit decision rule.

## Official Review, by Reviewer kJtY, Jun 25 2026

**title:** PINNBench, a benchmark and evaluation study of policy selection

**summary:** The paper introduces PINNBench, a benchmark and evaluation study focused on training-policy selection for hybrid PINN–operator PDE solvers. It is explicitly framed as an ED‑track evaluation contribution, not a new architecture. The benchmark spans 13 PDE configurations from 8 equation families (diffusion, advection, Burgers with varying viscosity, KdV, Allen-Cahn, reaction-diffusion, 2D Navier-Stokes, 2D Wave) with 3-5 training policies per PDE and 10 seeds per condition, yielding 1,539 runs. The hybrid architecture combines a PINN backbone with an operator branch, gated by a learned causal gate; training is in three stages: operator pretraining, physics refinement, and causal calibration, with multiple policy variants. 

The main findings are: (i) no single training policy dominates across PDEs; (ii) accuracy and regret can strongly dissociate for routing (a physics-loss heuristic and a Random Forest router have equal top‑1 accuracy but hugely different regret); and (iii) causal loss effectiveness is stage-mediated -- it helps when combined with pretraining but mostly harms when stage 1 is skipped.

**contribution type check:** Yes

**strengths:** * The paper is explicit about being an evaluation contribution: it does not propose a new solver but instead studies how to choose training policies and how to evaluate that choice, complementing architecture-centric benchmarks like PINNacle and PDEBench.
* I like the strong statistical methodology: Using 10 seeds per condition, Wilcoxon signed-rank, paired bootstrap CIs, Cohen’s d, and BH-FDR correction is a real strength; many ML benchmarks rely on much weaker statistical treatment.
* Well-controlled PDE suite design, with diverse but manageable settings. The design holds carefully many factors fixed so that training policy and routing are the main axes of variation. 
* Concrete non-trivial finding. The usual observation "no single policy dominates" is quantified in this paper: the different policies win different subsets of PDEs. Furthermore, the accuracy vs. regret dissociation is an important ED-style insight: evaluating accuracy on its own is misleading.
* Open discussion of findings and limitations.

**weaknesses:** * The paper explicitly states that all evidence is in a synthetic exact-solution regime. This is honest, but it means that conclusions about routing, regret, and causal loss are conditional on clean analytic references; their behavior under measurement noise, discretization error, or real boundary data remains unknown.
* The PDE configurations are mostly only 1D, but many important PDE applications involve higher-dimensional settings, multi-physics, and complex geometries. I suggest the authors to add a short discussion how they expect theses findings to change / generalize in more realistic regimes. Which aspects might be robust?
* Some terms like "regret" or "probe-then-commit routing" may be unfamiliar to some ED readers. Please define regret and how to interprete regret vs accuracy in routing decisions.
* The paper is very condensed and written more in a bullet-list fashion than in full text. With that it is faster to browse, but harder to read. A characteristic observation is that the caption of table 4 is the second longest section of text after the abstract.
* The font size in some figures, in particular in Fig.3, is too small.

**ethical concerns:** No or very minor ethics concerns only

**ethical comments:** It is about simulation data.

**reproducibility:** Partly

**reproducibility comments:** I was able to download the repository. Following the instructions I failed on a recent Ubuntu system during

    pip install -e .[dev]

with

     File "<frozen importlib._bootstrap>", line 1387, in _gcd_import
     File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
     File "<frozen importlib._bootstrap>", line 1310, in _find_and_load_unlocked
     File "<frozen importlib._bootstrap>", line 488, in _call_with_frames_removed
     File "<frozen importlib._bootstrap>", line 1387, in _gcd_import
     File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
     File "<frozen importlib._bootstrap>", line 1324, in _find_and_load_unlocked
    ModuleNotFoundError: No module named 'setuptools.backends'

Fast bug fixing discovery via search and stackoverflow did not help.
Apart from that, the instructions seem to be sufficient.

**dataset assessment:** Yes

**dataset comments:** easy to reproduce and download

**limitations:** Limitations are well-discussed; two remaining suggestions are listed in weaknesses

**questions:** * The benchmark and analysis are rich, but the practical guidance for users is somewhat implicit. Could you add a short section summarizing concrete rules-of-thumb for selecting training policies (and using causal loss) based on your findings

**rating:** 5

**confidence:** 4

**paper formatting concerns:** none

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** My concerns have been addressed in the rebuttal, and I would stay with my evaluation of 5.

### Rebuttal, by Authors, Jul 26 2026

**rebuttal:** Thank you for the positive assessment, and especially for the exact traceback, which made the install problem trivial to locate.

The culprit is one line in `pyproject.toml`: the build backend is set to a module that does not exist (`setuptools.backends._legacy:_Backend`), and that is what produces your `ModuleNotFoundError: No module named 'setuptools.backends'`. The correct line is

`build-backend = "setuptools.build_meta"`

On a clean Ubuntu 22.04 / Python 3.12 venv we checked that this single edit is enough: `pip install -e .[dev]` then succeeds and `make test` reports 390 passed, 1 xfailed (the FNO/MKL-FFT case we already flag as environment-specific). The response-period rules mean we are not editing the submitted artifact right now, but since it is a one-line change you can reproduce it locally in seconds, and it will be in the final version. It is purely a packaging issue and does not touch any of the 1,539 runs or any reported number. As a side note, the `verify_claims.py` script already in the submission recomputes the headline figures straight from the released JSONs with no model calls (77.27× = 0.0850/0.0011, nested router 84.6%, full RF+PDE 61.5%, Stage-2 saving 60%, regret bound 33/52, family-macro 81.2%).

On the terminology: top-1 accuracy just asks whether the router picked the oracle-best policy for a given PDE, a hit-or-miss count. Regret asks how much you actually lose when it misses, measured as the (chosen minus best) relative-L2 gap and averaged over PDEs. The reason two routers can share 62% accuracy but sit 77× apart in regret is that the physics-loss heuristic tends to fail badly when it fails, committing to a policy far from optimal, whereas the learned router's misses are usually near-ties. That gap is the whole argument for not scoring routers on accuracy alone, and we will add this definition plus a worked example to the final version.

We will also add the short "how to actually use this" box you asked for:
1. Score routers by regret, not top-1 accuracy.
2. If pretraining data is available, use hybrid_full with causal loss (it helps on 7/9 PDEs, +5.9% on average; a noise probe we ran during the discussion also shows it holds up to 20% reference noise, 0.113→0.123 while the no-pretrain branch stays near 0.97).
3. If pretraining is not possible, drop plain causal loss (it hurts on 5/9, −4.2%) and use the adaptive-ε schedule instead. A budget sweep we ran shows even 50 pretraining epochs is enough to flip causal loss from harmful to helpful (+1.0 to +1.3% across three PDEs).
4. When routing a new PDE, probe at k ∈ {10, 50, 100}; on shock-dominated PDEs like Burgers, trust the learned router rather than the heuristic (regret 0.0011 vs 0.085).
5. Count on hybridization for in-domain gains, not out-of-domain.

On presentation, we agree. The final version will turn the bullet-heavy results passages into prose, pull the Table 4 caption back into the body, and bump up the font in Figure 3 (we are going through all the figures for legibility). Thanks for pointing to the specific spots.

#### Official Comment, by Reviewer kJtY, Aug 01 2026

**comment:** I thank the authors for their reply, clarifications, and the fix to the install script. 
No further questions on my side.

## Official Review, by Reviewer NMHK, Jun 26 2026

**title:** A Benchmark and Evaluation Study of Training Policy Selection

**summary:** PINNBench benchmarks training-policy selection within a fixed family of hybrid physics-informed neural network and neural operator solvers.  It comprises 1,539 runs across 13 PDE configurations drawn from 8 equation families, with 3 to 5 training policies evaluated per PDE and 10 independent seeds per condition. Additionally, seven performance metrics are reported.

**contribution type check:** Yes

**strengths:** The benchmark dataset is thorough, and authors' distinction between accuracy and regret as evaluation criteria is genuinely important and under-appreciated in the PDE solver community.

**weaknesses:** The main limitation of the dataset is that it is confined to an exact-solution regime. All reported results are conditioned upon analytical reference solutions and Stage-1 supervised training data, a constraint the authors themselves acknowledge explicitly.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Partly

**reproducibility comments:** No code is present at the time of the review.

**dataset assessment:** Partly

**dataset comments:** The dataset is available via HuggingFace with some metadata missing.

**limitations:** Researchers working in this domain depend on noisy data, incomplete boundary data, or severe data sparsity, and there is no guarantee that the policy rankings and interaction effects documented here would remain stable under such conditions. The authors should address how well the benchmark's conclusions generalise beyond the idealised exact-solution setting.

**questions:** What is the cost of running the 1,539-run benchmark for a new PDE family?
What would be further required to evaluate the performance of real noisy data compared to the synthetic datasts?

**rating:** 4

**confidence:** 4

**paper formatting concerns:** None

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** I am satisfied with both the research quality of the work and the authors' responses, and I will maintain my score.

### Rebuttal, by Authors, Jul 26 2026

**rebuttal:** Thanks for the careful read, and in particular for singling out the accuracy/regret distinction; that separation is really the point we were trying to make, so it is good to see it land. You raised two things we can speak to directly: how the results behave away from clean data, and what it costs to extend the benchmark. Neither requires us to touch the submitted artifacts.

On the noise question, we used the discussion window to run one more experiment. We take the Stage-1 reference signal, add relative Gaussian noise at σ = 0, 0.01, 0.05, 0.1, 0.2 on Heat1D, and compare the full pretrained pipeline against the no-pretrain branch, ten seeds each. Relative L2 (mean ± std):

| σ | with pretraining | no pretraining |
|---|---|---|
| 0.00 | 0.113 ± 0.015 | 0.982 ± 0.039 |
| 0.05 | 0.121 ± 0.023 | 0.974 ± 0.056 |
| 0.10 | 0.122 ± 0.023 | 0.974 ± 0.056 |
| 0.20 | 0.123 ± 0.023 | 0.974 ± 0.056 |

Even though the pretraining stage now consumes a corrupted reference, its error barely moves (0.113 to 0.123, about 9%) and it stays roughly eight times more accurate than the no-pretrain branch at every noise level, including 20% corruption. In other words the "pretraining dominates" result is not something that only holds when the data is perfectly clean. We will fold this into the final version and push it further toward sparse measurements. It is also worth saying why we started from exact solutions in the first place: regret is defined against an oracle-best policy, and without a reference there is no oracle, so the clean regime is what makes the regret analysis possible at all.

On cost: a new equation family is 3–5 policies times 10 seeds, so 30–50 runs. In our logs a single 1D run is roughly 6–51 s on one TITAN Xp (about 6.6 s at a 50-epoch pretraining budget, about 37 s for a full AdvDiff1D pipeline), which puts a new 1D family at tens of GPU-minutes to a couple of GPU-hours. Practically, adding a PDE means writing a `PDEProblem` subclass and registering its descriptors; the seed and policy sweep is automated. We will include this cost table in the final version.

For genuinely noisy or sparse field data, where an oracle is not available, the physics residual (already one of our seven metrics) can stand in as a regret surrogate, and the noise result above suggests the pretraining signal survives reference corruption reasonably well. We will spell this out in the Limitations.

Finally, the install problem: it comes down to a single wrong line, which we detail in our reply to the reviewer who sent the traceback. We confirmed locally that the one-line change clears it and the test suite passes. Following the no-revision rule we are leaving the submitted artifact untouched for now and will apply that change, and finish the remaining dataset-card fields, in the final version.
