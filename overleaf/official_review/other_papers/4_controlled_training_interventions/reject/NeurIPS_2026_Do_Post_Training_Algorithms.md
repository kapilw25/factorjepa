# Do Post-Training Algorithms Actually Differ on Mathematical Reasoning at Scale?

- Page: https://openreview.net/forum?id=EFTtSR0qnk
- Venue: Submitted to NeurIPS 2026 Evaluations and Datasets Track
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Xiaoyi Li, Dongming Shen, Huapeng Zhou, Mu Li, Alex Smola

**TLDR:** A systematical comparison over almost all popular RL algorithms with very interesting findings.

**abstract:** Practitioners routinely benchmark post-training algorithms at small scale, then
deploy the winner at large scale. We frame the question as a scaling-law study of
post-training algorithms—measuring how algorithm rankings evolve as a function
of model size—and show this practice is anti-predictive for mathematical reasoning:
rankings invert as models grow. In a controlled study spanning∼350 training runs
across two model families (Qwen 2.5 0.5B–14B, Gemma 3 1B–12B), 8 algorithms,
and 20 DPO variants with up to N=5 seeds, we find three results. (1) Rankings
invert with scale: at ≤1.5B, Self-Play RFT (SP-RFT) is the strongest offline
method; at 7B+, SP-RFT collapses to worst while DPO leads (p < 0.001). The
inversion replicates in Gemma 3 and persists at Qwen 14B. (2) Initialization
dominates algorithm choice: switching Instruct→Base compresses the spread
3–15×. (3) Apparent differences have two regimes: format compliance at small
scale, architecture-specific reasoning at large scale. Together, these findings imply
that small-scale algorithm selection is unreliable for mathematical reasoning, and
practitioners should validate at deployment scale.

**review mode:** Double-blind (default; anonymized submission)

**dataset submission:** This submission includes a dataset.

**croissant file:** /attachment/e2a49fb8990e76d6f4f84a41d4b90c35e1333f1e.json

**dataset URL:** https://huggingface.co/datasets/warlockee/oxrl-nips-2026

**code URL:** https://github.com/warlockee/oxRL/tree/main

**primary area:** LLMs

**contribution type:** evaluation_tools_frameworks_and_infrastructure

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Reject

**metareview:** The paper asks whether rankings of post-training algorithms for mathematical reasoning transfer across model scale. Across Qwen2.5 and Gemma3, SP-RFT performs best at small scale while DPO-like methods dominate at larger scales, a pattern the authors attribute to initialization and format compliance rather than reasoning. This is an important question, and the study is extensive (many runs, algorithms, DPO variants, seeds) with useful controls like Base-vs-Instruct and fixed-dataset comparisons.

The paper, however, over-claims relative to its evidence. The core story centers on GSM8K, possibly saturated and formatting-sensitive; the format-compliance explanation lacks direct support such as error rates or item-level breakdowns. Cross-architecture evidence spans only two families, with MATH suggesting architecture-specific behavior, and the largest scale studied is modest for the paper's framing. The fixed-dataset control addresses only one direction of the data-quality confound, and the LoRA/full-finetuning split shifts across scales without adequate ablation.

A rebuttal may like to temper generality claims, substantiate format compliance, address saturation and extraction effects, clarify architecture reversals, resolve confounds, and fix presentation issues like inconsistent scale claims and missing entries. The paper needs the correct NeurIPS 2026 template.

Final meta-review update:
The authors responded constructively to several concerns and these responses partially reduce them about experimental validity and presentation. The reviewer discussion, however, leaves important issues unresolved like newer Qwen3 results appear to bypass the reported inversion, weakening the practical generality of the central claim; the GRPO/on-policy rollout argument remains under-analyzed. Overall, while the rebuttal improved the paper, the remaining limitations still make the empirical claim insufficiently convincing.

**final justification:** please see meta-review update.

## Meta Review, by Area Chair uJDV, Jul 22 2026

**metareview:** The paper asks whether rankings of post-training algorithms for mathematical reasoning transfer across model scale. Across Qwen2.5 and Gemma3, SP-RFT performs best at small scale while DPO-like methods dominate at larger scales, a pattern the authors attribute to initialization and format compliance rather than reasoning. This is an important question, and the study is extensive (many runs, algorithms, DPO variants, seeds) with useful controls like Base-vs-Instruct and fixed-dataset comparisons.

The paper, however, over-claims relative to its evidence. The core story centers on GSM8K, possibly saturated and formatting-sensitive; the format-compliance explanation lacks direct support such as error rates or item-level breakdowns. Cross-architecture evidence spans only two families, with MATH suggesting architecture-specific behavior, and the largest scale studied is modest for the paper's framing. The fixed-dataset control addresses only one direction of the data-quality confound, and the LoRA/full-finetuning split shifts across scales without adequate ablation.

A rebuttal may like to temper generality claims, substantiate format compliance, address saturation and extraction effects, clarify architecture reversals, resolve confounds, and fix presentation issues like inconsistent scale claims and missing entries. The paper needs the correct NeurIPS 2026 template.

Final meta-review update:
The authors responded constructively to several concerns and these responses partially reduce them about experimental validity and presentation. The reviewer discussion, however, leaves important issues unresolved like newer Qwen3 results appear to bypass the reported inversion, weakening the practical generality of the central claim; the GRPO/on-policy rollout argument remains under-analyzed. Overall, while the rebuttal improved the paper, the remaining limitations still make the empirical claim insufficiently convincing.

**final justification:** please see meta-review update.

## Official Review, by Reviewer 4h1s, Jun 16 2026

**title:** 1

**summary:** This paper investigates whether post-training algorithm rankings for mathematical reasoning are stable across model scales. Through approximately 350 training runs spanning Qwen 2.5 (0.5B-14B) and Gemma 3 (1B-12B) with 8 algorithms and 20 DPO variants, the authors demonstrate three findings: (1) algorithm rankings invert with scale (SP-RFT dominates at small scale but DPO dominates at 7B+), (2) initialization (Base vs. Instruct) explains most inter-algorithm variance, and (3) small-scale differences primarily reflect format compliance rather than reasoning ability. The paper presents a well-controlled empirical study with proper statistical testing (Welch's t-tests, Bonferroni correction, N=5 seeds at key scales).

**contribution type check:** Yes

**strengths:** 1. Well-designed controls. The fixed-dataset control (training 1.5B on 14B self-play data) and gold-data SFT control (MetaMathQA) systematically rule out confounds that would otherwise undermine the central claims. The Base-vs-Instruct ablation provides a mechanistic lens.

2. Honest scope qualification. The authors explicitly state that the inversion is task-specific to mathematical reasoning and do not overclaim generality to instruction following or safety. The caveat about MC-format general benchmarks (Section 4.4) is appropriately placed.

3. Practical relevance. The finding that small-scale benchmarking can be anti-predictive is directly actionable for practitioners. The recommendation hierarchy (Section 4.6) is concrete.

4. Cross-architecture validation. Replicating the inversion pattern on Gemma 3 (1B-12B) in addition to Qwen 2.5 strengthens the claim beyond a single model family.

**weaknesses:** ### Key Weaknesses

1. **Narrow task domain limits generalizability.** Despite the paper's careful scope qualifications, the findings are established only on GSM8K and MATH. The absence of generative instruction-following benchmarks (AlpacaEval, MT-Bench) leaves the most practically important question unanswered: do rankings also invert on the tasks where post-training matters most for deployment?

2. **Confound between scale and LoRA/full-FT.** While Appendix D provides a 7B factorial showing the inversion holds under both regimes, this ablation uses only a single seed. The primary comparison mixes full FT (<=3B) and LoRA (>=7B), which complicates attribution. A multi-seed factorial at 7B would strengthen confidence.

3. **Limited hyperparameter exploration for DPO variants.** The 20-variant sweep uses shared hyperparameters (beta=0.1, LR=1e-6). The paper acknowledges this but draws strong conclusions ("variants are unresolvable") from an experimental design that systematically disadvantages methods designed for different hyperparameter regimes.

---

### Major Comments

**M1. Generative benchmark gap.** The paper establishes that on MC-format general benchmarks (ARC-C, HellaSwag, WinoGrande), algorithms differ by <1.2 pp. However, these benchmarks evaluate log-likelihood ranking, not generation quality. Since post-training primarily alters the generative distribution, the absence of AlpacaEval or MT-Bench results leaves the paper's scope incomplete. The authors should either add at least one generative instruction-following benchmark or more prominently discuss this as a limitation throughout the paper (not just in Section 4.4 and the Conclusion).

**M2. Data quality confound not fully resolved.** The fixed-dataset control trains 1.5B on 14B data, confirming the ranking at 1.5B. However, the reverse experiment (training 7B on 1.5B data) is absent. If the inversion at 7B partially depends on access to high-quality 7B self-play data, the fixed-dataset control only addresses half the confound. The authors should discuss whether training 7B on low-quality data might restore the SP-RFT advantage.

**M3. Single-seed ablations at critical junctions.** The LoRA factorial (Appendix D) at 7B uses single seeds for full-FT runs. Given that the paper establishes SimPO has sigma=1.79 at 7B, single-seed comparisons in ablation conditions are insufficient. The authors should either add seeds or acknowledge this as a limitation with appropriate uncertainty bounds.

**M4. Mechanistic explanation remains speculative.** The Discussion (Section 5) offers a conjecture about why rankings invert (RFT ceiling effect, contrastive signal advantage at scale), but this remains a post-hoc narrative. The gold-data SFT control partially supports it, but the paper would benefit from more direct evidence (e.g., analysis of solution diversity, gradient norms, or loss landscape properties at different scales).

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Partly

**dataset assessment:** Yes

**limitations:** yes

**questions:** 1. Have you considered whether the ranking inversion depends on the specific prompt format used for GSM8K evaluation? Different chat templates between Qwen and Gemma could interact differently with post-training algorithms.

2. For the Gemma 3 experiments at 12B, LoRA is used "matching the Qwen 7B setup." Was the LoRA rank (r=16) also validated as appropriate for Gemma 12B, or was it simply inherited?

3. The paper shows that at Qwen 14B MATH, SimPO dominates (+13 pp over DPO), while at Gemma 12B MATH, DPO dominates (+17 pp over SimPO). Is there any hypothesis for this architecture-dependent reversal beyond "loss functions interact with architecture-specific representations"?

4. Does the self-play data generation process produce different pass-rate distributions at different scales? If so, the effective dataset composition (ratio of easy-to-hard problems with correct solutions) could differ across scales, creating a confound separate from model capacity.

**rating:** 4

**confidence:** 4

**paper formatting concerns:** No

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

### Rebuttal, by Authors, Jul 28 2026

**rebuttal:** We thank the reviewer for a careful and constructive review — the summary is precise, and we especially appreciate the recognition of the control design and honest scoping. Below we address each point; three of the four major comments are answered with **new experiments run during the discussion period**. All numbers (per-seed) are verifiable in the anonymized artifact repository: https://anonymous.4open.science/r/nips-dnb-artifact-2026-883E (`results/RESULTS_SUMMARY.md`; raw eval JSONs in `results/`; frozen configs in `release/configs/`) — this also addresses the Reproducibility: Partly assessment.

**M1 — Generative benchmark gap.** We agree, and we took both actions the reviewer proposed. (a) *A generative datapoint*: we evaluated the released 7B full-FT checkpoints on **IFEval** — generative instruction following with rule-based (judge-free) verification. Prompt-level strict accuracy: base 73.01, DPO 71.53, SP-RFT 70.24, SimPO 69.87 — a ≤1.7 pp spread among trained models with no inversion, plus a small uniform cost of math-specialization vs base (≈1.5–2.8 pp). This extends the task-specificity finding beyond multiple-choice log-likelihood benchmarks to a generative instruction-following benchmark: the large, scale-dependent divergences we report are confined to mathematical reasoning. (b) *Prominence*: the revision now states the generative-benchmark limitation in the abstract and introduction, not only §4.4 and the Conclusion. AlpacaEval/MT-Bench require LLM-judge infrastructure we could not stand up within the discussion window; we commit to at least one judge-based benchmark for the camera-ready.

**M2 — The reverse fixed-dataset control.** An excellent gap; we ran it: **Qwen-7B trained on 1.5B-generated (low-quality, abundant) self-play data**, SP-RFT vs DPO, 3 seeds each, full-FT protocol (GSM8K 8-shot strict-match):

| 7B learner trained on | SP-RFT | DPO |
|---|---|---|
| own (7B) data | 79.35 ± 0.77 | **83.85 ± 0.85** |
| 1.5B-teacher data | 82.26 ± 0.68 | 81.68 ± 0.98 |

The reviewer's hypothesis is **partially confirmed, and we report it as a refinement**: on abundant weak-teacher data (6,614 pairs vs 1,848 from the 7B's own saturated self-play), SP-RFT rises to statistical parity with DPO — data composition does modulate the 7B gap. However, the inversion is not restored (no SP-RFT advantage emerges), and the best 7B configuration remains DPO-on-own-data. The revision will state the sharpened conclusion: the 7B inversion is jointly driven by scale and the self-play data regime — SP-RFT's collapse on own-data is the RFT ceiling made visible (pass-rate table below), while DPO's lead is robust to data source but not amplified by it. Together with the forward control, the 1.5B teacher sweep (SP-RFT ≥ DPO at every teacher scale), and the gold-data control, both directions of the data-quality axis are now covered.

**M3 — Single-seed ablations.** We added seeds 123/456 to all three 7B full-FT factorial cells. At N=3: DPO 83.85 ± 0.85, SimPO 83.22 ± 1.41, SP-RFT 79.35 ± 0.77 — the inversion holds under full FT with a 4.5 pp DPO−SP-RFT separation, mirroring the LoRA-protocol cells (83.38/83.32/77.38) and closing the scale-vs-method confound with proper uncertainty. The revision reports the factorial as mean ± σ and flags any remaining single-seed cells explicitly.

**M4 — Mechanistic evidence beyond the narrative.** Two quantitative additions ground the RFT-ceiling account. (a) *Pass-rate composition across scales* (also the reviewer's Q4): the fraction of GSM8K training prompts yielding informative preference pairs falls monotonically with scale in every family — Qwen: 85.5% (0.5B) → 88.5% (1.5B) → 24.7% (7B) → 17.8% (14B) → 10.9% (32B); Gemma: 58.0% (1B) → 33.9% (12B); Llama-3: 89.1% (1B) → 51.0% (8B). The reviewer's suspicion is correct that effective dataset composition shifts with scale — this is inherent to the practitioner self-play workflow we benchmark, and it is exactly the confound the fixed-dataset, gold-data, and (new) reverse controls isolate. (b) *Item-level analysis at 1.5B* (3 seeds, per-item logs): format-error rates (flexible-correct ∧ strict-wrong) of 1.3–5.7% track strict-rank deficits, and strict solve-sets overlap heavily across algorithms (Jaccard 0.65–0.89) — methods largely solve the same items and differ at the margin, as the format-compliance regime predicts. We agree that gradient-norm / loss-landscape probes would be stronger still and scope them as future work in the Discussion.

**Weakness 3 — Shared hyperparameters for variants.** The conclusion is deliberately scoped to the *plug-and-play* setting (the revision states this explicitly): the claim is that variants provide no reliable out-of-the-box gains, not that tuned ceilings are equal. Two checks bound the risk: β sweeps for the two strongest 1.5B variants (DPOP: 54.7/55.2/53.3; ORPO: 54.8/54.4/53.8 at β ∈ {0.01, 0.1, 0.5}) move results ≤1.9 pp, and LR sweeps at 1.5B/3B/7B preserve the core rankings at every tested LR including per-algorithm optima.

**Q1 — Prompt-format sensitivity.** All evaluations use the identical LM-Eval-Harness prompt across families, so the evaluation side is held fixed; training data, however, is formatted with each model's own chat template (the practitioner workflow). We cannot fully deconfound template-algorithm interaction, and we will note this in Limitations. The strict-vs-flexible analysis bounds the concern at deployment scale: the 7B inversion persists under flexible extraction (+4.7 pp), so it is not an artifact of answer-format parsing.

**Q2 — LoRA rank at Gemma-12B.** Honest answer: r=16/α=32 was inherited from the Qwen setup, not separately validated for Gemma. The default LR was validated per-family only insofar as it matches both families' official fine-tuning guidance; a Gemma-side rank/LR sweep is noted as a limitation in the revision.

**Q3 — The MATH architecture reversal.** Our working hypothesis, stated as testable rather than established: SimPO's length-normalized, reference-free objective interacts with family-specific output-length and formatting distributions (Qwen-14B MATH responses are longer and benefit from length normalization; Gemma's stronger prior formatting favors reference-anchored updates). The item-level tooling released with the artifacts supports testing this; we prefer not to overclaim beyond the data.

**Q4 — Pass-rate distributions.** Yes — quantified above under M4(a); per-scale parquets with per-prompt outcomes are in the artifact repository.

We hope the discussion-period additions (reverse control, multi-seed factorial, IFEval, pass-rate quantification), together with the 32B extension and third model family reported in the other threads, give the reviewer confidence to advocate for the paper. We are happy to run any further check the reviewer considers decisive.

## Official Review, by Reviewer bqGV, Jun 20 2026

**title:** Review of the paper "Do Post-Training Algorithms Actually Differ on Mathematical Reasoning at Scale?"

**summary:** In this paper, the authors study whether post-training algorithms, including variants of preference methods (e.g., DPO, SimPO, IPO) and Self-Play Rejection Sampling Fine-Tuning (SP-RFT), maintain a consistent performance ranking across model scales. Utilizing around 350 controlled training runs across the Qwen 2.5 (0.5B to 14B) and Gemma 3 (1B to 12B) model families, the authors demonstrate that algorithm rankings on mathematical reasoning benchmarks systematically invert with scale. While SP-RFT dominates at less than or equal to 1.5B parameters, DPO leads at 7B. Furthermore, the authors establish that performance variance between algorithms collapses when initialized from Base rather than Instruct checkpoints, indicating that the performance delta is heavily influenced by initialization rather than by the loss formulation alone. Finally, further results and analysis show that the performance gap between methods may depend on specific datasets and models, and model scale remains the main driver of the ranking inversion.

**contribution type check:** Yes

**strengths:** * Experiments are quite extensive, covering various algorithms and two model families and utilizing multi-seed validation.
* The problem is interesting as it challenges one common methodology of inferring the effectiveness of post-training methods at a large scale from experiments run at smaller scales.
* Empirical results show that rankings derived from the small scale are not a reliable predictor of those at larger scales.

**weaknesses:** * The paper has presentation issues: in the introduction, the authors do not provide the full names of algorithms and corresponding citations. In the abstract, the authors say SP-RFT leads at <= 1.5B, but the introduction states <=3B, which causes confusion. Also, in the introduction, it’s not clear how to understand the difference between “capable base model” and “useful one”. In section 4.2, the term “formatting capabilities” is not clear. Model names are not used consistently: Qwen2.5-14B should be used rather than Qwen 14B.
* The paper lacks some evidence and discussions: in the abstract and section 3, the authors state results on multiple-choice datasets such as ARC-c, but no corresponding results are found in the main text. In Table 1, SGRPO leads to worse performance compared to the base model and IPO>SP-RFT without any explanation. In section 4.4, the authors say “At small scale, algorithms differ only in format compliance, not reasoning” without presenting analysis.
* Although experiments are quite extensive, the scale of 14B is not very large. It would be more convincing if the authors could run at larger scales, such as 32B. Additionally, many variants of preference algorithms are considered, but it would be more interesting if the experiment design involved GRPO, as it’s the primary and popular post-training method now. Also, analysis such as fixed dataset control only relies on one model, Qwen2.5-1.5B, so it’s unclear whether it’s the case for other model families and scales.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Yes

**reproducibility comments:** The authors released code and a training dataset as well as detailed hyperparameters were provided in the Appendix.

**dataset assessment:** Partly

**dataset comments:** No. All responsible AI Fields were missing; instead, the authors released training data. As the main contribution is not the dataset, missing such fields may not be a major issue.

**limitations:** No. See the weaknesses and questions.

**questions:** * Could the authors clarify why there are some missing values in Table 1?
* Due to the rapid iteration of foundational models, do the authors anticipate that the observed ranking inversion will hold for more recent models such as the Qwen3?
* Could the authors explain that in some experiments, 5 seeds are employed but for others, 3 seeds are used?
* In Table 1, could the authors elaborate on the zero variance reported for algorithms at the 0.5B scale? Given that these algorithms exhibit non-zero variances at larger scales and no variance is reported for the base model, an explanation for this discrepancy would be helpful.

**rating:** 3

**confidence:** 4

**paper formatting concerns:** The paper does not follow the correct submission template.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Thank you to the authors very much for the rebuttal and follow-up responses. My primary concerns are
* The lack of evidence for more recent and larger models such as Qwen3
* Anomaly zero-variance
* Presentation issues
* More analysis on GRPO for the authors' claim "on-policy rollouts get zero reward for ill-formatted generations, so the crisis compounds"

The authors demonstrated that the inversion phenomenon is still present for larger models like Qwen2.5-32B and explained the relationships between format and accuracy rewards and provided experiments for zero variance. Although these efforts have effectively addressed my concerns, new experiments show that Qwen 3 bypasses the ranking inversion, raising the ongoing practical value of the main finding. As a result, I increase my score from 2 to 3.

### Rebuttal, by Authors, Jul 25 2026

**rebuttal:** # Response to Reviewer

We thank the reviewer for the careful reading and for recognizing the extensiveness of the experiments, the importance of the problem, and the reproducibility of the release. During the discussion period we ran **new experiments answering each main request**: (1) a **Qwen2.5-32B** scale point; (2) the **fixed-dataset control replicated on Gemma 3**; (3) the **missing 3B cells of Table 1**; (4) a **multi-seed rerun of the entire 0.5B grid** resolving the zero-variance question. All per-seed values are in the results appendix accompanying this response; raw evaluation JSONs ship with the released artifacts. **Every presentation fix below and all new results are already applied to the revised manuscript** (new Appendix: "Discussion-Period Additions"; revised Table 1).

**Headline — the requested 32B run completes the inversion.** With the identical deployment protocol (self-play data generated by the 32B model itself, shared hyperparameters, GSM8K 8-shot strict-match):

| Qwen2.5-32B (N=3) | Mean ± σ (%) | Δ vs Base |
|---|---|---|
| Base (Instruct) | 80.52 | — |
| SP-RFT | 80.82 ± 0.23 | +0.30 |
| DPO | 82.23 ± 0.04 | +1.71 |
| **SimPO** | **83.42 ± 1.14** | **+2.90** |

SimPO — the *worst* method at every scale ≤1.5B — is *best* at 32B; SP-RFT — the best small-scale method — gains a statistically zero +0.30 ± 0.23 over base, and DPO > SP-RFT is significant at p < 0.01 (Welch). The ordering holds in every seed, and per-method seed variances reproduce the paper's signatures at the new scale (DPO σ = 0.04, most stable; SimPO σ = 1.14, least). The RFT ceiling closes exactly as the paper's mechanism predicts: SP-RFT's gain over base falls +23.2pp (1.5B) → +1.6 (7B) → +0.3 (32B), and at 32B only 816 of 7,473 prompts still yield informative preference pairs (vs 1,332 at 14B). Small-scale selection is anti-predictive precisely for the methods practitioners would discard early. Per-seed values and raw eval JSONs: https://anonymous.4open.science/r/nips-dnb-artifact-2026-883E (`results/RESULTS_SUMMARY.md`; raw JSONs in `results/`; frozen configs in `release/configs/`).

**One clarification: GRPO is already a first-class method in the study.** §3 states "SGRPO (token-level GRPO with on-policy rollouts, exact-match reward, group-normalized advantages, λ_KL=0) is the online-RL representative in all main tables," with GSPO/CISPO and KL ablations in the appendix. SGRPO appears in Table 1 at every scale (best method at 1.5B: 58.0%). Table 1 now reads "SGRPO (GRPO)" and the introduction spells out Group Relative Policy Optimization at first mention (applied in the revision).

**On the rating rationale.** We gently note a tension: the rationale cites "inadequate reproducibility," while the review's Reproducibility field says "Yes — the authors released code and a training dataset as well as detailed hyperparameters" (520 frozen per-run configs, ~145k-row datasets, per-seed checkpoints, one-command train/eval, datasheet + Croissant metadata). Similarly, no technical flaw is identified, and the ethics assessment is "no or very minor concerns." We hope the final assessment can reconcile these with the score.

---

**W1 — Presentation (all applied in the revision).** (1) Full algorithm names + citations now appear at first mention in the introduction (Direct Preference Optimization, Simple Preference Optimization, Kahneman-Tversky Optimization, Odds-Ratio Preference Optimization, Group Relative Policy Optimization). (2) Abstract "≤1.5B" vs intro "≤3B": the reviewer is right this was confusing. SP-RFT leads DPO at 0.5B–3B — at 3B at *every* LR tested (55.7 vs 34.6 at per-algorithm best LR) — so the abstract now reads "≤3B" with the 3B caveat attached. (3) "Capable base model → useful one" is replaced with a precise statement: post-training converts raw problem-solving ability into reliably formatted, instruction-following behavior (base Qwen2.5-3B: 62.9% flexible-extract vs 10.7% strict-match). (4) "Formatting capabilities" is replaced by *answer-format compliance under strict-match grading*, cross-referenced to the strict-vs-flexible gap appendix. (5) Naming normalized to Qwen2.5-14B etc. throughout.

**W2 — Evidence.** (1) *ARC-C/multiple-choice results are in the submission*: per-benchmark tables at 1.5B and 7B, a cross-scale summary appendix, and the 14B general-average column; cited from abstract, intro, §4.6, Limitations. We will move the 1.5B table into the main text, and add Gemma-3 1B/4B/12B general results (spreads ≤1.6pp, no inversion). (2) *SGRPO < base at 3B* is the documented pathology; the appendix explains the mechanism (on-policy rollouts get zero reward for ill-formatted generations, so the crisis compounds: 4.93% ep1, 8.11% ep2 vs base 10.69%). We will surface this in the Table 1 caption. (3) *IPO > SP-RFT at 0.5B*: +0.53pp at the paper's documented noise floor. Our new multi-seed rerun quantifies it: IPO 33.97±0.68 vs SP-RFT 33.59±0.26 — within one seed-σ; the four stable methods cluster within 0.79pp and we will state that no 0.5B ordering is meaningful. (4) *§4.4 format-compliance claim*: supported by the 36× (MATH) and 41× (general) spread compressions and the strict-vs-flexible table; cross-references will be moved to the sentence itself.

---

**W3.1 — 32B**: see Global response table (all cells N=3 seeds). The deployment picture now spans 7B→32B in Qwen plus 12B in Gemma; the DPO–SP-RFT gap is +6.0pp (7B) → +2.2 (14B) → +1.4 (32B), the ordering stable at every deployment scale and every seed.

**W3.2 — GRPO**: covered in the Global response — SGRPO *is* GRPO (DeepSeekMath token-level clipped surrogate), in Table 1 at all scales, with §4.7 online-vs-offline analysis and appendix KL/GSPO/CISPO ablations. The reviewer's W2 itself discusses our SGRPO results, so we read this as a presentation issue and will fix it as such.

**W3.3 — Fixed-dataset control beyond Qwen-1.5B**: the reviewer's caution was warranted; we ran the control on Gemma and it does **not** transfer unchanged. Gemma-3-1B, 3 seeds, identical hyperparameters; own-data checkpoints re-evaluated under the identical protocol:

| Gemma-1B trained on | SP-RFT | DPO | Winner |
|---|---|---|---|
| own (1B) data | **26.91 ± 0.55** | 22.82 ± 2.08 | SP-RFT +4.1 |
| 12B-generated data | 21.41 ± 1.01 | **24.69 ± 1.01** | DPO +3.3 |

Unlike Qwen (where 14B data preserves SP-RFT > DPO: 58.4 vs 53.3), on Gemma strong-teacher data flips the ordering — consistent with a capability-gap effect (SP-RFT imitates trajectories the 1B cannot reproduce; DPO's contrastive signal degrades gracefully). We will scope §4.7 to Qwen, add this control with discussion, and note it reinforces the paper's central message: rankings are unstable across scale, architecture, *and data provenance* — validate under your own workflow. We thank the reviewer for pushing on this.

---

**Q1 — Missing Table-1 values.** The "---" cells were IPO/KTO/SimPO at 3B, omitted because the 3B default-LR pathology made strict-match uninformative and the LR sweep covered the claim-bearing methods. Now filled (3 seeds, shared default LR): IPO 24.92±0.85, KTO 23.68±0.87, SimPO 9.60±3.84 — all far below base's 62.9% flexible-extract, confirming a checkpoint-wide pathology. These cells and the reason for any remaining "—" (SGRPO at 14B: ~6× rollout compute) are in the revised appendix.

**Q2 — Qwen3.** We cannot claim it without running it, and we deliberately do not. The mechanisms we identify (initialization dominance: 15.7→1.07pp spread compression at 1.5B; format-compliance regime at small scale) are not tied to Qwen 2.5 internals and replicate on Gemma 3. Because Qwen3's instruct initialization differs substantially, Finding 2 predicts the initialization effect will again dominate the algorithm effect — a falsifiable prediction we will state in the Discussion.

**Q3 — 5 vs 3 seeds.** Seed budget followed the statistical load: N=5 where headline significance tests live (7B core methods, p<0.001 after Bonferroni; the 20-variant 1.5B study = 100 runs), N=3 for supporting grids (1.5B core, IPO/KTO-7B, 14B, Gemma, controls), N=1 only for footnoted exploratory cells. Per-cell N is printed in every table; a sentence in §3 will state the policy.

**Q4 — Zero variance at 0.5B.** Base rows have no ± because ± is variance over *training* seeds and base models undergo no training. The σ=0 cells were real, separately-trained runs that produced bit-identical accuracies: in the framework version used for the March runs the data sampler received a fixed default seed, so runs differing only in `run.seed` were bit-reproducible (fixed in oxRL v1.9.0; the 1.5B/7B tables already use post-fix reruns). We re-ran the **entire 0.5B grid** under the fixed mechanism (Table-1 protocol): SP-RFT 33.59±0.26, DPO 33.18±0.31, IPO 33.97±0.68, KTO 33.38±0.98, SimPO 23.55±5.19. Variance is genuine and nonzero; original point estimates were accurate to <1pp; the exact SP-RFT=DPO coincidence disappears; SimPO's σ=5.19 independently replicates the paper's SimPO-instability finding at a third scale. The revised Table 1 now carries these numbers, and the mechanism is documented in the Multi-Seed Verification appendix.

**Dataset assessment.** The release includes a full Gebru-et-al. datasheet (confidentiality, offensive content, human subjects, ethical review, licensing, maintenance — `DATASHEET.md`) and Croissant metadata (`croissant.json`). If the concern is the submission-form fields, we apologize and will mirror the datasheet answers there.

**Closing.** We have fixed every presentation issue, added the requested 32B scale point, replicated the fixed-dataset control on a second family, filled the missing cells, and resolved the zero-variance question with new multi-seed runs. Given the review's own assessments (reproducibility: Yes; ethics: no/very minor; no technical flaw identified), we respectfully ask the reviewer to consider raising the score.

#### Official Comment, by Reviewer bqGV, Aug 01 2026

**comment:** Thank you for the detailed response and the substantial effort in providing the new 32B results, running the Gemma controls, and resolving the zero-variance issue.  However, there are some concerns regarding the scope of the evaluation. Specifically, the lack of validation on more contemporary architectures, such as the Qwen 3/3.6 series, leaves open questions regarding whether this ranking inversion is a general phenomenon or tied to slightly older model families.

Furthermore, the authors' explanation regarding the SGRPO that "on-policy rollouts get zero reward for ill-formatted generations, so the crisis compounds" requires deeper analysis. In standard online RL pipelines, there are two decoupled rewards used: an accuracy reward and a distinct format reward. The claim needs more analysis demonstrating how the relationship between format and correctness rewards would impact this 3B baseline.

##### Official Comment, by Authors, Aug 04 2026

**comment:** Thank you for engaging with our response and for two precise follow-up requests. We ran both during the remaining discussion window.

**1. Contemporary architectures (Qwen 3 / 3.6).** We replicated the full protocol on **Qwen3-1.7B and Qwen3-8B** (SP-RFT/DPO/SimPO × 3 seeds each, self-play data generated by each model, hybrid thinking disabled for protocol parity) and are completing **Qwen3.6-27B** — the newest dense model in the series you name (single seed; appended in a follow-up). GSM8K 8-shot strict-match:

| Qwen3 | 1.7B (base 69.07) | 8B (base 88.70) |
|---|---|---|
| SP-RFT | 69.09 ± 0.12 (+0.02) | 88.25 ± 0.08 (−0.45) |
| DPO | **70.20 ± 0.59 (+1.13)** | **89.18 ± 0.16 (+0.48)** |
| SimPO | 70.18 ± 0.53 (+1.11) | **89.46 ± 0.20 (+0.76)** |

*(Qwen3.6-27B is a hybrid-reasoning model. Evaluated with thinking disabled for protocol parity, its base GSM8K is markedly lower — 57.2% strict, vs 88.7% for the non-reasoning 8B — placing it in an **un-saturated** regime where post-training gains return in force (DPO reaches 85.8%, +28.7 over base). This is exactly what our thesis predicts: behaviour tracks a checkpoint's position on the capability/saturation curve, not its parameter count — a large reasoning model run without thinking is effectively "small-scale." We defer the full multi-method single-seed comparison at 27B to the revision rather than present it partially here.)*

The result sharpens rather than merely extends our claims: **on Qwen3 there is no inversion to observe — because there is no small-scale SP-RFT regime left to invert from.** SP-RFT's gain over base is statistically zero at *both* scales (+0.02 at 1.7B; −0.45 at 8B), while preference methods extract small consistent gains (SimPO best at 8B: +0.76, echoing its dominance at Qwen2.5-32B). The mechanism is directly measurable in the data pipeline: Qwen3-1.7B retains only 39.8% of prompts as informative preference pairs (Qwen3-8B: 15.7%) — i.e., the modern 1.7B sits where Qwen2.5-7B sat on the saturation curve (24.7%), and the modern 8B sits between the old 14B (17.8%) and 32B (10.9%). **The ranking inversion is not tied to older families; it is tied to where a checkpoint sits on the capability/saturation curve, and contemporary models reach that point at much smaller parameter counts.** For practitioners this makes small-scale algorithm selection *more* treacherous with modern families, not less: the crossover has moved below the smallest commonly-prototyped scales. The revision will state this scoping explicitly.

**2. SGRPO under decoupled format/accuracy rewards.** We implemented the design you describe — a distinct format reward (+0.2 for a parseable final answer, exactly the extractor used in evaluation) added to the accuracy reward (+1.0) — and ran a paired ablation at 3B on the identical stack (format+accuracy: 2 seeds; accuracy-only: 1 seed).

Result: the decoupled reward produces **statistically identical outcomes to accuracy-only** (seed 42, 8-shot: strict 15.62 / flexible 57.85 for *both* arms). The reason is mechanistic, and we verified it with a direct measurement: sampling n=4 rollouts per prompt from the 3B checkpoint (200 groups, temperature 1.0, the SGRPO rollout configuration), **200/200 groups are format-uniform** — every rollout already contains a parseable final answer under the lenient extractor. Because GRPO-family methods use *group-normalized advantages*, any reward component that is constant within a rollout group cancels exactly; a format reward only shapes learning in format-*mixed* groups, which do not occur at 3B under either definition of format (the lenient pattern is uniformly satisfied; the strict `####` pattern is uniformly failed, which is also cancelled — and sparse). This refines our original explanation: the 3B pathology is specifically a *strict-format* deficit that outcome-style on-policy RL cannot bootstrap under group normalization, regardless of reward decoupling. Escaping it requires a signal that survives group normalization (e.g., a non-normalized format baseline or format curriculum) — which we now state in the revision, with this ablation and measurement in the appendix. (We also note 3B SGRPO outcomes are high-variance across seeds in this pathological regime — seed 123 of the decoupled arm lands at strict 6.90 — consistent with the compounding-instability account.)

All per-seed evaluation JSONs, the new reward implementation, and the rollout-uniformity measurement are in the anonymized repository (https://anonymous.4open.science/r/nips-dnb-artifact-2026-883E, `results/eval_r10/`). We thank the reviewer for both suggestions — the Qwen3 replication materially strengthened the paper's framing, and the reward ablation surfaced a subtlety of GRPO-style normalization that we believe is of independent interest.

## Official Review, by Reviewer oAJd, Jun 24 2026

**title:** A useful empirical study, but lacking sufficient experiments to support its core insights.

**summary:** This paper examines whether post-training algorithm rankings transfer—or even invert—as models scale up on mathematical reasoning tasks. The authors compare several post-training algorithms, including DPO, SP-RFT, SimPO, KTO, IPO, and SGPO, on Qwen2.5 and Gemma3. The paper reports three main findings. First, algorithm rankings can invert with model scale when starting from Instruct checkpoints, and this pattern appears across architectures. Second, the initialization explains most of the variance, suggesting that the choice between a base model and an instruct model is more important than the specific algorithm. Third, the apparent differences between algorithms fall into two regimes: format compliance at small scale and architecture-specific reasoning at large scale. The implication for practitioners is that methods should be validated at the deployment scale rather than only at the prototype scale. Overall, this work serves as a useful intermediate empirical step toward understanding post-training algorithm scaling, but the current evidence is not yet sufficient to support the paper’s broad publication-level claims.

**contribution type check:** Yes

**strengths:** First, the empirical evaluation is relatively broad and carefully organized. The paper reports approximately 323 training runs on Qwen and 27 runs on Gemma, covering 8 post-training algorithms, 20 DPO variants, and several benchmarks. This provides a useful empirical basis for comparing different post-training methods across model scales and architectures.

Second, the paper studies a practically important question. In practice, many researchers first select algorithms based on results from small-scale models and then apply them to larger deployment-scale models. Therefore, examining whether methods validated at prototype scale remain reliable at deployment scale is valuable for both research and practical model development.

Third, the analysis of Base versus Instruct initialization provides useful insight. Table 3 suggests that algorithm performance depends not only on the loss function itself but is also strongly affected by the interaction between the algorithm and the prior alignment already present in the checkpoint. This observation helps explain why algorithm rankings may change across different initialization settings.

Last, the fixed-dataset control and the gold-data SFT control strengthen the empirical story by addressing two natural alternative explanations: whether the observed ranking inversion is merely caused by higher-quality self-play data from larger models, and whether SP-RFT’s behavior is a self-play/RFT artifact or not.

**weaknesses:** The main weakness of this paper is that some claims are broader than what the current evidence can fully support. First, although the paper frames its conclusion as a general finding about mathematical reasoning at scale, much of the main empirical story is still centered on GSM8K. GSM8K may be relatively easy for 7B/14B models, and its exact-match evaluation is sensitive to answer formatting. Therefore, the observed ranking inversion may partly reflect format compliance or benchmark saturation rather than a clear difference in reasoning ability.

Second, the cross-architecture evidence is still limited. The paper evaluates Qwen 2.5 and Gemma 3, which is useful, but two model families are not enough to support a strong architecture-level claim. In particular, the MATH results already show that the winning algorithm can differ sharply between Gemma and Qwen, suggesting that the conclusion may depend heavily on the specific model family.

Third, the explanation based on format compliance is not sufficiently analyzed. The paper argues that small-scale algorithm differences mainly come from format compliance because the performance spread collapses from GSM8K to MATH. However, this conclusion is mostly based on aggregate benchmark-level comparisons. The paper would be stronger with more detailed item-level error analysis, explicit format-error rates, comparisons between strict and flexible extraction, and controls for problem type and difficulty.

Fourth, although the paper includes several useful supplementary experiments, such as the fixed-dataset control, the Gold-SFT control, LR sweeps, and the LoRA/full-FT factorial, these controls are still not sufficiently comprehensive. The paper’s core explanation involves multiple intertwined factors, including model scale, self-play data quality, initialization, training objective, and the choice between LoRA and full fine-tuning. However, most of the current controls only examine one alternative explanation at a time and at a relatively limited scale. For example, the fixed-dataset control only compares SP-RFT and DPO when a 1.5B learner is trained on 14B self-play data, and the Gold-SFT control also covers only a limited set of scales and methods. These results suggest that data quality or the RFT ceiling effect is not the sole cause of the ranking inversion, but they are not sufficient to fully establish that the inversion is mainly driven by scale. A more convincing design would include a more complete factorial ablation over learner scale, data source, and algorithm, and repeat this analysis across different model families and benchmarks. Turning the control experiments into a more systematic ablation study would make the causal explanation much more convincing.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Partly

**reproducibility comments:** Although the paper reports many experimental details, the code, configurations, and raw outputs do not seem to be fully accessible during the review stage, which limits the reproducibility and verifiability of the empirical claims.

**dataset assessment:** NA - no dataset included

**limitations:** Yes.

**questions:** First，Is GSM8K saturated for larger models such as 7B and 14B? Since GSM8K may be relatively easy and sensitive to exact-match formatting, the ranking inversion would be more convincing if the same pattern could be observed on more mathematical reasoning benchmarks beyond GSM8K.

Second，Can the authors provide more direct evidence for the format-compliance explanation? For example, item-level error analysis, format-error rates, or strict-versus-flexible extraction results would help clarify whether the small-scale differences mainly come from formatting rather than reasoning ability.

Third，Can the cross-architecture evaluation be extended to more model families? The current comparison between Qwen2.5 and Gemma3 is useful, but more architectures would be needed to support a stronger general claim.

Fourth， Can the fixed-dataset control be expanded? For example, it would be helpful to evaluate more combinations of learner scale, data source, and algorithm, rather than only using 14B self-play data for a 1.5B learner

Last， Would more careful hyperparameter tuning change the algorithm rankings? Since some algorithms and DPO variants are compared under shared default hyperparameters, it is unclear whether the reported rankings reflect the algorithms themselves or their sensitivity to the chosen training setup.

**rating:** 3

**confidence:** 3

**paper formatting concerns:** This paper didn't use the right template for NeurIPS 2026, where there are black lines above and below the paper title.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

### Rebuttal, by Authors, Jul 25 2026

**rebuttal:** # Response

We thank the reviewer for an unusually careful reading — the summary is accurate, and we appreciate the recognition of the breadth of the evaluation, the practical importance of the question, and the value of the initialization analysis and controls. The review's central concern — that some claims are broader than the evidence — is fair, and we respond in two ways: with **evidence already in the submission that speaks directly to several concerns** (including the strict-vs-flexible analysis the reviewer requests), and with **new discussion-period experiments** that widen the controls in exactly the directions the reviewer identifies. We will also tighten claim scoping in the revision as detailed below.

**On reproducibility ("Partly"):** the artifact release exists and is substantial — 520 frozen per-run YAML configs, the derived datasets (~145k rows), per-seed checkpoints, one-command train/eval entry points, a Gebru-et-al. datasheet, and Croissant metadata. The submission deferred the link to acceptance for anonymity; we have now prepared an **anonymized review-time snapshot** https://anonymous.4open.science/r/nips-dnb-artifact-2026-883E so every number can be verified during the discussion: per-seed summary tables in `results/RESULTS_SUMMARY.md`, raw evaluation JSONs under `results/` (including every discussion-period experiment cited below), frozen per-run configs in `release/configs/`, framework source and run matrix in `framework/`. This also addresses the Dataset Assessment field: this is a D&B-track submission with released data and documentation.

## W1 / Q1 — "Mostly GSM8K; saturation; format sensitivity"

Three separate answers:

1. **GSM8K is not saturated at deployment scale under our protocol.** Base strict-match: 75.8 (7B), 79.5 (14B), 80.5 (32B — new run below); post-training reaches 87.4. The 7B inversion gap is 6.0 pp with p < 0.001 (N=5, Bonferroni) — an order of magnitude above seed noise, in the middle of the metric's dynamic range.
2. **The deployment-scale inversion is not a formatting artifact — the submission already tests this.** Appendix Table format_gap reports strict *and flexible-extract* accuracy: at 7B, DPO = 84.99 and SP-RFT = 80.29 under **flexible extraction** — the inversion persists (+4.7 pp) when answer formatting is removed from the metric entirely. We will surface this in the main text, since it directly rebuts the saturation/format concern.
3. **Beyond GSM8K, the key claims replicate where we have data.** On MATH: at Qwen-14B, SP-RFT is again last (23.0 vs DPO 25.8, SimPO 39.1); at Gemma-12B, DPO leads SP-RFT by 9 pp. The paper's own Finding 3 *agrees* with the reviewer about small scale — at ≤1.5B the differences are format compliance (that is the two-regime claim) — while MATH at ≥4B shows genuine, architecture-dependent reasoning differences. We will make the scoping explicit: the inversion claim is established on GSM8K+MATH for two families, not "mathematical reasoning" universally.

New 32B evidence (discussion-period runs, now N=3): base 80.52, SP-RFT 80.82 ± 0.23, DPO 82.23 ± 0.04, SimPO 83.42 ± 1.14 (8-shot strict-match) — the small-scale Qwen ranking is fully reversed at 32B, SP-RFT's gain over base is statistically zero (+0.30 ± 0.23), and the mechanism is visible in the data pipeline (only 816/7,473 prompts still yield preference pairs).

## W3 / Q2 — Direct evidence for the format-compliance explanation

The submission contains the strict-vs-flexible comparison the reviewer requests (Appendix Table format_gap: per-algorithm strict and flexible accuracy at 1.5B/3B/7B). We agree aggregate deltas are not item-level evidence, so we ran a dedicated **item-level analysis** at 1.5B (5 algorithms × 3 seeds, per-item outputs, both protocols). Under the 8-shot protocol:

| 1.5B | strict % | flexible % | format-err % (flex-correct ∧ strict-wrong) |
|---|---|---|---|
| SP-RFT | 57.11 ± 0.22 | 58.38 ± 0.42 | 1.26 ± 0.29 |
| IPO | 55.80 ± 0.46 | 57.64 ± 0.57 | 1.97 ± 0.08 |
| KTO | 54.79 ± 0.76 | 56.71 ± 0.84 | 2.10 ± 0.16 |
| DPO | 54.64 ± 1.73 | 56.91 ± 1.22 | 2.55 ± 0.66 |
| SimPO | 49.25 ± 1.49 | 54.61 ± 1.23 | 5.66 ± 0.34 |

Item-level findings: (i) format errors scale inversely with strict rank (SimPO's 5.7% format-error rate accounts for roughly half of its strict-match deficit); (ii) under 0-shot (no in-context format anchor) format-error rates grow to 7–14% and reorder the ranking — formatting dominates exactly when the protocol withholds format cues; (iii) strict solve-sets overlap heavily across algorithms (Jaccard 0.65–0.89), i.e., the methods largely solve the same items and differ at the margin. This is precisely the two-regime picture, now grounded at item level. As a bonus, this analysis required an independent end-to-end rerun of the full 1.5B grid on the current framework: it reproduces Table 1's ranking exactly (SP-RFT > IPO > KTO > DPO > SimPO), with a uniform ~3 pp offset from the newer inference stack. We will also annotate per-column evaluation protocols in Table 1 in the revision.

## W2 / Q3 — More model families

We agree two families cannot support a strong architecture-general claim, and the reviewer's instinct proves exactly right. We ran a **third family during the discussion period**: Llama-3.2-1B and Llama-3.1-8B, SP-RFT/DPO/SimPO, 3 seeds each, identical shared recipe and self-play protocol (GSM8K 8-shot strict-match):

| Llama 3 | 1B (base 36.69) | 8B (base 74.00) |
|---|---|---|
| SP-RFT | 37.15 ± 0.53 | **75.97 ± 0.72** |
| DPO | **38.29 ± 0.20** | 71.82 ± 1.03 |
| SimPO | 38.19 ± 0.63 | 66.87 ± 7.59 |

The result is a *third distinct pattern*: at 1B all methods gain ≤1.6 pp (no meaningful small-scale ranking exists); at 8B **the trend runs opposite to Qwen** — SP-RFT leads while both preference methods fall below base (DPO's training loss collapses to ~0.003, i.e., the shared plug-and-play recipe over-optimizes DPO on this family; SimPO reproduces its high-variance signature, σ = 7.59). We will revise the paper accordingly: the specific SP-RFT→preference inversion direction is scoped to Qwen and Gemma, and the general claim becomes the one this data actually supports — *scale-trends themselves are architecture-dependent, so no small-scale or cross-family result predicts deployment behavior*. This is a stronger practitioner warning than the original claim, and we thank the reviewer for forcing the test that revealed it.

## W4 / Q4 — Toward a factorial control design

The reviewer is right that the existing controls probe one factor at a time. Two additions during the discussion period move toward the requested factorial:

1. **Teacher-data sweep at fixed learner scale (new).** Qwen-1.5B learner trained on self-play data from {0.5B, 1.5B (own), 7B, 14B} teachers × {SP-RFT, DPO} × 3 seeds (GSM8K 8-shot strict-match):

   | teacher → | 0.5B | 1.5B (own) | 7B | 14B |
   |---|---|---|---|---|
   | SP-RFT | 57.19 ± 0.57 | 57.11 ± 0.22 | 58.15 ± 0.35 | 58.38 ± 0.49 |
   | DPO | 57.01 ± 1.05 | 54.64 ± 1.73 | 56.41 ± 0.27 | 53.32 ± 0.70 |

   (The 14B-data column is the submission's original control, evaluated on the April inference stack; the other columns are new runs on the current stack, which reads ~3 pp higher — within-column SP-RFT-vs-DPO comparisons are unaffected.) SP-RFT ≥ DPO at *every* teacher scale on Qwen — the small-scale SP-RFT lead is robust across the entire data-quality axis, completing the factorial margin the reviewer requested. A protocol contrast sharpens the mechanism: under 0-shot (no in-context format anchor), SP-RFT on weak-teacher (0.5B) data collapses to 9.4% while DPO retains 24.8% — SP-RFT inherits its teacher's formatting wholesale, while DPO's KL anchor preserves the initialization's format. Both observations reinforce that data provenance acts through format transmission at small scale.
2. **Cross-family replication of the fixed-dataset control (new, run for Reviewer 1).** On Gemma-1B, strong-teacher (12B) data *flips* the SP-RFT/DPO ordering (own-data: SP-RFT 26.91 ± 0.55 > DPO 22.82 ± 2.08; 12B-data: DPO 24.69 ± 1.01 > SP-RFT 21.41 ± 1.01) — unlike Qwen, where the ordering is preserved. We report this honestly: the fixed-dataset conclusion is scoped to Qwen, and data provenance joins scale and architecture as a factor practitioners must validate under their own workflow. The revision's §4.7 is rescoped accordingly, and a full factorial across families is stated as the natural next step.

## Q5 — Would per-algorithm tuning change the rankings?

Evidence in and beyond the submission says no, within the explored ranges: (1) LR sweeps at 1.5B, 3B, and 7B show SP-RFT > DPO at *every* LR at small scale and DPO > SP-RFT at the per-algorithm optimal LRs at 7B; (2) β sweeps for the two strongest 1.5B variants (DPOP: 54.7/55.2/53.3 and ORPO: 54.8/54.4/53.8 at β ∈ {0.01, 0.1, 0.5}) move results ≤1.9 pp — far below the 6 pp inversion gap; (3) the shared-hyperparameter design is deliberate: it evaluates *plug-and-play transferability*, the setting in which practitioners actually deploy variants, and the revision states explicitly that per-variant-tuned capability ceilings are a complementary open question.

## Closing

The reviewer calls the paper "a useful intermediate empirical step" whose claims outrun its evidence. We believe the combination of (a) evidence already in the submission (flexible-extraction inversion, MATH replications, LR/β sweeps), (b) the new discussion-period experiments (32B at N=3, the Llama-3 third family, the teacher-data sweep, the item-level format analysis, and the cross-family control), and (c) the explicit claim-rescoping in the revision addresses each specific gap the review identifies. We would be grateful if the reviewer could indicate whether any specific analysis remains missing for the score to move.
