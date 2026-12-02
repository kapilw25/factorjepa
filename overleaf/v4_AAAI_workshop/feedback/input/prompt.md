# Judge prompt: FactorJEPA Continual Causality draft (official reviews first)

## Official reviews of earlier versions (attach every file listed here in Step 1)

| Venue | Decision | File |
|---|---|---|
| AAAI-27 main track, submission 43837 | Reject (Phase 1), Sep 24 2026 | [v1_AAAI27_main.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/official_review/v1_AAAI27_main.md) |
| AAAI-27 student abstract, submission 30 | Reject, reviews released Wed Nov 18 2026 | [v3_AAAI27_student_abstract.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/official_review/v3_AAAI27_student_abstract.md) |

Add a row here when another venue's official reviews arrive; Step 1 reads every file in this table.

Updated Tue Dec 1 2026, 9:04 PM PST (owner: Continual Causality ONLY; focus on the official REVIEWS, least weight on the accepted papers): Data2AgentEx is submitted (OpenReview #11) and Human-Centric is due later, so both are dropped. Step 1 now turns both official reviews into a concern checklist before the judge sees the draft; the 10 accepted papers are read last, in an optional Step 4, only for a short calibration table that never changes the verdict (owner ~9:10 PM PST: keep all 10). The 3-venue prompt of Dec 1 is in git history.

Updated Tue Dec 1 2026, ~10:50 PM PST (owner: one layout for all 4 judge prompts): Step 4 attaches 2 calibration PDFs of 5 papers each; Part 4 ends with 4C, a YES or NO on new GPU runs; Sources table at the end.

Use a FRESH chat in each of ChatGPT, Claude and Gemini. Send STEP 1, wait for the answer, then STEP 2, then STEP 3, then (optional) STEP 4.
Attach the files with the chat's paperclip button:

- STEP 1 attachments: the 2 official review files in the Official reviews table above.
- STEP 2 attachment: none (venue context only).
- STEP 3 attachment: the Continual Causality draft, [v5_Continual_Causality/0_main.pdf](https://github.com/kapilw25/factorjepa/blob/7caffd5f/overleaf/v4_AAAI_workshop/v5_Continual_Causality/0_main.pdf) (commit 7caffd5f; all build gates pass).
- STEP 4 attachments (optional, lowest priority): `aaai_ws_00_combined_5papers_4page_1.pdf` (papers 1 to 5, 33 pages) and `aaai_ws_00_combined_5papers_4page_2.pdf` (papers 6 to 10, 22 pages), the **Save PDF** buttons on the FactorJEPA card of the Downloads tab of the private [Workshop Deadlines](https://claude.ai/artifact/FemMusSPv4xxXJBTWGcw6b) page. They are kept out of git because the papers are by other authors and the PMLR ones state no licence (list in Sources).

Save each model's final answer as `overleaf/v4_AAAI_workshop/feedback/output/v5_Continual_Causality/by_<model>.md` (`<model>` = chatgpt, claude, gemini).

## STEP 1 (attach the 2 official review files)

```text
[explain answers with colorful emojis (though not official)]
You are a senior program-committee member for the AAAI-27 Continual Causality Bridge. Attached are the OFFICIAL reviews
of two earlier versions of one paper (FactorJEPA): an AAAI-27 main-track reject (several reviewers plus an AI reviewer)
and an AAAI-27 student-abstract reject. These reviews are the main standard for everything that follows.
Ignore the authors' own notes in those files (the fact-check section and the submission facts); only the reviewers'
text counts.

Do not judge any new draft yet. Build a concern checklist:
1. One numbered row per distinct concern: the reviewer (for example "Main R2", "Main AI", "Student R1 W3"), the exact
   quote, and the severity the reviewer implied (FATAL: grounds for rejection; MAJOR: weakens the contribution;
   MINOR: presentation).
2. Merge concerns that several reviewers raised, and say how many raised each.
3. Group the rows: (a) the central claim and its evidence; (b) metrics and statistics; (c) baselines, controls and
   fairness; (d) novelty and related work; (e) data, labels and generalisation; (f) clarity and presentation.
4. For each group, one line on what a revised paper must show to resolve it.
Keep the numbering; I will refer to these rows later.
```

## STEP 2 (no attachment: the venue)

```text
[explain answers with colorful emojis (though not official)]
Next I will send a version of the same paper tailored to the venue below. Read it and keep it in mind; do not judge
anything yet. Reply with one short paragraph on what this venue's reviewers will look for first, and which rows of your
Step 1 checklist matter most here.

Continual Causality Bridge, 4th edition, novel-work track (AAAI-27 Bridge)
- URL: https://www.continualcausality.com/cfp/ (OpenReview AAAI.org/2027/Bridge/Continual_Causality_Novel)
- Deadline: extended to Dec 7 2026, AoE (Tue Dec 8, 3:59 AM PST). Bridge Feb 17 2027, Montreal.
- About: "how learning systems can continually build and maintain accurate causal world models when the world is
  non-stationary and only partially observed." Suggested topics include continual learning in non-stationary
  environments; causal structure for continual and non-stationary RL and world models; agents in dynamic, confounded and
  partially observable worlds; shortcut learning and confounding in non-stationary data; foundation models at the
  intersection of causal and continual learning (including continual pretraining); datasets, benchmarks and applications.
  Earlier editions were published in PMLR volumes 208 (2023) and 268 (2024).
- Track used: short paper, 4 pages excluding references and optional appendices, AAAI format, double-blind,
  non-archival; "works must be original".

The same work is a public arXiv preprint and was submitted to two other non-archival AAAI-27 bridges (Cog2Soc and
Data2AgentEx); an earlier version was an AAAI-27 student abstract (not accepted). The draft carries an anonymous page-1
footnote naming the other venues, and it has its own title.
```

## STEP 3 (attach the Continual Causality PDF)

```text
[explain answers with colorful emojis (though not official)]
Now judge the attached PDF: the Continual Causality draft of FactorJEPA. The official reviews (your Step 1 checklist) are
the main standard. Do not use any accepted paper in this step.

Rules for every part: be specific and honest. Cite page, section, table, figure or quoted sentence for every point. Do not
invent results the paper does not contain. Hard constraint for any suggestion (except the conference plan in Part 7B):
it must be doable before the deadline (Tue Dec 8, 3:59 AM PST, about 6 days), and the paper must stay within 4 pages of main text (say what to cut for anything
you add; appendices after the references are not counted). A rented GPU box (1x RTX PRO 6000, 96 GB) can be restarted,
so new training runs, inference and evaluation are allowed if they finish before the deadline (give rough GPU hours), as
are re-analysis of saved results, new tables or figures, and rewriting. Already done and reported: a human check of the
automatic interaction pairs (100 pairs, 3 raters), seed repeats for the 1B FactorJEPA, RAW and LoRA runs, an unseen-video
test set, Western clips, and a background-swap table (appendix).

EMOJIS (not part of the official format; for easier eyeballing only): on top of the official layout, use colorful
emojis. Keep every official heading's words exactly as written; the emoji goes in front of them. Start the answer with
this one-line legend and use the same codes everywhere:
  headings: 📝 Summary · 💪 Strengths · ⚠️ Weaknesses · 💬 Comments · ⚖️ Rating or Overall · 🎯 Confidence ·
            🧑‍⚖️ Area chair · 🏁 Decision
  severity: 🛑 FATAL · 🔶 MAJOR · 🔹 MINOR
  official-review concerns: ✅ fully resolved · 🟡 partially resolved · ❌ unresolved · ⬜ no longer central
  head-to-head cells: 🟢 Draft wins · ⚪ Tie · 🔴 Paper wins
  recommendation: 🟩 accept · 🟨 borderline · 🟥 reject

PART 1. Official-review resolution (do this first; it is the core of the answer)
One table with every row of your Step 1 checklist, in its numbering:
  # | concern (quoted, with reviewer) | ✅ / 🟡 / ❌ / ⬜ | evidence in this draft (page, section, table or quote) |
  what would close it before Dec 8 (writing, re-analysis, or GPU run with rough hours)
⬜ "no longer central" is allowed only when the draft no longer makes the claim the concern was about; quote the draft
to show it. Then list every ❌ and 🟡 row that a reviewer of THIS venue would still treat as FATAL or MAJOR, ranked.

PART 2. Reviewer simulation (nothing later may soften it)
Act as 3 independent reviewers of this draft at this venue. Each reviewer judges the draft only against what it claims:
state its central claim in one sentence, and do not import claims of earlier versions that this draft does not make.
Each reviewer must say which unresolved rows of Part 1 they would raise again, in their own words.
Write each review exactly in the layout of the attached official reviews: the same headings, in the same order, and
nothing outside them:
  Official Review by Reviewer <1, 2 or 3>, Continual Causality draft
  Summary: <the central claim in one sentence, then what the draft does and finds>
  Strengths: <one numbered paragraph per strength>
  Weaknesses: <one numbered paragraph per weakness, each starting with [FATAL], [MAJOR] or [MINOR] and, where it
               repeats an official concern, the Step 1 row number>
  Justification of Recommendation: <one paragraph>
  Rating: <value>: <label>   (the venue publishes no scale: -1: Reject, 0: Borderline, +1: Accept)
  Confidence: <1 to 5>: <label>   (for example "3: The reviewer is fairly confident that the evaluation is correct")
Each reviewer must:
1. List every result that tests the central claim and say whether the claim is established, partly established or not
   established.
2. Give the strongest alternative explanation of the main result and say whether any experiment rules it out.
3. Audit the metrics: one definition per metric across abstract, tables and appendix, whether results are measured only
   in the model's own latent space, and whether they hold under other reasonable choices.
4. Treat every limitation, change or admission the draft makes as a possible reject reason: was anything chosen or
   changed after seeing test results?
5. Check fairness (do baselines get the same data, tuning and compute?) and what the model can actually see at inference.
6. Check the venue's own terms: does the draft claim retention, forgetting, causal structure or mechanisms it does not
   measure? Is "continual" earned by the experiments?
7. Name the 3 closest prior works and state what is new beyond "a new dataset" or "a new domain".
8. List the experiments you would require, whether or not they fit the deadline.
Scientific validity is a non-compensatory veto: novelty, thematic relevance, dataset size, statistical sophistication and
writing quality cannot compensate for an unsupported central claim. If the central claim is established, say so plainly;
a FATAL label needs a cited result that contradicts the claim or a missing control the claim depends on. Distinguish
experiments that are missing from existing results that actively weaken the claim. Audit statistical validity:
denominators, confidence intervals (clip, video and seed level), confounders, floor effects, multiple comparisons, and
readings of non-significant results.

PART 3. Area chair
  Meta Review by Area Chair, Continual Causality draft
  Metareview: <one paragraph: what the draft does and finds>
  Pros: <one line each>
  Cons: <one line each, naming the experiment or clarification that would fix it and its Part 1 row, if any>
  <a closing paragraph that weighs the pros against the cons and ends "Overall, I recommend <decision>.">
  Recommendation: <decision>
  Paper Decision
  Decision: <decision>
Default to reject if the central claim is not established, however rigorous the rest is. Then:
- Mark which required experiments can and cannot be done before Dec 8. Do not assume a proposed experiment or
  re-analysis will come out favourably: say how a positive, a negative and an inconclusive outcome would each change the
  recommendation.
- Rank all proposed improvements by their ability to resolve ❌ or 🟡 official-review rows and remove FATAL or MAJOR
  grounds, with time or GPU hours for each.

PART 4. Finish
4A. Verdict: current acceptance recommendation; decisive rejection grounds (with Part 1 row numbers); minimum evidence
required to change the verdict.
4B. Improvements: feasible improvements before Dec 8, ranked, each with what to cut to stay within 4 pages; fundamental
weaknesses that cannot be resolved before submission.
4C. Start with YES or NO on its own line: is any NEW GPU run needed before Dec 8? Say YES only when a run removes a
FATAL or MAJOR ground that a text, table or re-analysis fix with existing numbers cannot; then name the run and its
rough GPU hours.

PART 5. Double-blind check
List anything in the PDF (links, dataset names, self-citations, acknowledgements, metadata wording) that could reveal the
authors, and the anonymous replacement for each.

PART 6. Tone audit (tone only)
Find every line or paragraph that reads as NEGATIVE and self-critical, or as an ENGINEERING/operations report, instead of
a RESEARCH paper that leads with its contribution and novelty. Output a table:
# | page/section | quoted original (exact) | problem (negative / criticism / engineering-only) | rewrite
The rewrite must be positive, constructive and centred on the contribution, BUT it must keep every fact and every number
true: never remove an interval, never turn a non-significant difference into a win or a tie, never hide a negative
result, never add a claim the paper does not test. Rewrites change tone only: never soften or hide a genuine scientific
limitation that Parts 1 to 4 found. No em dashes. Finish with the 3 rewrites that matter most, and a rewritten abstract
(same facts, at most the current length) that opens with the contribution.

PART 7. Plan: short-term changes for the workshops, long-term GPU tasks for the conference
7A. Short term (workshops). One table of changes for the Continual Causality draft before Tue Dec 8, 3:59 AM PST (the
same shared text also reaches the Human-Centric AgMS draft, due Fri Dec 25, 8:59 PM PST), ranked by how many FATAL or
MAJOR grounds each removes:
  # | change | kind (writing / re-analysis of saved results / GPU run with rough hours) | Part 1 row or reviewer
  weakness it closes | what to cut to stay within 4 pages | this venue only or shared
7B. Long term (conference). The target is ICML 2027 main (abstract Thu Jan 14, full paper Fri Jan 22, 2027, both AoE;
8 pages, appendices unlimited). One table of GPU tasks, sorted by highest ROI first (acceptance gain per GPU hour on one
RTX PRO 6000, 96 GB):
  # | experiment (model scale, data, seeds) | what it tests and which official-review concern or reviewer weakness it
  answers | rough GPU hours | ROI (high / medium / low, with one line why) | how a positive, a negative and an
  inconclusive outcome would change the conference paper | latest start date to finish before Jan 14
7C. Spill-over into the workshops. Which 7B tasks could finish early enough to add results to a workshop draft
(Continual Causality by Dec 8, Human-Centric by Dec 25): task | draft | section, table or appendix where the result goes |
what to cut | what the draft says if the result is negative.
```

## STEP 4 (optional, lowest priority: attach the 2 calibration PDFs)

```text
[explain answers with colorful emojis (though not official)]
Last and least important: a short calibration against accepted papers. It must not change anything you concluded in
Steps 1 to 3. The 2 attached PDFs join 10 short papers ACCEPTED at AAAI workshops and bridges, 5 per PDF, each with at
most 4 pages of main text (page ranges are pages of each PDF):
PDF 1:
(1) How Well Can Vision-Language Models Understand Humans' Intention?, pp. 1-5 (ToM4AI, AAAI-25)
(2) From Biased Chatbots to Biased Agents, pp. 6-11 (TrustAgent, AAAI-26)
(3) How Does the Spatial Distribution of Pre-training Data Affect Geospatial Foundation Models?, pp. 12-22 (Good-Data, AAAI-25)
(4) "Are We Done Yet?": A Vision-Based Judge for Computer Use Agents, pp. 23-27 (TrustAgent, AAAI-26)
(5) Towards Adaptive Environment Generation for Training Embodied Agents, pp. 28-33 (Embodied AI reliability bridge, AAAI-26)
PDF 2:
(6) From IID to the Independent Mechanisms assumption in continual learning, pp. 1-5 (Continual Causality, AAAI-23, oral)
(7) Spurious Features in Continual Learning, pp. 6-9 (Continual Causality, AAAI-23, poster)
(8) Never Ending Reasoning and Learning: Opportunities and Challenges, pp. 10-13 (Continual Causality, AAAI-23, oral)
(9) Formal Safety Guarantees for Autonomous Vehicles using Barrier Certificates, pp. 14-17 (Embodied AI reliability bridge, AAAI-26)
(10) Fine-tuning LLMs for Tourist Trajectory Prediction using Field Experiment Data, pp. 18-22 (AI for Urban Planning, AAAI-26)
Papers 6 to 8 come from the earlier edition of this same bridge (PMLR one-column layout, about 2 AAAI pages each); weigh
them most. Judge each paper as if it were submitted to the Continual Causality bridge today.
Give no scores and no percentages. One table: accepted paper | Continual Causality draft ahead of it? (🟢 Draft wins /
⚪ Tie / 🔴 Paper wins) | one-line why. Then "Draft wins W of 10 (ties T, loses L)", the same count for papers 6 to 8
alone ("W of 3"), and at most 5 lines on what these papers did that the draft could borrow (framing or positioning only).
```

## Sources (checked Tue Dec 1, 2026)

Calibration papers of Step 4. Every acceptance was checked on an official page; "main text" is measured to the References heading.

<!-- joined-words: off --> <!-- why: paper titles, venue names and licence names are quoted verbatim -->
| # | PDF, pages | Paper | Accepted at | Main text | Source | Licence |
|---|---|---|---|---|---|---|
| 👥 1 | 1, pp. 1-5 | How Well Can Vision-Language Models Understand Humans' Intention? An Open-ended Theory of Mind Question Evaluation Benchmark | ToM4AI workshop, AAAI-25, poster ([list](https://sites.google.com/view/theory-of-mind-aaai-2025/poster-sessions)) | 3.8 p | [arXiv](https://arxiv.org/abs/2503.22093) | CC BY-SA 4.0 |
| 👥 2 | 1, pp. 6-11 | From Biased Chatbots to Biased Agents: Examining Role Assignment Effects on LLM Agent Robustness | TrustAgent workshop, AAAI-26, poster ([OpenReview](https://openreview.net/forum?id=WavZ34iiGB)) | 4.0 p | [arXiv](https://arxiv.org/abs/2602.12285) | CC BY 4.0 |
| 🧪 3 | 1, pp. 12-22 | How Does the Spatial Distribution of Pre-training Data Affect Geospatial Foundation Models? | Good-Data workshop, AAAI-25 ([OpenReview](https://openreview.net/forum?id=P4xkFMRyQJ)) | 4.0 p | [arXiv](https://arxiv.org/abs/2501.12535) | CC BY-SA 4.0 |
| 🧪 4 | 1, pp. 23-27 | "Are We Done Yet?": A Vision-Based Judge for Autonomous Task Completion of Computer Use Agents | TrustAgent workshop, AAAI-26, poster ([OpenReview](https://openreview.net/forum?id=cYKcJGsgnA)) | 3.9 p | [arXiv](https://arxiv.org/abs/2511.20067) | CC BY 4.0 |
| 🧪 5 | 1, pp. 28-33 | Towards Adaptive Environment Generation for Training Embodied Agents | Bridge "Making Embodied AI Reliable with Testing and Formal Verification", AAAI-26 ([program](https://www.tacps.org/program/)) | 4.1 p | [arXiv](https://arxiv.org/abs/2602.06366) | CC BY 4.0 |
| 🔁 6 | 2, pp. 1-5 | From IID to the Independent Mechanisms assumption in continual learning | Continual Causality bridge, AAAI-23, oral ([list](https://www.continualcausality.com/23/papers)) | 3.4 p, one column | [PMLR 208](https://proceedings.mlr.press/v208/ostapenko23a/ostapenko23a.pdf) | not stated |
| 🔁 7 | 2, pp. 6-9 | Spurious Features in Continual Learning | Continual Causality bridge, AAAI-23, poster (same list) | 3.4 p, one column | [PMLR 208](https://proceedings.mlr.press/v208/lesort23a/lesort23a.pdf) | not stated |
| 🔁 8 | 2, pp. 10-13 | Never Ending Reasoning and Learning: Opportunities and Challenges | Continual Causality bridge, AAAI-23, oral (same list) | 3.1 p, one column | [PMLR 208](https://proceedings.mlr.press/v208/natarajan23a/natarajan23a.pdf) | not stated |
| 🚗 9 | 2, pp. 14-17 | Formal Safety Guarantees for Autonomous Vehicles using Barrier Certificates | Bridge "Making Embodied AI Reliable with Testing and Formal Verification", AAAI-26 ([program](https://www.tacps.org/program/)) | 2.9 p | [arXiv](https://arxiv.org/abs/2601.09740) | CC BY-NC-ND 4.0 |
| 🚗 10 | 2, pp. 18-22 | Fine-tuning LLMs for Tourist Trajectory Prediction using Field Experiment Data | AI for Urban Planning workshop, AAAI-26 ([list](https://ai-for-urban-planning.github.io/AAAI26-workshop/papers.html)) | 3.6 p | [arXiv](https://arxiv.org/abs/2608.20830) | CC BY 4.0 |

Legend: 👥 human behaviour · 🧪 data for agent learning · 🔁 Continual Causality (earlier edition of the same bridge) · 🚗 mobility and traffic agents. About 3.4 one-column PMLR pages is roughly 2 AAAI pages.
