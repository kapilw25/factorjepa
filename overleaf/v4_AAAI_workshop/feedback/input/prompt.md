# Judge prompt: FactorJEPA 4-page drafts for the 3 open AAAI-27 venues

Updated Mon Nov 30 2026, 8:35 PM PST: Cog2Soc is submitted (Mon Nov 30, 3:46 AM PST) and dropped from all three steps (Step 1 now reads only Groups B to D); the 4-venue round of Nov 27 is in git history.

Updated Tue Dec 1 2026, ~7:00 PM PST (owner: follow BOTH official reviews in feedback_official/): Step 3 now judges each draft as 3 reviewers and an area chair in the official review layout, checks every concern of the two official reviews, and keeps the accepted papers only as a head-to-head calibration (no scores); drafts are named by venue.

Use a FRESH chat in each of ChatGPT, Claude and Gemini. Send STEP 1, wait for the answer, then STEP 2, wait, then STEP 3.
Attach the files with the chat's paperclip button. Every file is on the **Downloads** tab of the private [Workshop Deadlines](https://claude.ai/artifact/FemMusSPv4xxXJBTWGcw6b) page (open it while logged in to claude.ai):

- STEP 1 attachment: `aaai_ws_00_combined_10papers_4page.pdf` (10 accepted short papers, 55 pages, 1.8 MB; the judge reads only pages 12 to 55, Groups B to D, because pages 1 to 11 calibrated the submitted Cog2Soc draft): the **Save PDF** button on the Downloads tab. It is kept out of git because the papers are by other authors and the PMLR ones state no licence; this Mac keeps a copy at `prev_acceptances/pdf/` (gitignored).
- STEP 2 attachment: none (venue context only)
- STEP 3 attachments: the 2 official review files in the Official reviews table below, and one PDF per open venue (each is the draft for that venue, built from one shared source, all gates pass; the links follow main, so they always give the newest build):
  1. Data2AgentEx: [v4_Data2AgentEx/0_main.pdf](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/v4_Data2AgentEx/0_main.pdf)
  2. Continual Causality: [v5_Continual_Causality/0_main.pdf](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/v5_Continual_Causality/0_main.pdf)
  3. Human-Centric: [v1_Human_Centric/0_main.pdf](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/v1_Human_Centric/0_main.pdf)

Save each model's final review split by draft, one file per draft: `overleaf/v4_AAAI_workshop/feedback/output/<draft>/by_<model>.md` (`<draft>` = v1_Human_Centric, v4_Data2AgentEx, v5_Continual_Causality; `<model>` = chatgpt, claude, gemini). Each file keeps the shared parts and that draft's section.

The earlier one-venue prompts are in git history (Human-Centric) and in [prompt_v2_Cog2Soc.md](prompt_v2_Cog2Soc.md) (the fresh Claude judge loop on Cog2Soc).

## 📚 Calibration set (8 of the 10 accepted short papers in the combined PDF are used, grouped by the venue they calibrate)

Owner pick Fri Nov 27 2026 ~6:05 AM PST: venue-matched papers, each with at most 4 pages of main text, so the comparison is like for like (the earlier 7-paper AAAI-26 set had 4 papers of 7 to 8 pages and is retired; round 1 of the Cog2Soc judge used it). Every acceptance was checked on an official page; "main text" is measured to the References heading.

<!-- joined-words: off --> <!-- why: paper titles, venue names and licence names are quoted verbatim -->
| # | Pages in combined PDF | Paper | Accepted at | Main text | Source | Licence |
|---|---|---|---|---|---|---|
| 👥 1 (not used) | 1-5 | How Well Can Vision-Language Models Understand Humans' Intention? An Open-ended Theory of Mind Question Evaluation Benchmark | ToM4AI workshop, AAAI-25, poster ([list](https://sites.google.com/view/theory-of-mind-aaai-2025/poster-sessions)) | 3.8 p | [arXiv](https://arxiv.org/abs/2503.22093) | CC BY-SA 4.0 |
| 👥 2 (not used) | 6-11 | From Biased Chatbots to Biased Agents: Examining Role Assignment Effects on LLM Agent Robustness | TrustAgent workshop, AAAI-26, poster ([OpenReview](https://openreview.net/forum?id=WavZ34iiGB)) | 4.0 p | [arXiv](https://arxiv.org/abs/2602.12285) | CC BY 4.0 |
| 🧪 3 | 12-22 | How Does the Spatial Distribution of Pre-training Data Affect Geospatial Foundation Models? | Good-Data workshop, AAAI-25 ([OpenReview](https://openreview.net/forum?id=P4xkFMRyQJ)) | 4.0 p | [arXiv](https://arxiv.org/abs/2501.12535) | CC BY-SA 4.0 |
| 🧪 4 | 23-27 | "Are We Done Yet?": A Vision-Based Judge for Autonomous Task Completion of Computer Use Agents | TrustAgent workshop, AAAI-26, poster ([OpenReview](https://openreview.net/forum?id=cYKcJGsgnA)) | 3.9 p | [arXiv](https://arxiv.org/abs/2511.20067) | CC BY 4.0 |
| 🧪 5 | 28-33 | Towards Adaptive Environment Generation for Training Embodied Agents | Bridge "Making Embodied AI Reliable with Testing and Formal Verification", AAAI-26 ([program](https://www.tacps.org/program/)) | 4.1 p | [arXiv](https://arxiv.org/abs/2602.06366) | CC BY 4.0 |
| 🔁 6 | 34-38 | From IID to the Independent Mechanisms assumption in continual learning | Continual Causality bridge, AAAI-23, oral ([list](https://www.continualcausality.com/23/papers)) | 3.4 p, one column | [PMLR 208](https://proceedings.mlr.press/v208/ostapenko23a/ostapenko23a.pdf) | not stated |
| 🔁 7 | 39-42 | Spurious Features in Continual Learning | Continual Causality bridge, AAAI-23, poster (same list) | 3.4 p, one column | [PMLR 208](https://proceedings.mlr.press/v208/lesort23a/lesort23a.pdf) | not stated |
| 🔁 8 | 43-46 | Never Ending Reasoning and Learning: Opportunities and Challenges | Continual Causality bridge, AAAI-23, oral (same list) | 3.1 p, one column | [PMLR 208](https://proceedings.mlr.press/v208/natarajan23a/natarajan23a.pdf) | not stated |
| 🚗 9 | 47-50 | Formal Safety Guarantees for Autonomous Vehicles using Barrier Certificates | Bridge "Making Embodied AI Reliable with Testing and Formal Verification", AAAI-26 ([program](https://www.tacps.org/program/)) | 2.9 p | [arXiv](https://arxiv.org/abs/2601.09740) | CC BY-NC-ND 4.0 |
| 🚗 10 | 51-55 | Fine-tuning LLMs for Tourist Trajectory Prediction using Field Experiment Data | AI for Urban Planning workshop, AAAI-26 ([list](https://ai-for-urban-planning.github.io/AAAI26-workshop/papers.html)) | 3.6 p | [arXiv](https://arxiv.org/abs/2608.20830) | CC BY 4.0 |

Legend: 👥 Cog2Soc (submitted, not used) · 🧪 Data2AgentEx · 🔁 Continual Causality · 🚗 Human-Centric AgMS.

Limits of the set, said plainly:
- Data2AgentEx is a new bridge with no earlier edition, so its group comes from the nearest AAAI-25 and AAAI-26 workshops.
- The Continual Causality group is that bridge's own first edition, but in PMLR's one-column layout: about 3.4 one-column pages is roughly 2 AAAI pages, less text than our drafts.
- Human-Centric has 2 papers. Every AAAI-25 autonomous-driving workshop paper found ran 6 to 7 pages of main text.
- arXiv copies were measured where the workshop version sits only on OpenReview, so a camera-ready may differ slightly.
- Dropped: a 2-page extended abstract (Rank-O-ToM, ToM4AI AAAI-25), by the 4-page rule.

## STEP 1 (attach the combined PDF; the judge reads Groups B to D)

```text
You are a senior program-committee member for AAAI workshops and bridges on human behaviour modelling, agent data,
continual learning and mobility. The attached 55-page PDF joins short papers ACCEPTED at AAAI workshops and bridges,
each with at most 4 pages of main text, grouped by the venue type they calibrate (page ranges are pages of the combined PDF).
Use only Groups B to D below (pp. 12-55) and skip pp. 1-11, which calibrate a venue I no longer target:
Group B, data for agent learning (for a bridge on turning domain data into agent experience):
(3) How Does the Spatial Distribution of Pre-training Data Affect Geospatial Foundation Models?, pp. 12-22 (Good-Data, AAAI-25)
(4) "Are We Done Yet?": A Vision-Based Judge for Computer Use Agents, pp. 23-27 (TrustAgent, AAAI-26)
(5) Towards Adaptive Environment Generation for Training Embodied Agents, pp. 28-33 (Embodied AI reliability bridge, AAAI-26)
Group C, continual learning and causality (earlier edition of the same bridge; PMLR one-column layout):
(6) From IID to the Independent Mechanisms assumption in continual learning, pp. 34-38 (Continual Causality, AAAI-23)
(7) Spurious Features in Continual Learning, pp. 39-42 (Continual Causality, AAAI-23)
(8) Never Ending Reasoning and Learning: Opportunities and Challenges, pp. 43-46 (Continual Causality, AAAI-23)
Group D, mobility and traffic agents:
(9) Formal Safety Guarantees for Autonomous Vehicles using Barrier Certificates, pp. 47-50 (Embodied AI reliability bridge, AAAI-26)
(10) Fine-tuning LLMs for Tourist Trajectory Prediction using Field Experiment Data, pp. 51-55 (AI for Urban Planning, AAAI-26)

Read these 8. Then write a calibration sheet I will use to judge a new paper:

1. For each paper, 3 lines: core claim, the main evidence (tables/figures), and what most
   likely got it accepted.
2. The common bar for acceptance at a 4-page AAAI workshop or bridge paper: what every accepted
   paper has (framing, novelty statement, evidence level, statistics, figures, writing tone).
3. What these papers get away with (weaknesses that did NOT block acceptance).
4. How each paper states its contribution in the abstract and introduction: quote the one
   sentence per paper that best sells its novelty.
5. How they write about their own limitations and negative results (tone, placement, length).
6. How each paper handles evaluation evidence: repeated runs, variance or intervals, ablations,
   failure analyses, and whether it reports what did not work.
7. For each group B to D: what that community's reviewers reward most, and how its bar differs
   from the other groups (for example, Group C papers are vision and position papers; Group B
   papers lead with data or evaluation resources).

Be concrete, cite page numbers. Do not judge any other paper yet; I will send the venues next.
```

## STEP 2 (no attachment: the 3 venues)

```text
Next I will send 3 versions of one paper, each tailored to one AAAI-27 venue that is still open. All 3 share the same
data, method, results and tables; each has its own title, abstract, introduction and one discussion section for its venue.
Read the 3 venue descriptions below and keep them in mind; do not judge anything yet. Reply with one short paragraph per
venue saying what its reviewers will look for first.

Venue 1. From Domain Data to Agentic Experience: Bridging Data-Centric AI and Agent Learning (AAAI-27 Bridge, Data2AgentEx)
- URL: https://data2agentex.github.io/AAAI2027/ (OpenReview AAAI.org/2027/Bridge/Data2AgentEx)
- Deadline: Tue Dec 1 2026, 9:00 PM PST (OpenReview closes before the site's Dec 1 AoE). Notification Dec 13.
- About: "how can domain knowledge, data, and workflows become grounded, informative, and responsibly governed experience
  for learning and evaluating agents?" Five themes: workflow representation; experience production and management
  (demonstrations, logs, simulations, trace schemas, lineage); verification and evaluation (executable checks, expert
  review, learned evaluators, evaluation shortcuts, uncertainty); learning utility and transfer ("curricula, selection
  bias, training-test overlap, and controlled evaluation of transfer"); human and physical context (sensors, robots,
  consent, conditions for reuse). Reviews judge relevance, technical or empirical substance, clarity to a
  cross-disciplinary audience, and discussion value. Datasets, benchmarks and failure analyses are welcome.
- Track used: short paper, 4 pages (references and appendices not counted), AAAI-27 author kit, double-blind, non-archival.

Venue 2. Continual Causality Bridge, 4th edition, novel-work track (AAAI-27 Bridge)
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

Venue 3. Human-Centric Agentic Mobility Services (AAAI-27 Workshop W4, Human-Centric AgMS)
- URL: https://agentic-mobility-workshop.github.io/cfp.html (OpenReview AAAI.org/2027/Workshop/Human-Centric_AgMS)
- Deadline: Fri Dec 25 2026, 8:59 PM PST. Results Sat Jan 2 2027. Montreal, Feb 22 or 23 2027, in person.
- About: agentic AI for vehicles, fleets and traveller assistants needs human-centred design to be reliable and
  accountable; agency covers goal interpretation, social interaction, tool use and ethical reasoning, not only autonomy.
  Themes: (A) agentic vehicles and in-cabin services, including grounding plans in perception and "world models of
  traffic scenes"; (B) fleets, transit and traffic, including multi-agent RL and generative-agent city simulation;
  (C) travellers, drivers and road users, including communication with pedestrians and accessibility; (D) trustworthy
  deployment on real roads, including "benchmarks beyond driving metrics". Early-stage work, benchmark proposals and
  negative results are welcome.
- Track used: up to 4 pages excluding references, AAAI-27 author kit, double-blind, non-archival, concurrent
  submissions allowed.

The same work is a public arXiv preprint and was submitted to the non-archival AAAI-27 Cog2Soc bridge; an earlier
version was an AAAI-27 student abstract (not accepted). Each draft carries an anonymous page-1 footnote naming the other
venues, and each has its own title.
```

## STEP 3 (attach the 3 PDFs and the 2 official review files)

```text
[use colorful emojies (though not official) for easier eyeballing]
Now judge the 3 attached PDFs: the Data2AgentEx draft, the Continual Causality draft and the Human-Centric draft of
FactorJEPA, one per venue from Step 2. Also attached: the official reviews of earlier versions of this work (an AAAI-27
main-track reject and an AAAI-27 student-abstract reject). Use your Step 1 calibration sheet only in Part 4.

Rules for every part: be specific and honest. Cite page, section, table, figure or quoted sentence for every point. Do not
invent results the paper does not contain. Hard constraint for any suggestion: it must be doable before THAT VENUE's
deadline (Data2AgentEx: Tue Dec 1, 9:00 PM PST, about 2 hours; Continual Causality: Tue Dec 8, 3:59 AM PST; Human-Centric:
Fri Dec 25, 8:59 PM PST), and the paper must stay within 4 pages of main text (say what to cut for anything you add).
Shared sections change all 3 drafts at once, so say whether each change is for one venue or for all. One rented GPU box
(1x RTX PRO 6000, 96 GB) is available, so new training runs, inference and evaluation are allowed if they finish before
the deadline (give rough GPU hours), as are re-analysis of saved results, new tables or figures, and rewriting. A human
check of the automatic interaction pairs (100 pairs, 3 raters) is done and reported in the drafts; seed repeats exist for
the 1B FactorJEPA, RAW and LoRA runs. Always name a draft by its venue, never by a folder code.

EMOJIS (not part of the official format; for easier eyeballing only): on top of the official layout, use colorful
emojis. Keep every official heading's words exactly as written; the emoji goes in front of them. Start the answer with
this one-line legend and use the same codes everywhere:
  headings: 📝 Summary · 💪 Strengths · ⚠️ Weaknesses · 💬 Comments · ⚖️ Rating or Overall · 🎯 Confidence ·
            🧑‍⚖️ Area chair · 🏁 Decision
  severity: 🛑 FATAL · 🔶 MAJOR · 🔹 MINOR
  official-review concerns: ✅ fully resolved · 🟡 partially resolved · ❌ unresolved · ⬜ no longer central
  head-to-head cells: 🟢 Draft wins · ⚪ Tie · 🔴 Paper wins
  recommendation: 🟩 accept · 🟨 borderline · 🟥 reject

PART 1. Reviewer simulation (do this first; nothing later may soften it)
Act as 3 independent reviewers for each draft at its own venue. Each reviewer judges a draft only against what that
draft itself claims: extract each draft's central claim separately, and do not import claims of earlier versions that
this draft does not make. Do not compare with the accepted papers here, and do not read the official reviews or the other
drafts until Part 2.
Write each review exactly in the layout of the attached official reviews: the same headings, in the same order, and
nothing outside them:
  Official Review by Reviewer <1, 2 or 3>, <venue> draft
  Summary: <the central claim in one sentence, then what the draft does and finds>
  Strengths: <one numbered paragraph per strength>
  Weaknesses: <one numbered paragraph per weakness, each starting with [FATAL], [MAJOR] or [MINOR]>
  Justification of Recommendation: <one paragraph>
  Rating: <value>: <label>   (the venue's scale; if the venue publishes none: -1: Reject, 0: Borderline, +1: Accept)
  Confidence: <1 to 5>: <label>   (for example "3: The reviewer is fairly confident that the evaluation is correct")
Items 1 to 8 go inside those headings (item 1 in Summary, items 2 to 7 in Weaknesses, item 8 in Rating and Confidence).
Each reviewer must:
1. State the central claim in one sentence, list every result that tests it, and say whether the claim is established,
   partly established or not established.
2. Give the strongest alternative explanation of the main result and say whether any experiment rules it out.
3. Audit the metrics: one definition per metric across abstract, tables and appendix, whether results are measured only
   in the model's own latent space, and whether they hold under other reasonable choices.
4. Treat every limitation, change or admission the draft makes as a possible reject reason: was anything chosen or
   changed after seeing test results?
5. Check fairness (do baselines get the same data, tuning and compute?) and what the model can actually see at inference.
6. Name the 3 closest prior works and state what is new beyond "a new dataset" or "a new domain".
7. List the experiments you would require, whether or not they fit the deadline.
8. Give the Rating and the Confidence.
Scientific validity is a non-compensatory veto: novelty, thematic relevance, dataset size, statistical sophistication and
writing quality cannot compensate for an unsupported central claim. If the central claim is established, say so plainly;
a FATAL label needs a cited result that contradicts the claim or a missing control the claim depends on. Classify every
major weakness as FATAL (independently sufficient grounds for rejection), MAJOR (materially weakens the contribution) or
MINOR (does not materially affect acceptance). Distinguish experiments that are missing from existing results that
actively weaken the claim. Audit statistical validity: denominators, confidence intervals, confounders, floor effects,
multiple comparisons, and readings of non-significant results.

PART 2. Area chair
The area chair writes one meta-review per draft exactly in this layout:
  Meta Review by Area Chair, <venue> draft
  Metareview: <one paragraph: what the draft does and finds>
  Pros: <one line each>
  Cons: <one line each, naming the experiment or clarification that would fix it>
  <a closing paragraph that weighs the pros against the cons and ends "Overall, I recommend <decision>.">
  Recommendation: <decision>
  Paper Decision
  Decision: <decision>
Default to reject if the central claim is not established, however rigorous the rest is. Only now:
- Read BOTH attached official reviews (every reviewer of each, including the AI reviewer). Make one table per draft:
  concern (quoted, with reviewer) | fully resolved / partially resolved / unresolved / no longer central to this
  draft's claim | evidence in the draft (page/section). Ignore the authors' own notes in those files (the fact-check
  section and the submission facts); only the reviewers' text counts.
- Compare the 3 drafts on the same absolute scientific standard; assess venue fit separately. Do not use relative
  rankings as proxies for acceptance.
- Mark which experiments required in Part 1 can and cannot be done before each venue's deadline. Do not assume a
  proposed experiment or re-analysis will come out favourably: say how a positive, a negative and an inconclusive
  outcome would each change the recommendation.
- Rank proposed improvements by their ability to remove FATAL or MAJOR grounds for rejection.

PART 3. Finish, per draft, in this order:
- Current acceptance recommendation.
- Decisive rejection grounds.
- Minimum evidence required to change the verdict.
- Feasible improvements before the deadline.
- Fundamental weaknesses that cannot be resolved before submission.

PART 4. Calibration against the 8 accepted papers of Step 1 (never used for the decision in Parts 1 to 3)
RANKING RULE for this part: give no scores and no percentages. Every judgment is a head-to-head comparison of each
draft with each of the 8 accepted papers read in Step 1 (numbered 3 to 10 as there), each accepted paper judged as if it
were submitted to that draft's venue today. Each cell says "Draft wins", "Tie" or "Paper wins". Each row ends with
"Draft wins W of 8 (ties T, loses L)": a bigger W is better, 8 of 8 is the best.
4A. Acceptance: one table, accepted paper | Data2AgentEx draft ahead of it? | Continual Causality draft ahead of it? |
Human-Centric draft ahead of it? (each cell Draft wins / Tie / Paper wins) | one-line why; then, for each draft,
"Draft wins W of 8 (ties T, loses L)" and one paragraph on why.
4B. Ten rubrics: choose the 10 rubrics reviewers for these venues weigh most for this paper (justify each in one line).
Head-to-head table: three rows per rubric (one per draft), one column per accepted paper, each cell Draft wins / Tie /
Paper wins, and a last column "Draft wins W of 8" for that row.
4C. Which of the Part 2 improvements would also turn cells into "Draft wins", per draft, ranked by how many; plus what
to CUT to make room.

PART 5. Double-blind check
List anything in each PDF (links, dataset names, self-citations, acknowledgements, metadata wording) that could reveal
the authors, and the anonymous replacement for each.

PART 6. Tone audit, once per draft (name each draft by its venue; tone only)
Find every line or paragraph that reads as NEGATIVE and self-critical, or as an ENGINEERING/operations report, instead of
a RESEARCH paper that leads with its contribution and novelty. Output a table:
# | page/section | quoted original (exact) | problem (negative / criticism / engineering-only) | rewrite
The rewrite must be positive, constructive and centred on the contribution, BUT it must keep every fact and every number
true: never remove an interval, never turn a non-significant difference into a win or a tie, never hide a negative
result, never add a claim the paper does not test. Rewrites change tone only: never soften or hide a genuine scientific
limitation that Parts 1 to 3 found. No em dashes. Finish with the 3 rewrites that matter most, and a rewritten abstract
(same facts, at most the current length) that opens with the contribution.
```

## Official reviews of earlier versions (attach every file listed here in Step 3)

| Venue | Decision | File |
|---|---|---|
| AAAI-27 main track, submission 43837 | Reject (Phase 1), Sep 24 2026 | [v1_AAAI27_main.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/feedback_official/v1_AAAI27_main.md) |
| AAAI-27 student abstract, submission 30 | Reject, reviews released Wed Nov 18 2026 | [v3_AAAI27_student_abstract.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/feedback_official/v3_AAAI27_student_abstract.md) |

Add a row here when another venue's official reviews arrive; Step 3 reads every file in this table.
