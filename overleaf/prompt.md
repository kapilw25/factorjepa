# Judge prompt: FactorJEPA, one file for every open submission

Copied from the HospitalBench and SwiPO judge prompts ([dataset-bench-lab prompt.md](https://github.com/kapilw25/dataset-bench-lab/blob/main/papers/p03-spatial-agent-bench/overleaf/prompt.md), [cita_ecliptica prompt.md](https://github.com/kapilw25/cita_ecliptica/blob/main/overleaf/prompt.md)) and filled with FactorJEPA's papers, reviews and run times (owner, Sun Dec 6 2026). Venue facts: [venues_all.json](https://github.com/kapilw25/dataset-bench-lab/blob/main/deadlines/venues_all.json) and [venues.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/venues.md) (Continual Causality deadline read from OpenReview Sun Dec 6 2026). Task list: [TODOs.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/TODOs.md), with deadlines, gates and budget in [plan_details.md](https://github.com/kapilw25/factorjepa/blob/main/knowledge-base/plan_details.md). Measured run times: [run_times.json](https://github.com/kapilw25/factorjepa/blob/main/overleaf/run_times.json), written by [measure_run_times.py](https://github.com/kapilw25/factorjepa/blob/main/overleaf/measure_run_times.py) from the GPU box job logs.

## Open papers

| Paper | Last deadline (PST) | Pages and track | Draft PDF |
|---|---|---|---|
| Continual Causality | Tue Dec 8 2026, 3:59 AM PST | novel-work track, short 4 p | https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/v5_Continual_Causality/0_main.pdf |
| Human-Centric AgMS | Fri Dec 25 2026, 8:59 PM PST | workshop paper, 4 p excluding references | https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/v1_Human_Centric/0_main.pdf |
| ACL 2027 | Tue Jan 5 2027, 3:59 AM PST | long 8 p or short 4 p, via ACL Rolling Review (call, ARR) | none yet (the v5_ACL_2027 folder holds only its judge kit) |
| ICML 2027 | Sat Jan 23 2027, 3:59 AM PST | main track, contribution type Datasets, Evaluations and Benchmarks, 8 p (dates) | https://github.com/kapilw25/factorjepa/blob/main/overleaf/v6_ICML_2027/draft/0_main.pdf (skeleton with 14 marked slots; full text from Jan 10) |

A paper drops out of this file after its last deadline. The AAAI-27 main track (rejected) and student abstract (not accepted) are closed; Cog2Soc (submitted Nov 30, results Thu Dec 10) and Data2AgentEx (submitted Dec 1, results Sun Dec 13) are submitted and are not listed.

**Owner decision (Sun Dec 6 2026): one FactorJEPA paper, covering all ablations, is submitted to both ACL 2027 and ICML 2027, with no split; open work is ranked by its return in acceptance points.** Venue rules on record: ARR does not consider a paper under review at another conference or journal and forbids submitting it elsewhere during the ARR review period ([ARR policies](https://aclrollingreview.org/about/policies)); ICML bars parallel submission of identical or substantially similar papers (2026 call; the 2027 wording is in the dual-submission section of the [call](https://icml.cc/Conferences/2027/CallForPapers)); the ARR January cycle and ICML reviewing overlap (ARR review dates not posted yet; ICML decides May 3 2027). ACL fit is weak for this study (it has no language component; ACL kit, Nov 30). Step 4 prices every TODO for both venues.

## How to run

Use a fresh chat in each of ChatGPT, Claude and Gemini, once per paper. The FIRST line of your Step 1 message is the JUDGE line, so the judge knows which venue box applies:

```text
JUDGE: Continual Causality
JUDGE: Human-Centric AgMS
JUDGE: ACL 2027
JUDGE: ICML 2027
```

Send each step as its own message and wait for each answer. Step 4 goes only AFTER the Step 3 verdict, so the task list cannot sway the draft score.

| Step | Send | Attach |
|---|---|---|
| 1 | the JUDGE line, then the Step 1 text | the two official-review files below |
| 2 | the Step 2 text (it holds every venue box) | nothing |
| 3 | the Step 3 text | the draft PDF named in the venue box of your JUDGE paper |
| 4 | the Step 4 text, after the Step 3 verdict, with the NOW line filled in (it prices TODOs.md for both ACL 2027 and ICML 2027, whichever JUDGE paper the chat started with) | [TODOs.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/TODOs.md) |
| 5 (optional, lowest priority) | the Step 5 text | Continual Causality or Human-Centric AgMS: `aaai_ws_00_combined_5papers_4page_1.pdf` and `_2.pdf` (Downloads tab of the private [Workshop Deadlines](https://claude.ai/artifact/FemMusSPv4xxXJBTWGcw6b) page, FactorJEPA card); ACL 2027: `v5_ACL_2027/feedback/input/prev_acceptances/pdf/acl_00_combined_5main.pdf`; ICML 2027: `v6_ICML_2027/feedback/input/prev_acceptances/pdf/icml_00_combined_5main.pdf` (both local only: papers by other authors stay out of this public repo) |

Official reviews of earlier versions (attach in Step 1):

| Venue | Decision | File |
|---|---|---|
| AAAI-27 main track, submission 43837 (several reviewers and an AI reviewer) | Reject (Phase 1), Thu Sep 24 2026 | [v1_AAAI27_main.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/official_review/v1_AAAI27_main.md) |
| AAAI-27 student abstract, submission 30 | Reject, reviews released Wed Nov 18 2026 | [v3_AAAI27_student_abstract.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/official_review/v3_AAAI27_student_abstract.md) |

Each venue box names where to save the answers (step1.md to step5.md).

## STEP 1 (attach both official-review files)

```text
JUDGE: <paper>   (the owner types this line first; it is not part of the text below)
[explain answers with colorful emojis (though not official)]
You are a senior program-committee member for the venue named in the JUDGE line at the top of this message. Attached are the OFFICIAL
reviews of two earlier versions of one paper (FactorJEPA): an AAAI-27 main-track reject (several reviewers plus an AI reviewer) and an
AAAI-27 student-abstract reject. These reviews are the main standard for everything that follows. Ignore the authors' own notes in those
files (the fact-check section and the submission facts); only the reviewers' text counts.

Do not judge any new draft yet. Build a concern checklist:
1. One numbered row per distinct concern: the reviewer (for example "Main R2", "Main AI", "Student R1 W3"), the exact quote, and the
   severity the reviewer implied (FATAL: grounds for rejection; MAJOR: weakens the contribution; MINOR: presentation).
2. Merge concerns that several reviewers raised, and say how many raised each.
3. Group the rows: (a) the central claim and its evidence; (b) metrics and statistics; (c) baselines, controls and fairness; (d) novelty
   and related work; (e) data, labels and generalisation; (f) clarity and presentation.
4. For each group, one line on what a revised paper must show to resolve it.
Keep the numbering; I will refer to these rows later.
```

## STEP 2 (no attachment: the venue boxes)

```text
[explain answers with colorful emojis (though not official)]
Next I will send one paper, "FactorJEPA", for the venue named in the JUDGE line of this chat. Below is one venue box per open venue.
Use only the box whose name is on the JUDGE line, keep that venue context in mind, and do not judge anything yet.
Reply with one short paragraph on what its reviewers will look for first.
Also say which rows of your Step 1 checklist matter most at this venue.

The study in one line: a video world model (V-JEPA 2.1, 1B and 2B) is adapted to crowded South Asian street video with a staged
three-stage clip curriculum (FactorJEPA) and compared with the same schedule on raw clips (RAW), LoRA, DoRA, full fine-tuning, plain
continued pretraining and the frozen backbone on 13 diagnostics; the research direction is diagnostic evaluation, then a mathematical
characterization (M1: variance split by seed, source video and clip; M2: why predictive gains cost motion structure), then a validated
DENSEWORLD-115k evaluation benchmark (115,687 clips, 714 videos, 22 cities; video- and city-disjoint test splits, human labels, five
density axes against BDD100K and nuScenes), then controlled training interventions (views, stages, seeds, background, data size).

Paper history: AAAI-27 main track (submission 43837, rejected in Phase 1, Sep 24 2026); an AAAI-27 student abstract (not accepted);
a public arXiv preprint (arXiv:2608.01049); non-archival AAAI-27 bridges Cog2Soc (submitted Nov 30) and Data2AgentEx (submitted Dec 1);
Continual Causality and Human-Centric AgMS drafts open. The workshop drafts carry an anonymous page-1 footnote naming the other venues.

VENUE BOX: Continual Causality   (applies when the JUDGE line says "Continual Causality")
- Deadline as listed (all times PST): Tue Dec 8, 3:59 AM (Dec 7 AoE, extended from Dec 2; the OpenReview form closes 4:59 AM, read Sun Dec 6 2026)
- Deadline used in Step 4 (PST): Tue Dec 8 2026, 3:59 AM PST
- Pages and track or contribution type: novel-work track, short paper, 4 pages excluding references and optional appendices
- Fit: world models under distribution shift (weak fit as built: "Causal L1" is only a metric name; the draft is framed as a diagnosis of what a continual update gains and costs)
- Results out: Fri Dec 11 (may slip after the extension)
- Rating scale: the venue publishes none: use -1 Reject, 0 Borderline, +1 Accept
- Review mode: double-blind, non-archival; "works must be original"
- Call facts: "how learning systems can continually build and maintain accurate causal world models when the world is non-stationary and only partially observed." Suggested topics include continual learning in non-stationary environments; causal structure for continual and non-stationary RL and world models; agents in dynamic, confounded and partially observable worlds; shortcut learning and confounding in non-stationary data; foundation models at the intersection of causal and continual learning (including continual pretraining); datasets, benchmarks and applications. Earlier editions were published in PMLR volumes 208 (2023) and 268 (2024). Bridge Feb 17 2027, Montreal.
- Official links: Continual Causality https://www.continualcausality.com/cfp/, OpenReview https://openreview.net/group?id=AAAI.org/2027/Bridge/Continual_Causality_Novel
- Draft PDF: https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/v5_Continual_Causality/0_main.pdf
- Save your answers as: overleaf/feedback/output/continual/by_<model>/step1.md to step5.md (<model> = chatgpt, claude, gemini)

VENUE BOX: Human-Centric AgMS   (applies when the JUDGE line says "Human-Centric AgMS")
- Deadline as listed (all times PST): Fri Dec 25, 8:59 PM
- Deadline used in Step 4 (PST): Fri Dec 25 2026, 8:59 PM PST
- Pages and track or contribution type: workshop paper, at most 4 pages excluding references
- Fit: best fit of the workshops: the call names "world models of traffic scenes" and asks for benchmarks; the draft is the diagnosis by scene type
- Results out: Sat Jan 2, 2027
- Rating scale: not in the repo sources: use the scale of the attached official reviews
- Review mode: double-blind, non-archival, concurrent work allowed
- Call facts: Human-Centric Agentic Mobility Services (W4), a one-day AAAI-27 workshop arguing that agentic AI for vehicles, fleets and traveller assistants needs human-centred design to be reliable and accountable; "agency" is read broadly (goal interpretation, social interaction, tool use, ethical reasoning). Theme A names world models of traffic scenes and grounding plans in perception; Theme D asks for benchmarks beyond driving metrics. Research, position, benchmark, dataset or systems papers; at most 4 pages excluding references, AAAI-27 kit; double-blind on OpenReview, at least 2 reviews; non-archival; work submitted elsewhere at the same time is allowed; at least one author attends in person. Early-stage work, benchmark proposals and negative results are welcome.
- Official links: Human-Centric AgMS https://agentic-mobility-workshop.github.io/cfp.html, OpenReview https://openreview.net/group?id=AAAI.org/2027/Workshop/Human-Centric_AgMS
- Draft PDF: https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/v1_Human_Centric/0_main.pdf
- Save your answers as: overleaf/feedback/output/human_centric/by_<model>/step1.md to step5.md (<model> = chatgpt, claude, gemini)

VENUE BOX: ACL 2027   (applies when the JUDGE line says "ACL 2027")
- Deadline as listed (all times PST): ARR Tue Jan 5, 3:59 AM (Jan 4 AoE); commitment TBA
- Deadline used in Step 4 (PST): Tue Jan 5 2027, 3:59 AM PST
- Pages and track or contribution type: long 8 p or short 4 p, via ACL Rolling Review (call, ARR)
- Fit: weak: the study has no language component (ACL kit, Nov 30); it fits only through a language-grounded angle (for example scene descriptions, multimodal evaluation or language agents), which no finished result covers yet
- Results out: TBA (commitment and notification TBD)
- Rating scale: the ARR scale (Overall Assessment, Soundness, Excitement, Confidence)
- Review mode: double-blind (ARR)
- Call facts: ACL 2027 is in Kyoto, Japan, Aug 17 to 22, 2027; papers go through ACL Rolling Review, ARR submission deadline Jan 4, 2027, 11:59 PM AoE (UTC-12); the ACL commitment deadline, notification and camera-ready are TBD on the official call (no date is guessed here); long papers 8 pages, short 4 pages; the only named track is the special theme Homogenization and Knowledge Collapse in LLMs; ARR's own dates page lists no January 2027 cycle dates yet. Multiple submissions (ARR policies page): ARR does not consider a paper that is under review at a journal or another conference at submission time, a paper submitted to ARR must not be submitted elsewhere during the ARR review period, and concurrent submissions are uploaded anonymized in the "concurrent submissions" field.
- Official links: ACL 2027 https://2027.aclweb.org/, call https://www.aclweb.org/portal/content/acl-2027-first-call-papers, ARR https://aclrollingreview.org/dates
- Draft PDF: none yet (no ACL draft exists: the owner attaches the newest FactorJEPA draft in Step 3)
- Save your answers as: overleaf/feedback/output/acl2027/by_<model>/step1.md to step5.md (<model> = chatgpt, claude, gemini)

VENUE BOX: ICML 2027   (applies when the JUDGE line says "ICML 2027")
- Deadline as listed (all times PST): abstract Fri Jan 15, 3:59 AM; full paper Sat Jan 23, 3:59 AM (Jan 14 and Jan 22 AoE, strict, no extensions)
- Deadline used in Step 4 (PST): Sat Jan 23 2027, 3:59 AM PST   [abstract: Fri Jan 15 2027, 3:59 AM PST]
- Pages and track or contribution type: main track, contribution type Datasets, Evaluations and Benchmarks, 8 p (dates)
- Fit: the target venue of the research direction (owner pick Dec 2 2026): diagnosis, M1 and M2, a validated benchmark and controlled interventions in one paper; results freeze Sun Jan 10, math gate Sun Dec 20
- Results out: Mon May 3, 2027 (first-stage rejections Tue Feb 23)
- Rating scale: not in the repo sources: use the scale of the attached official reviews
- Review mode: not stated in the repo sources: read it from the call
- Call facts: ICML 2027 is in Riocentro, Rio de Janeiro, Brazil, Jul 31 to Aug 6, 2027; abstract Jan 14 and full paper Jan 22, 2027, both 11:59 PM AoE (official call and dates pages); first-stage rejections Feb 23 and final decisions May 3, 2027 (time zone not stated); 8 pages of main text; the call has no separate datasets track, only the contribution type Datasets, Evaluations and Benchmarks inside the main track; work shown at a workshop without published proceedings does not break the dual-submission rule. Dual submissions: the ICML 2026 call barred papers identical or substantially similar to papers submitted in parallel to other conferences or journals; the 2027 wording is in the call's dual-submission section (read it on the call page before submitting). The owner plans the same FactorJEPA paper for ACL 2027 (ARR, Jan 5), so it would be under ARR review during ICML reviewing.
- Official links: ICML 2027 https://icml.cc/Conferences/2027/CallForPapers, dates https://icml.cc/Conferences/2027/Dates
- Draft PDF: https://github.com/kapilw25/factorjepa/blob/main/overleaf/v6_ICML_2027/draft/0_main.pdf (skeleton: main text 6 of 8 pages, 14 marked slots that later runs fill)
- Save your answers as: overleaf/feedback/output/icml2027/by_<model>/step1.md to step5.md (<model> = chatgpt, claude, gemini)
```

## STEP 3 (attach the draft PDF of your JUDGE paper)

```text
[explain answers with colorful emojis (though not official)]
Now judge the attached FactorJEPA draft for the venue named in the JUDGE line, using that venue's box from Step 2. The official reviews (your Step 1 checklist) are the main standard. Do not use any accepted paper in this step.

Rules for every part: be specific and honest. Cite page, section, table, figure or quoted sentence for every
point. Do not invent results the paper does not contain. Any suggestion (except the long-term experiments in Part 7B) must be doable before
the deadline in the venue box and fit its page limit (say what to cut for anything you add; appendices after the references are not counted
where the venue allows them).
Compute: one rented GPU box (RTX PRO 6000, 96 GB) is available and the owner launches every run, so prefer re-analysis of the saved results;
any new run you propose must name the methods (arms), model size (1B or 2B), data size (10k or 115k) and seeds. Do not estimate hours or
costs: they are priced separately.

EMOJIS (not part of the official format; for easier eyeballing only): on top of the official layout, use colorful
emojis. Keep every official heading's words exactly as written; the emoji goes in front of them. Start the answer with
this one-line legend and use the same codes everywhere:
  headings: 📝 Summary · 💪 Strengths · ⚠️ Weaknesses · 💬 Comments · ⚖️ Rating or Overall · 🎯 Confidence ·
            🧑‍⚖️ Area chair · 🏁 Decision
  severity: 🛑 FATAL · 🔶 MAJOR · 🔹 MINOR
  official-review concerns: ✅ fully resolved · 🟡 partially resolved · ❌ unresolved · ⬜ no longer central
  recommendation: 🟩 accept · 🟨 borderline · 🟥 reject

PART 1. Official-review resolution (do this first; it is the core of the answer)
One table with every row of your Step 1 checklist, in its numbering:
  # | concern (quoted, with reviewer) | ✅ / 🟡 / ❌ / ⬜ | evidence in this draft (page, section, table or quote) |
  what would close it before the deadline (writing, re-analysis, or a new run named by arms, model size, data size and seeds)
⬜ "no longer central" is allowed only when the draft no longer makes the claim the concern was about; quote the draft
to show it. Then list every ❌ and 🟡 row that a reviewer of THIS venue would still treat as FATAL or MAJOR, ranked.

PART 2. Reviewer simulation (nothing later may soften it)
Act as 3 independent reviewers for the FactorJEPA draft at the venue of the JUDGE line. Each reviewer judges the draft only against what it
itself claims: extract its central claim; do not import claims of earlier versions that this draft does not make. Each reviewer must say
which unresolved rows of Part 1 they would raise again, in their own words.
Write each review exactly in the layout of the attached official reviews: the same headings, in the same order, and nothing outside them:
  Official Review by Reviewer <1, 2 or 3>
  Summary: <the central claim in one sentence, then what the draft does and finds>
  Strengths: <one numbered paragraph per strength>
  Weaknesses: <one numbered paragraph per weakness, each starting with [FATAL], [MAJOR] or [MINOR] and, where it repeats an official
               concern, the Step 1 row number>
  Justification of Recommendation: <one paragraph>
  Rating: <value>: <label>   (the venue box's scale; ACL 2027 uses the four ARR ratings: Overall Assessment, Soundness, Excitement, Confidence)
  Confidence: <1 to 5>: <label>
Items 1 to 8 go inside those headings (item 1 in Summary, items 2 to 7 in Weaknesses, item 8 in the ratings). Each reviewer must:
1. State the central claim in one sentence, list every result that tests it, and say whether the claim is established, partly
   established or not established.
2. Give the strongest alternative explanation of the main result (for example, the gain comes from seed noise, from the curriculum's
   clip selection rather than its stages, or from a metric measured only in the model's own latent space) and say whether any
   experiment rules it out.
3. Audit the metrics: one definition per metric across abstract, tables and appendix, whether results are measured only in the model's
   own latent space, and whether they hold under other reasonable choices (test split, horizon, encoder features).
4. Treat every limitation, change or admission the draft makes as a possible reject reason: was anything chosen or changed after seeing
   test results?
5. Check fairness (do baselines get the same data, tuning and compute?) and whether the method does more than RAW, the same schedule on
   raw clips.
6. Name the 3 closest prior works and state what is new beyond "a new dataset" or "a new domain".
7. List the experiments you would require, whether or not they fit the deadline.
8. Give the ratings.
Scientific validity is a non-compensatory veto: novelty, thematic relevance, dataset size, mathematical sophistication and writing quality
cannot compensate for an unsupported central claim. If the central claim is established, say so plainly; a FATAL label needs a cited result
that contradicts the claim or a missing control the claim depends on. Classify every major weakness as FATAL (independently sufficient
grounds for rejection), MAJOR (materially weakens the contribution) or MINOR (does not materially affect acceptance). Distinguish
experiments that are missing from existing results that actively weaken the claim. Audit statistical validity: seeds and variance,
denominators, confidence intervals (clip, video and seed level), confounders, multiple comparisons, and readings of non-significant
results.

PART 3. Area chair
The area chair writes one meta-review:
  Meta Review by Area Chair
  Metareview: <one paragraph: what the draft does and finds>
  Pros: <one line each>
  Cons: <one line each, naming the experiment or clarification that would fix it and its Part 1 row, if any>
  <a closing paragraph that weighs the pros against the cons and ends "Overall, I recommend <decision>.">
  Recommendation: <decision>
Default to reject if the central claim is not established, however rigorous the rest is. Then:
- Mark which experiments required in Part 2 can and cannot be done before the deadline. Do not assume a proposed
  experiment or re-analysis will come out favourably: say how a positive, a negative and an inconclusive outcome would
  each change the recommendation.
- Rank all proposed improvements by their ability to resolve ❌ or 🟡 official-review rows and remove FATAL or MAJOR
  grounds.

PART 4. Finish
4A. Verdict: current acceptance recommendation; decisive rejection grounds (with Part 1 row numbers); minimum evidence
required to change the verdict.
4B. Improvements: feasible improvements before the deadline, ranked, each with what to cut to stay within the page limit; fundamental
weaknesses that cannot be resolved before submission.
4C. Start with YES or NO on its own line: is any NEW GPU run needed before the deadline? Say YES only when a run removes a
FATAL or MAJOR ground that a text, table or re-analysis fix with existing numbers cannot; then name the run (arms, model size, data size,
seeds).

PART 5. Anonymity check
If the venue is double-blind or anonymous (the venue box or its call says so), list anything in the PDF (links, dataset names, self-citations,
acknowledgements, metadata wording) that could reveal the authors, and the anonymous replacement for each. Otherwise write "not applicable".

PART 6. Tone audit (tone only): every line that reads as negative, self-critical, or an engineering report
instead of a research paper leading with its contribution. Table: # | page/section | quoted
original | problem | rewrite. Rewrites keep every fact and number true (never remove an
interval, never turn a non-significant difference into a win). No em dashes. Finish with the 3
rewrites that matter most and a rewritten abstract that opens with the contribution. Rewrites change tone only: never soften or hide a genuine
scientific limitation that Parts 1 to 4 found.

PART 7. Plan
7A. Short term. One table of changes before the deadline for this draft, ranked by how many FATAL or MAJOR grounds each removes:
  # | change | kind (writing / re-analysis of saved results / new run by arms, model size, data size, seeds) | official concern or reviewer weakness it closes | what to cut to stay within the page limit
7B. Long term. One table of experiments that the venue's reviewers would require and that cannot finish before the deadline (no hours, no costs):
  # | experiment (arms, model size, data size, seeds) | which reviewer weakness it answers | how a positive, a negative and an inconclusive outcome would change the paper
```

## STEP 4 (separate message after the Step 3 verdict; attach TODOs.md)

```text
[explain answers with colorful emojis (though not official)]
NOW: <the owner types the current California date and time here, for example Sun Dec 6 2026, 9:00 PM PST>

This is a separate task, sent after your Step 3 verdict. Your Step 3 verdict and scores stay exactly as they are; do not revise them.
Attached is TODOs.md, the one list of open work for FactorJEPA. One FactorJEPA paper, covering all ablations, will be submitted to BOTH ACL 2027 and ICML 2027 (owner decision, no split), whichever paper is on the JUDGE line of this chat. Price every open row of TODOs.md for both venues and rank the rows by return: acceptance points gained per hour.

The paper follows the research direction at the top of TODOs.md (diagnostic evaluation, mathematical characterization, validated DENSEWORLD-115k evaluation benchmark, controlled training interventions) and ICML's contribution type Datasets, Evaluations and Benchmarks. The study has no language component: say what the ACL version would need that no TODO row covers yet, and which reviewer concern from Step 1 matters more at ACL than at ICML.

Open papers and the deadline each is judged against (PST):
- Continual Causality: Tue Dec 8 2026, 3:59 AM PST
- Human-Centric AgMS: Fri Dec 25 2026, 8:59 PM PST
- ACL 2027: Tue Jan 5 2027, 3:59 AM PST
- ICML 2027: Sat Jan 23 2027, 3:59 AM PST   (abstract Fri Jan 15 2027, 3:59 AM PST; results freeze Sun Jan 10 2027)

Measured run times. This is the ONLY source for hours. If a row's run type is not in the table, hours are "no measurement": do not guess, do not borrow a nearby number.

| Run type | Hours per unit: median (middle half) | n | Where measured |
|---|---|---|---|
| Training, 1B (V-JEPA 2.1 ViT-g) staged schedule, 10k set, 1 seed (FactorJEPA, RAW or random views) | 4.39 (4.38 to 4.39) | 3 | GPU box job logs, run_train.sh start to exit 0 |
| Held-out evaluation, 1 trained 1B arm, 1,702 clips from 136 unseen videos | 0.55 (0.55 to 0.62) | 7 | GPU box job logs, arm start to arm done |
| Training at 115k, 1B, the July run set (FactorJEPA and LoRA together) | 77.4 (one run set) | 1 | July job logs, cost review Fri Dec 4 2026 |
| GPU box: measured jobs running at once while busy | 1.0 | 10 finished jobs | GPU box job logs, Nov 28 to 29 2026 (17.4 busy hours) |

The 10k hours were measured on the RTX PRO 6000 box with one job at a time.

Run types with no measurement (write "no measurement" for hours and finish time; never guess):
- Training of LoRA, DoRA, full fine-tuning, CaSSLe or EWC rivals (no finished run of these is in the synced box logs)
- Any 2B training or evaluation run, and evaluation at 115k (the 115k test was planned, not timed)
- Retention and horizon evaluations (G1, G6) and the H1 clip cutting on the box (G7)
- City held-out retrain (G4) and the data-size curve (G8): their TODO rows give estimates, not measurements
- CPU re-analysis of saved results (new tables, bootstrap intervals, variance splits)
- Writing, literature and release tasks (paper sections, datasheet, licence, positioning)
- Human rating time (the rating page has no timed session yet)

Rows to price: every row of TODOs.md whose status is not fully done (partly done counts for its open part; a blocked row counts and is flagged blocked; a row that waits for the owner counts and is flagged as such). One output row each, with these columns:
  # (the TODO id) | type (GPU run, CPU re-analysis, human rating or writing) | papers it helps (ACL, ICML, Continual Causality, Human-Centric AgMS; the JUDGE paper first) |
  expected gain in acceptance points, ACL and ICML separately (the change in YOUR acceptance probability at each venue, in percentage points, if the result comes out as the paper needs it; one clause naming the weakness it addresses; 0 for a venue it does not help) |
  hours (runs or questions the row names x measured hours per unit from the table, divided by the box concurrency for GPU runs; show the arithmetic; "no count in the row" or "no measurement" when either is missing) |
  finish time (see lanes below) and "fits" or "late" against ACL (Tue Jan 5 2027, 3:59 AM PST) and ICML (abstract Fri Jan 15, paper Sat Jan 23 2027, 3:59 AM PST; results freeze Sun Jan 10), and against Continual Causality or Human-Centric AgMS if it helps that draft |
  gain per hour (ACL gain plus ICML gain, divided by hours; "n/a" when hours are not measured) |
  at risk / unverified (one reason: late, blocked, waits for the owner, no measurement, no run count, or gain under 0.5 point; and the one step that keeps the task from slipping)

Lanes for finish times: GPU runs share one box and run one task after another in the order of your ranking, so a GPU task finishes at NOW plus the hours of every higher-ranked GPU task plus its own. Human rating runs in its own lane, in parallel with the GPU. CPU and writing tasks with no measurement have finish time "unknown".

Then give:
1. The top 5 rows overall, ranked by gain per hour (ACL gain plus ICML gain) among rows that fit before the ACL deadline or the ICML results freeze and have measured hours; break ties by the larger gain. For each: the first action to take now, and whether it lands before ACL (Jan 5), before the ICML freeze (Jan 10), or only before the ICML paper deadline (Jan 23).
2. "At risk / unverified": every row that is not in the top 5, one line each with its reason and the owner step that keeps it from slipping silently.
3. One line naming any row where your gain estimate depends on a result you cannot know (so the owner treats it as unverified).
```

## STEP 5 (optional, lowest priority: attach the calibration PDFs of your JUDGE paper)

```text
[explain answers with colorful emojis (though not official)]
Last and least important. A short calibration against accepted papers. It must not change anything you concluded in Steps 1 to 4.
Use only the block for the venue on your JUDGE line.

Continual Causality or Human-Centric AgMS: the 2 attached PDFs join 10 short papers ACCEPTED at AAAI workshops and bridges, 5 per PDF,
each with at most 4 pages of main text (page ranges are pages of each PDF):
PDF 1 (aaai_ws_00_combined_5papers_4page_1.pdf):
(1) How Well Can Vision-Language Models Understand Humans' Intention?, pp. 1-5 (ToM4AI, AAAI-25)
(2) From Biased Chatbots to Biased Agents, pp. 6-11 (TrustAgent, AAAI-26)
(3) How Does the Spatial Distribution of Pre-training Data Affect Geospatial Foundation Models?, pp. 12-22 (Good-Data, AAAI-25)
(4) "Are We Done Yet?": A Vision-Based Judge for Computer Use Agents, pp. 23-27 (TrustAgent, AAAI-26)
(5) Towards Adaptive Environment Generation for Training Embodied Agents, pp. 28-33 (Embodied AI reliability bridge, AAAI-26)
PDF 2 (aaai_ws_00_combined_5papers_4page_2.pdf):
(6) From IID to the Independent Mechanisms assumption in continual learning, pp. 1-5 (Continual Causality, AAAI-23, oral)
(7) Spurious Features in Continual Learning, pp. 6-9 (Continual Causality, AAAI-23, poster)
(8) Never Ending Reasoning and Learning: Opportunities and Challenges, pp. 10-13 (Continual Causality, AAAI-23, oral)
(9) Formal Safety Guarantees for Autonomous Vehicles using Barrier Certificates, pp. 14-17 (Embodied AI reliability bridge, AAAI-26)
(10) Fine-tuning LLMs for Tourist Trajectory Prediction using Field Experiment Data, pp. 18-22 (AI for Urban Planning, AAAI-26)
For Continual Causality weigh papers 6 to 8 most (the earlier edition of the same bridge); for Human-Centric AgMS weigh papers 9 and 10
most (mobility and traffic agents).

ACL 2027: the attached acl_00_combined_5main.pdf joins 5 papers ACCEPTED at the ACL main conference:
(1) MMToM-QA: Multimodal Theory of Mind Question Answering, ACL 2024 (starts page 1)
(2) Video-ChatGPT: Towards Detailed Video Understanding via Large Vision and Language Models, ACL 2024 (starts page 27)
(3) OSCBench: Benchmarking Object State Change in Text-to-Video Generation, ACL 2026 (starts page 45)
(4) Exploring Collaboration Mechanisms for LLM Agents: A Social Psychology View, ACL 2024 (starts page 63)
(5) Having Beer after Prayer? Measuring Cultural Bias in Large Language Models, ACL 2024 (starts page 127)

ICML 2027: the attached icml_00_combined_5main.pdf joins 5 papers ACCEPTED at the ICML main conference:
(1) Genie: Generative Interactive Environments, ICML 2024 (starts page 1)
(2) DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning, ICML 2025 (starts page 22)
(3) VideoJAM: Joint Appearance-Motion Representations for Enhanced Motion Generation in Video Models, ICML 2025 (starts page 43)
(4) MS-TIP: Imputation Aware Pedestrian Trajectory Prediction, ICML 2024 (starts page 65)
(5) VJEPA: Variational Joint Embedding Predictive Architectures as Probabilistic World Models, ICML 2026 (starts page 79)

Judge each paper as if it were submitted today to the venue on your JUDGE line.
RANKING RULE: give no scores and no percentages; every judgment is head-to-head. One table: accepted paper | the FactorJEPA draft ahead of
it? (🟢 Draft wins / ⚪ Tie / 🔴 Paper wins) | one-line why.
Then "Draft wins W of N (ties T, loses L)" (N is 10 for the workshops and 5 for ACL and ICML; a bigger W is better),
and at most 5 lines on what these papers did that the draft could borrow (framing or positioning only).
```

## Sources (venue data read Sat Dec 05 2026, 05:59 AM PST; Continual Causality deadline read Sun Dec 6 2026)

Venue calls come from [venues_all.json](https://github.com/kapilw25/dataset-bench-lab/blob/main/deadlines/venues_all.json) and [venues.md](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/venues.md); calibration papers are listed with their sources in the [workshop prompt](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/feedback/input/prompt.md), the [ACL kit](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v5_ACL_2027/feedback/input/prompt.md) and the [ICML kit](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v6_ICML_2027/feedback/input/prompt.md).

| What | Source | Why this paper |
|---|---|---|
| Continual Causality: call | [official](https://www.continualcausality.com/cfp/) | venue rules |
| Continual Causality: OpenReview | [official](https://openreview.net/group?id=AAAI.org/2027/Bridge/Continual_Causality_Novel) | deadline (form closes Tue Dec 8, 4:59 AM PST) |
| Human-Centric AgMS: call | [official](https://agentic-mobility-workshop.github.io/cfp.html) | venue rules |
| Human-Centric AgMS: OpenReview | [official](https://openreview.net/group?id=AAAI.org/2027/Workshop/Human-Centric_AgMS) | venue rules |
| ACL 2027: ACL 2027 | [official](https://2027.aclweb.org/) | venue rules |
| ACL 2027: call | [official](https://www.aclweb.org/portal/content/acl-2027-first-call-papers) | venue rules |
| ACL 2027: ARR | [official](https://aclrollingreview.org/dates) | venue rules |
| ICML 2027: ICML 2027 | [official](https://icml.cc/Conferences/2027/CallForPapers) | venue rules |
| ICML 2027: dates | [official](https://icml.cc/Conferences/2027/Dates) | venue rules |
| ARR multiple-submission policy | [official](https://aclrollingreview.org/about/policies) | venue rule on record for the both-venues decision |

Older FactorJEPA judge files, kept for the record: [AAAI-27 workshops prompt](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v4_AAAI_workshop/feedback/input/prompt.md), [ACL kit](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v5_ACL_2027/feedback/input/prompt.md), [ICML kit](https://github.com/kapilw25/factorjepa/blob/main/overleaf/v6_ICML_2027/feedback/input/prompt.md).
