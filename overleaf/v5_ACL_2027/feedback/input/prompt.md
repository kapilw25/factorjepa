# Judge prompt: FactorJEPA for ACL 2027 (main conference, via ARR)

Built Mon Nov 30 2026 (owner: main-conference targets after the AAAI-27 workshops; same format as the SwiPO prompt in
cita_ecliptica/Overleaf_draft/v7_ACL_2027/feedback/input/prompt.md and the workshop prompt
overleaf/v4_AAAI_workshop/feedback/input/prompt.md).

Scope warning: FactorJEPA is a video-only model with no language component. ACL's closest area is "Multimodality and
Language Grounding to Vision, Robotics and Beyond"; no ACL paper on self-supervised video world models was found, so the
calibration set below mixes video-language, social-behaviour and cultural-shift papers. Step 2 asks the judges to rule
on scope first.

- STEP 1 attachment: `feedback/input/prev_acceptances/pdf/acl_00_combined_5main.pdf` (5 long papers accepted at ACL 2024 and ACL 2026 main conference; see Sources).
  The PDFs are papers by other authors, so they stay local and git-ignored (public repo); fetch them from the links below.
- STEP 2 attachment: none (venue context only).
- STEP 3 attachment: the FactorJEPA draft for this venue, `v5_ACL_2027/0_main.pdf` (not built yet).
- Save each judge's answers to `v5_ACL_2027/feedback/outputs/by_<model>/step1.md`, `step2.md`, `step3.md` (`<model>` = chatgpt, claude, gemini).

## STEP 1 (attach the combined PDF of 5 accepted papers)

```text
You are a senior reviewer for ACL 2027 (main conference, via ARR) in multimodality and language grounding to vision.
The attached PDF joins 5 long papers ACCEPTED at the ACL main conference, in this order:
(1) MMToM-QA: Multimodal Theory of Mind Question Answering, ACL 2024 (starts page 1; https://aclanthology.org/2024.acl-long.851/)
(2) Video-ChatGPT: Towards Detailed Video Understanding via Large Vision and Language Models, ACL 2024 (starts page 27; https://aclanthology.org/2024.acl-long.679/)
(3) OSCBench: Benchmarking Object State Change in Text-to-Video Generation, ACL 2026 (starts page 45; https://aclanthology.org/2026.acl-long.1425/)
(4) Exploring Collaboration Mechanisms for LLM Agents: A Social Psychology View, ACL 2024 (starts page 63; https://aclanthology.org/2024.acl-long.782/)
(5) Having Beer after Prayer? Measuring Cultural Bias in Large Language Models, ACL 2024 (starts page 127; https://aclanthology.org/2024.acl-long.862/)

Read all 5. Then write a calibration sheet I will use to judge a new paper:
1. For each paper, 3 lines: core claim, the main evidence, and what most likely got it accepted.
2. The common bar for acceptance at this venue: framing, novelty statement, evidence level
   (models, scales, seeds, baselines, human evaluation), statistics, figures, writing tone.
3. What these papers get away with (weaknesses that did NOT block acceptance).
4. The one sentence per paper that best sells its novelty (quote it).
5. How they write about limitations and negative results.
6. How they handle evaluation evidence: repeated runs, intervals, scorer validation, ablations.
7. What a submission must show to be accepted here, and what it may leave to the appendix.

Be concrete, cite page numbers. Do not judge any other paper yet; I will send it next.
```

## STEP 2 (no attachment: the venue)

```text
Next I will send one paper, "FactorJEPA", for ACL 2027 (main conference, via ARR). Keep this venue context in mind; do
not judge anything yet. Reply with one short paragraph on what its reviewers will look for first, and say whether a
video-only self-supervised world model with no language component is in scope for ACL, and what minimal language
grounding would make it so.

ACL 2027 reviews through ACL Rolling Review (ARR): double-blind, with a mandatory Limitations section and the
responsible NLP research checklist; dual submissions are not allowed. The closest area is "Multimodality and Language
Grounding to Vision, Robotics and Beyond".
Format: long paper, 8 pages of main text (one extra page for the final version); references, Limitations and
appendices do not count. Deadline: ARR submission Mon Jan 4, 2027, 11:59 PM UTC-12 (2027.aclweb.org).
The study has earlier non-archival versions submitted to four AAAI-27 workshops and an arXiv preprint (arXiv:2608.01049). The
preprint describes factorized layout-agent-interaction channels; the method that was trained and evaluated is a
three-stage clip curriculum with one predictor, and the new draft describes only that. Earlier versions were rejected
at the AAAI-27 main track (Phase 1) and the AAAI-27 student abstract program.
```

## STEP 3 (attach the draft PDF; the draft is not built yet)

```text
Now judge the attached FactorJEPA draft for ACL 2027 (main conference, via ARR). Use your Step 1 calibration sheet as
the bar.

Rules: be specific and honest. Cite page, section, table, figure or quoted sentence for every
point. Do not invent results the paper does not contain. Any suggestion must be doable before
the deadline (ARR submission Mon Jan 4, 2027, 11:59 PM UTC-12) and fit the page limit (long paper, 8 pages of main
text; references, Limitations and appendices do not count); say what to cut for anything you add.
A GPU is available (one 96 GB RTX PRO 6000): evaluation runs on existing checkpoints (about 40 minutes per model on
the 1,702-clip video-disjoint set) and new V-JEPA 2.1 1B training runs on 10k clips (about 4 GPU-hours each) are
allowed; full 115k-clip runs take about 30 GPU-hours or more, and 2B runs were not timed.

PART A. Acceptance probability: one number (0 to 100%) at ACL 2027 (main conference, via ARR), one paragraph why,
including the risk of an out-of-scope verdict; the 3 things most likely to make a reviewer reject, and the 3 strongest
points.

PART B. Ten rubrics: choose the 10 that ACL 2027 (main conference, via ARR) reviewers weigh most for this paper
(justify each in one line). Table: rubric | why it matters here | score /10 | evidence (page/section) |
the one change that adds the most. Total /100, compared with the 5 accepted papers.

PART C. Improvements before the deadline: up to 5, ranked by expected score gain. For each:
what it shows, what it needs (existing numbers, re-analysis, or a new run with model, data and
GPU hours), where it goes, which rubric it raises and by how much; plus what to CUT.

PART D. Tone audit: every line that reads as negative, self-critical, or an engineering report
instead of a research paper leading with its contribution. Table: # | page/section | quoted
original | problem | rewrite. Rewrites keep every fact and number true (never remove an
interval, never turn a non-significant difference into a win). No em dashes. Finish with the 3
rewrites that matter most and a rewritten abstract that opens with the contribution.

PART E. Prior reviews: for each concern in the official AAAI-27 reviews below (main track and student abstract), say
whether this draft answers it (quote where) or not, and what still needs to change.
```

Prior official reviews (both not accepted):
- AAAI-27 main track, Phase 1 reject: https://github.com/kapilw25/factorjepa/blob/main/overleaf/feedback_official/v1_AAAI27_main.md
- AAAI-27 student abstract, rejected (weak accept and borderline): https://github.com/kapilw25/factorjepa/blob/main/overleaf/feedback_official/v3_AAAI27_student_abstract.md

## Sources (checked Mon Nov 30 2026)

| What | Source | Why this paper |
|---|---|---|
| ACL 2027 deadline, 8 pages, ARR, dual-submission rule, areas | [ACL 2027 main call](https://2027.aclweb.org/calls/main/) | venue rules |
| MMToM-QA, ACL 2024 long (Outstanding Paper) | [ACL Anthology](https://aclanthology.org/2024.acl-long.851/) | video plus social reasoning about people |
| Video-ChatGPT, ACL 2024 long | [ACL Anthology](https://aclanthology.org/2024.acl-long.679/) | video model, new video dataset, ACL-style evaluation |
| OSCBench, ACL 2026 long | [ACL Anthology](https://aclanthology.org/2026.acl-long.1425/) | how video models handle state change over time |
| LLM agent collaboration, ACL 2024 long | [ACL Anthology](https://aclanthology.org/2024.acl-long.782/) | collective behaviour, social-science framing |
| CAMeL cultural bias, ACL 2024 long (Best Social Impact) | [ACL Anthology](https://aclanthology.org/2024.acl-long.862/) | Western-default models meeting a non-Western culture |

Our searches found no self-supervised video world-model or traffic-video long paper at the ACL 2024 to 2026 main conference.
