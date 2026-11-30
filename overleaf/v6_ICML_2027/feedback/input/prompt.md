# Judge prompt: FactorJEPA for ICML 2027 (main conference)

Built Mon Nov 30 2026 (owner: main-conference targets after the AAAI-27 workshops; same format as the SwiPO prompt in
cita_ecliptica/Overleaf_draft/v8_ICML_2027/feedback/input/prompt.md and the workshop prompt
overleaf/v4_AAAI_workshop/feedback/input/prompt.md).

- STEP 1 attachment: `feedback/input/prev_acceptances/pdf/icml_00_combined_5main.pdf` (5 papers accepted at ICML 2024, 2025 and 2026, chosen as the closest accepted work to FactorJEPA; see Sources).
  The PDFs are papers by other authors, so they stay local and git-ignored (public repo); fetch them from the links below.
- STEP 2 attachment: none (venue context only).
- STEP 3 attachment: the FactorJEPA draft for this venue, `v6_ICML_2027/0_main.pdf` (not built yet).
- Save each judge's answers to `v6_ICML_2027/feedback/outputs/by_<model>/step1.md`, `step2.md`, `step3.md` (`<model>` = chatgpt, claude, gemini).

## STEP 1 (attach the combined PDF of 5 accepted papers)

```text
You are a senior reviewer for ICML 2027 (main conference) in self-supervised video representation learning and world
models. The attached PDF joins 5 papers ACCEPTED at ICML, in this order:
(1) Genie: Generative Interactive Environments, ICML 2024 (starts page 1; https://proceedings.mlr.press/v235/bruce24a.html)
(2) DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning, ICML 2025 (starts page 22; https://proceedings.mlr.press/v267/zhou25t.html)
(3) VideoJAM: Joint Appearance-Motion Representations for Enhanced Motion Generation in Video Models, ICML 2025 (starts page 43; https://proceedings.mlr.press/v267/chefer25a.html)
(4) MS-TIP: Imputation Aware Pedestrian Trajectory Prediction, ICML 2024 (starts page 65; https://proceedings.mlr.press/v235/chib24a.html)
(5) VJEPA: Variational Joint Embedding Predictive Architectures as Probabilistic World Models, ICML 2026 (starts page 79; arXiv version https://arxiv.org/abs/2601.14354)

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
Next I will send one paper, "FactorJEPA", for ICML 2027 (main conference). Keep this venue context in mind; do not
judge anything yet. Reply with one short paragraph on what its reviewers will look for first.

ICML 2027 is double-blind and reviews in two stages: the area chair first decides whether a paper goes to full review,
and papers that would clearly not be accepted receive a first-stage rejection (confirmed by a senior area chair).
Reviewers look for original and rigorous research of significant interest to the machine learning community, with every
claim supported. For self-supervised video and world-model papers this means a clear technical contribution, comparison
with strong adaptation and representation baselines, more than one model scale, repeated runs, controlled ablations, and
claims scoped to the evidence.
Format: 8 pages for the main paper; references, the impact statement and appendices are unlimited, in one file.
Deadlines: abstract Thu Jan 14, 2027; full paper Fri Jan 22, 2027, both 11:59 PM AoE (OpenReview).
The study has earlier non-archival versions submitted to four AAAI-27 workshops (allowed: ICML's dual-submission policy excludes
workshops without published proceedings) and an arXiv preprint (arXiv:2608.01049). The preprint describes factorized
layout-agent-interaction channels; the method that was trained and evaluated is a three-stage clip curriculum with one
predictor, and the new draft describes only that. Earlier versions were rejected at the AAAI-27 main track (Phase 1)
and the AAAI-27 student abstract program.
```

## STEP 3 (attach the draft PDF; the draft is not built yet)

```text
Now judge the attached FactorJEPA draft for ICML 2027 (main conference). Use your Step 1 calibration sheet as the bar.

Rules: be specific and honest. Cite page, section, table, figure or quoted sentence for every
point. Do not invent results the paper does not contain. Any suggestion must be doable before
the deadline (abstract Thu Jan 14, 2027; full paper Fri Jan 22, 2027, AoE) and fit the page limit (8 pages for the
main paper; references, impact statement and appendices unlimited); say what to cut for anything you add.
A GPU is available (one 96 GB RTX PRO 6000): evaluation runs on existing checkpoints (about 40 minutes per model on
the 1,702-clip video-disjoint set) and new V-JEPA 2.1 1B training runs on 10k clips (about 4 GPU-hours each) are
allowed; full 115k-clip runs take about 30 GPU-hours or more, and 2B runs were not timed.

PART A. Acceptance probability: one number (0 to 100%) at ICML 2027 (main conference), one paragraph why; the
probability of a first-stage rejection; the 3 things most likely to make a reviewer reject, and the 3 strongest points.

PART B. Ten rubrics: choose the 10 that ICML 2027 (main conference) reviewers weigh most for this paper (justify
each in one line). Table: rubric | why it matters here | score /10 | evidence (page/section) |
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
| ICML 2027 dates, 8 pages, two-stage review, workshop rule | [ICML 2027 Call for Papers](https://icml.cc/Conferences/2027/CallForPapers) | venue rules |
| Genie, ICML 2024 | [PMLR v235](https://proceedings.mlr.press/v235/bruce24a.html) | world model learned from unlabeled video, new large video corpus |
| DINO-WM, ICML 2025 | [PMLR v267](https://proceedings.mlr.press/v267/zhou25t.html) | prediction in a frozen pretrained feature space, not pixels |
| VideoJAM, ICML 2025 (oral) | [PMLR v267](https://proceedings.mlr.press/v267/chefer25a.html) | training objective change for motion, same data and scale |
| MS-TIP, ICML 2024 | [PMLR v235](https://proceedings.mlr.press/v235/chib24a.html) | pedestrians under incomplete observations |
| VJEPA, ICML 2026 | [ICML 2026 poster](https://icml.cc/virtual/2026/poster/61579), [arXiv](https://arxiv.org/abs/2601.14354) | JEPA as a world model, robustness claims |

Not used: V-JEPA 2 and the V-JEPA intuitive-physics paper (our searches found no ICML acceptance); UniJEPA (ICML 2026 only
per its arXiv comment, no official page found). VJEPA's ICML 2026 proceedings PDF was not found, so the arXiv version is
attached.
