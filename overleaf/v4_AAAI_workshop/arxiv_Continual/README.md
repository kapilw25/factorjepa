# 📦 arXiv source: What Continual Adaptation Gains and Costs in a Video World Model under Shift and Partial Observability

> Owner, Thu Dec 24 2026: ZIP LaTeX source for arXiv with the OpenReview author list, all dependencies, not uploaded.
> Owner picks the same day: author block correct as shown, port the Dec 9 to 11 findings, red TODOs for H1 Round 2, H2,
> N35 and the G15 coherence rows, and keep the TODOs in the upload ZIP. Built Thu Dec 24 2026 4:36 PM PST. **Not uploaded.**

## 📤 Upload file

| Item | Value |
|---|---|
| 📦 ZIP | [upload ZIP](arxiv_Continual_source.zip), 9 files, 3.5 MB |
| 📄 PDF it compiles to | [0_main.pdf](0_main.pdf), 10 pages (main text, references, supplement S1 to S10) |
| ✅ arXiv check | unzipped into an empty folder, `pdflatex` twice with the shipped `main.bbl`: no error, no undefined reference, every page the same as 0_main.pdf |
| 🔁 Rebuild | run the [builder script](make_arxiv.py) in this folder with the tools venv |

## 🗂️ Files in the ZIP

| File | Bytes | What it is |
|---|---|---|
| main.tex | 66,875 | the whole paper in one file: every input expanded, comments removed, venue switches resolved |
| main.bbl | 7,920 | bibliography, so arXiv needs no BibTeX run |
| factorjepa.bib | 11,621 | the reference database behind main.bbl |
| aaai2027.sty | 16,915 | AAAI-27 style, preprint option (authors shown, no AAAI copyright line) |
| aaai2027.bst | 30,207 | AAAI-27 bibliography style |
| Figure 1 image (png) | 1,521,594 | figs folder, name 1 below |
| Figure 2 image (png) | 1,450,058 | figs folder, name 2 below |
| Figure 3 image (pdf) | 1,069,171 | figs folder, name 3 below |
| Figure 4 image (pdf) | 28,352 | figs folder, name 4 below |

Figure file names: 1 `figs/hook_gain_cost.png`, 2 `figs/denseworld_teaser_allreal.png`,
3 `figs/denseworld_vs_west_density_bold.pdf`, 4 `figs/g6_horizon.pdf`.

## 🧾 Source files the ZIP is built from

| Kind | Files |
|---|---|
| 📝 This paper's own text | [0_main.tex](0_main.tex): title, authors, abstract, introduction, Section 5, supplement headings |
| 🔗 Shared sections | 11 files of the common folder (list A below) |
| 🔢 Numbers | 2 macro files of the knowledge base (list B) |
| 📊 Tables | 10 table files of the knowledge base (list C) |
| 🖼️ Figures | the 4 figure files above, from the knowledge base |

- **A (common folder):** `preamble`, `links`, `fig_hook`, `fig_teaser`, `sec_data`, `sec_method`, `sec_eval`, `ladder_defs`,
  `tab_ladder_float`, `tab_ablations_hc`, `fig_horizon` (`disclosure` is read by the local build but never used, and left out of the ZIP).
- **B (numbers):** `numbers`, `numbers_icml`.
- **C (tables):** `tab_swap`, `tab_scene`, `tab_density_axes`, `tab_forecast`, `tab_stages`, `tab_m1`, `tab_oneseed`, `tab_m2`,
  `tab_western8`, `tab_retention`.

## 👀 The version the reviewers read

| Item | Value |
|---|---|
| 📄 Reviewed PDF | [submitted frozen PDF](../../official_review/AAAI_2027_Bridge_Continual_Causality_Novel_Submission_submitted_frozen.pdf), md5 789f48d5…, 10 pages (main plus supplement) |
| 🔒 Its source | commit 354f0526 (Tue Dec 8 2026), the [reviewed folder](../v5_Continual_Causality/) (FROZEN, never rebuilt) |
| 🏁 Decision | accepted Mon Dec 14 2026, ratings 3, 3 and 3, non-archival ([reviews](../../official_review/AAAI_2027_Bridge_Continual_Causality_Novel_Submission_review.md)) |

## ✏️ What changed against the reviewed PDF

| Change | Where |
|---|---|
| 👥 Authors: Wanaskar, Jena, Chadha, Sharma, Jain, Das, with affiliations and the independent-work footnote | page 1 |
| 🗑️ Page-1 footnote about other venues removed, anonymity notice gone | page 1 |
| 🔄 Dec 9 to 11 results ported: one-stage RAW keeps 97% of the gain, five seeds split in sign (about 17 needed), contraction on unseen cities, dispersion fix, forecasting head against persistence, frozen-encoder leaderboard, Kinetics-700 retention | abstract, Section 4, Table 4, Section 5 |
| 📊 Supplement tables at their current knowledge-base values (five-seed M1 table and the rest) | Tables S1 to S10 |
| 🔴 Red TODOs (5): H1 Round 2, H2 about 1,000 labels, N35 twice (Figure 3, Table S3 text), G15 coherence for seeds 2 and 3 | pages 2, 3, 4, 7 |

Gates on the build: check-table-yesno 14 tables 0 problems, AI signatures PASS, other-submission gate PASS, no venue name in
the ZIP source. The Human-Centric draft is unchanged by the shared edits (same text and pixels on every page).
