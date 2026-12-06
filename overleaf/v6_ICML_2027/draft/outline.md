# 🏛️ ICML 2027 draft: outline (plan row N10)

Skeleton started Thu Dec 3 2026 (owner decision ~8:45 PM PST). Full writing Sun Jan 10 to Fri Jan 22, 2027; abstract Thu Jan 14 and paper Fri Jan 22, 11:59 PM AoE, OpenReview ([kit.json](../feedback/input/kit.json)). 8 pages main text; impact statement, AI use statement, references and appendix do not count. Template: official ICML 2027 kit (`icml2027.sty`, version dated Oct 30 2026).

## 📖 The story in 8 bullets

1. Video world models are kept current by continued pretraining, but what an update gains and what it costs are rarely measured apart.
2. Dense Indian street video is a sharp shift from lane-structured driving data: more agents, more pixels covered, a wider mix of road-user types, more agents cut by the frame edge.
3. We release DENSEWORLD-115k as an **evaluation set** (not yet a "validated benchmark": Benchmark gate open) with clip-, video- and city-disjoint test splits and a human check of its automatic labels.
4. Diagnosis: every update predicts masked and future content better than the frozen backbone, while the frozen backbone or plain continued pretraining keeps most temporal-coherence diagnostics (23 of 27 coherence cells go to the rival, 18 of them to those two).
5. Motion cosine on encoder features only: full fine-tuning leads at 10k, LoRA leads at 115k; the staged update is below RAW in all three seed pairs.
6. M1: the view effect on the Mask-ratio slope separates from zero in every seed and changes sign between seeds; seeds hold 99.5% of its variance, ~15 seeds would settle it; one-seed intervals hide this. Prediction costs (Future-frame, Forward L1) separate with 3 seeds.
7. M2: adapted encoders contract their features and lose motion-class structure (first account, L1 median shrinkage, failed its preregistration; the restated claim was preregistered before the Western data and survives there); enters the paper only after G2 or G4.
8. Controlled interventions: the schedule carries most of the predictive gain; views, stages, seeds and a background swap separate the rest; full fine-tuning at 115k (G3) and continual-learning rivals (G5) close the comparison.

## 📏 Page budget (main text, 8 pages)

| § | Section | Pages | Skeleton today |
|---|---|---|---|
| 1 | Introduction with contributions | 1.0 | draft text, 4 contribution bullets |
| 2 | Related work (continual adaptation, JEPA world models, evaluation suites) | 0.5 | draft text; 15-suite table in Appendix B |
| 3 | DENSEWORLD-115k, an evaluation set we release (data, splits, density, human check, release) | 1.5 | teaser, density figure, Tables 1 and 2 |
| 4 | What adaptation gains and costs (methods, 13 diagnostics, scene types, road users, transfer) | 1.75 | Table 3 (13 diagnostics, encoder-only Motion cosine) |
| 5 | Why the comparisons look the way they do (M1 variance split, M2 contraction) | 1.5 | model, Proposition 1, results; proof sketch slot |
| 6 | Controlled interventions on one staged update | 1.25 | Table 4 (ladder with seed means) |
| 7 | Discussion and limitations | 0.5 | draft text |
| | **Total** | **8.0** | main text now ends on page 6 (slots included) |

## 🧩 Which plan rows fill which slot

| Slot in the draft | Row | Where | What lands there |
|---|---|---|---|
| City-disjoint results | 🖥️ G4 | §3 Splits; §5.2 | retrained 1B arms scored on the 2,211-clip city subset; second M2 test set |
| H1 / H2 human labels | 👥 H1, H2, N28 | §3 Human check | 300-clip v1 round (occlusion question added), then about a thousand labels; Benchmark gate |
| Datasheet answers | 👤 N23 | §3 Release, Impact Statement | licence, consent and ethics review, takedown contact, host |
| Retention | 🖥️ G1 → N21 | §4 Road users and transfer; Table 4 | Western retention row for the 4 remaining 1B rivals |
| Horizon curve | 🖥️ G6 (after G2, N27 done) | §4 | per-step L1(Δt) figure |
| Seed term measured | 🖥️ G2 | §5.1 | 5-seed interval (half-width ~0.0038), a bound on the view effect |
| M2 gate and G6a to G6c | 🖥️ G2 or G4, then G6 | §5.2, abstract (red marker) | C1, C2 on a second held-out set; contraction of predictor outputs and targets; token-median share of the L1 gain |
| Full fine-tuning at 115k | 🖥️ G3 | §6, Table 3 | F column at 115k, source-video intervals |
| Continual-learning rivals | 🖥️ G5 (N19 done, N26 optional) | §6 | CaSSLe and EWC on the 13 diagnostics and Western |
| Text | ✍️ N10 (Jan 10) | §1, §5.1 proof sketch, §7, Appendix | intro lead, proof sketch, discussion, M2 preregistration in full |
| AI use statement | 👤 owner | after §7 | required by the ICML 2027 call |

## 🔧 Build and gates

```bash
# WHERE: devbox shell, folder overleaf/v6_ICML_2027/draft. CPU only.
set -o pipefail
/usr/bin/python3 -I tools/gen_numbers_icml.py 2>&1 | tee ../../../logs/icml_gen_numbers_$(date +%Y%m%d_%H%M%S).log   # numbers_icml.tex, tab_diagnosis.tex, tab_ladder.tex from the results JSONs
pdflatex -interaction=nonstopmode 0_main && bibtex 0_main && pdflatex -interaction=nonstopmode 0_main && pdflatex -interaction=nonstopmode 0_main
/usr/bin/python3 -I tools/check_draft.py 2>&1 | tee ../../../logs/icml_check_draft_$(date +%Y%m%d_%H%M%S).log      # build, pages, '??', em dash, claim words, anonymity, typed numbers, AI signatures, open slots
```

| File | Role |
|---|---|
| [paper](0_main.tex) | the paper; measured numbers only through macros |
| [ICML numbers](../../../knowledge-base/tables/numbers_icml.tex) | generated: ICML-only macros (`\nIc...`), each with a source comment naming the JSON and field |
| [diagnosis table](../../../knowledge-base/tables/tab_diagnosis.tex), [ladder table](../../../knowledge-base/tables/tab_ladder.tex) | generated tables (do not edit by hand) |
| [positioning table](../../../knowledge-base/tables/tab_positioning.tex) | Appendix B, from the [N4 notes](../notes/positioning_suites.md) |
| [diagnosis values](../../../knowledge-base/results/diag13_eval_metrics.json) | the 12 non-Motion diagnosis rows, copied from the eval metrics files on the outputs repository |
| [extra bib](icml_extra.bib) | references added to the [shared bib](../../v4_AAAI_workshop/common/factorjepa.bib) |
| [tools](tools/) | number generator and gate script |
| [kit example](icml2027_kit/example_paper.tex) | the kit's example, reference only |

Shared and read only: `../../v4_AAAI_workshop/common/numbers.tex`, `fig_teaser.tex`, `tab_composition.tex`, `tab_cities.tex`, `tab_stages.tex`, `tab_swap.tex`, `figs/`, `results/`, `factorjepa.bib`. Relative paths reach outside this folder, so an Overleaf upload needs those files copied in.

## ⚠️ Open points for the owner

| # | Point |
|---|---|
| 1 | Working title starts like the Continual Causality title; pick an ICML title before Jan 14 (double-blind: a near-identical title points to the workshop version). |
| 2 | Shared `numbers.tex` rounds two 115k percentages from rounded means (`\nFutPct` 2.7%, `\nMaskPct` 19%); the JSON gives 2.8% and 17.8%, which this draft uses. `\nPairFwd` is +.0036 from rounded pairs; the JSON mean is +0.0037. |
| 3 | Shared Motion macros still hold the head-included values (N32 drafts pending); this draft uses only `\nIc` encoder-only Motion macros. |
| 4 | M1's Motion cosine row in the [M1 result](../../../knowledge-base/results/m1_variance_split_1B10k_heldout.json) is on the old features; on encoder features the seed interval is −0.0074 to +0.0008 (all three pairs negative). A CPU rerun of the [M1 script](../../../src/utils/variance_split.py) on encoder features would give its full split. |
| 5 | Whether the PDF names the non-archival AAAI-27 workshop versions (ICML allows them; never name the arXiv preprint). |
