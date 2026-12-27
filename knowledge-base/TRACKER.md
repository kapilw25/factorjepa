# Knowledge-base tracker: redundant and outdated

Written by kb_tracker.py every 15 minutes (cron, no Claude call) and on every draft build, last run Sun Dec 27 3:21 AM PST. Fails its line until each problem is fixed; paper builds still run. Do not edit by hand.

**Legend:** 🔁 redundant · ⏳ outdated · ❌ broken · ⚪ shown only · ✅ none · 🔧 to fix

| 🧩 Check | 🔢 Found | 📍 State |
|---|---|---|
| 🔁 same name, two values | 0 | ✅ none |
| 🔁 same name, same value | 0 | ✅ none |
| 🔁 same bytes | 0 | ✅ none |
| 🔁 picture outside | 5 | 🔧 to fix |
| ⏳ source newer | 2 | 🔧 to fix |
| ⏳ picture stale | 21 | 🔧 to fix |
| ❌ missing file | 0 | ✅ none |
| ⚪ unused by open drafts | 16 | ⚪ shown |

🧒 ELI5: 28 things to tidy; each row below says what and where.

## 🔁 picture outside (5)

| 🖼️ File | ⚠️ Why |
|---|---|
| overleaf/v7_ICWM_2027/draft/0_main_8pages.pdf | a regular file, not a link into knowledge-base/ |
| overleaf/v7_ICWM_2027/draft/0_main_pagecheck.pdf | a regular file, not a link into knowledge-base/ |
| overleaf/v7_ICWM_2027/draft/appendix.pdf | a regular file, not a link into knowledge-base/ |
| overleaf/v4_AAAI_workshop/v5_Continual_Causality/1_suppl.pdf | a regular file, not a link into knowledge-base/ |
| overleaf/v4_AAAI_workshop/v5_Continual_Causality/2_upload_main_plus_supplement.pdf | a regular file, not a link into knowledge-base/ |

🧒 ELI5: a picture was saved next to a paper instead of into the drawer; move it into knowledge-base/figures and leave a link.

## ⏳ source newer (2)

| 📄 Table | 📦 Source | 🕒 Source changed |
|---|---|---|
| tab_ladder_n36.tex | src/utils/stats_reanalysis.py | Sun Dec 27 3:21 AM PST |
| tab_scene43_fdr.tex | src/utils/stats_reanalysis.py | Sun Dec 27 3:21 AM PST |

🧒 ELI5: the data changed after this table was made, so the table may be old.

## ⏳ picture stale (21)

| 🖼️ PDF | ⏳ Why |
|---|---|
| numbers.pdf | older than its inputs |
| numbers_icml.pdf | older than its inputs |
| tab_ablations.pdf | older than its inputs |
| tab_cities.pdf | older than its inputs |
| tab_composition.pdf | older than its inputs |
| tab_density_axes.pdf | older than its inputs |
| tab_diagnosis.pdf | older than its inputs |
| tab_forecast.pdf | older than its inputs |
| tab_ladder.pdf | older than its inputs |
| tab_ladder_n36.pdf | older than its inputs |
| tab_m1.pdf | older than its inputs |
| tab_m1_general.pdf | older than its inputs |
| tab_m2.pdf | older than its inputs |
| tab_oneseed.pdf | older than its inputs |
| tab_positioning.pdf | older than its inputs |
| tab_retention.pdf | older than its inputs |
| tab_scene.pdf | older than its inputs |
| tab_scene43_fdr.pdf | older than its inputs |
| tab_stages.pdf | older than its inputs |
| tab_swap.pdf | older than its inputs |
| tab_western8.pdf | older than its inputs |

🧒 ELI5: the picture of the table is older than the table.

## ⚪ unused by open drafts (16)

| 📄 File |
|---|
| tab_ablations.tex |
| tab_cities.tex |
| tab_composition.tex |
| tab_density_axes.tex |
| tab_forecast.tex |
| tab_ladder_n36.tex |
| tab_m1.tex |
| tab_m1_general.tex |
| tab_m2.tex |
| tab_oneseed.tex |
| tab_positioning.tex |
| tab_retention.tex |
| tab_scene43_fdr.tex |
| tab_stages.tex |
| tab_swap.tex |
| tab_western8.tex |

🧒 ELI5: no open paper uses this file; it may be left over.

## 🧪 Ablations

All ablations and where each draft shows them: [tracker_ablation.md](tracker_ablation.md) (ablation tracker: 36 ablations, 28 done, 14 in Continual, 28 in Human-Centric, 24 in ICML 2027, 18 missing).
