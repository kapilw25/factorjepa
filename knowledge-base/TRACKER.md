# Knowledge-base tracker: redundant and outdated

Written by kb_tracker.py every 15 minutes (cron, no Claude call) and on every draft build, last run Tue Dec 8 4:40 AM PST. Fails its line until each problem is fixed; paper builds still run. Do not edit by hand.

**Legend:** 🔁 redundant · ⏳ outdated · ❌ broken · ⚪ shown only · ✅ none · 🔧 to fix

| 🧩 Check | 🔢 Found | 📍 State |
|---|---|---|
| 🔁 same name, two values | 0 | ✅ none |
| 🔁 same name, same value | 0 | ✅ none |
| 🔁 same bytes | 0 | ✅ none |
| 🔁 picture outside | 2 | 🔧 to fix |
| ⏳ source newer | 0 | ✅ none |
| ⏳ picture stale | 10 | 🔧 to fix |
| ❌ missing file | 0 | ✅ none |
| ⚪ unused by open drafts | 1 | ⚪ shown |

🧒 ELI5: 12 things to tidy; each row below says what and where.

## 🔁 picture outside (2)

| 🖼️ File | ⚠️ Why |
|---|---|
| overleaf/v4_AAAI_workshop/v5_Continual_Causality/1_suppl.pdf | a regular file, not a link into knowledge-base/ |
| overleaf/v4_AAAI_workshop/v5_Continual_Causality/2_upload_main_plus_supplement.pdf | a regular file, not a link into knowledge-base/ |

🧒 ELI5: a picture was saved next to a paper instead of into the drawer; move it into knowledge-base/figures and leave a link.

## ⏳ picture stale (10)

| 🖼️ PDF | ⏳ Why |
|---|---|
| tab_density_axes.pdf | older than its inputs |
| tab_forecast.pdf | older than its inputs |
| tab_m1.pdf | older than its inputs |
| tab_m2.pdf | older than its inputs |
| tab_oneseed.pdf | older than its inputs |
| tab_retention.pdf | older than its inputs |
| tab_scene.pdf | older than its inputs |
| tab_stages.pdf | older than its inputs |
| tab_swap.pdf | older than its inputs |
| tab_western8.pdf | older than its inputs |

🧒 ELI5: the picture of the table is older than the table.

## ⚪ unused by open drafts (1)

| 📄 File |
|---|
| tab_density_axes.tex |

🧒 ELI5: no open paper uses this file; it may be left over.

## 🧪 Ablations

All ablations and where each draft shows them: [tracker_ablation.md](tracker_ablation.md) (ablation tracker: 35 ablations, 21 done, 13 in Continual, 18 in Human-Centric, 21 in ICML 2027, 11 missing).
