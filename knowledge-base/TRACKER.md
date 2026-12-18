# Knowledge-base tracker: redundant and outdated

Written by kb_tracker.py every 15 minutes (cron, no Claude call) and on every draft build, last run Fri Dec 18 1:00 AM PST. Fails its line until each problem is fixed; paper builds still run. Do not edit by hand.

**Legend:** 🔁 redundant · ⏳ outdated · ❌ broken · ⚪ shown only · ✅ none · 🔧 to fix

| 🧩 Check | 🔢 Found | 📍 State |
|---|---|---|
| 🔁 same name, two values | 0 | ✅ none |
| 🔁 same name, same value | 0 | ✅ none |
| 🔁 same bytes | 0 | ✅ none |
| 🔁 picture outside | 3 | 🔧 to fix |
| ⏳ source newer | 0 | ✅ none |
| ⏳ picture stale | 0 | ✅ none |
| ❌ missing file | 0 | ✅ none |
| ⚪ unused by open drafts | 1 | ⚪ shown |

🧒 ELI5: 3 things to tidy; each row below says what and where.

## 🔁 picture outside (3)

| 🖼️ File | ⚠️ Why |
|---|---|
| overleaf/v6_ICML_2027/draft/0_main_8pages.pdf | a regular file, not a link into knowledge-base/ |
| overleaf/v4_AAAI_workshop/v5_Continual_Causality/1_suppl.pdf | a regular file, not a link into knowledge-base/ |
| overleaf/v4_AAAI_workshop/v5_Continual_Causality/2_upload_main_plus_supplement.pdf | a regular file, not a link into knowledge-base/ |

🧒 ELI5: a picture was saved next to a paper instead of into the drawer; move it into knowledge-base/figures and leave a link.

## ⚪ unused by open drafts (1)

| 📄 File |
|---|
| tab_density_axes.tex |

🧒 ELI5: no open paper uses this file; it may be left over.

## 🧪 Ablations

All ablations and where each draft shows them: [tracker_ablation.md](tracker_ablation.md) (ablation tracker: 35 ablations, 28 done, 14 in Continual, 20 in Human-Centric, 25 in ICML 2027, 25 missing).
