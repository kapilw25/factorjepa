# Proof: no second copy of any knowledge-base file

Searched 2 places byte for byte (sha256), Fri Dec 11 2026, 10:30 PM PST: this repo (git history excluded) and Claude's memory folder for this project. 20 files had the size of a knowledge-base file and were hashed; links were skipped (a link is a pointer into the folder, not a copy).

**Legend:** ✅ allowed and explained · ❌ violation

| 🔍 Place | ❌ Second copies |
|---|---|
| factorjepa repo | 3 |
| Claude memory | 0 |

🧒 ELI5: we looked in every box in the house for a twin of anything in the drawer; ✅ twins are copies already mailed (submitted drafts) or the website's own copy.

## ❌ Violations: 3

- ❌ `outputs/heldout_video/forecast_head/summary.json` = knowledge-base/results/g16_forecast_head_summary_1B10k_heldout.json
- ❌ `outputs/heldout_video/frozen_leaderboard/leaderboard.json` = knowledge-base/results/frozen_leaderboard_1B_heldout.json
- ❌ `outputs/heldout_video/paired/paired_ladder_heldout_video.json` = knowledge-base/results/heldout_video_1B10k_paired.json

## ✅ Allowed identical files: 7

- ✅ old or submitted draft, kept as sent (AAAI-27 main track and arXiv, submitted): 2 files
  - `overleaf/v2_AAAI27_main_submission_arXiv/figures/denseworld_vs_west_density_bold.pdf` = knowledge-base/figures/denseworld_vs_west_density_bold.pdf
  - `overleaf/v2_AAAI27_main_submission_arXiv/arxiv_submission/figures/denseworld_vs_west_density_bold.pdf` = knowledge-base/figures/denseworld_vs_west_density_bold.pdf
- ✅ old or submitted draft, kept as sent (AAAI-27 main-track draft, kept as it was): 2 files
  - `overleaf/v1_AAAI27_main_draft/figures/denseworld_vs_west_density_bold.pdf` = knowledge-base/figures/denseworld_vs_west_density_bold.pdf
  - `overleaf/v1_AAAI27_main_draft/figures/backup_before_rename/denseworld_vs_west_density_bold.pdf` = knowledge-base/figures/denseworld_vs_west_density_bold.pdf
- ✅ old or submitted draft, kept as sent (AAAI-27 student abstract, submitted): 1 files
  - `overleaf/v3_AAAI27_student_abstract/figures/denseworld_teaser.png` = knowledge-base/figures/denseworld_teaser.png
- ✅ old or submitted draft, kept as sent (Cog2Soc first version, frozen): 2 files
  - `overleaf/v4_AAAI_workshop/v2_Cog2Soc/figures/denseworld_teaser.png` = knowledge-base/figures/denseworld_teaser.png
  - `overleaf/v4_AAAI_workshop/v2_Cog2Soc/figures/denseworld_vs_west_density_bold.pdf` = knowledge-base/figures/denseworld_vs_west_density_bold.pdf
