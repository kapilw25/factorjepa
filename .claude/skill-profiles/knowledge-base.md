# knowledge-base profile: FactorJEPA

Owner Sat Dec 5 2026 ~8:15 PM PST: "similar to dataset-bench-lab/papers/p03-spatial-agent-bench/knowledge-base/tracker_ablation.md and all
other files in knowledge-base/, create factorjepa/knowledge-base/tracker_ablation.md and all other files in knowledge-base/". Picks on
buttons ~8:42 PM PST: "Move now, prove" (every figure, table, number and result file moved in, old names left as links, open drafts
rebuilt with 0 changed text lines) and "Every 15 min + builds" with "ONLY hardcoded cron ... NOT use claude credits".

| 🧩 Part | 📍 Where |
|---|---|
| 📁 folder | knowledge-base (figures/, tables/, results/) |
| 📝 open drafts | Continual Causality, Human-Centric, ICML 2027 |
| 🔒 not rebuilt here | Cog2Soc (FROZEN), Data2AgentEx (submitted Dec 1), the AAAI-27 main, arXiv and student-abstract folders |
| 🔁 runs | knowledge-base/kb_cron.sh every 15 minutes from the devbox crontab (check only, plain Python, no Claude call); the full run (update and rebuild) by hand or after a result lands |

🧒 ELI5: one drawer holds every picture, table and number; the papers may only take from that drawer.

Only table generators are update commands; figure scripts never are, because a built figure changes only when the owner names the
change. Edit a moved file at its knowledge-base path: the Edit tool refuses to write through a link.

```json
{
  "folder": "knowledge-base",
  "update": [
    "/usr/bin/python3 -I overleaf/v4_AAAI_workshop/common/figs/edits/city_table.py --clips src/hf_denseworld_115k/clips.csv --out knowledge-base/tables/tab_cities.tex",
    "/usr/bin/python3 -I overleaf/v4_AAAI_workshop/common/figs/edits/swap_table.py --json knowledge-base/results/background_swap_1B10k_heldout.json --out knowledge-base/tables/tab_swap.tex",
    "/usr/bin/python3 -I overleaf/v6_ICML_2027/draft/tools/gen_numbers_icml.py",
    "/usr/bin/python3 -I knowledge-base/kb_tex_pdf.py"
  ],
  "pinned": {},
  "aliases": [
    "overleaf/v4_AAAI_workshop/common/results",
    "overleaf/v4_AAAI_workshop/common/figs/denseworld_teaser_allreal.png",
    "overleaf/v4_AAAI_workshop/common/figs/denseworld_teaser.png",
    "overleaf/v4_AAAI_workshop/common/figs/denseworld_teaser_real.png",
    "overleaf/v4_AAAI_workshop/common/figs/denseworld_vs_west_density_bold.pdf",
    "overleaf/v4_AAAI_workshop/common/figs/density_effects.pdf",
    "overleaf/v4_AAAI_workshop/common/figs/density_effects.png",
    "overleaf/v4_AAAI_workshop/common/figs/forest_115k_col_enc.pdf",
    "overleaf/v4_AAAI_workshop/common/figs/forest_115k_col_enc.png",
    "overleaf/v4_AAAI_workshop/common/figs/forest_115k_col.pdf",
    "overleaf/v4_AAAI_workshop/common/figs/forest_115k_col.png",
    "overleaf/v4_AAAI_workshop/common/tab_cities.tex",
    "overleaf/v4_AAAI_workshop/common/tab_composition.tex",
    "overleaf/v4_AAAI_workshop/common/tab_scene.tex",
    "overleaf/v4_AAAI_workshop/common/tab_stages.tex",
    "overleaf/v4_AAAI_workshop/common/tab_swap.tex",
    "overleaf/v4_AAAI_workshop/common/numbers.tex",
    "overleaf/v6_ICML_2027/draft/tab_diagnosis.tex",
    "overleaf/v6_ICML_2027/draft/tab_ladder.tex",
    "overleaf/v6_ICML_2027/draft/tab_positioning.tex",
    "overleaf/v6_ICML_2027/draft/numbers_icml.tex",
    "overleaf/v6_ICML_2027/draft/data/diag13_eval_metrics.json"
  ],
  "scan": [
    "overleaf/v4_AAAI_workshop/common",
    "overleaf/v4_AAAI_workshop/v5_Continual_Causality",
    "overleaf/v4_AAAI_workshop/v1_Human_Centric",
    "overleaf/v6_ICML_2027/draft",
    "docs"
  ],
  "allow": [],
  "drafts": [
    {
      "name": "Continual",
      "folder": "overleaf/v4_AAAI_workshop/v5_Continual_Causality",
      "build": "cd overleaf/v4_AAAI_workshop/v5_Continual_Causality && latexmk -pdf -interaction=nonstopmode -silent 0_main.tex",
      "log": "0_main.log",
      "pdf": "0_main.pdf"
    },
    {
      "name": "Human-Centric",
      "folder": "overleaf/v4_AAAI_workshop/v1_Human_Centric",
      "build": "cd overleaf/v4_AAAI_workshop/v1_Human_Centric && latexmk -pdf -interaction=nonstopmode -silent 0_main.tex",
      "log": "0_main.log",
      "pdf": "0_main.pdf"
    },
    {
      "name": "ICML 2027",
      "folder": "overleaf/v6_ICML_2027/draft",
      "build": "cd overleaf/v6_ICML_2027/draft && pdflatex -interaction=nonstopmode 0_main >/dev/null && bibtex 0_main >/dev/null && pdflatex -interaction=nonstopmode 0_main >/dev/null && pdflatex -interaction=nonstopmode 0_main >/dev/null",
      "log": "0_main.log",
      "pdf": "0_main.pdf"
    }
  ],
  "text_patterns": [
    "overleaf/v4_AAAI_workshop/*/0_main.tex",
    "overleaf/v4_AAAI_workshop/*/venue.tex",
    "overleaf/v4_AAAI_workshop/common/sec_*.tex",
    "overleaf/v4_AAAI_workshop/common/preamble.tex",
    "overleaf/v4_AAAI_workshop/common/disclosure.tex",
    "overleaf/v4_AAAI_workshop/common/links.tex",
    "overleaf/v4_AAAI_workshop/common/fig_teaser.tex",
    "overleaf/v6_ICML_2027/draft/0_main.tex"
  ],
  "publish": [],
  "manifests": [],
  "repo_files": [],
  "live_files": [],
  "checks": [],
  "grace_min": 20
}
```

`common/fig_teaser.tex` stays with the text: it is the figure's float and caption, and the picture it loads is in the folder.
