# knowledge-base: the only copy of every FactorJEPA figure, table, number and result

Owner Sat Dec 5 2026 ~8:15 PM PST: "similar to dataset-bench-lab ... p03-spatial-agent-bench/knowledge-base/ ... create
factorjepa/knowledge-base/tracker_ablation.md and all other files". Picks on buttons ~8:42 PM PST: "Move now, prove" and "Every 15 min +
builds", with "ONLY hardcoded cron ... NOT use claude credits".

**Legend:** 📁 folder · 📝 open draft · 🔒 submitted (not rebuilt) · 🔗 old name, now a link here · 🤖 script · 📄 list it writes

| 📁 Part | 🧩 Holds | 📝 Read by |
|---|---|---|
| 📁 figures/ | paper pictures (candidates/ holds figure drafts no paper uses yet) | 📝 Continual, Human-Centric, ICML 2027 |
| 📁 tables/ | table bodies and number macros, each with a PDF picture of itself | 📝 the same three drafts |
| 📁 results/ | the result files every number comes from | the number generators and the macros' source notes |
| 📄 manifest.json | every file with its sha256 | the 15-minute check |

🧒 ELI5: one drawer holds every picture, table and number; the papers may only take from that drawer.

## 📄 The lists in this folder

| 📄 File | 🧩 Says | 🤖 Written by |
|---|---|---|
| [tracker_ablation.md](tracker_ablation.md) | every ablation, its status, and how each open draft shows it | kb_ablation_tracker.py |
| [TRACKER.md](TRACKER.md) | what is stored twice or fell behind | kb_tracker.py |
| [INDEX.md](INDEX.md) | every file, one link each, and who reads it | kb_lists.py |
| [HOOKS.md](HOOKS.md) | every hook that can stop or refuse work | kb_lists.py |
| [PROOF.md](PROOF.md) | a byte search for second copies of any file here | kb_lists.py |
| [decisions.md](decisions.md) | owner decisions and the code that holds each | by hand |
| [plan_details.md](plan_details.md) | deadlines, gates, budget, reviewer concerns, closed tasks | by hand (companion of [TODOs.md](../overleaf/TODOs.md)) |

🧒 ELI5: the labels on the drawer: what is inside, what is missing, who may open it.

## 🔗 Old names are links here

| 🔗 Old name | 📍 Now |
|---|---|
| overleaf/v4_AAAI_workshop/common/results/ (whole folder) | results/ |
| overleaf/v4_AAAI_workshop/common/figs/*.png, *.pdf (10 files) | figures/ |
| overleaf/v4_AAAI_workshop/common/tab_*.tex, numbers.tex (6 files) | tables/ |
| overleaf/v6_ICML_2027/draft/tab_*.tex, numbers_icml.tex (4 files) | tables/ |
| overleaf/v6_ICML_2027/draft/data/diag13_eval_metrics.json | results/ |

Every script that writes an old name now writes here. The Edit tool refuses to write through a link, so edit a file at its
knowledge-base path. A figure script that saves a new picture next to a draft is caught by TRACKER.md ("picture outside").

## ✅ The checks, every 15 minutes

| ✅ Check | ❌ Fails when |
|---|---|
| 🔗 one copy | an old name stopped being a link, or a same-name file sits in a draft folder |
| 📝 drafts | an open draft's LaTeX log shows a figure, table or number file read from outside |
| 🔁 redundant | one number name in two files, two identical files, a picture saved outside |
| ⏳ outdated | a table older than its data, a table PDF older than its table |
| 🔍 proof | a second copy anywhere in the repo or in Claude's memory folder |

🧒 ELI5: a guard opens every paper every 15 minutes and checks each picture came from the drawer.

- **Cron (devbox, plain Python, no Claude call, no build, no git):** [kb_cron.sh](kb_cron.sh), one line per run in `logs/kb_cron.log`.
- **Full run (update the tables, rebuild the open drafts):** `/usr/bin/python3 -I <research-skills>/skills/knowledge-base/kb_sync.py --rebuild`
  from the repo root; profile `.claude/skill-profiles/knowledge-base.md`.
- **Draft builds:** build_all.py and the ICML check_draft.py refresh the lists at the end; a list problem never fails a build.
- **Move proof (Sat Dec 5 2026):** Continual, Human-Centric, Data2AgentEx, Cog2Soc and ICML rebuilt after the move with 0 changed text
  lines; the PDFs were byte-identical.
