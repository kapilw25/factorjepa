# Owner decisions and the code that holds each one

One row per standing decision: what was decided, when (California time), and the hook, gate or script that refuses anything against it.
A decision with no code yet says so (⬜): it is held only by Claude's memory of this project, so it can slip.

**Legend:** 💵 money and GPU · 📄 paper text · 🖼️ figures · ✅ checking · 🏗️ build and push · ⚙️ code that enforces it · ⬜ no code yet

## 💵 GPU and money

| 📌 Decision | 🗣️ Owner, when | ⚙️ Held by |
|---|---|---|
| 💵 The owner launches every GPU run; Claude never starts, stops or kills one | Nov 2026, repeated Dec 4 | ⬜ memory only |
| 💵 Stop the GPU box only on the owner's third approval (not the CPU devbox) | Nov 2026 | ⬜ memory only |
| 💵 Spending money never runs on a question timeout; it waits for the owner | Dec 3 | ⬜ memory only (the question skill has no money check here) |
| 💵 Checkpoints and embeddings are never deleted without a safeguard | Jul 2026 | ⚙️ .claude/hooks/protect-checkpoints.sh |

🧒 ELI5: only the owner turns the expensive machine on or off; Claude asks and waits.

## 📄 Paper text

| 📌 Decision | 🗣️ Owner, when | ⚙️ Held by |
|---|---|---|
| 📄 Submitted Cog2Soc and Data2AgentEx text and figures never change before camera-ready | Dec 1 | ⚙️ Cog2Soc: FROZEN file, build_all.py skips it; ⬜ Data2AgentEx has no FROZEN file (build_all.py rebuilds it, so far byte-identical) |
| 📄 Every measured number is a macro with a source | Nov 2026 | ⚙️ build_all.py drift gate, check_draft.py typed-number gate |
| 📄 No em dashes or stock AI wording | Nov 2026 | ⚙️ build_all.py and check_draft.py (AI-signature check) |
| 📄 "Validated benchmark" only when every benchmark-gate row is met | Dec 2 | ⚙️ check_draft.py claim-word gate ([plan_details.md](plan_details.md)) |
| 📄 Motion cosine is the encoder-only value everywhere (N32) | Dec 3 | ⚙️ gen_numbers_icml.py reads motion_cos_encoder_only.json |
| 📄 Review files: not one word changes except personal details | Nov 2026 | ⬜ memory only |
| 📄 Results freezes: Continual Sun Dec 6, Human-Centric Tue Dec 22, ICML Sun Jan 10 | Dec 3 | ⬜ memory and [plan_details.md](plan_details.md) |

🧒 ELI5: the papers may only say what a script can prove, in the words the owner allowed.

## 🖼️ Figures and ✅ checking

| 📌 Decision | 🗣️ Owner, when | ⚙️ Held by |
|---|---|---|
| 🖼️ A built figure changes only when the owner names the change | Dec 2026 | ⚙️ partly: no figure script is a knowledge-base update command (profile); otherwise ⬜ memory |
| 🖼️ Every figure passes the visual-audit agent before the owner sees it | Jul 2026 | ⚙️ .claude/hooks/surface-visual-mistakes.sh (reminder); the audit itself ⬜ memory |
| ✅ Every owner question gets a real-data picture first and each option an ICML pp estimate | Dec 3 | ⚙️ .claude/skill-profiles/ask-user-question.md ("visuals": "always"); ⬜ no gate refuses a question without one |
| ✅ Compare 10k and 115k only with one seed-aware interval recipe | Dec 5 | ⬜ memory only |

## 🏗️ Build, push and this folder

| 📌 Decision | 🗣️ Owner, when | ⚙️ Held by |
|---|---|---|
| 🏗️ Push only with git_push.sh, after a clean build and a secrets and e-mail grep; never raw git | Nov 26 to 27 | ⚙️ .claude/hooks/enforce-dev-rules.sh blocks raw git; the build-first order ⬜ memory |
| 🏗️ Python only by full path or a venv, never bare python3 | Nov 2026 | ⚙️ .claude/hooks/enforce-dev-rules.sh |
| 🏗️ src/ and scripts/ change only through Edit or Write, never sed | Nov 2026 | ⚙️ .claude/hooks/post-edit-lint.sh lints Edit/Write; sed itself ⬜ memory |
| 🏗️ One knowledge-base folder holds every figure, table, number and result; old names are links | Sat Dec 5, ~8:42 PM ("Move now, prove") | ⚙️ kb_sync.py (one copy, drafts read only from here), kb_tracker.py, kb_lists.py |
| 🏗️ The knowledge-base lists refresh every 15 minutes from a plain cron line, never with Claude credits | Sat Dec 5, ~8:42 PM ("ONLY hardcoded cron") | ⚙️ the devbox crontab line running kb_cron.sh |

🧒 ELI5: each rule has a guard; a ⬜ rule has no guard yet, only a note.
