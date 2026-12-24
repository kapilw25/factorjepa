---
name: audit-judge-pattern
description: Pointer. /audit-judge-pattern lives in the shared research-skills plugin (research-skills:audit-judge-pattern, 0.23.0 and later - read every AI judge's step2.md, check the abstract for the pattern the judges repeat, list judge "Before" sentences still in the paper, and fix each finding the same turn); this repo keeps its facts in .claude/skill-profiles/audit-judge-pattern.md (anchor_from_tex true) and no code in this folder.
---

# /audit-judge-pattern (moved to the research-skills plugin, Thu Dec 24 2026)

- **Owner pick (Thu Dec 24 2026, just after midnight PST, asked in the hospital-bench session):** "Yes, ask both sessions": replace
  this copy with a pointer to the shared skill.
- **Method, one copy:** `/workspace/research-skills/plugins/research-skills/skills/audit-judge-pattern/SKILL.md` and its
  `judge_pattern_check.py` (selftest 5 of 5).
- **This repo's facts:** `.claude/skill-profiles/audit-judge-pattern.md`. `anchor_from_tex: true` keeps the old behaviour (the
  abstract is found by its first five words in the `.tex` beside the PDF, and it stops at the first blank line).
- **Checked on the move:** the shared script with this profile prints the same report as the old copy on the Human-Centric,
  Data2AgentEx and ICML PDFs.
- **Old copy:** this folder held its own `judge_pattern_check.py` (Nov 29 2026). No hook, build or cron called it, so it was
  removed, not wrapped. Every rule it held is in the shared skill, and the push step is in the profile's build row.
