# FactorJEPA profile for /audit-paper-checklist-discrepancy

Copy to `factorjepa/.claude/skill-profiles/audit-paper-checklist-discrepancy.md`. Read by `check_paper.py` (the ```json block)
and by the skill (this table). Every FactorJEPA fact lives here; the skill stays the same in every project.

| Key | FactorJEPA value | Why |
|---|---|---|
| Drafts | `overleaf/v4_AAAI_workshop/v{1,3,4,5}_*/0_main.pdf` | four venue drafts of one paper (paper-variants) |
| Run from | repo root | paths in the output are relative to it |
| Kit | AAAI-27 author kit, two columns, US Letter | every workshop asks for the AAAI-27 kit ([submission rules](https://aaai.org/conference/aaai/aaai-27/submission-instructions/)) |
| Page limit | 4 body pages, references excluded, read from each draft's `venue.tex` (`% pages: 4`) | venues.md: "up to 4 pages excluding references" |
| Review mode | double-blind (all four), `\anontrue` in `venue.tex` | OpenReview invitations, venues.md |
| Numbers | macros only in VENUE files (`v*_*/0_main.tex`); the shared table files `common/sec_eval.tex`, `sec_data.tex`, `tab_composition.tex` may hold typed table numbers (house rule of the paper-variants drift gate, owner pick Sun Nov 29 2026) | paper-variants number gate |
| Baselines | frozen backbone, full fine-tuning, LP-FT, plain continued pretraining, LoRA, DoRA, Auto-RGN | named in every draft (keep named baselines) |
| Identity terms | the owner's GitHub handle; add real names and e-mails locally, never commit them | anonymity gate |
| LLM rule | AAAI-27: disclosure per venue call; `common/disclosure.tex` | venues.md |

```json
{
  "page_limit": 4,
  "page_limit_from": {"file": "venue.tex", "regex": "% pages: (\\d+)"},
  "anonymous": true,
  "identity_terms": ["kapilw25"],
  "baselines": ["frozen backbone", "full fine-tuning", "linear probing then fine-tuning|LP-FT", "continued pretraining",
                "LoRA", "DoRA", "Auto-RGN"],
  "max_abstract_numbers": 3,
  "model_names": ["V-JEPA ?2(?:\\.1)?", "DENSEWORLD-115k", "BDD100K", "nuScenes", "\\b\\d+B\\b", "1B\\u00b7\\d+k"],
  "numbers_as_macros": true,
  "macro_files": ["numbers.tex", "preamble.tex", "aaai2027.sty", "sec_eval.tex", "sec_data.tex", "tab_composition.tex"],
  "overfull_pt": 1.0,
  "ignore_line_regex": "anonymized submission for review|Distribution, citation, or public sharing|Copyright and publication details|final version if accepted",
  "em_dash_ignore_regex": "^\\s*(Dataset|Datasets|Code|Extended version)\\s+—\\s",
  "notes": "limitations heading in these drafts is 'Scope and Next Steps' (matched by the default regex)"
}
```
