# Hooks that can stop or refuse work

From `.claude/settings.json`: 14 hooks, 8 of them can block (refuse a tool call, refuse to stop, or refuse a prompt). Written by kb_lists.py, Sun Dec 6 2026, 7:45 PM PST.

**Legend:** 🛑 can block · ⚪ reports only

| ⏱️ When it runs | 🛑 Can block | ⚪ Reports only |
|---|---|---|
| PostToolUse | 0 | 3 |
| PreToolUse | 6 | 2 |
| Stop | 1 | 1 |
| UserPromptSubmit | 1 | 0 |

🧒 ELI5: these are the guards at the doors; a 🛑 guard can say no.

## PostToolUse

- ⚪ [.claude/hooks/demo-audit-gate.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/demo-audit-gate.sh) · tools: Bash · demo-audit-gate.sh — PostToolUse:Bash hook (iter19 task2.2a, 2026-07-12).
- ⚪ [.claude/hooks/post-edit-lint.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/post-edit-lint.sh) · tools: Edit · PostToolUse hook: Auto-run py_compile + AST structural check after Edit/Write on src/m*.py files.
- ⚪ [.claude/hooks/post-edit-lint.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/post-edit-lint.sh) · tools: Write · PostToolUse hook: Auto-run py_compile + AST structural check after Edit/Write on src/m*.py files.

## PreToolUse

- 🛑 [.claude/hooks/enforce-dev-rules.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/enforce-dev-rules.sh) · tools: Bash · Enforce project development rules via PreToolUse hook.
- 🛑 [.claude/hooks/protect-checkpoints.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/protect-checkpoints.sh) · tools: Bash · PreToolUse hook: Block deletion of GPU training outputs without safeguards.
- 🛑 [.claude/hooks/fail-hard-research.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/fail-hard-research.sh) · tools: Edit · PreToolUse hook: Block silent error swallowing in pipeline scripts.
- 🛑 [.claude/hooks/protect-checkpoints.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/protect-checkpoints.sh) · tools: Edit · PreToolUse hook: Block deletion of GPU training outputs without safeguards.
- ⚪ [.claude/hooks/surface-visual-mistakes.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/surface-visual-mistakes.sh) · tools: Edit · 
- 🛑 [.claude/hooks/fail-hard-research.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/fail-hard-research.sh) · tools: Write · PreToolUse hook: Block silent error swallowing in pipeline scripts.
- 🛑 [.claude/hooks/protect-checkpoints.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/protect-checkpoints.sh) · tools: Write · PreToolUse hook: Block deletion of GPU training outputs without safeguards.
- ⚪ [.claude/hooks/surface-visual-mistakes.sh](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/surface-visual-mistakes.sh) · tools: Write · 

## Stop

- 🛑 `/root/.claude/skills/quiet-mode/quiet_mode.py` · tools: all · quiet_mode.py: the owner's quiet-mode switch, held in code (owner Sun Dec 6 2026 ~7:40 PM PST: "create and install SKILL for following
- ⚪ [.claude/hooks/buried_decision_gate.py](https://github.com/kapilw25/factorjepa/blob/main/.claude/hooks/buried_decision_gate.py) · tools: all · buried_decision_gate.py: Stop hook. A decision for the owner written in reply text, in a turn with no AskUserQuestion call, is refused.

## UserPromptSubmit

- 🛑 `/root/.claude/skills/quiet-mode/quiet_mode.py` · tools: all · quiet_mode.py: the owner's quiet-mode switch, held in code (owner Sun Dec 6 2026 ~7:40 PM PST: "create and install SKILL for following
