#!/bin/bash
# Enforce project development rules via PreToolUse hook.
# Blocks: pip install, git state changes, bare python3.
# See src/CLAUDE.md for the rules these enforce.

INPUT=$(cat)
COMMAND=$(echo "$INPUT" | jq -r '.tool_input.command // empty')

# Skip if no command (non-Bash tool)
if [ -z "$COMMAND" ]; then
  exit 0
fi

# Rule 1: Block pip install / uv pip install
# Enforcement of: "NEVER install packages directly — always modify requirements files + run setup script"
# For reproducibility: all deps must be tracked in requirements.txt or requirements_gpu.txt
if echo "$COMMAND" | grep -qiE '(^|\s)(pip|uv\s+pip)\s+install'; then
  echo "BLOCKED: Direct pip/uv install not allowed (breaks reproducibility)."
  echo ""
  echo "Required workflow:"
  echo "  1. Add the package to requirements.txt (CPU/base) or requirements_gpu.txt (GPU-only)"
  echo "  2. Run: ./setup_env_uv.sh --gpu --from-wheels  (GPU server)"
  echo "     Or:  ./setup_env_uv.sh --mac                (M1 Mac)"
  echo ""
  echo "This ensures every dependency is tracked and reproducible across machines."
  exit 2
fi

# Rule 2: Block git commit, push, add, reset (also the `git -C <dir> push` form)
# Enforcement of: "Git: provide commit message text only. NEVER run git commands."
# One exception (owner Sun Dec 6 2026 ~8:05 PM PST: "modify the hook so that you have rights to push it"): add, commit and push
# written as `git -C /workspace/research-skills <add|commit|push>`, for the research-skills plugin repo only. Every other repo
# still pushes through its own git_push.sh.
GIT_STATE='(^|[[:space:];&|(])git[[:space:]]+(-C[[:space:]]+[^[:space:]]+[[:space:]]+)?(commit|push|add|reset|rebase|cherry-pick|merge|tag)([[:space:]]|$)'
if echo "$COMMAND" | grep -qiE "$GIT_STATE"; then
  OTHER=$(echo "$COMMAND" | grep -oiE "$GIT_STATE" | sed -E 's/^[[:space:];&|(]+//; s/[[:space:]]+$//' \
          | grep -vE '^git[[:space:]]+-C[[:space:]]+/workspace/research-skills/?[[:space:]]+(add|commit|push)$')
  if [ -n "$OTHER" ]; then
    echo "BLOCKED: Git state-change commands not allowed. Provide commit message text only — user runs git manually via git_push.sh"
    echo "(only exception: git -C /workspace/research-skills add|commit|push)"
    exit 2
  fi
fi

# Rule 3: Block bare python3 without venv activation
# Enforcement of: "ALWAYS activate the venv before running any python3 command"
# Allow: source venv_walkindia/bin/activate && python3 ...
# Allow: venv_walkindia/bin/python3 ...
# Block: python3 -m ... (no venv prefix)
if echo "$COMMAND" | grep -qE '(^|\s)python3\s+' ; then
  # Allow if command contains venv activation or full venv path
  if echo "$COMMAND" | grep -qE '(source\s+.*venv_|venv_walkindia/bin/)'; then
    exit 0
  fi
  # Allow py_compile and ast checks (M1 lint-only, no GPU needed)
  if echo "$COMMAND" | grep -qE 'python3\s+-(m\s+py_compile|m\s+ast|c\s+)'; then
    exit 0
  fi
  echo "BLOCKED: Bare python3 without venv activation. Use: source venv_walkindia/bin/activate && python3 ..."
  exit 2
fi

exit 0
