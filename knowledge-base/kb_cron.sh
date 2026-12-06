#!/usr/bin/env bash
# FactorJEPA knowledge base, every 15 minutes from the devbox crontab (owner Sat Dec 5 2026 ~8:42 PM PST: "Every 15 min + builds",
# "ONLY hardcoded cron ... NOT use claude credits"). Plain Python only: no Claude call, no draft build, no git, no push.
# Order: table PDFs, the one-copy check (check only), the redundancy and ablation trackers, the index, hooks and proof lists.
# One line per run is appended to logs/kb_cron.log by the crontab line.
set -u
export LC_ALL=C PATH=/usr/local/bin:/usr/bin:/bin
cd /workspace/factorjepa || exit 1
PY=/usr/bin/python3
KS=$(ls -d /root/.claude/plugins/cache/research-skills/research-skills/*/skills/knowledge-base/kb_sync.py 2>/dev/null | sort -V | tail -1)
ts=$(TZ=America/Los_Angeles date '+%a %b %-d %-I:%M %p %Z')
pdf=$($PY -I knowledge-base/kb_tex_pdf.py 2>&1 | tail -1)
if [ -n "$KS" ]; then sync=$($PY -I "$KS" --check-only 2>&1 | tail -1); else sync="kb_sync.py not found"; fi
trk=$($PY -I knowledge-base/kb_tracker.py 2>&1 | tail -1)
lst=$($PY -I knowledge-base/kb_lists.py 2>&1 | tail -1)
echo "$ts | $sync | $trk | $lst | $pdf"
