#!/usr/bin/env bash
# Build the ICWM 2027 paper (0_main.pdf) and its separate appendix (appendix.pdf), then run the draft gates.
# The two documents read each other's labels (xr), so the order is: paper, appendix, both again.
# Usage (repo root or anywhere): bash overleaf/v6_ICML_2027/draft/tools/build_icwm.sh
set -euo pipefail
cd "$(dirname "$0")/.."
b() { pdflatex -interaction=nonstopmode "$1" >/dev/null 2>&1 || { echo "pdflatex $1 failed, see $1.log" >&2; exit 1; }; }
b 0_main
b appendix
bibtex appendix >/dev/null
bibtex 0_main >/dev/null
b appendix
b 0_main
b appendix
b 0_main
/usr/bin/python3 -I tools/check_draft.py
