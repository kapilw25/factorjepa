"""Gates for the ICWM 2027 draft (run after a build; the same checks as the workshop build_all.py where they apply).

    cd overleaf/v7_ICWM_2027/draft && pdflatex 0_main && bibtex 0_main && pdflatex 0_main && pdflatex 0_main
    /usr/bin/python3 -I tools/check_draft.py

Rows: build (no LaTeX error, no undefined citation or reference), pages (main text ends by page 8: the Impact
Statement heading, which the call excludes from the limit, starts on page 9 at the latest), pdf text (no '??', no em
dash glyph), claim words ("validated benchmark" never, until every Benchmark-gate row of knowledge-base/plan_details.md is met),
anonymity (no identifying string in the sources or the PDF, no dates or author in the PDF metadata), typed numbers
(a measured number typed in 0_main.tex instead of a macro), AI signatures (.claude/skills/audit-ai-signatures), and
the open slots (information: the draft is never submitted with one). Exit 1 if any gate fails.
"""
import re
import subprocess
import sys
from pathlib import Path

DRAFT = Path(__file__).resolve().parents[1]
ROOT = DRAFT.parents[2]
AI_SIG = ROOT / ".claude/skills/audit-ai-signatures/check_ai_signatures.py"
PLUGIN_CACHE = Path.home() / ".claude/plugins/cache/research-skills/research-skills"
PAGE_LIMIT = 9  # ICWM call for papers: 9 pages with figures and tables; references, appendices and checklist excluded
# as build_all.py, except a size factor in front of \columnwidth, \linewidth or \textwidth
TYPED = re.compile(r"(?<![\w.\\-])(\d+\.\d+|\d{1,3}(?:,\d{3})+|\d{3,})(?![\w.])(?!\\(?:column|line|text)width)")
TYPED_OK = {"2026", "2027", "2.1"}  # years; 2.1 is the model name V-JEPA 2.1
IDENTIFYING = re.compile(r"kapilw|wanaskar|github\.com/kapil|arxiv\.org/abs/2608|2608\.01049|factorjepa_anon", re.I)
SOURCES = ["0_main.tex", "numbers_icml.tex", "tab_diagnosis.tex", "tab_ladder.tex", "tab_positioning.tex", "tab_settings.tex", "checklist_icwm.tex",
           "icml_extra.bib"]


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=DRAFT)
    return p.returncode, p.stdout + p.stderr


def live(path: Path):
    for ln in path.read_text().splitlines():
        code = re.split(r"(?<!\\)%", ln, maxsplit=1)[0]
        if code.strip():
            yield code


def main():
    pdf, log = DRAFT / "0_main.pdf", DRAFT / "0_main.log"
    if not pdf.exists() or not log.exists():
        raise FileNotFoundError("build the draft first (0_main.pdf and 0_main.log missing)")
    rows = []
    L = log.read_text(errors="ignore")
    errs = len(re.findall(r"^! ", L, flags=re.M))
    undef = sorted(set(re.findall(r"(?:Citation|Reference) `([^']+)' on page \d+ undefined", L)))
    rows.append(("build", errs == 0 and not undef, f"{errs} errors; undefined: {', '.join(undef) or 'none'}"))

    _, info = run(["pdfinfo", str(pdf)])
    # the page limit is measured on a copy built as jobname 0_main_pagecheck, which hides every red note and n/a
    # cell (preamble_icwm.tex), as the submitted text will have none
    for cmd in (["pdflatex", "-interaction=nonstopmode", "-jobname=0_main_pagecheck", "0_main"],
                ["bibtex", "0_main_pagecheck"],
                ["pdflatex", "-interaction=nonstopmode", "-jobname=0_main_pagecheck", "0_main"],
                ["pdflatex", "-interaction=nonstopmode", "-jobname=0_main_pagecheck", "0_main"]):
        run(cmd)
    pc = DRAFT / "0_main_pagecheck.pdf"
    _, pinfo = run(["pdfinfo", str(pc)])
    pages = int(re.search(r"Pages:\s+(\d+)", pinfo).group(1))
    # ICWM (Sun Dec 27 2026): the main text ends where the References heading starts; the impact and AI use
    # statements now follow the references
    refs, top = None, False
    for p in range(1, pages + 1):
        _, pg = run(["pdftotext", "-f", str(p), "-l", str(p), str(pc), "-"])
        if re.search(r"^References$", pg, re.M):
            refs = p
            top = pg.lstrip().startswith("References")
            break
    # the references may start at the top of page 10 (main text filled 9 pages) or lower on page 9 or earlier
    rows.append(("pages", refs is not None and (refs <= PAGE_LIMIT or (refs == PAGE_LIMIT + 1 and top)),
                 f"References start on page {refs} of {pages}; main text must end by page {PAGE_LIMIT}"))

    _, text = run(["pdftotext", str(pdf), "-"])
    em = text.count("—")
    rows.append(("pdf text", "??" not in text and em == 0, f"{text.count('??')} '??', {em} em-dash glyphs"))
    flat = re.sub(r"\s+", " ", text).lower()
    rows.append(("claim words", "validated benchmark" not in flat,
                 "no 'validated benchmark'" if "validated benchmark" not in flat else "'validated benchmark' in PDF"))

    leaks = sorted({m.group(0) for s in SOURCES for ln in live(DRAFT / s) for m in IDENTIFYING.finditer(ln)}
                   | {m.group(0) for m in IDENTIFYING.finditer(text)})
    # the kit writes the author list into the PDF Author field; only "Anonymous Authors" may stand there
    meta = [k for k in ("CreationDate", "ModDate") if re.search(rf"^{k}:", info, re.M)]
    author = re.search(r"^Author:[ \t]*(.*)$", info, re.M)  # [ \t]: an empty field must not swallow the next line
    if author and author.group(1).strip() not in ("", "Anonymous Authors"):
        meta.append(f"Author '{author.group(1).strip()}'")
    rows.append(("anonymity", not leaks and not meta,
                 f"leaks: {', '.join(leaks) or 'none'}; PDF metadata: {', '.join(meta) or 'no dates or author'}"))

    typed = [(i, m.group(0)) for i, ln in enumerate(live(DRAFT / "0_main.tex"), 1)
             for m in TYPED.finditer(ln) if m.group(0) not in TYPED_OK]
    rows.append(("typed numbers", not typed, ", ".join(f"{v}" for _, v in typed[:10]) or "none in 0_main.tex"))

    rc, out = run([sys.executable, str(AI_SIG), str(DRAFT / "0_main.tex")])
    rows.append(("ai-signatures", rc == 0, out.strip().splitlines()[-1] if out.strip() else "no output"))
    # hardcoded list shipped by the research-skills plugin (owner Tue Dec 8 2026 ~4:55 AM PST: fails open drafts)
    gate = sorted(PLUGIN_CACHE.glob("*/hooks/ai_signature_gate.py"),
                  key=lambda p: [int(x) for x in p.relative_to(PLUGIN_CACHE).parts[0].split(".")])
    if not gate:
        raise FileNotFoundError(f"research-skills plugin not installed: no {PLUGIN_CACHE}/*/hooks/ai_signature_gate.py")
    rc, out = run([sys.executable, "-I", str(gate[-1]), str(DRAFT / "0_main.tex")])
    rows.append(("ai-sig-hardcoded", rc == 0, out.strip().splitlines()[-1] if out.strip() else "no output"))

    slots = sum(ln.count("\\slot{") + ln.count("\\pend{") for ln in live(DRAFT / "0_main.tex"))
    slots -= 2  # the two \newcommand definitions
    rows.append(("open slots", True, f"{slots} (information only; none may remain at submission)"))

    w = max(len(r[0]) for r in rows)
    for name, ok, detail in rows:
        print(f"{name:<{w}} | {'PASS' if ok else 'FAIL'} | {detail}")
    # knowledge-base lists after a build (owner pick Sat Dec 5 2026, "Every 15 min + builds"); information only, never fails the gates
    for script in ("kb_tracker.py", "kb_lists.py"):
        rc, out = run([sys.executable, "-I", str(ROOT / "knowledge-base" / script)])
        print(f"knowledge base: {(out.strip().splitlines() or ['no output'])[-1]}")
    sys.exit(0 if all(ok for _, ok, _ in rows) else 1)


if __name__ == "__main__":
    main()
