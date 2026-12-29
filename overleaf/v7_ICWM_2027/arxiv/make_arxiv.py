"""make_arxiv.py: build the arXiv upload of the ICWM 2027 paper (a replacement of arXiv 2608.01049) from ../draft.

Owner Mon Dec 28 2026: "resend Arxiv package ... without any RED colored text or any incomplete values, as Arxiv has
rejected incomplete paper; mention those work in future or upcoming work". The draft builds a clean copy when its job
name is 0_main_arxiv or appendix_arxiv (preamble_icwm.tex: \\arxivtrue, \\slotsfalse): author block from
authors_arxiv.tex, "Preprint." footer, no red slot, no row or paragraph whose value is still to come, the open work in
one "Upcoming work" paragraph, no checklist. The appendix stays its own PDF (owner HARD RULE Sun Dec 27 2026) and goes
into the upload as the ancillary file anc/appendix.pdf, so arXiv lists it apart from the paper PDF.

Steps: (1) build both arXiv job names in ../draft (pdflatex, bibtex, pdflatex x2) and refuse a LaTeX error, an
undefined reference or citation, or a main text that runs past 9 pages; (2) write one flat main.tex: every \\input
expanded, comments stripped, the build switches resolved, the slot macros and their calls removed, each reference into
the appendix PDF written out as text (Table A3, Appendix B) so no .aux of another document is needed, unused number
macros dropped; (3) zip main.tex, main.bbl, icwm.sty, the figures it uses and anc/appendix.pdf; (4) unzip into an empty
folder, compile with pdflatex only (as arXiv does with a .bbl) and refuse unless the text of every page matches the
draft's arXiv build; (5) refuse any banned word, path, comment, colour or placeholder in the flat source or in either
PDF's text. Copies the PDF arXiv will show and the appendix PDF next to this script.

Usage (from the repo root): /usr/bin/python3 -I overleaf/v7_ICWM_2027/arxiv/make_arxiv.py
"""
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAFT = (HERE / "../draft").resolve()
ZIP = HERE / "arxiv_ICWM_source.zip"
PDF = HERE / "arxiv_ICWM.pdf"            # what arXiv compiles from the ZIP
APPX = HERE / "arxiv_ICWM_appendix.pdf"  # the same file as anc/appendix.pdf in the ZIP
PAGE_LIMIT = 9  # ICWM call: 9 pages with figures and tables; references and appendices excluded
KNOWN = {"ifarxiv": True, "ifslots": False, "ifanon": True,
         "ifvenueCog": False, "ifvenueData": False, "ifvenueCausal": False, "ifvenueAgms": False}
SETTERS = ("\\arxivtrue", "\\slotstrue", "\\slotsfalse", "\\anontrue")
SLOT_MACROS = ("slot", "pend", "todona", "added", "pendrow", "slotnote")
TOK = re.compile(r"\\(if[a-zA-Z]+|else|fi)(?![a-zA-Z])")
# words that must not reach the public source or the PDF text (other venues, tracking, placeholders, private paths)
BANNED_SRC = re.compile(r"\b(?:ICML|AAAI|TODO|TBD)\b|(?i:\b(?:workshop|submission|reviewer|owner|pending|in progress)"
                        r"|knowledge-base|overleaf|v4_AAAI|v7_ICWM|jobname|pagecheck)|n/a|\?\?|\\textcolor|\\color\b|"
                        r"\\fcolorbox|red!|/workspace|common/|\.\./|[\w.+-]+@[\w-]+\.[a-z]{2,}|---|(?<!\\)%|"
                        r"\\pend\b|\\todona|\\added|\\slot")
BANNED_PDF = re.compile(r"\b(?:ICML|AAAI|TODO|TBD)\b|n/a|\?\?|—|(?i:\b(?:workshop|submission|reviewer|pending|"
                        r"in progress|so far|still running|not yet scored|plan row)\b)")
CREF_NAME = {"table": "Table", "figure": "Figure", "appendix": "Appendix", "subappendix": "Appendix",
             "section": "Section", "subsection": "Section", "equation": "Equation"}


def sh(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def log_problems(log_path: Path, xr: bool = False):
    """LaTeX errors, undefined or doubly defined references and citations. With xr (the draft builds, which read the
    other document's .aux) natbib also sees that document's citations and warns that they are defined twice; the
    flat main.tex has no xr, so its compile is held to every row."""
    log = log_path.read_text(errors="ignore")
    return [ln for ln in log.splitlines() if ln.startswith("!") or re.search(r"(Reference|Citation) .* undefined", ln)
            or ("multiply defined" in ln and not (xr and re.match(r"Package natbib Warning: (Citation|There were)", ln)))]


def build_draft():
    """The draft's own arXiv job names; main and appendix read each other's labels (xr), so both run three times."""
    main = ["pdflatex", "-interaction=nonstopmode", "-jobname=0_main_arxiv", "0_main"]
    appx = ["pdflatex", "-interaction=nonstopmode", "-jobname=appendix_arxiv", "appendix"]
    for step in (main, appx, ["bibtex", "0_main_arxiv"], ["bibtex", "appendix_arxiv"], main, appx, main, appx):
        sh(step, DRAFT)
    for name in ("0_main_arxiv", "appendix_arxiv"):
        bad = log_problems(DRAFT / f"{name}.log", xr=True)
        if bad or not (DRAFT / f"{name}.pdf").exists():
            raise SystemExit(f"FATAL: {name} does not build cleanly: {bad[:5]}")


def references_page(pdf: Path):
    n = int(re.search(r"Pages:\s+(\d+)", sh(["pdfinfo", str(pdf)], HERE).stdout).group(1))
    for p in range(1, n + 1):
        pg = sh(["pdftotext", "-f", str(p), "-l", str(p), str(pdf), "-"], HERE).stdout
        if re.search(r"^References$", pg, re.M):
            return p, pg.lstrip().startswith("References"), n
    raise SystemExit(f"FATAL: no References heading in {pdf.name}")


def strip_comments(t):
    out = []
    for line in t.split("\n"):
        m = re.search(r"(?<!\\)%", line)
        if m is None:
            out.append(line)
        elif line[:m.start()].strip():
            out.append(line[:m.start()] + "%")  # keep the % so the line end stays suppressed (removed again below)
    return "\n".join(out)


def join_lines(t):
    """Remove the line-end % that strip_comments kept, as TeX reads it: the line end goes, the next line's leading
    blanks go, a control word before it stays ended (one space), and a blank line after it stays a paragraph break.
    In the preamble a line whose braces close on that line keeps its line end, since TeX is in vertical mode there
    and the space a line end makes does nothing."""
    head, sep, body = t.partition("\\begin{document}")
    lines, depth = head.split("\n"), 0
    for k, ln in enumerate(lines):
        start = depth
        depth += ln.count("{") - ln.count("\\{") - ln.count("}") + ln.count("\\}")
        if start == 0 and depth == 0 and re.search(r"(?<!\\)%$", ln):
            lines[k] = ln[:-1].rstrip()
    t = "\n".join(lines) + sep + body

    def rep(m):
        if m.group(2):  # the next line is blank: it still ends the paragraph
            return "\n\n"
        return " " if re.search(r"\\[A-Za-z]+$", t[max(0, m.start() - 40):m.start()]) else ""
    return re.sub(r"(?<!\\)%\n([ \t]*)(\n?)", rep, t)


def expand(path: Path, seen=()):
    def rep(m):
        name = m.group(1)
        # TeX reads every \input path from the folder it runs in (the draft folder), whichever file holds the \input
        f = (DRAFT / (name if name.endswith(".tex") else name + ".tex")).resolve()
        if f in seen:
            raise SystemExit(f"FATAL: \\input loop at {f}")
        return expand(f, seen + (f,)).rstrip("\n")
    return re.sub(r"\\input\{([^}]+)\}", rep, strip_comments(path.read_text()))


def skip_after(t, i):
    """TeX skips blanks and one line end after a control word; a blank line after that is still a paragraph break."""
    m = re.match(r"[ \t]*(\n[ \t]*)?", t[i:])
    j = i + len(m.group(0))
    return j, ("\n" if m.group(1) and t[j:j + 1] == "\n" else "")


def resolve(t):
    """Keep the branch each known switch takes in the arXiv build; leave every other conditional as written."""
    out, stack, i = [], [], 0  # frame: [value or None for an unknown \if, then-parts, else-parts, in-else]

    def emit(s):
        if not stack:
            out.append(s)
        else:
            (stack[-1][2] if stack[-1][3] else stack[-1][1]).append(s)
    for m in TOK.finditer(t):
        if m.start() < i:
            continue
        emit(t[i:m.start()])
        name, i = m.group(1), m.end()
        if name.startswith("if") and t[max(0, m.start() - 6):m.start()] == "\\newif":
            emit(m.group(0))
        elif name.startswith("if"):
            if name in KNOWN:
                i, keep = skip_after(t, m.end())
                stack.append([KNOWN[name], [keep], [], False])
            else:
                stack.append([None, [m.group(0)], [], False])
        elif not stack:
            raise SystemExit(f"FATAL: \\{name} outside a conditional")
        elif name == "else":
            if stack[-1][0] is None:
                (stack[-1][2] if stack[-1][3] else stack[-1][1]).append(m.group(0))
            else:
                i, keep = skip_after(t, m.end())
                stack[-1][3] = True
                stack[-1][2].append(keep)
        else:
            f = stack.pop()
            if f[0] is None:
                emit("".join(f[1] + f[2]) + m.group(0))
            else:
                i, keep = skip_after(t, m.end())
                emit("".join(f[1] if f[0] else f[2]) + keep)
    if stack:
        raise SystemExit("FATAL: unclosed conditional")
    out.append(t[i:])
    return "".join(out)


def group_end(t, i):
    """Index just past the brace group that opens at t[i] == '{'."""
    if t[i] != "{":
        raise SystemExit(f"FATAL: expected '{{' at {t[i:i + 40]!r}")
    depth, j = 0, i
    while j < len(t):
        if t[j] == "\\":  # a control symbol such as \{, \} or \\ is one token: skip the character after it
            j += 2
            continue
        if t[j] == "{":
            depth += 1
        elif t[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise SystemExit("FATAL: unbalanced braces")


def drop_slot_macros(t):
    """Remove every call of the slot macros (\\added keeps its text) and then their definitions."""
    defs = re.compile(r"\\newcommand\{\\(" + "|".join(SLOT_MACROS) + r")\}(\[\d\])?\{")
    while (m := defs.search(t)):
        t = t[:m.start()] + t[group_end(t, m.end() - 1):]
    nargs = {"slot": 2, "pend": 2, "added": 2, "pendrow": 1, "slotnote": 1, "todona": 0}
    call = re.compile(r"\\(" + "|".join(SLOT_MACROS) + r")(?![a-zA-Z])")
    while (m := call.search(t)):
        name, j, args = m.group(1), m.end(), []
        for _ in range(nargs[name]):
            k = group_end(t, j)
            args.append(t[j + 1:k - 1])
            j = k
        if name == "todona" and t[j:j + 2] == "{}":
            j += 2
        i = m.start()
        line_start = t.rfind("\n", 0, i) + 1
        line_end = t.find("\n", j)
        if (name == "pendrow" and not t[line_start:i].strip() and line_end != -1 and not t[j:line_end].strip()):
            i, j = line_start, line_end + 1  # a dropped table row takes its whole line, so no blank line is left
        t = t[:i] + (args[1] if name == "added" else "") + t[j:]
    return t


def external_labels():
    """Labels of the appendix PDF as cleveref prints them (\\cref{tab:ablations} -> Table A3)."""
    aux = (DRAFT / "appendix_arxiv.aux").read_text()
    labels = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)@cref\}\{\{\[([a-z]+)\]\[[^\]]*\]\[[^\]]*\]([^}]*)\}", aux):
        kind = m.group(2)
        if kind not in CREF_NAME:
            raise SystemExit(f"FATAL: no printed name for label type {kind!r} ({m.group(1)})")
        num = f"({m.group(3)})" if kind == "equation" else m.group(3)
        labels[m.group(1)] = (CREF_NAME[kind], num)
    own = set(re.findall(r"\\newlabel\{([^}@]+)\}", (DRAFT / "0_main_arxiv.aux").read_text()))
    return {k: v for k, v in labels.items() if k not in own}


def write_out_refs(t):
    ext = external_labels()

    def rep(m):
        cmd, keys = m.group(1), [k.strip() for k in m.group(2).split(",")]
        hit = [k in ext for k in keys]
        if not any(hit):
            return m.group(0)
        if not all(hit) or len(keys) != 1:
            raise SystemExit(f"FATAL: {m.group(0)} mixes or lists labels of the appendix PDF; write it out by hand")
        name, num = ext[keys[0]]
        return num if cmd == "ref" else f"{name}~{num}"
    return re.sub(r"\\(cref|Cref|ref)\{([^}]+)\}", rep, t)


def prune_number_macros(t):
    """Drop macros the paper never uses (most are numbers of other tables), so the public source carries only its own
    values."""
    pat = re.compile(r"\\(?:re)?newcommand\{\\([A-Za-z]+)\}(?:\[\d\])?\{")
    while True:
        spans = [(m.group(1), m.start(), group_end(t, m.end() - 1)) for m in pat.finditer(t)]
        own = {}
        for name, a, b in spans:
            own.setdefault(name, []).append((a, b))
        unused = []
        for name, places in own.items():
            rest, last = [], 0
            for a, b in sorted(places):
                rest.append(t[last:a])
                last = b
            rest.append(t[last:])
            if not re.search(re.escape("\\" + name) + r"(?![A-Za-z])", "".join(rest)):
                unused.extend(places)
        if not unused:
            return t
        for a, b in sorted(unused, reverse=True):
            end = b + 1 if t[b:b + 1] == "\n" else b
            t = t[:a] + t[end:]


def flat_main():
    t = expand(DRAFT / "0_main.tex")
    t = re.sub(r"\\ifnum\\pdfstrcmp\{\\jobname\}\{\\detokenize\{[^}]*\}\}=0 ?\\[a-zA-Z]+\\fi", "", t)
    t = resolve(t)
    for name in KNOWN:
        t = re.sub(r"\\newif\\" + name + r"(?![a-zA-Z])[ \t]*", "", t)
    for s in SETTERS:
        t = re.sub(re.escape(s) + r"(?![a-zA-Z])[ \t]*", "", t)
    t = drop_slot_macros(t)
    t = write_out_refs(t)
    t = re.sub(r"\\externaldocument\{[^}]*\}[ \t]*", "", t)
    t = re.sub(r"\\usepackage\{xr\}[ \t]*", "", t)
    for old, new in (("\\graphicspath{{../../v4_AAAI_workshop/common/figs/}}", "\\graphicspath{{figs/}}"),
                     ("\\bibliography{../../v4_AAAI_workshop/common/factorjepa,icml_extra}", "\\bibliography{main}")):
        if t.count(old) != 1:
            raise SystemExit(f"FATAL: expected one {old!r}, found {t.count(old)}")
        t = t.replace(old, new)
    t = prune_number_macros(t)
    t = re.sub(r"[ \t]+$", "", t, flags=re.M)
    t = join_lines(t)
    t = re.sub(r"[ \t]+$", "", t, flags=re.M)
    t = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", t)
    t = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", t).lstrip()
    left = sorted(set(re.findall(r"\\if(?:arxiv|slots|anon|venue[A-Za-z]*)\b|\\(?:slot|pend|todona|added|pendrow|"
                                 r"slotnote)\b|\\input\{", t)))
    if left:
        raise SystemExit(f"FATAL: switches or slot macros left in the flat source: {left}")
    return t


def page_texts(pdf: Path):
    n = int(re.search(r"Pages:\s+(\d+)", sh(["pdfinfo", str(pdf)], HERE).stdout).group(1))
    return [sh(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(pdf), "-"], HERE).stdout for p in range(1, n + 1)]


def check_text(label, text, pat):
    hits = sorted({m.group(0) for m in pat.finditer(text)})
    if hits:
        raise SystemExit(f"FATAL: {label} holds banned text: {hits}")


def main():
    build_draft()
    refs, top, pages = references_page(DRAFT / "0_main_arxiv.pdf")
    if not (refs <= PAGE_LIMIT or (refs == PAGE_LIMIT + 1 and top)):
        raise SystemExit(f"FATAL: References start on page {refs}; the main text must end by page {PAGE_LIMIT}")
    t = flat_main()
    check_text("main.tex", t, BANNED_SRC)
    with tempfile.TemporaryDirectory() as out:
        OUT = Path(out)
        (OUT / "figs").mkdir()
        (OUT / "anc").mkdir()
        figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", t)))
        for n in figs:
            src = (DRAFT / "../../v4_AAAI_workshop/common/figs" / n).resolve()
            shutil.copy2(src, OUT / "figs" / Path(n).name)
        (OUT / "main.tex").write_text(t)
        bbl = (DRAFT / "0_main_arxiv.bbl").read_text()
        check_text("main.bbl", bbl, re.compile(r"/workspace|overleaf|knowledge-base"))
        (OUT / "main.bbl").write_text(bbl)
        shutil.copy2(DRAFT / "icwm.sty", OUT / "icwm.sty")
        shutil.copy2(DRAFT / "appendix_arxiv.pdf", OUT / "anc" / "appendix.pdf")
        files = sorted(p for p in OUT.rglob("*") if p.is_file())
        ZIP.unlink(missing_ok=True)
        with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.relative_to(OUT).as_posix())
        sizes = [(p.relative_to(OUT).as_posix(), p.stat().st_size) for p in files]
    with tempfile.TemporaryDirectory() as d:
        D = Path(d)
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(D)
        for _ in range(3):
            sh(["pdflatex", "-interaction=nonstopmode", "main"], D)
        bad = log_problems(D / "main.log")
        if bad:
            raise SystemExit(f"FATAL: the ZIP does not compile cleanly with pdflatex alone: {bad[:5]}")
        got, want = page_texts(D / "main.pdf"), page_texts(DRAFT / "0_main_arxiv.pdf")
        if got != want:
            diff = [i + 1 for i, (a, b) in enumerate(zip(got, want)) if a != b]
            raise SystemExit(f"FATAL: the ZIP's PDF ({len(got)} pages) differs in text from the draft's arXiv build "
                             f"({len(want)} pages), pages {diff}")
        fonts = sh(["pdffonts", str(D / "main.pdf")], D).stdout
        if re.search(r"Type 3", fonts):
            raise SystemExit("FATAL: Type 3 fonts in the PDF")
        shutil.copy2(D / "main.pdf", PDF)
    shutil.copy2(DRAFT / "appendix_arxiv.pdf", APPX)
    for label, pdf in (("paper PDF", PDF), ("appendix PDF", APPX)):
        text = sh(["pdftotext", str(pdf), "-"], HERE).stdout
        check_text(f"{label} (whole)", text, re.compile(r"\?\?|n/a|TODO|—"))
        # the reference list names the venues of cited work, which are not venues of this paper
        parts = re.split(r"\nReferences\n", text)
        if len(parts) != 2:
            raise SystemExit(f"FATAL: {label}: expected one References heading, found {len(parts) - 1}")
        after = parts[1].split("Impact Statement", 1)[1] if "Impact Statement" in parts[1] else ""
        check_text(label, parts[0] + "\n" + after, BANNED_PDF)
    print(f"ZIP {ZIP.name}: {len(sizes)} files, {ZIP.stat().st_size / 1e6:.1f} MB; compiles with pdflatex alone; "
          f"same text on all {pages} pages as the draft's arXiv build; References start on page {refs}")
    for name, size in sizes:
        print(f"  {name:40s} {size:>10,d} B")
    print(f"PDF {PDF.name} (what arXiv shows), appendix {APPX.name} (= anc/appendix.pdf)")


if __name__ == "__main__":
    sys.exit(main())
