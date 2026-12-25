"""make_arxiv.py: build the arXiv upload ZIP of the Continual paper from 0_main.tex in this folder.

Owner Thu Dec 24 2026: a ZIP LaTeX source for arXiv, all dependencies included, not uploaded; red TODOs for upcoming
results also in the ZIP. Steps: compile 0_main.tex (pdflatex, bibtex, pdflatex x2), then write one flat main.tex with
every \\input expanded, comments stripped and the venue switches resolved (so the public source holds one text and no
other venue), the figures it really uses in figs/, main.bbl, the AAAI style files and the .bib; zip it; unzip into a fresh
folder and compile with pdflatex only (as arXiv does with a .bbl); refuse unless every page matches the local build.
Usage (from this folder): /workspace/.venv_tools/bin/python -I make_arxiv.py
"""
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = (HERE / "../common").resolve()
ZIP = HERE / "arxiv_Continual_source.zip"
# this paper takes the shared text of the Human-Centric branch (it carries the Dec 9 to 11 results)
KNOWN = {"ifvenueAgms": True, "ifvenueCausal": False, "ifvenueCog": False, "ifvenueData": False,
         "ifopenDraft": True, "ifdensfig": False, "ifanon": False}
SETTERS = ("\\venueAgmstrue", "\\openDrafttrue", "\\densfigtrue")
SKIP_INPUTS = {"../common/disclosure"}  # its text names other venues: never in this paper's public source
BANNED = re.compile(r"Cog2Soc|Data2Agent|AgMS|Human-Centric|concurrent|disclosure|owner|venue", re.I)
TOK = re.compile(r"\\(if[a-zA-Z]+|else|fi)(?![a-zA-Z])")


def sh(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def compile_tex(cwd, name, bib):
    for step in (["pdflatex", "-interaction=nonstopmode", name], ["bibtex", name] if bib else None,
                 ["pdflatex", "-interaction=nonstopmode", name], ["pdflatex", "-interaction=nonstopmode", name]):
        if step:
            sh(step, cwd)
    log = (cwd / f"{name}.log").read_text(errors="ignore")
    bad = [ln for ln in log.splitlines() if ln.startswith("!") or "undefined" in ln or "multiply defined" in ln]
    if bad or not (cwd / f"{name}.pdf").exists():
        raise SystemExit(f"FATAL: {cwd / name}.tex does not compile cleanly: {bad[:5]}")


def strip_comments(t):
    out = []
    for line in t.split("\n"):
        m = re.search(r"(?<!\\)%", line)
        if m is None:
            out.append(line)
        elif line[:m.start()].strip():
            out.append(line[:m.start()] + "%")  # keep the % so the line end stays suppressed
    return "\n".join(out)


def expand(path, seen=()):
    def rep(m):
        name = m.group(1)
        if name in SKIP_INPUTS:
            return ""
        f = (HERE / (name if name.endswith(".tex") else name + ".tex")).resolve()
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
                stack[-1][1].append(m.group(0))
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


def flat_main():
    t = resolve(expand(HERE / "0_main.tex"))
    for name in KNOWN:
        t = re.sub(r"\\newif\\" + name + r"(?![a-zA-Z])[ \t]*%?", "", t)
    for s in SETTERS:
        t = re.sub(re.escape(s) + r"(?![a-zA-Z])[ \t]*%?", "", t)
    for old, new in (("\\graphicspath{{../common/figs/}}", "\\graphicspath{{figs/}}"),
                     ("\\bibliography{../common/factorjepa}", "\\bibliography{factorjepa}")):
        if t.count(old) != 1:
            raise SystemExit(f"FATAL: expected one {old!r}, found {t.count(old)}")
        t = t.replace(old, new)
    t = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", t).lstrip()
    left = sorted(set(re.findall(r"venue[A-Z]\w*|openDraft|densfig|\\ifanon|\\disclosure", t)))
    banned = sorted(set(m.group(0) for m in BANNED.finditer(t)))
    if left or banned:
        raise SystemExit(f"FATAL: switches left {left}, words that must not be public {banned}")
    return t


def page_hashes(pdf):
    n = int(re.search(r"Pages:\s+(\d+)", sh(["pdfinfo", str(pdf)], HERE).stdout).group(1))
    return [hashlib.md5(subprocess.run(["pdftoppm", "-r", "40", "-f", str(p), "-l", str(p), "-png", str(pdf)],
                                       capture_output=True).stdout).hexdigest() for p in range(1, n + 1)]


def main():
    compile_tex(HERE, "0_main", bib=True)
    with tempfile.TemporaryDirectory() as out:
        build_zip(Path(out))


def build_zip(OUT):
    """The upload tree lives in a temporary folder: copies of the knowledge-base figures never stay in the repo."""
    (OUT / "figs").mkdir(parents=True)
    t = flat_main()
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", t)))
    for n in figs:
        shutil.copy2((COMMON / "figs" / n).resolve(), OUT / "figs" / Path(n).name)
    (OUT / "main.tex").write_text(t)
    shutil.copy2(HERE / "0_main.bbl", OUT / "main.bbl")
    for f in ("aaai2027.sty", "aaai2027.bst"):
        shutil.copy2(HERE / f, OUT / f)
    shutil.copy2((COMMON / "factorjepa.bib").resolve(), OUT / "factorjepa.bib")
    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(OUT).as_posix())
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(d)
        for _ in range(2):
            sh(["pdflatex", "-interaction=nonstopmode", "main"], Path(d))
        log = (Path(d) / "main.log").read_text(errors="ignore")
        if any(ln.startswith("!") or "undefined" in ln for ln in log.splitlines()):
            raise SystemExit("FATAL: the ZIP does not compile cleanly with pdflatex alone")
        pages = page_hashes(Path(d) / "main.pdf")
        if pages != page_hashes(HERE / "0_main.pdf"):
            raise SystemExit("FATAL: the ZIP's PDF differs from the local build")
    print(f"ZIP {ZIP.name}: {len(files)} files, {ZIP.stat().st_size / 1e6:.1f} MB, compiles with pdflatex alone, "
          f"{len(pages)} pages identical to the local build (0_main.pdf)")
    for p in files:
        print(f"  {p.relative_to(OUT).as_posix():45s} {p.stat().st_size:>9,d} B")


if __name__ == "__main__":
    sys.exit(main())
