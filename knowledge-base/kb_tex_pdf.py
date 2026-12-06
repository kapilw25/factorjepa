#!/usr/bin/env python3
"""kb_tex_pdf.py: one PDF next to every .tex of knowledge-base/tables, so each table and number list can be looked at, not only read
as source. Ported from HospitalBench's knowledge base (owner Sat Dec 5 2026: "similar to ... dataset-bench-lab ... knowledge-base/,
create /workspace/factorjepa/knowledge-base/ ... and all other files").

  table    (a tabular or table float)    the table drawn with the real numbers (every number list of the folder is loaded first)
  macros   (only \\newcommand / \\def)     a 3-column list: name, value as typeset, source text
  other    (a preamble, a figure)        the source text, line by line

A PDF is rebuilt only when it is missing or older than its .tex or any number list; output is byte-reproducible (no dates inside), so
an unchanged table never changes its PDF. Usage:
  python3 kb_tex_pdf.py [--all] [name ...]     build (default: only stale PDFs)
  python3 kb_tex_pdf.py --check                 exit 1 when any PDF is missing or older than its inputs (no build)
"""
import concurrent.futures as cf, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "tables")
ROOT = os.path.dirname(HERE)
OL = os.path.join(ROOT, "overleaf")
TEXDIRS = [TAB, HERE, os.path.join(HERE, "figures"), os.path.join(OL, "v4_AAAI_workshop", "common"),
           os.path.join(OL, "v4_AAAI_workshop", "v5_Continual_Causality"), os.path.join(OL, "v6_ICML_2027", "draft")]
DEF = re.compile(r"\\(?:re|provide)?newcommand\*?\s*\{?\\([A-Za-z@]+)\}?\s*(\[\d\])?|\\[gex]?def\s*\\([A-Za-z@]+)\s*(#\d)?")
TABLE = re.compile(r"\\begin\{(tabular\*?|tabularx|longtable|table\*?)\}")
PREAMBLE = re.compile(r"\\(usepackage|documentclass|RequirePackage)\b")

HEAD = r"""\documentclass[10pt]{article}
\pdfinfoomitdate=1 \pdftrailerid{} \pdfsuppressptexinfo=-1
\usepackage[letterpaper,landscape,margin=0.45in]{geometry}
\usepackage{newtxtext,newtxmath,amsmath,array,bm,booktabs,caption,graphicx,multicol,pifont,tikz,multirow,makecell,longtable,tabularx,needspace,float,stfloats,verbatim}
\usepackage[dvipsnames,table]{xcolor}
\usepackage[hyphens]{url}
\usepackage[hidelinks]{hyperref}
\pagestyle{empty}\setlength{\parindent}{0pt}
\makeatletter
% knowledge-base files define the same name in several files (\newcommand twice, \renewcommand before any \newcommand): inside \kbon a
% definition always wins, as the last file loaded wins in a draft; packages keep the normal rules
\let\kb@new\newcommand \let\kb@renew\renewcommand
\def\kb@any{\@ifstar{\kb@s}{\kb@n}}\def\kb@n#1{\let#1\@undefined\kb@new#1}\def\kb@s#1{\let#1\@undefined\kb@new*#1}
\def\kbon{\let\newcommand\kb@any\let\renewcommand\kb@any}\def\kboff{\let\newcommand\kb@new\let\renewcommand\kb@renew}
\makeatother
\providecommand{\citep}[1]{[#1]}\providecommand{\citet}[1]{#1}
% tables and figures stay where they are loaded, under the title
\makeatletter
\renewenvironment{table}[1][]{\par\medskip\def\@captype{table}}{\par\medskip}
\renewenvironment{table*}[1][]{\par\medskip\def\@captype{table}}{\par\medskip}
\renewenvironment{figure}[1][]{\par\medskip\def\@captype{figure}}{\par\medskip}
\renewenvironment{figure*}[1][]{\par\medskip\def\@captype{figure}}{\par\medskip}
\makeatother
"""


def kind(src):
    if PREAMBLE.search(src): return "other"
    if TABLE.search(src): return "table"
    if DEF.search(src): return "macros"
    return "other"


def balanced(s, i):
    """text of the {...} group starting at s[i] == '{'"""
    depth = 0
    for j in range(i, len(s)):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0: return s[i + 1:j]
    return s[i + 1:]


def defs(src):
    """[(name, n_args, raw value)] of every macro the file defines"""
    out = []
    body = re.sub(r"(?<!\\)%.*", "", src)
    for m in DEF.finditer(body):
        name = m.group(1) or m.group(3); nargs = int((m.group(2) or m.group(4) or "[0]").strip("[]#") or 0)
        k = m.end()
        while k < len(body) and body[k] in " \t\n": k += 1
        out.append((name, nargs, balanced(body, k) if k < len(body) and body[k] == "{" else ""))
    return out


def def_lines(src):
    """only the definition statements of a file (a table file that also defines numbers must not draw its table when loaded)"""
    body = re.sub(r"(?<!\\)%.*", "", src); out = []
    for m in DEF.finditer(body):
        k = m.end()
        while k < len(body) and body[k] in " \t\n": k += 1
        if k < len(body) and body[k] == "{": out.append(body[m.start():k] + "{" + balanced(body, k) + "}")
    return "\n".join(out)


def files():
    return sorted(f[:-4] for f in os.listdir(TAB) if f.endswith(".tex"))


def loader(m):
    src = open(os.path.join(TAB, m + ".tex"), errors="replace").read()
    return rf"\input{{{m}}}" if kind(src) == "macros" else def_lines(src) + "\n"


def macro_files():
    return [n for n in files() if kind(open(os.path.join(TAB, n + ".tex"), errors="replace").read()) in ("macros", "table")
            and DEF.search(open(os.path.join(TAB, n + ".tex"), errors="replace").read())]


def tex_esc(s):
    return s.replace("\\", r"\textbackslash{}").replace("{", r"\{").replace("}", r"\}").replace("#", r"\#").replace("$", r"\$") \
            .replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("^", r"\^{}").replace("~", r"\~{}")


def doc(name):
    src = open(os.path.join(TAB, name + ".tex"), errors="replace").read(); k = kind(src)
    loads = "".join(loader(m) for m in macro_files() if m != name) if k != "other" else ""
    title = rf"{{\Large\bfseries knowledge-base/tables/{tex_esc(name)}.tex}}\\[2pt]{{\small kind: {k}"
    if k == "macros":
        d = defs(src)
        rows = []
        for nm, na, raw in d:
            shown = (r"\emph{(table row, see source)}" if "&" in raw or "\\\\" in raw else rf"\csname {nm}\endcsname") if na == 0 else r"\emph{(takes arguments)}"
            rows.append(rf"\texttt{{\textbackslash {tex_esc(nm)}}} & {shown} & \texttt{{\footnotesize {tex_esc(raw[:90])}}}\\")
        body = (rf"{title}; {len(d)} numbers}}\par\medskip" + "\n" + r"\kbon" + loads + rf"\input{{{name}}}\kboff" + "\n"
                r"\begin{longtable}{@{}p{2.6in}p{2.4in}p{4.6in}@{}}\toprule Name & Value & Source\\\midrule\endhead" + "\n"
                + "\n".join(rows) + "\n" r"\bottomrule\end{longtable}")
    elif k == "table":
        body = rf"{title}}}\par\medskip" + "\n" + r"\kbon" + loads + "\n" + rf"\input{{{name}}}\kboff"
    else:
        body = rf"{title}; shown as source}}\par\medskip" + "\n" + rf"{{\footnotesize\verbatiminput{{{name}.tex}}}}"
    return HEAD + r"\begin{document}" + "\n" + body + "\n" + r"\end{document}" + "\n"


def stale(name):
    pdf = os.path.join(TAB, name + ".pdf")
    if not os.path.exists(pdf): return True
    newest = max(os.path.getmtime(os.path.join(TAB, f + ".tex")) for f in [name] + macro_files())
    return os.path.getmtime(pdf) < newest


def build(name):
    tmp = tempfile.mkdtemp(prefix="kbpdf_")
    try:
        open(os.path.join(tmp, "w.tex"), "w").write(doc(name))
        env = dict(os.environ, TEXINPUTS=":".join(TEXDIRS) + ":")
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "w.tex"], cwd=tmp, env=env, capture_output=True, text=True, timeout=300)
        out = os.path.join(tmp, "w.pdf")
        if not os.path.exists(out):
            err = re.findall(r"^! .*", r.stdout, re.M)
            return name, "FAILED", (err[0] if err else "no PDF")[:120]
        dst = os.path.join(TAB, name + ".pdf")
        same = os.path.exists(dst) and open(dst, "rb").read() == open(out, "rb").read()
        if same: os.utime(dst)
        else: shutil.copyfile(out, dst)
        nerr = len(re.findall(r"^! ", r.stdout, re.M))
        return name, "built" if not same else "unchanged", f"{nerr} LaTeX error(s)" if nerr else ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(a):
    names = [x for x in a if not x.startswith("--")] or files()
    if "--check" in a:
        bad = [n for n in names if stale(n)]
        print(f"kb_tex_pdf: {len(bad)} of {len(names)} PDFs missing or older than their .tex" + (": " + ", ".join(bad[:8]) if bad else ""))
        return 1 if bad else 0
    todo = names if "--all" in a else [n for n in names if stale(n)]
    with cf.ThreadPoolExecutor(6) as ex: res = list(ex.map(build, todo))
    for n, st, note in res:
        if st == "FAILED" or note: print(f"  {n}: {st} {note}")
    c = {s: sum(1 for _, x, _ in res if x == s) for s in ("built", "unchanged", "FAILED")}
    print(f"kb_tex_pdf: {len(names)} .tex, {c['built']} built, {c['unchanged']} unchanged, {len(names) - len(todo)} up to date, {c['FAILED']} failed")
    return 1 if c["FAILED"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
