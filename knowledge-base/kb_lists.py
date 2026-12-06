#!/usr/bin/env python3
"""kb_lists.py: writes three lists into FactorJEPA's knowledge-base/ for the owner to eyeball each file. Ported from HospitalBench's
bench/hospital/kb_lists.py (owner Sat Dec 5 2026: "similar to ... knowledge-base/ ... create ... and all other files").

  INDEX.md   every file of the knowledge base: link, kind, size, and who reads it (each draft's last LaTeX log; for a result file, the
             table or number file that names it)
  HOOKS.md   every hook wired in .claude/settings.json: when it runs, whether it can block, and its own first line of description
  PROOF.md   a byte-for-byte search for copies of every knowledge-base file across this repo (git history excluded) and Claude's
             memory folder for this project; each hit is named as a submitted or old draft kept as sent, the project page, or a VIOLATION
Run every 15 minutes by kb_cron.sh and on every draft build, so the three files never go stale. Exit 1 on a VIOLATION.
"""
import datetime as dt, hashlib, json, os, re, sys

KB = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(KB)
BLOB = "https://github.com/kapilw25/factorjepa/blob/main/knowledge-base/"
HOOKBLOB = "https://github.com/kapilw25/factorjepa/blob/main/"
MEMORY = "/root/.claude/projects/-workspace-factorjepa/memory"
SCAN = [ROOT, MEMORY]
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "wandb"}
WS = "overleaf/v4_AAAI_workshop"
DRAFTS = [("Continual", f"{WS}/v5_Continual_Causality", "open"), ("Human-Centric", f"{WS}/v1_Human_Centric", "open"),
          ("ICML 2027", "overleaf/v6_ICML_2027/draft", "open"), ("Data2AgentEx", f"{WS}/v4_Data2AgentEx", "submitted"),
          ("Cog2Soc", f"{WS}/v3_Cog2Soc_fixes", "submitted")]
# folders of drafts already sent or replaced: their files are kept exactly as submitted (overleaf/plan_details.md, venues.md)
SENT = {"overleaf/v1_AAAI27_main_draft/": "AAAI-27 main-track draft, kept as it was",
        "overleaf/v2_AAAI27_main_submission_arXiv/": "AAAI-27 main track and arXiv, submitted",
        "overleaf/v3_AAAI27_student_abstract/": "AAAI-27 student abstract, submitted",
        f"{WS}/v2_Cog2Soc/": "Cog2Soc first version, frozen",
        f"{WS}/legacy/": "workshop legacy folder, kept as it was",
        "overleaf/v5_ACL_2027/feedback/": "ACL judge kit, calibration copies",
        "overleaf/v6_ICML_2027/feedback/": "ICML judge kit, calibration copies"}
SITE = ("docs/", "the project page (GitHub Pages serves real files, not links)")
NOW = dt.datetime.now(__import__("zoneinfo").ZoneInfo("America/Los_Angeles")).strftime("%a %b %-d %Y, %-I:%M %p %Z")
LOG_TEX = re.compile(r"\(((?:\.{1,2}/|/)[^\s()]*?\.tex)")
LOG_GFX = re.compile(r"<((?:use )?[^<>\s,]+?\.(?:pdf|png|jpe?g))[,>]")


def save(path, text):
    """write only when something other than the run time changed, so a quiet run leaves git clean"""
    old = open(path).read() if os.path.exists(path) else ""
    stamp = r"[A-Z][a-z]{2} [A-Z][a-z]{2} \d{1,2} \d{4}, \d{1,2}:\d{2} [AP]M P[SD]T"
    if re.sub(stamp, NOW, old) != text:
        open(path, "w").write(text)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def items():
    out = {}
    for r, ds, fs in os.walk(KB):
        ds[:] = [d for d in ds if not d.startswith((".", "__"))]
        for f in fs:
            p = os.path.join(r, f); rel = os.path.relpath(p, KB)
            if f.startswith(".") or os.path.dirname(rel) == "": continue   # the folder's own lists and scripts are not items
            out[rel] = p
    return dict(sorted(out.items()))


def readers():
    """knowledge-base item -> [draft names], from each draft's last LaTeX log (links resolved)"""
    out = {}
    for name, folder, state in DRAFTS:
        lg = os.path.join(ROOT, folder, "0_main.log")
        if not os.path.isfile(lg): continue
        t = open(lg, errors="replace").read().replace("\n", "")
        for f in LOG_TEX.findall(t) + [g[4:] if g.startswith("use ") else g for g in LOG_GFX.findall(t)]:
            rp = os.path.realpath(os.path.join(ROOT, folder, f))
            if rp.startswith(KB + os.sep): out.setdefault(os.path.relpath(rp, KB), set()).add(name + (" 🔒" if state != "open" else ""))
    return out


def write_index(it):
    rd = readers()
    tabsrc = {k: open(p, errors="replace").read() for k, p in it.items() if k.startswith("tables/") and k.endswith(".tex")}
    figs = [k for k in it if k.startswith("figures/")]; tabs = [k for k in it if k.startswith("tables/")]
    res = [k for k in it if k.startswith("results/")]
    L = ["# Knowledge base: every file, one link each", "",
         f"Folder: `knowledge-base/` ({len(it)} files: {len(figs)} pictures, {len(tabs)} tables and number files with their PDFs, "
         f"{len(res)} result files). Written by kb_lists.py, {NOW}.", "",
         "**Legend:** 🖼️ picture · 📊 table or number file · 📦 result file · 📝 read by an open draft · 🔒 read by a submitted draft only · "
         "⚪ kept, read by no draft", "",
         "| 🧩 Kind | 🔢 Files |", "|---|---|", f"| 🖼️ pictures | {len(figs)} |", f"| 📊 tables, numbers (with PDFs) | {len(tabs)} |",
         f"| 📦 results | {len(res)} |", "",
         "🧒 ELI5: this is the drawer's label: one line per thing inside, with a link to look at it.", ""]
    for title, keys in (("## 🖼️ Pictures (figures/)", figs), ("## 📊 Tables and number files (tables/)", tabs), ("## 📦 Results (results/)", res)):
        L += [title, ""]
        for k in keys:
            who = sorted(rd.get(k, set()))
            if k.startswith("tables/") and k.endswith(".pdf"): who = ["picture of " + os.path.basename(k)[:-4] + ".tex"]
            if k.startswith("results/"):
                base = os.path.basename(k)
                who = [f"named by {os.path.basename(t)}" for t, s in sorted(tabsrc.items()) if base in s]
            mark = "📝" if any("🔒" not in w for w in who) and not k.startswith(("results/",)) and not k.endswith(".pdf") or (k.startswith("results/") and who) \
                else ("🔒" if who and all("🔒" in w for w in who) else ("📊" if k.endswith(".pdf") and k.startswith("tables/") else "⚪"))
            L.append(f"- {mark} [{k}]({BLOB}{k}) · {os.path.getsize(it[k]) / 1024:.0f} KB · " + (", ".join(who) if who else "read by no draft"))
        L.append("")
    save(os.path.join(KB, "INDEX.md"), "\n".join(L))


def write_hooks():
    s = json.load(open(os.path.join(ROOT, ".claude/settings.json"))); rows = []
    for ev, lst in s.get("hooks", {}).items():
        for blk in lst:
            for h in blk.get("hooks", []):
                cmd = h.get("command", ""); m = re.search(r"([\w./~$-]*\.(?:py|sh))", cmd)
                path = m.group(1).replace('"', "") if m else cmd[:60]
                ap = path.replace("$CLAUDE_PROJECT_DIR", ROOT).replace("$HOME", "/root").replace("~", "/root")
                if not ap.startswith("/"): ap = os.path.join(ROOT, ap)
                txt = open(ap, errors="replace").read() if os.path.isfile(ap) else ""
                doc = re.search(r'"""(.*?)(?:\n|""")', txt, re.S)
                first = [l.lstrip("# ").strip() for l in txt.splitlines()[1:6] if l.startswith("#") and len(l.strip("# ")) > 3]
                desc = (doc.group(1).strip() if doc else (first[0] if first else ""))[:160]
                can = ev in ("PreToolUse", "Stop", "UserPromptSubmit", "SubagentStop") and bool(
                    re.search(r"exit\(2\)|exit 2|\"decision\"\s*:\s*\"block\"|'decision'\s*:\s*'block'|permissionDecision|\"block\"", txt))
                rel = os.path.relpath(ap, ROOT) if ap.startswith(ROOT) else ap
                rows.append((ev, blk.get("matcher", "") or "all", rel, can, desc))
    blocking = [r for r in rows if r[3]]
    L = ["# Hooks that can stop or refuse work", "",
         f"From `.claude/settings.json`: {len(rows)} hooks, {len(blocking)} of them can block (refuse a tool call, refuse to stop, or refuse "
         f"a prompt). Written by kb_lists.py, {NOW}.", "", "**Legend:** 🛑 can block · ⚪ reports only", "",
         "| ⏱️ When it runs | 🛑 Can block | ⚪ Reports only |", "|---|---|---|"]
    for ev in sorted({r[0] for r in rows}):
        L.append(f"| {ev} | {sum(1 for r in rows if r[0] == ev and r[3])} | {sum(1 for r in rows if r[0] == ev and not r[3])} |")
    L += ["", "🧒 ELI5: these are the guards at the doors; a 🛑 guard can say no.", ""]
    for ev in sorted({r[0] for r in rows}):
        L += [f"## {ev}", ""]
        for e, mt, rel, can, desc in [r for r in rows if r[0] == ev]:
            link = f"[{rel}]({HOOKBLOB}{rel})" if not rel.startswith("/") else f"`{rel}`"
            L.append(f"- {'🛑' if can else '⚪'} {link} · tools: {mt} · {desc}")
        L.append("")
    save(os.path.join(KB, "HOOKS.md"), "\n".join(L))


def write_proof(it):
    frozen = [os.path.join(ROOT, f) for _, f, st in DRAFTS if st != "open"]
    by_size = {}
    for k, p in it.items(): by_size.setdefault(os.path.getsize(p), []).append(k)
    want, hits, scanned = {}, [], 0
    for top in SCAN:
        for r, ds, fs in os.walk(top):
            ds[:] = [d for d in ds if d not in SKIP_DIRS and not os.path.islink(os.path.join(r, d)) and os.path.realpath(os.path.join(r, d)) != KB]
            for f in fs:
                p = os.path.join(r, f)
                if os.path.islink(p) or not os.path.isfile(p): continue
                try: n = os.path.getsize(p)
                except OSError: continue
                if n not in by_size or n == 0: continue
                scanned += 1; h = sha(p)
                for k in by_size[n]:
                    if k not in want: want[k] = sha(it[k])
                    if want[k] == h: hits.append((k, p))

    def kind(p):
        rel = os.path.relpath(p, ROOT) if p.startswith(ROOT) else p
        if p.startswith("/root/.claude"): return "VIOLATION: in Claude's memory folder"
        if any(p.startswith(f + os.sep) for f in frozen): return "submitted draft (kept as sent, never rebuilt)"
        for d, why in SENT.items():
            if rel.startswith(d): return f"old or submitted draft, kept as sent ({why})"
        if rel.startswith(SITE[0]): return SITE[1]
        if rel.startswith(("logs/", "iter/")): return "dated log or iteration snapshot (a picture as it was on that day)"
        return "VIOLATION: a leftover second copy (no draft or site reads it)"
    bad = [(k, p, kind(p)) for k, p in hits if kind(p).startswith("VIOLATION")]
    ok = [(k, p, kind(p)) for k, p in hits if not kind(p).startswith("VIOLATION")]
    L = ["# Proof: no second copy of any knowledge-base file", "",
         f"Searched {len(SCAN)} places byte for byte (sha256), {NOW}: this repo (git history excluded) and Claude's memory folder for this "
         f"project. {scanned} files had the size of a knowledge-base file and were hashed; links were skipped (a link is a pointer into the "
         "folder, not a copy).", "", "**Legend:** ✅ allowed and explained · ❌ violation", "",
         "| 🔍 Place | ❌ Second copies |", "|---|---|",
         f"| factorjepa repo | {sum(1 for k, p, w in bad if p.startswith(ROOT))} |",
         f"| Claude memory | {sum(1 for k, p, w in bad if p.startswith(MEMORY))} |", "",
         "🧒 ELI5: we looked in every box in the house for a twin of anything in the drawer; ✅ twins are copies already mailed (submitted "
         "drafts) or the website's own copy.", "", f"## ❌ Violations: {len(bad)}", ""]
    L += [f"- ❌ `{os.path.relpath(p, ROOT) if p.startswith(ROOT) else p}` = knowledge-base/{k}" for k, p, w in bad] or ["- none"]
    L += ["", f"## ✅ Allowed identical files: {len(ok)}", ""]
    groups = {}
    for k, p, w in ok: groups.setdefault(w, []).append((k, p))
    for w, lst in sorted(groups.items()):
        L.append(f"- ✅ {w}: {len(lst)} files")
        for k, p in lst[:40]: L.append(f"  - `{os.path.relpath(p, ROOT) if p.startswith(ROOT) else p}` = knowledge-base/{k}")
        if len(lst) > 40: L.append(f"  - and {len(lst) - 40} more")
    save(os.path.join(KB, "PROOF.md"), "\n".join(L) + "\n")
    return bad


if __name__ == "__main__":
    it = items(); write_index(it); write_hooks(); bad = write_proof(it)
    print(f"kb_lists: INDEX.md {len(it)} files, HOOKS.md written, PROOF.md {len(bad)} violations")
    sys.exit(1 if bad else 0)
