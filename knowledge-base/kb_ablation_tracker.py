#!/usr/bin/env python3
"""kb_ablation_tracker.py: writes tracker_ablation.md, the one file that lists every FactorJEPA ablation and check, its status, and how
each open draft shows it (table, figure, text mention, placeholder, or missing).

Ported from HospitalBench's knowledge base (owner Sat Dec 5 2026: "similar to ... tracker_ablation.md and all other files in
knowledge-base/, create /workspace/factorjepa/knowledge-base/tracker_ablation.md"). kb_tracker.py calls this on every run.
Source of truth: the audit-ablation-coverage profile (.claude/skill-profiles/audit-ablation-coverage.md: the experiment inventory from
overleaf/TODOs.md, the results folder and the arm registry), read by research-skills check_coverage.py against the open drafts' PDFs.
    python3 kb_ablation_tracker.py      write tracker_ablation.md, print one line
"""
import datetime as dt, glob, json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OL = os.path.join(ROOT, "overleaf")
DRAFTS = [("Continual", os.path.join(OL, "v4_AAAI_workshop/v5_Continual_Causality/0_main.pdf")),
          ("Human-Centric", os.path.join(OL, "v4_AAAI_workshop/v1_Human_Centric/0_main.pdf")),
          ("ICML 2027", os.path.join(OL, "v6_ICML_2027/draft/0_main.pdf"))]
SHOW = {"TABLE": "✅ table", "FIGURE": "✅ figure", "MENTION": "✅ text", "MISSED": "❌ missing", "PLACEHOLDER": "🟡 placeholder",
        "EARLY-T": "🟡 early (table)", "EARLY-F": "🟡 early (figure)", "EARLY-M": "🟡 early (text)", "SKIPPED": "⚪ left out",
        "NOT-YET": "⏳ not yet", "UNVERIFIED": "❓ unverified"}
STATUS = {"done": "✅ done", "running": "🔧 running", "blocked": "⛔ blocked", "closed": "⚪ closed", "queued": "⏳ queued",
          "planned": "⏳ planned", "registered": "❓ registered", "unknown": "❓ no status"}


def pst():
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%a %b %-d %Y %-I:%M %p %Z")
    except Exception: return dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")


def main():
    cov = sorted(glob.glob("/root/.claude/plugins/cache/research-skills/research-skills/*/skills/audit-ablation-coverage/check_coverage.py"),
                 key=lambda p: [int(x) for x in re.findall(r"/(\d+)\.(\d+)\.(\d+)/", p)[0]])
    if not cov: print("ablation tracker: check_coverage.py not found"); return 1
    fd, out = tempfile.mkstemp(prefix="ablation_cov_", suffix=".json"); os.close(fd)   # scratch: never tracked by git
    drafts = [(n, p) for n, p in DRAFTS if os.path.exists(p)]
    r = subprocess.run([sys.executable, "-I", cov[-1], *[p for _, p in drafts], "--json", out], cwd=ROOT, capture_output=True, text=True)
    txt = r.stdout
    try: d = json.load(open(out))
    except Exception: print("ablation tracker: coverage run failed: " + (r.stderr or txt)[-200:]); return 1
    finally: os.remove(out)
    meta, sect = {}, ""          # experiment name and status from the text matrix (ID | Experiment | Status | ...)
    for line in txt.splitlines():
        if line.startswith("=="): sect = line; continue
        if "experiment x draft" not in sect: continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0] and not cells[0].startswith(("+", "ID")): meta[cells[0]] = (cells[1], cells[2])
    full = {}                    # untruncated names from the profile
    prof = open(os.path.join(ROOT, ".claude/skill-profiles/audit-ablation-coverage.md")).read()
    for m in re.finditer(r'\{"id":\s*"([^"]+)",\s*"name":\s*"([^"]+)"', prof): full[m.group(1)] = m.group(2)
    names = [n for n, _ in drafts]
    rows, done, shown = [], 0, [0] * len(names)
    for eid, cellmap in d["matrix"].items():
        key = next((k for k in meta if k == eid or (k.endswith("...") and eid.startswith(k[:-3]))), None)
        st = meta[key][1] if key else "?"
        vals = list(cellmap.values()); cells = [SHOW.get(vals[i], vals[i]) if i < len(vals) else "?" for i in range(len(names))]
        if st == "done":
            done += 1
            for i, c in enumerate(cells): shown[i] += c.startswith("✅")
        rows.append(f"| {full.get(eid, eid)} | {STATUS.get(st, st)} | " + " | ".join(cells) + " |")
    md = ["# Ablation tracker: every ablation and check, and where each draft shows it", "",
          f"Written by kb_ablation_tracker.py (called by kb_tracker.py every 15 minutes and on every draft build), last run {pst()}. "
          "Do not edit by hand. Inventory: the audit-ablation-coverage profile; drafts read from their built PDFs.", "",
          "**Legend:** ✅ done or shown · 🔧 running · ⛔ blocked · ⏳ not yet or planned · 🟡 placeholder or early · ❌ missing · "
          "⚪ closed or left out by plan · ❓ no status", "",
          "| 🧪 Ablation | 📍 Status | " + " | ".join(f"📄 {n}" for n in names) + " |", "|---|---|" + "---|" * len(names)] + rows
    md += ["", f"🧒 ELI5: {done} ablations are finished; " + ", ".join(f"{s} of them appear in {n}" for s, n in zip(shown, names))
           + ". A row marked ❌ is finished but missing from that draft; ⚪ means the draft's plan leaves it out."]
    gaps = [g for g in d.get("gaps", []) if "MISSED" in g]
    if gaps:
        md += ["", f"## ❌ Finished but missing ({len(gaps)})", "", "| 🧪 Ablation | 📄 Draft |", "|---|---|"]
        md += [f"| {g[0]} | {dict(zip([os.path.basename(os.path.dirname(p)) for _, p in drafts], names)).get(g[1], g[1])} |" for g in gaps]
    path = os.path.join(HERE, "tracker_ablation.md"); new = "\n".join(md) + "\n"
    old = open(path).read() if os.path.exists(path) else ""
    strip = lambda s: re.sub(r"last run [^.]*\.", "", s)
    if strip(old) != strip(new): open(path, "w").write(new)   # the run time alone is no change
    print(f"ablation tracker: {len(rows)} ablations, {done} done, " + ", ".join(f"{s} in {n}" for s, n in zip(shown, names))
          + f", {len(gaps)} missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
