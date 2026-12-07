#!/usr/bin/env python3
"""buried_decision_gate.py: Stop hook. A decision for the owner written in reply text, in a turn with no AskUserQuestion call, is refused.

Owner Sun Dec 6 2026 ~7:40 PM PST, quoting "The two GPU decisions from earlier are still open: G8, G3, both or neither, and whether to add
G9.": "why are you NOT invoking BUTTONs? /research-skills:ask-user-question can you build a HARDCODED script whenever such decision making
text is hidden in PILE of TEXT". In this session the same G3/G8/G9 decision went out as text three times (Dec 4 and twice on Dec 6), and
"Say if you want the marker added" once. This repo's ask-user-question profile has away_mode "buttons", so a decision always goes on buttons.

Rule: every assistant text block of the current turn (since the owner's last message) is searched for decision wording (DECIDE below);
a sentence that only reports a decision already made ("you picked", "as you chose") is skipped. If any remains and the turn made no
AskUserQuestion call, the stop is refused once with the sentence found (at most 2 refusals in 10 minutes, so it cannot loop).
    python3 .claude/hooks/buried_decision_gate.py --selftest
"""
import json, os, re, sys, time

STATE = "/tmp/buried_decision_gate_factorjepa.json"
MAX_BLOCKS, WINDOW_S = 2, 600
DECIDE = re.compile("|".join([
    r"\b(?:decisions?|questions?|choices?)\b[^.\n]{0,80}\b(?:still|remain|are|is)\s+(?:open|pending|waiting)\b",
    r"\b(?:still|remain)\s+open\b[^.\n]{0,60}\b(?:G\d+|decide|pick|choose)\b",
    r"\bdecisions?\s+for\s+you\b", r"\byour\s+call\b", r"\bup\s+to\s+you\b",
    r"\b(?:say|tell me|let me know)\s+(?:if|whether|which)\b", r"\bdo\s+you\s+want\b", r"\bwould\s+you\s+like\b",
    r"\bshould\s+I\b[^.\n]{0,80}\?", r"\bwhich\s+(?:one|option|do you)\b",
    r"\bnothing\s+(?:runs|starts|happens|is launched)\s+until\s+you\b", r"\buntil\s+you\s+(?:reply|answer|pick|choose|decide)\b",
    r"(?-i:\bReply)\s+(?:e\.g\.|\"?\d)", r"\bor\s+neither\b", r"\bpick\s+(?:one|between)\b", r"\bawaiting\s+your\b",
    r"\bwaits?\s+(?:on|for)\s+your?\s+(?:answer|go|pick|decision|reply)\b"]), re.I)
REPORTED = re.compile(r"\byou\s+(?:picked|chose|chosen|decided|answered|said|asked)\b|\bas\s+you\s+(?:picked|chose)\b|\bowner\s+pick\b", re.I)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def found(texts):
    for t in texts:
        for s in sentences(t):
            if DECIDE.search(s) and not REPORTED.search(s): return s
    return ""


def turn(path):
    """assistant text blocks and tool names of the current turn"""
    texts, tools = [], []
    for line in open(path, errors="replace"):
        try: e = json.loads(line)
        except ValueError: continue
        if e.get("isSidechain") or e.get("isMeta"): continue   # skill loads and hook feedback are meta, not the owner (7:55 PM false refusal)
        c = (e.get("message") or {}).get("content")
        if e.get("type") == "user" and not e.get("toolUseResult"):
            t = c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text") if isinstance(c, list) else ""
            if t.strip() and not t.lstrip().startswith(("<system-reminder", "<task-notification", "Stop hook feedback", "[Request interrupted")):
                texts, tools = [], []
        elif e.get("type") == "assistant" and isinstance(c, list):
            for b in c:
                if not isinstance(b, dict): continue
                if b.get("type") == "text" and b.get("text", "").strip(): texts.append(b["text"])
                if b.get("type") == "tool_use": tools.append(b.get("name", ""))
    return texts, tools


def refusal(texts, tools):
    if "AskUserQuestion" in tools: return ""
    s = found(texts)
    if not s: return ""
    return (f"buried_decision_gate: this turn puts a decision for the owner in text with no AskUserQuestion call: \"{s[:200]}\". The owner "
            "(Sun Dec 6 2026): \"why are you NOT invoking BUTTONs?\". Send the picture for it, then ask it with AskUserQuestion (recommended "
            "option first, each option's pro, con, ICML pp and deadline line), and drop the sentence from the text.")


def main(data):
    path = data.get("transcript_path")
    if not path or not os.path.isfile(path): return 0
    msg = refusal(*turn(path))
    if not msg: return 0
    try: st = [x for x in json.load(open(STATE)) if time.time() - x < WINDOW_S]
    except Exception: st = []
    if len(st) >= MAX_BLOCKS: return 0
    st.append(time.time()); json.dump(st, open(STATE, "w"))
    print(msg, file=sys.stderr); return 2


def selftest():
    cases = [  # real sentences sent in this repo's session on Dec 4 to 6 2026
        ("Dec 6: 'The two GPU decisions from earlier are still open' (no buttons)", bool(refusal(["The two GPU decisions from earlier are still open: G8, G3, both or neither, and whether to add G9."], ["Bash"])), True),
        ("Dec 5: 'Two decisions for you ... nothing runs until you answer'", bool(refusal(["Two decisions for you. Both spend GPU money, so neither has a default and nothing runs until you answer."], [])), True),
        ("Dec 5: 'Say if you want the marker added'", bool(refusal(["Data2AgentEx has no FROZEN marker. Say if you want the marker added; nothing in the paper would change."], ["Bash"])), True),
        ("Dec 4: 'nothing runs until you reply, for example \"1, 1\"'", bool(refusal(["They spend money, so nothing runs until you reply, for example \"1, 1\"."], [])), True),
        ("the same decision asked on buttons in the turn passes", refusal(["The two GPU decisions from earlier are still open."], ["SendUserFile", "AskUserQuestion"]), ""),
        ("a report of a past pick passes: 'I stopped nothing, as you picked.'", refusal(["I stopped nothing, as you picked."], []), ""),
        ("'You picked HOLD for G3/G8 and Add G9.' passes", refusal(["You picked HOLD for G3/G8 and Add G9."], []), ""),
        ("the quiet-mode confirmation passes", refusal(["Quiet mode is on: replies stay to 1 or 2 lines, with no tables, until you say \"quiet mode off\"."], []), ""),
        ("a plain status passes", refusal(["Pushed as 952d71c6; the Deadlines page is version 1796613746-f983."], ["Bash"]), ""),
        ("Dec 6 7:55 PM false hit: 'a check that refuses any reply with a decision in text' passes",
         refusal(["I've installed `/quiet-mode` (on now: replies are 1 line) and a check that refuses any reply with a decision in text but no buttons, both live in FactorJEPA."], ["Bash"]), "")]
    ok = sum(g == w for _, g, w in cases)
    for n, g, w in cases: print(f"{'ok  ' if g == w else 'FAIL'} {n}")
    print(f"selftest {ok}/{len(cases)}"); return ok == len(cases)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: sys.exit(0 if selftest() else 1)
    try: data = json.load(sys.stdin) or {}
    except Exception: data = {}
    try: sys.exit(main(data))
    except SystemExit: raise
    except Exception: sys.exit(0)
