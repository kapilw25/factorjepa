#!/usr/bin/env python3
"""ICML GPU queue status for the owner's phone (owner Wed Dec 9 2026: every hour, GPU utilization, ETAs of the
remaining tasks, when the GPU box can stop and when the updated draft can go to the AI judges).

One ssh call reads the box: a 30 s nvidia-smi sample, the training lane logs (queue_icml_*.log), the evaluation
lane logs (eval_icml_*.log, which also carry the inserts' output), the running training log's stage progress and
the city reference log. Remaining work is the plan's standalone hours (eta_plan.json); a fair-share simulation
turns it into PST finish times: while both lanes run, each gets half the GPU (measured Wed Dec 9: a training step
went from 21 s to 44 s and an eval from 0.58 to 1.08 s per clip, so total throughput is unchanged).

Flags: STALL when the running training log has not been written for 20 minutes (the Dec 9 hang sat 2:40 at step 0),
LANE DOWN when the training or evaluation lane script is not running, FAILED <job> when a training run's newest exit is
non-zero and the plan does not count it as requeued (its "reruns"), DISK when the box has under 50 GB free.

USAGE (devbox, repo root):
  /usr/bin/python3 -I overleaf/box_scripts/eta_status.py --plan overleaf/box_scripts/eta_plan.json \\
      --out-md <dir>/etas_pst.md --out-png <dir>/etas_pst.png
The last stdout line is the phone line (under 200 characters).
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

PST = ZoneInfo("America/Los_Angeles")
STALL_MIN = 20
DISK_MIN_GB = 50   # a staged run holds up to ~22 GB of checkpoints; queue_icml_b.sh waits below 40 GB

REMOTE = r"""
cd {repo} || exit 3
echo "@@GPU"
for i in $(seq 15); do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits; sleep 2; done
echo "@@PROCS"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l
pgrep -f "bash /root/queue_icml" >/dev/null && echo "train_lane up" || echo "train_lane down"
pgrep -f "bash /root/eval_icml.sh" >/dev/null && echo "eval_lane up" || echo "eval_lane down"
echo "@@NOW"
date -u +%s
echo "@@DISK"
df -BG --output=avail / | tail -1 | tr -dc 0-9; echo
echo "@@QUEUE"
for f in $(ls -tr logs/queue_icml_*.log); do grep -a "^== " "$f"; done
echo "@@EVAL"
for f in $(ls -tr logs/eval_icml_*.log); do grep -a "^== " "$f"; done
echo "@@TRAINLOG"
f=$(ls -t logs/train_*.log | head -1)
echo "$f $(stat -c %Y "$f")"
grep -a -E "^STAGE [0-9]+/[0-9]+|trainable \| [0-9]+ steps" "$f"
tail -c 6000 "$f" | tr '\r' '\n' | grep -a -E "(surgery:[a-z0-9_]+|m09a1_pretrain_encoder): +[0-9]+%" | tail -1
echo "@@CITY"
c=$(ls -t logs/city10k_eval_refs_*.log 2>/dev/null | head -1)
[ -n "$c" ] && grep -a -c "^== .* arm .* done" "$c"
echo "@@END"
"""


def pst(t: datetime) -> str:
    return t.astimezone(PST).strftime("%a %b %-d, %-I:%M %p")


def short(t: datetime) -> str:
    return t.astimezone(PST).strftime("%a %-I:%M %p")


def utc_line_time(line: str) -> datetime:
    m = re.match(r"== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
    if not m:
        raise ValueError(f"no time in lane line: {line}")
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def read_box(box: dict) -> dict:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-p", str(box["port"]),
           f"{box['user']}@{box['host']}", REMOTE.format(repo=box["repo"])]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if "@@END" not in out.stdout:
        raise RuntimeError(f"box unreachable or remote script failed (rc {out.returncode}): {out.stderr[-300:]}")
    sec, cur = {}, None
    for line in out.stdout.splitlines():
        if line.startswith("@@"):
            cur = line[2:]
            sec[cur] = []
        elif cur:
            sec[cur].append(line)
    return sec


def run_progress(lines: list, two_epoch_plan: list) -> float:
    """Fraction of the running training job done, from its STAGE / steps lines and the last tqdm line."""
    stage_steps, stage_idx, n_stages = {}, None, len(two_epoch_plan)
    for ln in lines:
        m = re.match(r"STAGE (\d+)/(\d+)", ln)
        if m:
            stage_idx, n_stages = int(m.group(1)) - 1, int(m.group(2))
            continue
        m = re.search(r"trainable \| (\d+) steps", ln)
        if m and stage_idx is not None:
            stage_steps[stage_idx] = int(m.group(1))
    if stage_idx is None:   # a one-stage trainer (m09a1 pretrain) prints no STAGE line: its one bar is the whole run
        m = re.search(r"\|\s*(\d+)/(\d+) \[", lines[-1]) if lines else None
        return min(1.0, int(m.group(1)) / int(m.group(2))) if m else 0.0
    scale = stage_steps[0] / two_epoch_plan[0] if 0 in stage_steps else 1.0
    plan = [stage_steps.get(i, round(two_epoch_plan[i] * scale)) for i in range(n_stages)]
    m = re.search(r"\|\s*(\d+)/(\d+) \[", lines[-1]) if lines and "surgery:" in lines[-1] else None
    in_stage = int(m.group(1)) if m else 0
    return min(1.0, (sum(plan[:stage_idx]) + in_stage) / sum(plan))


def running_insert_work(ins: dict, elines: list, start: datetime, now: datetime, share: float) -> float:
    """Standalone GPU hours left for the running eval-lane insert, measured from its own progress lines (Wed Dec 9:
    a fixed estimate slid the G16 finish one hour later every hour). A unit is one line matching progress.unit after
    the insert started; the time per unit is the median of the last 3 gaps (a mask step before the first POC unit
    made one gap 2.2 h against 0.34 h per arm), or the time since the last unit when that is longer (a slower phase
    has begun); progress.tail_hours covers the work after the last unit."""
    pr = ins["progress"]
    ts = sorted(utc_line_time(ln) for ln in elines if re.search(pr["unit"], ln) and utc_line_time(ln) >= start)
    k = len(ts)
    if k == 0:
        wall = max(ins["hours"] / share - (now - start).total_seconds() / 3600, pr["tail_hours"] / share)
        return wall * share
    marks = [start] + ts
    gaps = [(b - a).total_seconds() / 3600 for a, b in zip(marks[:-1], marks[1:])][-3:]
    per_unit = max(statistics.median(gaps), (now - ts[-1]).total_seconds() / 3600)
    wall = max(0, pr["n"] - k) * per_unit + pr["tail_hours"] / share
    return wall * share


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    a = ap.parse_args()
    plan = json.loads(a.plan.read_text())
    sec = read_box(plan["box"])
    now = datetime.fromtimestamp(int(sec["NOW"][0]), tz=timezone.utc)

    util = [float(x.split(",")[0]) for x in sec["GPU"] if x.strip()]
    mem = [float(x.split(",")[1]) for x in sec["GPU"] if x.strip()]
    n_procs = int(sec["PROCS"][0])
    lanes_down = [ln.split()[0] for ln in sec["PROCS"][1:] if ln.endswith("down")]

    qlines, elines = sec["QUEUE"], sec["EVAL"]
    # Lane lines in time order (the lane logs are read oldest first; queue_icml_b.sh took over from queue_icml.sh on
    # Dec 10 05:42 UTC, so the lines are sorted by their own time stamp). last[key] is a run's newest event: an open
    # start is the running job; a non-zero exit is a failed run (Dec 10: three runs failed on a full disk and the
    # status kept saying "G15 seed 2 0%", because only exit 0 was read).
    qlines = sorted((ln for ln in qlines if re.match(r"== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d", ln)), key=utc_line_time)
    done_t, start_t, last, n_fail = {}, {}, {}, {}
    for ln in qlines:
        m = re.search(r" train (\S+) exit (\d+)$", ln)
        if m:
            k, rc = m.group(1), int(m.group(2))
            last[k] = ("exit", rc, utc_line_time(ln))
            if rc == 0:
                done_t[k] = utc_line_time(ln)
            else:
                n_fail[k] = n_fail.get(k, 0) + 1
            continue
        m = re.search(r" train (\S+)(?: DISPERSION_SWEEP_LAMBDA=(\S+))?\s*$", ln)   # a run with no env ends in a space
        if m:
            key = m.group(1) + (f"_sweep_lam{m.group(2)}" if m.group(2) else "")
            start_t[key] = utc_line_time(ln)
            last[key] = ("start", None, start_t[key])
    disk_gb = int(sec["DISK"][0]) if sec.get("DISK") and sec["DISK"][0].strip() else None
    eval_done = {}
    for ln in elines:
        m = re.search(r" eval (full|g6|city) (\S+) exit 0$", ln)
        if m:
            eval_done[(m.group(1), m.group(2))] = utc_line_time(ln)
    insert_done = {ins["done"]: utc_line_time(ln) for ins in plan["inserts"] for ln in elines if ins["done"] in ln}

    # running training job
    tl = sec["TRAINLOG"]
    tlog, tmtime = tl[0].split()[0], int(tl[0].split()[1])
    stall_min = (now.timestamp() - tmtime) / 60
    by_key = {it["key"]: it for it in plan["training"]}
    order = plan.get("train_order", [it["key"] for it in plan["training"]])   # the training lane's run order
    if sorted(order) != sorted(by_key):
        raise ValueError("eta_plan train_order must list every training key once")
    open_starts = [k for k, ev in last.items() if ev[0] == "start" and k in by_key]
    running = by_key[max(open_starts, key=lambda k: last[k][2])] if open_starts else None
    # a failed run stays queued only when the plan says it was requeued (reruns = failures the lane re-runs)
    failed = [by_key[k] for k, ev in last.items() if ev[0] == "exit" and ev[1] != 0 and k in by_key
              and n_fail[k] > by_key[k].get("reruns", 0)]
    tr_items = [by_key[k] for k in order if k not in done_t and by_key[k] not in failed]
    if running:
        tr_items.remove(running)
        tr_items.insert(0, running)
    frac = run_progress(tl[1:], plan["stage_steps_two_epochs"]) if running and running["key"] in tlog else 0.0

    # work queues (standalone hours)
    eh = plan["eval_hours"]
    train_q = [{"label": it["label"], "work": it["hours"] * ((1 - frac) if it is running else 1.0), "item": it}
               for it in tr_items]
    eval_q = []
    share = 0.5 if running else 1.0
    ins_start = max(insert_done.values()) if insert_done else None
    keyed = {}   # inserts that wait for a training run (before_eval_of): they run when its checkpoint lands
    for ins in plan["inserts"]:
        if ins["done"] in insert_done:
            continue
        if "start" in ins:   # an insert that logs its own start line (one that waits in the slot until ready)
            began_at = [utc_line_time(ln) for ln in elines if ins["start"] in ln]
            st = began_at[-1] if began_at else None
        else:
            st = ins_start if not eval_q and not keyed else None
        if "n_arms" in ins:
            n_done = int(sec["CITY"][0]) if sec.get("CITY") else 0
            work = ins["hours_per_arm"] * max(0, ins["n_arms"] - n_done)
        elif "progress" in ins and st is not None:
            work = running_insert_work(ins, elines, st, now, share)
        else:
            work = ins["hours"]
        e = {"label": ins["label"], "work": work, "after": ins.get("before_eval_of")}
        if e["after"]:
            keyed.setdefault(e["after"], []).append(e)
        else:
            eval_q.append(e)
    for it in plan["training"]:
        eval_q.extend(keyed.pop(it["key"], []))
        todo = [p for p in it.get("eval", []) if (p, it["variant"]) not in eval_done]
        if todo and it not in failed:   # a failed run that is not requeued is flagged, not simulated
            eval_q.append({"label": f"{it['label']} scored ({', '.join(todo)})", "work": sum(eh[p] for p in todo),
                           "after": it["key"], "item": it})
    if keyed:
        raise ValueError(f"eta_plan inserts wait for training keys the plan does not hold: {sorted(keyed)}")
    failed_keys = {it["key"] for it in failed}
    eval_q = [e for e in eval_q if e["after"] not in failed_keys]   # waits on a failed run: cannot start, flagged

    # fair-share simulation, 1-minute steps
    t, dt = now, timedelta(minutes=1)
    fin, began = dict(done_t), {}
    for it in plan["training"]:   # scored in every plan already: its result time is its last eval
        ts = [eval_done.get((p, it["variant"])) for p in it.get("eval", [])]
        if ts and all(ts):
            fin["eval:" + it["key"]] = max(ts)
    for e in eval_q:
        if e["after"] in done_t:
            e["after"] = None
    while train_q or eval_q:
        tr = train_q[0] if train_q else None
        ev = eval_q[0] if eval_q and (eval_q[0]["after"] is None or eval_q[0]["after"] in fin) else None
        if tr is None and ev is None:
            raise RuntimeError(f"simulation stuck at {pst(t)}: eval waits on {eval_q[0]['after']}")
        rate = 0.5 if (tr and ev) else 1.0
        for job, q in ((tr, train_q), (ev, eval_q)):
            if job is None:
                continue
            began.setdefault(job["label"], t)
            job["work"] -= rate / 60
            if job["work"] <= 1e-9:
                q.pop(0)
                job["end"] = t + dt
                fin[job.get("item", {}).get("key", job["label"]) if q is train_q else job["label"]] = t + dt
                if q is eval_q and "item" in job:
                    fin["eval:" + job["item"]["key"]] = t + dt
        t += dt

    last_gpu = max(v for v in fin.values())
    shutdown = last_gpu + timedelta(hours=plan["after_gpu_hours"]["shutdown_pad"])
    judge = shutdown + timedelta(hours=plan["after_gpu_hours"]["draft_update"])
    milestones = {it["milestone"]: fin.get("eval:" + it["key"]) for it in plan["training"] if "milestone" in it}

    rows = []
    for it in plan["training"]:
        k = it["key"]
        state = "done" if k in done_t else ("running" if it is running else "queued")
        if it is running:
            state = f"running, {round(100 * frac)}%"
        elif it in failed:
            state = f"FAILED, exit {last[k][1]}"
        elif state == "queued" and last.get(k, ("",))[0] == "exit":
            state = f"queued again after exit {last[k][1]}"
        b = start_t.get(k) if state == "done" or it is running else began.get(it["label"])
        end = fin.get("eval:" + k, fin.get(k)) if it.get("eval") else fin.get(k)
        rows.append((it["label"], state, pst(b) if b else "n/a", pst(end) if end else "n/a"))
    ins_rows = []
    for ins in plan["inserts"]:
        d = insert_done.get(ins["done"])
        end = d or fin.get(ins["label"])
        st = "done" if d else ("running" if began.get(ins["label"]) == now else "queued")
        if st == "queued" and ins["label"] not in began:
            st = f"waits on FAILED {ins.get('before_eval_of')}"
        ins_rows.append((ins["label"], st, pst(began[ins["label"]]) if ins["label"] in began and st == "queued" else "n/a",
                         pst(end) if end else "n/a"))
    rows = ins_rows + rows

    flags = []
    if running and stall_min > STALL_MIN:
        flags.append(f"STALL {stall_min:.0f} min")
    flags += [f"{x.replace('_', ' ')} DOWN" for x in lanes_down]
    flags += [f"FAILED {it['label']}" for it in failed]
    if disk_gb is not None and disk_gb < DISK_MIN_GB:
        flags.append(f"DISK {disk_gb} GB free")
    u = sum(util) / len(util)
    cur = f"{running['label']} {round(100 * frac)}%" if running else "no training running"
    g15 = milestones.get("G15 result")
    phone = (f"GPU {u:.0f}% ({n_procs} jobs){' ' + ' '.join(flags) if flags else ''} · now {cur} · "
             f"G15 {('done' if g15 <= now else 'result') + ' ' + short(g15) if g15 else 'result n/a'} · box can stop {short(shutdown)} · judge {short(judge)} PST")

    md = [f"# GPU queue status, {pst(now)} PST", "",
          f"GPU {u:.0f}% busy over 30 s, {max(mem) / 1024:.0f} GB used, {n_procs} jobs, disk {disk_gb} GB free."
          + (f" Flags: {', '.join(flags)}." if flags else "") + " Done = trained and scored.", "",
          "| Job | State | Starts (PST) | Done (PST) |", "|---|---|---|---|"]
    md += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rows]
    md += ["", f"Box can stop: {pst(shutdown)} PST (last GPU job plus uploads and backups).",
           f"Updated ICML draft to the AI judges: {pst(judge)} PST (results written in, draft rebuilt, gates pass)."]
    a.out_md.write_text("\n".join(md) + "\n")
    draw_png(a.out_png, f"GPU queue status, {pst(now)} PST", md[2], rows,
             [md[-2], md[-1]])
    print("\n".join(md))
    print(phone[:199])


def draw_png(path: Path, title: str, sub: str, rows: list, foot: list) -> None:
    from PIL import Image, ImageDraw, ImageFont
    fd = "/usr/share/fonts/truetype/dejavu/"
    f, fb = ImageFont.truetype(fd + "DejaVuSans.ttf", 22), ImageFont.truetype(fd + "DejaVuSans-Bold.ttf", 22)
    ft = ImageFont.truetype(fd + "DejaVuSans-Bold.ttf", 28)
    head = ("Job", "State", "Starts (PST)", "Done (PST)")
    cols = [max(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(str(r[i]), font=fb) for r in rows + [head]) + 30
            for i in range(4)]
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    w = int(max([sum(cols)] + [probe.textlength(x, font=fb) for x in foot] + [probe.textlength(title, font=ft)])) + 40
    rh = 38
    h = 120 + rh * (len(rows) + 1) + 40 * len(foot) + 30
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 15), title, font=ft, fill="black")
    d.text((20, 60), sub, font=f, fill="black")
    y = 110
    colour = {"done": "#1a7f37", "running": "#0969da", "queued": "#57606a"}
    for i, r in enumerate([head] + rows):
        if i % 2 == 1:
            d.rectangle([10, y - 4, w - 10, y + rh - 6], fill="#f3f4f6")
        x = 20
        for j, cell in enumerate(r):
            c = "black"
            if j == 1 and i > 0:
                c = colour.get(cell.split(",")[0].split()[0], "#cf222e")   # FAILED in red; "queued again" grey
            d.text((x, y), str(cell), font=fb if i == 0 or j == 3 else f, fill=c)
            x += cols[j]
        y += rh
    y += 15
    for line in foot:
        d.text((20, y), line, font=fb, fill="black")
        y += 40
    img.save(path)


if __name__ == "__main__":
    sys.exit(main())
