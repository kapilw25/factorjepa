#!/usr/bin/env python3
"""measure_run_times.py: measured GPU hours per FactorJEPA run type, for Step 4 of overleaf/prompt.md (the judges price TODO rows with
these hours only). Ported from HospitalBench's measure_run_times.py (owner Sun Dec 6 2026: FactorJEPA's prompt.md "exactly like" the
HospitalBench and SwiPO ones).

Reads the GPU box job logs synced to logs/box_fj_sync/ (the November 28 to 29 runs on the RTX PRO 6000 box):
  training   train_*.log: "== <date> UTC ... arm=<arm> mode=--POC" first line to the "== <date> UTC ... exit=0" footer of run_train.sh
  held-out   eval_*.log: "== <date> arm <arm> (...)" to "== <date> arm <arm> done" (one arm, the 1,702-clip video held-out test)
  overlap    mean number of measured jobs alive at once while any is alive
Only finished runs count (exit=0 or "done"); a run that crashed or was stopped is left out. The 115k training hours are the July
measurement of the cost review (knowledge-base/plan_details.md, GPU budget), not re-read from logs here.
Writes overleaf/run_times.json. Usage: /usr/bin/python3 -I overleaf/measure_run_times.py
"""
import datetime as dt, glob, json, os, re, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "logs", "box_fj_sync")
TRAIN_HEAD = re.compile(r"^== ([A-Z][a-z]{2} [A-Z][a-z]{2} +\d+ [\d:]{8}) UTC (\d{4})(.*)$")
EVAL_LINE = re.compile(r"^== (20\d\d-\d\d-\d\d \d\d:\d\d:\d\d) arm (\S+?)( done)?(?:\s|$)")


def summary(v):
    v = sorted(v)
    q = st.quantiles(v, n=4) if len(v) >= 2 else [v[0], v[0], v[0]]
    return {"median_h": round(st.median(v), 2), "q1_h": round(q[0], 2), "q3_h": round(q[2], 2), "n": len(v), "values_h": [round(x, 2) for x in v]}


def main():
    train, spans = [], []
    for f in sorted(glob.glob(os.path.join(LOGS, "train_*.log"))):
        hs = []
        for line in open(f, errors="replace"):
            m = TRAIN_HEAD.match(line.strip())
            if m: hs.append((dt.datetime.strptime(" ".join(m.group(1).split()) + " " + m.group(2), "%a %b %d %H:%M:%S %Y"), m.group(3)))
        ok = [t for t, rest in hs if "exit=0" in rest]
        if hs and ok:
            train.append((ok[-1] - hs[0][0]).total_seconds() / 3600); spans.append((hs[0][0], ok[-1]))
    evals = []
    for f in sorted(glob.glob(os.path.join(LOGS, "eval_*.log"))):
        start = {}
        for line in open(f, errors="replace"):
            m = EVAL_LINE.match(line.strip())
            if not m: continue
            t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            if m.group(3) and m.group(2) in start:
                s = start.pop(m.group(2)); evals.append((t - s).total_seconds() / 3600); spans.append((s, t))
            elif not m.group(3): start[m.group(2)] = t
    if not train or not evals:
        raise SystemExit(f"no finished runs found in {LOGS}: train {len(train)}, eval {len(evals)}")
    ev = sorted([(s, 1) for s, e in spans] + [(e, -1) for s, e in spans]); cur, last, busy, w = 0, None, 0.0, 0.0
    for t, d in ev:
        if last is not None and cur > 0:
            dur = (t - last).total_seconds(); busy += dur; w += cur * dur
        cur += d; last = t
    out = {"what": "measured GPU hours per run type (written by overleaf/measure_run_times.py)",
           "source": "logs/box_fj_sync (GPU box job logs, RTX PRO 6000 Blackwell 96 GB, Nov 28 to 29 2026)",
           "run_types": [
               dict(run_type="Training, 1B (V-JEPA 2.1 ViT-g) staged schedule, 10k set, 1 seed (FactorJEPA, RAW or random views)",
                    where="train_*.log, run_train.sh start to exit=0", **summary(train)),
               dict(run_type="Held-out evaluation, 1 trained 1B arm, 1,702 clips from 136 unseen videos",
                    where="eval_*.log, arm start to arm done", **summary(evals)),
               dict(run_type="Training at 115k, 1B, the July run set (FactorJEPA and LoRA)", median_h=77.4, q1_h=None, q3_h=None, n=1,
                    where="cost review Fri Dec 4 2026 (knowledge-base/plan_details.md, GPU budget), from the July job logs")],
           "concurrency": {"mean_jobs_alive_while_busy": round(w / busy, 1) if busy else None, "finished_jobs": len(spans),
                           "busy_hours": round(busy / 3600, 1)}}
    json.dump(out, open(os.path.join(HERE, "run_times.json"), "w"), indent=1)
    print(f"run_times.json: training {out['run_types'][0]['median_h']} h (n={len(train)}), held-out eval {out['run_types'][1]['median_h']} h "
          f"(n={len(evals)}), jobs at once {out['concurrency']['mean_jobs_alive_while_busy']}")


if __name__ == "__main__":
    main()
