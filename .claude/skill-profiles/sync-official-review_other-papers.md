# Profile: sync-official-review, second list (reviews of other people's papers)

Added Thu Dec 24 2026. Same script and same format as the [main profile](sync-official-review.md); only the rows differ. The skill's
todo_status.py runs both.

| 🔑 Key | 🧾 Value |
|---|---|
| 📋 file | 🔹 [TODOs from other papers](../../overleaf/official_review/other_papers/TODOs.md) |
| 🔢 rows | 🔹 L1 and up; task ids G, H, N, R, T from the living file |
| 🙋 reviewer dot | 🔹 would our draft satisfy what those reviewers asked of those papers |

ELI5: other papers got these complaints; the dots say whether ours still deserves them.

```json
{
 "review_dirs": [
  "overleaf/official_review"
 ],
 "stem_strip": "^(AAAI_2027_Bridge_workshop_|AAAI_2027_Bridge_|AAAI_2027_)",
 "raw_backup_dir": "/root/backups/official_review_raw/factorjepa",
 "todo": {
  "file": "overleaf/official_review/other_papers/TODOs.md",
  "sources": [
   "overleaf/TODOs.md",
   "overleaf/official_review/TODOs.md"
  ],
  "row_id": "L\\d+",
  "task_id": "[GHNRT]\\d+",
  "cover": {
   "L3": "part",
   "L4": "part",
   "L5": "part",
   "L9": "part",
   "L11": "part",
   "L12": "part"
  },
  "labels": {
   "L1": "claim wider than the evidence",
   "L2": "text and tables disagree",
   "L3": "little is new",
   "L4": "closest work missing",
   "L5": "one run, no test",
   "L6": "one model, one domain",
   "L7": "which part makes the gain",
   "L8": "rivals set up unequally",
   "L9": "no reason why",
   "L10": "labels weakly checked",
   "L11": "where the videos come from",
   "L12": "no outside gain",
   "L13": "no advice to act on",
   "L14": "hard to read",
   "L15": "settings and code missing"
  },
  "sections": {
   "Claims and novelty": {
    "slug": "claims",
    "question": "Do text, tables and claims say the same thing?",
    "toy": "board",
    "args": {
     "lines": [
      "text: every update predicts better",
      "shared score: plain −0.004",
      "shared score: frozen −0.002"
     ]
    }
   },
   "Evidence and controls": {
    "slug": "evidence",
    "question": "Does it hold for another model, and which part works?",
    "toy": "doors",
    "args": {
     "verb": "adapted",
     "items": [
      [
       "V-JEPA 2.1",
       true
      ],
      [
       "a second family",
       false
      ]
     ]
    }
   },
   "Benchmark and scoring": {
    "slug": "benchmark",
    "question": "Who checked the labels, and who else sees the gain?",
    "toy": "grid",
    "args": {
     "notes": [
      "100 pairs checked by 3 people",
      "300 clips not yet rated"
     ]
    }
   },
   "Use and readability": {
    "slug": "use",
    "question": "Can a reader follow it, rerun it and use it?",
    "toy": "page",
    "args": {
     "note": "which update to run, and every setting in one table"
    }
   }
  },
  "skip_marker": "🚫",
  "pictures_dir": "visuals/TODOs",
  "resources": {
   "header": "🧰 Needs",
   "kinds": {
    "gpu": "🖥️ GPU",
    "raters": "👥 raters",
    "cpu": "✍️ CPU",
    "owner": "👤 owner",
    "done": "✅ done",
    "untracked": "❔ untracked",
    "dropped": "⚪ dropped"
   },
   "sections": {
    "GPU (run in this order; the owner launches each)": "gpu",
    "Non-GPU": "cpu",
    "Human labels": "raters",
    "Official review critiques: Cog2Soc (rejected Thu Dec 10 2026)": "cpu",
    "Official review critiques: main track, student abstract and Continual (accepted Mon Dec 14 2026)": "cpu"
   },
   "markers": {
    "👥": "raters",
    "🖥️": "gpu",
    "👤": "owner"
   }
  }
 },
 "decision_targets": [],
 "notes": "Public OpenReview pages of other papers; no decision of ours is recorded here. The dot script cannot read the status marks ⏸️ and 👤 in overleaf/TODOs.md, so a row never names G5, G12, G13, G14, N23 or T5; the parked tasks line of the list does."
}
```
