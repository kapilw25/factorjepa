# Profile: sync-official-review (factorjepa)

Added Fri Dec 18 2026 with the research-skills skill /sync-official-review, when the Continual Causality review arrived (owner picks that
day: cards and review TODO rows for all 4 reviews, keep the owner's file name for the Continual review, push once the checks pass). The
review copies, cards.json and the review TODO file live in overleaf/official_review/; the living TODOs and their status column in
overleaf/TODOs.md.

| 🔑 Key | 🧾 Value |
|---|---|
| 📁 review dir | 🔹 [review folder](../../overleaf/official_review/) |
| 🖼️ card stems | 🔹 file name without the AAAI-27 bridge or conference prefix |
| 📋 review TODOs | 🔹 rows O1 and up; task ids G, H, N, R, T from the living file |

ELI5: where the reviews are, and where the to-do dots get their colors.

```json
{
 "review_dirs": [
  "overleaf/official_review"
 ],
 "stem_strip": "^(AAAI_2027_Bridge_workshop_|AAAI_2027_Bridge_|AAAI_2027_)",
 "raw_backup_dir": "/root/backups/official_review_raw/factorjepa",
 "todo": {
  "file": "overleaf/official_review/TODOs.md",
  "sources": [
   "overleaf/TODOs.md"
  ],
  "row_id": "O\\d+",
  "task_id": "[GHNRT]\\d+",
  "cover": {
   "O1": "part",
   "O2": "part",
   "O3": "none",
   "O5": "part",
   "O7": "part",
   "O11": "part",
   "O15": "part"
  },
  "labels": {
   "O1": "structure not shown responsible",
   "O2": "2 of 3 seeds, one 2B run",
   "O3": "no 115k RAW or full FT",
   "O4": "the rival wins: why?",
   "O5": "only latent-space evidence",
   "O6": "own space, contraction",
   "O7": "no behaviour task",
   "O8": "masks, not real occlusion",
   "O9": "reappearance test",
   "O10": "pairs by 2D proximity",
   "O11": "one step is not continual",
   "O12": "causal link only empirical",
   "O13": "weak fit with Cog2Soc",
   "O14": "2 of 5 density axes",
   "O15": "no failure analysis",
   "O16": "1,000 or 276 hours",
   "O17": "India, not Global South",
   "O18": "metric definitions disagree",
   "O19": "inputs at inference",
   "O20": "factor separation unreported",
   "O21": "sparsity and gate math",
   "O22": "unfinished manuscript",
   "O23": "related work missing",
   "O24": "roadmap and names"
  },
  "sections": {
   "Where does the gain come from?": {
    "slug": "attribution",
    "question": "Which part of the recipe makes the gain, and is it real?",
    "toy": "race",
    "args": {
     "labels": [
      "frozen",
      "plain",
      "LoRA",
      "RAW",
      "1 stage",
      "FactorJEPA"
     ],
     "caption": "same clips, same budget, same unseen-video test"
    }
   },
   "Beyond the model's own features": {
    "slug": "external",
    "question": "Does the gain show up outside the model's own features?",
    "toy": "roads",
    "args": {
     "labels": [
      "yielding labels",
      "trajectories",
      "RGB decoding"
     ]
    }
   },
   "Real occlusion and real interactions": {
    "slug": "occlusion",
    "question": "Do the results hold for real occlusions and real pairs?",
    "toy": "doors",
    "args": {
     "verb": "tested",
     "items": [
      [
       "synthetic mask",
       true
      ],
      [
       "real occlusion",
       false
      ]
     ]
    }
   },
   "Continual, causal and venue framing": {
    "slug": "framing",
    "question": "Is it really continual learning, and where is the causality?",
    "toy": "board",
    "args": {
     "lines": [
      "one step = domain adaptation?",
      "invariant mechanisms?",
      "a sequence of shifts?"
     ]
    }
   },
   "Benchmark claims": {
    "slug": "benchmark",
    "question": "Is the dataset shown to be harder, and where do models fail?",
    "toy": "grid",
    "args": {
     "notes": [
      "5 density axes vs BDD100K, nuScenes",
      "breakdown by scene"
     ]
    }
   },
   "Writing and method clarity": {
    "slug": "writing",
    "question": "Is the paper finished, consistent and easy to follow?",
    "toy": "page",
    "args": {
     "note": "references, metric names, method text, related work"
    }
   }
  },
  "skip_marker": "🚫",
  "pictures_dir": "visuals/TODOs",
  "resources": {
   "header": "🧰 Needs",
   "kinds": {"gpu": "🖥️ GPU", "raters": "👥 raters", "cpu": "✍️ CPU", "owner": "👤 owner", "done": "✅ done", "untracked": "❔ untracked", "dropped": "⚪ dropped"},
   "sections": {"GPU (run in this order; the owner launches each)": "gpu", "Non-GPU": "cpu", "Human labels": "raters",
                "Official review critiques: Cog2Soc (rejected Thu Dec 10 2026)": "cpu",
                "Official review critiques: main track, student abstract and Continual (accepted Mon Dec 14 2026)": "cpu"},
   "markers": {"👥": "raters", "🖥️": "gpu", "👤": "owner"}
  }
 },
 "decision_targets": [
  "overleaf/prompt.md (Submitted papers table, Decision column)",
  "overleaf/v4_AAAI_workshop/venues.md (status row)",
  "overleaf/TODOs.md (Due line; new R rows for critiques no task answers)"
 ],
 "notes": "Raw pastes carry author names and the logged-in user: back them up to raw_backup_dir, never commit them. Submitted drafts (Cog2Soc, Data2AgentEx, Continual) are frozen and never rebuilt; Continual gets no camera-ready and no poster (owner Fri Dec 18 2026: focus on the next submissions; use the reviews there). The method is the 3-stage clip curriculum; never describe a factorized predictor when answering a review."
}
```
