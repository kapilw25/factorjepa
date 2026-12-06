# Ablation tracker: every ablation and check, and where each draft shows it

Written by kb_ablation_tracker.py (called by kb_tracker.py every 15 minutes and on every draft build), last run Sat Dec 5 2026 8:48 PM PST. Do not edit by hand. Inventory: the audit-ablation-coverage profile; drafts read from their built PDFs.

**Legend:** ✅ done or shown · 🔧 running · ⛔ blocked · ⏳ not yet or planned · 🟡 placeholder or early · ❌ missing · ⚪ closed or left out by plan · ❓ no status

| 🧪 Ablation | 📍 Status | 📄 Continual | 📄 Human-Centric | 📄 ICML 2027 |
|---|---|---|---|---|
| Main comparison, 13 diagnostics | ✅ done | ✅ table | ✅ table | ✅ table |
| Attribution ladder (RAW) | ✅ done | ✅ table | ✅ table | ✅ table |
| Video held-out test (1B*) | ✅ done | ✅ table | ✅ table | ✅ table |
| Random-view control | ✅ done | ✅ table | ✅ table | ✅ text |
| Density split | ✅ done | ✅ table | ✅ text | ❌ missing |
| Western clips, 4 models | ✅ done | ✅ table | ✅ table | ✅ text |
| FactorJEPA seeds 2, 3 | ✅ done | ✅ table | ✅ table | ✅ text |
| RAW seeds 2, 3 | ✅ done | ✅ table | ✅ table | ✅ table |
| LoRA seeds 2, 3 | ✅ done | ✅ table | ✅ table | ✅ text |
| Stage checkpoints | ⏳ planned | 🟡 early (table) | ⚪ left out | 🟡 early (text) |
| Background swap test | ✅ done | ✅ table | ⚪ left out | ✅ table |
| Human check of interaction pairs | ✅ done | ✅ table | ✅ table | ✅ table |
| General video retention | ❓ no status | ❓ unverified | ❓ unverified | ❓ unverified |
| Retention on the remaining Western reference clips | ⏳ queued | ⏳ not yet | ⏳ not yet | 🟡 early (text) |
| Seeds 4 and 5 (FactorJEPA, RAW, LoRA) | ⏳ queued | ⏳ not yet | ⏳ not yet | 🟡 early (text) |
| M1 variance split by seed, video and clip (N2) | ✅ done | ✅ text | ✅ text | ✅ text |
| N3 breakdown by scene type | ✅ done | ⚪ left out | ✅ text | ✅ text |
| N14 density axes 3 to 5 | ✅ done | ⚪ left out | ⚪ left out | ✅ table |
| N15 115k and 2B effects clustered by video (T2) | ✅ done | ⚪ left out | ⚪ left out | ✅ text |
| M2 tests (shrinkage failed; restated as feature contraction) | ✅ done | ⚪ left out | ⚪ left out | ✅ text |
| N32 Motion cosine on encoder features only | ✅ done | ⚪ left out | ⚪ left out | ✅ table |
| G6 horizon curve and M2 outputs (eval only) | ⛔ blocked | ⏳ not yet | ⏳ not yet | 🟡 early (text) |
| Road-user forecasting probe | ✅ done | ⚪ left out | ✅ text | ✅ text |
| City held-out retrain | ⛔ blocked | ⚪ left out | 🟡 early (text) | 🟡 early (text) |
| Full fine-tuning, 115k | ⏳ planned | ⚪ left out | ⚪ left out | ⏳ not yet |
| CaSSLe and EWC baselines | ⚪ closed | ⚪ left out | ⚪ left out | ⚪ left out |
| iter18 development arms | ⚪ closed | ⚪ left out | ⚪ left out | ⚪ left out |

🧒 ELI5: 18 ablations are finished; 12 of them appear in Continual, 13 of them appear in Human-Centric, 17 of them appear in ICML 2027. A row marked ❌ is finished but missing from that draft; ⚪ means the draft's plan leaves it out.

## ❌ Finished but missing (1)

| 🧪 Ablation | 📄 Draft |
|---|---|
| Density split | ICML 2027 |
