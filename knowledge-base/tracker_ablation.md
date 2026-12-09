# Ablation tracker: every ablation and check, and where each draft shows it

Written by kb_ablation_tracker.py (called by kb_tracker.py every 15 minutes and on every draft build), last run Tue Dec 8 2026 7:15 PM PST. Do not edit by hand. Inventory: the audit-ablation-coverage profile; drafts read from their built PDFs.

**Legend:** ✅ done or shown · 🔧 running · ⛔ blocked · ⏳ not yet or planned · 🟡 placeholder or early · ❌ missing · ⚪ closed or left out by plan · ❓ no status

| 🧪 Ablation | 📍 Status | 📄 Continual | 📄 Human-Centric | 📄 ICML 2027 |
|---|---|---|---|---|
| Main comparison, 13 diagnostics | ✅ done | ✅ table | ✅ table | ✅ table |
| Attribution ladder (RAW) | ✅ done | ✅ figure | ✅ table | ✅ table |
| Video held-out test (1B*) | ✅ done | ✅ text | ✅ table | ✅ table |
| Random-view control | ✅ done | ✅ figure | ✅ table | ✅ table |
| Density split | ✅ done | ✅ text | ✅ table | ✅ table |
| Western clips, 4 models | ✅ done | ✅ text | ✅ table | ✅ table |
| FactorJEPA seeds 2, 3 | ✅ done | ❌ missing | ✅ table | ✅ table |
| RAW seeds 2, 3 | ✅ done | ❌ missing | ✅ table | ✅ table |
| LoRA seeds 2, 3 | ✅ done | ❌ missing | ✅ table | ✅ table |
| Stage checkpoints | ⏳ planned | 🟡 early (text) | 🟡 early (text) | 🟡 early (text) |
| Background swap test | ✅ done | ✅ text | ✅ text | ✅ table |
| Human check of interaction pairs | ✅ done | ✅ table | ✅ table | ✅ table |
| Retention on the pretraining distribution (G17, Kinetics-700) | ✅ done | ✅ text | ❌ missing | ✅ table |
| Transfer on the remaining Western reference clips (G1) | ✅ done | ✅ text | ❌ missing | ✅ table |
| Seeds 4 and 5 (FactorJEPA, RAW, LoRA) | 🔧 running | ⏳ not yet | ⏳ not yet | 🟡 early (text) |
| M1 variance split by seed, video and clip (N2) | ✅ done | ✅ text | ✅ text | ✅ table |
| N3 breakdown by scene type | ✅ done | ❌ missing | ✅ table | ✅ table |
| N14 density axes 3 to 5 | ✅ done | ❌ missing | ✅ text | ✅ table |
| N15 115k and 2B effects clustered by video (T2) | ✅ done | ❌ missing | ✅ text | ✅ table |
| M2 tests (shrinkage failed; restated as feature contraction) | ✅ done | ✅ text | ✅ text | ✅ table |
| N32 Motion cosine on encoder features only | ✅ done | ❌ missing | ✅ table | ✅ table |
| G6 horizon curve and M2 outputs (eval only) | ✅ done | ✅ figure | ❌ missing | ✅ text |
| Road-user forecasting probe | ✅ done | ❌ missing | ✅ text | ✅ table |
| City held-out retrain | ⛔ blocked | ⏳ not yet | 🟡 early (text) | 🟡 early (text) |
| Full fine-tuning, 115k | ⛔ blocked | ⏳ not yet | ⏳ not yet | ⏳ not yet |
| CaSSLe and EWC baselines | ⛔ blocked | ⏳ not yet | ⏳ not yet | 🟡 early (text) |
| Evaluation pass on every arm, common target (G9) | ✅ done | ❌ missing | ❌ missing | ❌ missing |
| Unstaged RAW control (G10) | ⏳ planned | ⏳ not yet | ⏳ not yet | ⏳ not yet |
| Random views seeds 2 and 3 (G11) | ✅ done | ❌ missing | ❌ missing | ❌ missing |
| Trajectory forecasting on human tracks (G12) | ⏳ planned | ⏳ not yet | ⏳ not yet | ⏳ not yet |
| Independent world-model family (G13) | ⏳ planned | ⏳ not yet | ⏳ not yet | ⏳ not yet |
| After-ICML runs: 2B seeds, sequential updates, powered view study (G14) | ⏳ planned | ⏳ not yet | ⏳ not yet | ⏳ not yet |
| A fix for the cost: dispersion-preserving update (G15) | ⏳ planned | ⏳ not yet | ⏳ not yet | ⏳ not yet |
| Forecasting head against persistence (G16) | ⏳ planned | ⏳ not yet | ⏳ not yet | ⏳ not yet |
| iter18 development arms | ⚪ closed | ⚪ left out | ⚪ left out | ⚪ left out |

🧒 ELI5: 23 ablations are finished; 13 of them appear in Continual, 18 of them appear in Human-Centric, 21 of them appear in ICML 2027. A row marked ❌ is finished but missing from that draft; ⚪ means the draft's plan leaves it out.

## ❌ Finished but missing (17)

| 🧪 Ablation | 📄 Draft |
|---|---|
| FactorJEPA seeds 2, 3 | Continual |
| RAW seeds 2, 3 | Continual |
| LoRA seeds 2, 3 | Continual |
| Retention on the pretraining distribution (G17, Kinetics-700) | Human-Centric |
| Transfer on the remaining Western reference clips (G1) | Human-Centric |
| N3 breakdown by scene type | Continual |
| N14 density axes 3 to 5 | Continual |
| N15 115k and 2B effects clustered by video (T2) | Continual |
| N32 Motion cosine on encoder features only | Continual |
| G6 horizon curve and M2 outputs (eval only) | Human-Centric |
| Road-user forecasting probe | Continual |
| Evaluation pass on every arm, common target (G9) | Continual |
| Evaluation pass on every arm, common target (G9) | Human-Centric |
| Evaluation pass on every arm, common target (G9) | ICML 2027 |
| Random views seeds 2 and 3 (G11) | Continual |
| Random views seeds 2 and 3 (G11) | Human-Centric |
| Random views seeds 2 and 3 (G11) | ICML 2027 |
