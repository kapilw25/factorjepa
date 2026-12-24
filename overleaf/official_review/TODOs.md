# 📋 TODOs from the official reviews

Every weakness, concern and requested revision in the four official reviews, merged where reviewers raised the same issue, with the fix
the reviewer asked for and the fix under the new research direction. The words change only when a new official review arrives (owner
pick Fri Dec 18 2026, as in cita_ecliptica); open work and plans live in [TODOs.md](../TODOs.md). The status dots are recomputed by the
sync-official-review skill's todo_status.py from the task ids in each row (G, H, N, R, T) and their status in that file (the reviewer
dot may differ from ours).

**New research direction.** ICML 2027: diagnostic evaluation → mathematical characterization → validated DENSEWORLD-115k evaluation
benchmark → controlled training interventions. The method is the 3-stage clip curriculum (layout, road users, interactions); the
factorized predictor the AAAI-27 main track reviewed was never implemented, so critiques of it are answered by the rewrite (R9).

**Reviews:** [AAAI-27 main track](AAAI_2027_conference_review.md) (Csju, E856, AI review) ·
[AAAI-27 student abstract](AAAI_2027_student_abstract_review.md) (review 1, review 2) ·
[Cog2Soc](AAAI_2027_Bridge_workshop_Cog2Soc_review.md) (chairs, 62Pn, HtSd) ·
[Continual Causality](AAAI_2027_Bridge_Continual_Causality_Novel_Submission_review.md) (chairs, yUCb, WdNp, sU58).
R1 to R8 (Cog2Soc) and R9 to R17 (main track, student abstract, Continual) are rows of the living [TODOs.md](../TODOs.md); G, H, N
and T are its task ids.

**Status dots:** 🟢 done · 🟡 partly done or running · 🔵 queued · 🔴 open · ⚪ skipped for the new direction, or deferred. Reviewer column:
how much of the reviewer's ask is met (never 🟢 when our plan covers only part of it, ⚪ when the new direction drops it). Our column: the
status of the tasks named in the cell.

**Stage legend:** 🔬 diagnostic evaluation · 📐 mathematical characterization · 🧪 validated benchmark · 🎯 controlled training
interventions · ✍️ writing · 🚫 outside the ICML paper

## 🧭 Where does the gain come from?

![Which part of the recipe makes the gain, and is it real?](visuals/TODOs/01_attribution.png)

| ❓ Issue | 🔧 Fix asked by reviewer | 🧭 Modified fix (new direction) | 🧰 Needs |
|---|---|---|---|
| **O1** The structure is not shown to cause the gain: raw-clip RAW matches or beats the structured variants (E856, AI review; student abstract review 1, W3; 62Pn; HtSd; sU58) | 🟡 Isolate the component: why credit the structure when raw predictor surgery does as well; a monolithic predictor with matched supervision (student abstract) | 🟢 🎯 The claim is now the staged recipe: staged RAW, the unstaged one-stage control (G10) and random views (G11) split the gain into schedule, stages and views; the method text is the clip curriculum (R9) | ✅ done |
| **O2** Views help in 2 of 3 matched seed pairs, and the 2B result is a single run (62Pn, HtSd, sU58) | 🟡 More seeds on the video-disjoint comparison | 🟢 📐 Seeds 4 and 5 for FactorJEPA and RAW (G2) with the variance split by seed, video and clip (N2), on every pair and diagnostic (N39); 2B seeds wait for after ICML | ✅ done |
| **O3** The data-scale claim: no RAW and no full fine-tuning at 115k, so the trade-off is not shown to be a data effect (62Pn, HtSd; student abstract review 1, W2) | ⚪ RAW and the strongest rivals at 115k | 🟡 🚫 The data-effect claim is dropped; no 115k runs under the 10k-only rule, stated in Limitations (R5, N10) | ✍️ CPU |
| **O4** The rival beats the proposed model in most cases (student abstract review 2) | 🟡 Explain the reason behind the outcome in more detail | 🟡 📐 M2: adapted encoders contract their features (N5), and the preregistered dispersion fix tests that account (G15) | 🖥️ GPU |

## 🔭 Beyond the model's own features

![Does the gain show up outside the model's own features?](visuals/TODOs/02_external.png)

| ❓ Issue | 🔧 Fix asked by reviewer | 🧭 Modified fix (new direction) | 🧰 Needs |
|---|---|---|---|
| **O5** The evidence lives in the JEPA latent space; RGB decoding results were placeholders (Csju; student abstract review 1, W4; AI review) | 🟡 An external predictive or downstream evaluation; finish the decoder test | 🟢 🔬 A forecasting head against persistence on frozen features (G16); RGB decoding dropped from the ICML draft (R17) | ✅ done |
| **O6** Each model is scored in its own embedding space, and its features contract, which may explain part of the lower error (sU58) | 🟡 The Table S11 comparison, skill against a constant prediction, on the Indian street clips | 🟡 📐 Per-clip token-median comparison on 651 unseen-video clips (G6), a common target for every arm (G9), contraction tested (N5) and its fix (G15) | 🖥️ GPU |
| **O7** No behaviour task: yielding, gap acceptance or trajectories (62Pn, HtSd, Cog2Soc chairs) | 🟡 One concrete behavioural task on frozen features; a cross-source yielding test with close passes as negatives (HtSd) | 🟡 🧪 Road-user forecasting head done, trajectories after ICML (R2); yielding labels and negatives in the next label round (R8, H2) | 🖥️ GPU 👥 raters |

## 🙈 Real occlusion and real interactions

![Do the results hold for real occlusions and real pairs?](visuals/TODOs/03_occlusion.png)

| ❓ Issue | 🔧 Fix asked by reviewer | 🧭 Modified fix (new direction) | 🧰 Needs |
|---|---|---|---|
| **O8** Random block masking is a weak stand-in for natural occlusion (62Pn, WdNp) | 🟡 Show how adaptation changes predictions under natural occlusion | 🟡 🧪 Occlusion check by people (N28), then occlusion labels at scale (H2, R7) | 👥 raters |
| **O9** Prediction of a road user's reappearance after a natural occlusion is untested (WdNp, sU58) | 🔴 Compare reappearance after natural occlusion with a synthetic mask of comparable duration | 🔴 🧪 Needs occlusion labels with times (R14) | 👥 raters |
| **O10** Interaction pairs come from 2D proximity: about 30% noise, and far pairs are still 31% interacting (62Pn) | 🟡 (implied) interaction labels that do not rest on proximity | 🟡 🧪 Human check of 300 clips (H1), labels to about 1,000 (H2), as in R6 | 👥 raters |

## 🔁 Continual, causal and venue framing

![Is it really continual learning, and where is the causality?](visuals/TODOs/04_framing.png)

| ❓ Issue | 🔧 Fix asked by reviewer | 🧭 Modified fix (new direction) | 🧰 Needs |
|---|---|---|---|
| **O11** One adaptation step from a pretrained checkpoint is domain adaptation, with no sequence of shifts (WdNp, Continual chairs) | 🟡 Clarify how a single adaptation step relates to sequential continual learning (camera-ready) | 🟢 ✍️ A paragraph in the Human-Centric and ICML drafts, no Continual camera-ready (R15); sequential updates with CaSSLe and EWC after ICML (R16) | ✅ done |
| **O12** The link to causality is empirical, not conceptual (yUCb, Continual chairs) | 🟢 Discuss whether the staged views lead to representations that capture invariant mechanisms | 🟢 ✍️ A discussion in the Human-Centric and ICML drafts (R15) | ✅ done |
| **O13** Weak fit with a behaviour bridge: the paper models no human behaviour (Cog2Soc chairs, 62Pn) | ⚪ A computer vision or representation learning venue, if the scope stays on representation diagnostics | ⚪ ICML 2027 with a representation-diagnosis story (R1) | ⚪ dropped |

## 📊 Benchmark claims

![Is the dataset shown to be harder, and where do models fail?](visuals/TODOs/05_benchmark.png)

| ❓ Issue | 🔧 Fix asked by reviewer | 🧭 Modified fix (new direction) | 🧰 Needs |
|---|---|---|---|
| **O14** Only count density and occupancy are compared with BDD100K and nuScenes, not all 5 axes (AI review) | 🟡 Show occlusion pressure, interaction pressure and heterogeneity against those sets | 🟡 🧪 Heterogeneity and truncation measured (N14); interaction pressure and occlusion with matched definitions (N35) | 👤 owner |
| **O15** No failure analysis over the motivating scenes (AI review) | 🟡 Breakdowns by density, occlusion, rare road-user type, interaction pressure, viewpoint and city | 🟢 🔬 Breakdown over 43 scene bins (N3), city held-out retrain (G4), full reporting (N36) | ✅ done |
| **O16** The dataset is described as about 1,000 hours of footage in the paper and a 276-hour corpus in the supplement (E856, AI review) | 🟢 Reconcile the two and explain how the hours relate to the 115k clips | 🟢 ✍️ One description, 276 hours and 115,687 clips (R10) | ✅ done |
| **O17** The evidence is from India, the claims are about Global South cities (AI review) | 🟢 India as the studied instance; cross-country validation as a separate question | 🟢 ✍️ Indian cities throughout (R12); Western reference clips as a transfer row (G1) | ✅ done |

## ✍️ Writing and method clarity

![Is the paper finished, consistent and easy to follow?](visuals/TODOs/06_writing.png)

| ❓ Issue | 🔧 Fix asked by reviewer | 🧭 Modified fix (new direction) | 🧰 Needs |
|---|---|---|---|
| **O18** Metric definitions disagree: L1 or MSE, two meanings of Causal L1, unclear roles of the audit and test sets (student abstract review 1, W1; E856) | 🟢 One definition per metric, and say which split each result uses | 🟢 ✍️ Future-frame L1 only, one unseen-video test set (R10) | ✅ done |
| **O19** How the agent and interaction inputs are built at inference, and whether they use future frames (Csju, AI review) | 🟢 Say whether FactorJEPA builds them or needs the DINOv2 pipeline, from context frames only | 🟢 ✍️ Moot: the curriculum has no agent inputs at inference (R9) | ✅ done |
| **O20** Factor separation is claimed, but the cross-channel leakage diagnostic is never reported (Csju) | 🟢 Report the leakage diagnostic | 🟢 ✍️ Moot: no factorized channels in the method (R9) | ✅ done |
| **O21** The interaction sparsity objective has a scale degeneracy, and the normalized visibility gate does not suppress (AI review) | 🟢 (implied) a norm constraint on the dictionary and an absolute gate | 🟢 ✍️ Moot: neither part is in the method (R9) | ✅ done |
| **O22** The manuscript looks unfinished: "Figure ??", "Appendix ??", equation and figure slips (E856, AI review) | 🟢 Resolve the references and the slips | 🟢 ✍️ No unresolved references in the ICML draft (R11); the slips belong to the dropped predictor text (R9) | ✅ done |
| **O23** Related work is thin: SlotFormer and DriveWorld missing, V-JEPA 2.1 provenance unclear (E856, AI review) | 🟢 Position against structured predictive world models; give the backbone's provenance | 🟢 ✍️ Positioning against 15 world-model suites (N4); SlotFormer and DriveWorld still to cite (R13) | ✅ done |
| **O24** The two-part paper is hard to follow, and method names live only in figure legends (AI review) | 🟡 A linear roadmap and one name per variant | 🟡 ✍️ The ICML rewrite (N10) | ✍️ CPU |
