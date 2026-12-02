"""(Updated Sun Nov 29 ~8 AM PST: random-view, density and Western sentences now live in the real drafts; the
separate random-view table and the Western paragraph are dropped here, n/a is red.) Build the four preview folders (owner ask Sun Nov 29 2026 ~7:20 AM PST): each venue draft's current 0_main.tex,
PREVIEW title prefix, plus preview_tables.tex input before the scope section. Numbers: common/results/*.json and the
seed means read on the box (seed_means.py), quoted in the parent's brief. Run from overleaf/v4_AAAI_workshop."""
import re
import shutil
from pathlib import Path

W = Path(".")
HDR = r"""% PREVIEW ONLY, NOT FOR SUBMISSION (owner ask Sun Nov 29 2026 ~7:20 AM PST): this venue's current draft
% (../{src}/0_main.tex, unchanged) plus the finished extra results and SKELETON tables (n/a = running or pending) from
% ../../TODOs.md "GPU results per submission". Values: 1B 10k models on the video-disjoint set (1,702 clips, 136 videos),
% per-clip means from outputs/heldout_video; paired differences from ../common/results/*_paired.json and
% ../common/results/density_split_1B10k_heldout.json. Outside build_all.py (it builds v*_* folders only); may exceed 4 pages.
\newcommand{\na}{\textcolor{red}{\textit{n/a}}}
\newcommand{\pend}[1]{{\color{red}\textbf{#1}}}
"""

SEEDS = r"""
% ---- Run variance: data seeds ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\hline
1B, 10k, video-disjoint set & Fut. L1 & Fwd. L1 & Mask sl. & Mot. cos \\
\hline
FactorJEPA, seed 1 & 0.5875 & 0.6122 & 0.0510 & 0.0534 \\
FactorJEPA, seed 2 & 0.5884 & 0.6133 & 0.0550 & 0.0490 \\
FactorJEPA, seed 3 & 0.5897 & 0.6148 & 0.0524 & 0.0559 \\
FactorJEPA, mean (3 seeds) & 0.5885 & 0.6134 & 0.0528 & 0.0528 \\
FactorJEPA, SD & 0.0011 & 0.0013 & 0.0020 & 0.0035 \\
\hline
RAW, seed 1 & 0.5849 & 0.6091 & 0.0523 & 0.0656 \\
RAW, seed 3 & 0.5867 & 0.6114 & 0.0575 & 0.0682 \\
RAW, mean (seeds 1, 3) & 0.5858 & 0.6103 & 0.0549 & 0.0669 \\
RAW, SD (seeds 1, 3) & 0.0013 & 0.0016 & 0.0037 & 0.0018 \\
RAW, seed 2 & 0.5850 & 0.6089 & 0.0539 & 0.0662 \\
RAW, mean (3 seeds) & 0.5855 & 0.6098 & 0.0546 & 0.0667 \\
RAW, SD (3 seeds) & 0.0010 & 0.0014 & 0.0027 & 0.0014 \\
\hline
FJ$-$RAW, seed 1 (June code) & $+$0.0026 & $+$0.0031 & $-$0.0013 & $-$0.0122 \\
FJ$-$RAW, seed 3 (Nov code) & $+$0.0030 & $+$0.0034 & $-$0.0051 & $-$0.0123 \\
FJ$-$RAW, seed 2 (Nov code) & $+$0.0034 & $+$0.0044 & $+$0.0011 & $-$0.0172 \\
FJ$-$RAW, mean of 3 pairs & $+$0.0030 & $+$0.0036 & $-$0.0018 & $-$0.0139 \\
%LORA%\hline
\end{tabular}
\caption{Run variance (data seed only). %LORACAP%. FactorJEPA's 3-seed mean Mask-ratio slope (0.0528) is 3.3\% below RAW's 3-seed mean (0.0546) and 1.2\% below LoRA's (0.0534), but RAW seed 1 (0.0523) and LoRA seed 3 (0.0529) are at or below it. Paired by seed, each pair shares data seed and code (seed 1 on June code, seeds 2 and 3 on November code; every seed trains on the same clip pool), and FactorJEPA's slope is flatter in two of three pairs (2.5\% and 8.9\%) and 2.0\% steeper in seed 2, while the other three diagnostics keep their sign in every pair: the 1B Mask-ratio gain is not established across seeds. Lower is better except Motion cosine.}
\label{tab:prev_seeds}
\end{table}
"""
LORA_ROWS = r"""\hline
LoRA, seed 1 & 0.5945 & 0.6163 & 0.0534 & 0.0746 \\
LoRA, seed 2 & 0.5962 & 0.6176 & 0.0540 & 0.0709 \\
LoRA, seed 3 & 0.5928 & 0.6157 & 0.0529 & 0.0719 \\
LoRA, mean (3 seeds) & 0.5945 & 0.6165 & 0.0534 & 0.0725 \\
LoRA, SD (3 seeds) & 0.0017 & 0.0010 & 0.0006 & 0.0019 \\
"""
LORA_CAP = "LoRA seeds 1 to 3 complete"

DENSITY_SCENE = r"""
% ---- Density within scene type (done Sun Nov 29 night) ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcc}
\hline
Mask sl./level & Ours$-$RAW & RAW$-$plain \\
\hline
no control & $-$1.01 [$-$1.31, $-$0.75] & \\
in scene & $-$0.63 [$-$1.08, $-$0.15] & $+$0.01$^{\circ}$ \\
markets h$-$m & $-$1.24 [$-$2.04, $-$0.41] & $+$0.68$^{\circ}$ \\
\hline
\end{tabular}
\caption{Density effect with scene type held fixed: change of the Mask-ratio slope gap per crowd-density level, $\times 10^{-3}$ (cells of at least 30 clips from 5 videos; 95\% intervals resample whole videos; markets h$-$m: high minus medium density within markets). About 60\% of the trend survives, mostly from markets; staged training alone shows no density trend. Low versus high inside one scene type cannot be tested: markets have only 7 low-density clips. $^{\circ}$: interval includes zero.}
\label{tab:prev_density_scene}
\end{table}
"""

RANDVIEW = r"""
% ---- Random-view control (done) ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\hline
1B, 10k, video-disjoint set & Fut. L1 & Fwd. L1 & Mask sl. & Mot. cos \\
\hline
Random-view control & 0.5872 & 0.6119 & 0.0537 & 0.0546 \\
FactorJEPA $-$ random-view & $+$0.0003$^{\circ}$ & $+$0.0003$^{\circ}$ & $\mathbf{-0.0027}$ & $-$0.0012 \\
\hline
\end{tabular}
\caption{Random-view control (done): the FactorJEPA recipe with every clip streaming another clip's masks, so the views keep their mask statistics but lose their meaning. Differences with $^{\circ}$ have a source-video 95\% interval that includes zero. The Mask-ratio difference excludes zero, and random-view is worse than RAW there ($+$0.0014), so the robustness gain needs meaningful views. Lower is better except Motion cosine.}
\label{tab:prev_randview}
\end{table}
"""

DENSITY = r"""
% ---- Density split (done) ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llcccc}
\hline
Difference & Density & Fut. L1 & Fwd. L1 & Mask sl. & Mot. cos \\
\hline
RAW $\rightarrow$ FactorJEPA & low & $+$0.0031 & $+$0.0032 & $-$0.0008 & $-$0.0125 \\
 & med & $+$0.0013$^{\circ}$ & $+$0.0028 & $-$0.0016 & $-$0.0120 \\
 & high & $+$0.0024 & $+$0.0035 & $-$0.0030 & $-$0.0112 \\
 & high $-$ low & $-$0.0007$^{\circ}$ & $+$0.0003$^{\circ}$ & $-$0.0021 & $+$0.0012$^{\circ}$ \\
\hline
Plain $\rightarrow$ RAW & low & $-$0.0224 & $-$0.0192 & $-$0.0055 & $+$0.0033 \\
 & med & $-$0.0179 & $-$0.0164 & $-$0.0059 & $+$0.0039 \\
 & high & $-$0.0176 & $-$0.0152 & $-$0.0057 & $+$0.0036 \\
 & high $-$ low & $+$0.0049 & $+$0.0041 & $-$0.0002$^{\circ}$ & $+$0.0003$^{\circ}$ \\
\hline
\end{tabular}
\caption{Density split (done): paired differences (later minus earlier model) by tagged crowd density on the video-disjoint set (low 1,098 clips from 124 videos, medium 363 from 89, high 241 from 61). Only the Mask-ratio gain of FactorJEPA over RAW grows with density (\nDensLowPct{} to \nDensHighPct{} of RAW), also within the \nDensWithinVideos{} videos with both low and high clips ($-$0.0007); staged training shows no such trend. Dense clips are mostly markets (70.5\% of high). Intervals resample whole source videos; $^{\circ}$: the 95\% interval includes zero.}
\label{tab:prev_density}
\end{table}
"""

DENSITY_COUNT = r"""
% ---- Density by road-user count and pixel occupancy (done Mon Nov 30 ~12:50 AM PST) ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcc}
\hline
Ours $-$ RAW, Mask sl. ($\times 10^{-3}$) & road-user count & pixel occupancy \\
\hline
bottom tertile & $-$1.01 [$-$1.34, $-$0.67] & $-$0.85 [$-$1.16, $-$0.51] \\
middle tertile & $-$1.12 [$-$1.48, $-$0.76] & $-$1.14 [$-$1.50, $-$0.81] \\
top tertile & $-$1.81 [$-$2.26, $-$1.43] & $-$1.96 [$-$2.38, $-$1.53] \\
top $-$ bottom & $-$0.80 [$-$1.36, $-$0.31] & $-$1.11 [$-$1.64, $-$0.61] \\
within videos & $-$0.37 [$-$0.94, $+$0.11]$^{\circ}$ & $-$0.60 [$-$1.02, $-$0.20] \\
within scene, per step & $-$0.16 [$-$0.49, $+$0.17]$^{\circ}$ & $-$0.53 [$-$0.82, $-$0.24] \\
RAW$-$plain, within scene & $-$1.11 [$-$1.81, $-$0.39] & $+$0.05 [$-$0.27, $+$0.34]$^{\circ}$ \\
\hline
\end{tabular}
\caption{Density measured from the masks instead of the crowd tag (src/utils/density\_count\_split.py, common/results/density\_count\_1B10k\_heldout.json; tertile edges 7 and 34 detections, 1.7\% and 10.2\% of pixels; video-clustered 95\% intervals). The gain grows with road users' pixel share, also within videos and scene types, and the staging control shows no such trend; by raw road-user count it does not survive the scene control, and the control itself trends. Spearman with the crowd tag: count 0.58, occupancy 0.48. $^{\circ}$: interval includes zero.}
\label{tab:prev_density_count}
\end{table}
"""

WESTERN = r"""

% ---- Western vs Indian held-out (done) ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llcccc}
\hline
Model & Clips & Fut. L1 & Fwd. L1 & Mask sl. & Mot. cos \\
\hline
FactorJEPA & Indian & 0.5875 & 0.6122 & 0.0510 & 0.0534 \\
 & Western & 0.6008 & 0.6136 & 0.0484 & 0.0259 \\
RAW & Indian & 0.5849 & 0.6091 & 0.0523 & 0.0656 \\
 & Western & 0.5968 & 0.6095 & 0.0497 & 0.0333 \\
Plain & Indian & 0.6057 & 0.6271 & 0.0579 & 0.0622 \\
 & Western & 0.6152 & 0.6262 & 0.0549 & 0.0287 \\
LoRA & Indian & 0.5945 & 0.6163 & 0.0534 & 0.0746 \\
 & Western & 0.6024 & 0.6136 & 0.0513 & 0.0358 \\
\hline
\end{tabular}
\caption{Each 1B 10k model on the Indian video-disjoint set (1,702 clips, 136 videos) and on Western street clips (1,555 clips, 60 videos, 10 cities). Lower is better except Motion cosine.}
\label{tab:prev_west_means}
\end{table}

\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llcccc}
\hline
Paired difference & Clips & Fut. L1 & Fwd. L1 & Mask sl. & Mot. cos \\
\hline
FactorJEPA $-$ LoRA & Indian & $-$0.0070 & $-$0.0041 & $-$0.0024 & $-$0.0212 \\
 & Western & $-$0.0016 & $-$0.0000$^{\circ}$ & $-$0.0029 & $-$0.0099 \\
Plain $\rightarrow$ RAW & Indian & $-$0.0208 & $-$0.0181 & $-$0.0056 & $+$0.0034 \\
 & Western & $-$0.0184 & $-$0.0168 & $-$0.0052 & $+$0.0046 \\
RAW $\rightarrow$ FactorJEPA & Indian & $+$0.0026 & $+$0.0031 & $-$0.0013 & $-$0.0122 \\
 & Western & $+$0.0041 & $+$0.0041 & $-$0.0013 & $-$0.0074 \\
\hline
\end{tabular}
\caption{Ladder differences (later minus earlier model) on Indian and Western clips. Every 95\% interval over source videos excludes zero except the one marked $^{\circ}$; every Western difference has the Indian sign.}
\label{tab:prev_west_diff}
\end{table}
"""

STAGES = r"""
% ---- v5: stage checkpoints (train_stages + eval_stages2 EXIT 0, Tue Dec 1 03:43 UTC; seed_means.py on the box) ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\hline
FactorJEPA, 1B 10k & Fut. L1 & Fwd. L1 & Mask sl. & Mot. cos \\
\hline
Start (plain cont. pretraining) & 0.6056 & 0.6271 & 0.0579 & 0.0622 \\
After stage 1 (layout) & 0.5859 & 0.6096 & 0.0568 & 0.0488 \\
After stage 2 (agents) & 0.5938 & 0.6169 & 0.0555 & 0.0488 \\
After stage 3 (interactions) & 0.5852 & 0.6101 & 0.0511 & 0.0488 \\
\hline
\end{tabular}
\caption{The same diagnostics after each stage of one FactorJEPA run, on the 1,702 video-disjoint clips. The Mask-ratio slope falls at every stage (0.0579, 0.0568, 0.0555, 0.0511), while Future-frame and Forward L1 dip after the layout stage, rise after the agent stage and recover after the interaction stage. Motion cosine is the same in all three snapshots, also on the encoder dimensions alone (0.0312), re-checked with each snapshot's own encoder (eval\_motionfix): the encoder blocks stay within about 0.3\% of their start under selective projection decay, so most of the stage-to-stage change is in the predictor. Lower is better except Motion cosine.}
\label{tab:prev_stages}
\end{table}
"""

SWAP = r"""
% ---- v5: background swap test (eval_swap EXIT 0, Tue Dec 1 01:50 UTC; common/results/background_swap_1B10k_heldout.json) ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lcccc}
\hline
1B, 10k & Fut. L1, orig. & Fut. L1, swapped & Change [95\% CI] & Road users \\
\hline
FactorJEPA & 0.5808 & 0.5816 & $+$0.0008 [$-$0.0033, $+$0.0049] & $+$0.0239 \\
RAW & 0.5782 & 0.5791 & $+$0.0010 [$-$0.0032, $+$0.0050] & $+$0.0241 \\
LoRA & 0.5880 & 0.5894 & $+$0.0013 [$-$0.0025, $+$0.0050] & $+$0.0240 \\
Plain & 0.5983 & 0.5994 & $+$0.0012 [$-$0.0026, $+$0.0048] & $+$0.0216 \\
\hline
\end{tabular}
\caption{Background swap test on unseen videos: the same road users over another clip's background (327 pairs, 108 videos; video-clustered intervals). For every model the change in overall Future-frame L1 has an interval that includes zero; FactorJEPA changes least, but its gap to LoRA (0.0005, 95\% CI -0.0010 to 0.0020) and to RAW and plain continued pretraining stays within the intervals. Error on the road-user region rises by about 0.024 for every model alike.}
\label{tab:prev_swap}
\end{table}
"""

FORECAST = r"""
% ---- v1: road-user forecasting probe (eval_forecast EXIT 0, Tue Dec 1 06:07 UTC; residual re-fit and label-only
% probes Tue Dec 1 ~06:30 UTC on the saved features; common/results/road_user_forecast_1B10k_heldout.json) ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lcccc}
\hline
1B, 10k, probe on & Occ.\ L1$\downarrow$ & Resid.\ L1$\downarrow$ & AUROC 1 s & AUROC 2 s \\
\hline
V-JEPA 2.1 (frozen) & 0.0946 & 0.0772 & 0.834 & 0.811 \\
Plain & 0.0958 & 0.0772 & 0.820 & 0.810 \\
RAW & 0.0948 & 0.0772 & 0.815 & 0.808 \\
LoRA & 0.0952 & 0.0772 & 0.814 & 0.796 \\
FactorJEPA & 0.0949 & 0.0772 & 0.813 & 0.806 \\
\hline
Label-only probe (last grid) & 0.0848 & 0.0776 & 0.656 & 0.657 \\
Persistence (last frame) & 0.0747 & & & \\
Training mean & 0.1331 & & & \\
\hline
\end{tabular}
\caption{Road-user forecasting probe on unseen videos (1,702 clips, 136 videos; 5-fold cross-fitting grouped by video). From frames 0 to 7, a ridge probe on pooled features predicts the road-user share of each cell of a 4x4 grid over frames 8 to 15 (Occ.\ L1), or only its change from the last observed grid (Resid.\ L1); a logistic probe predicts whether road users enter the central path within 1 or 2 s (1,015 clips with a clear path at frame 7; 168 and 221 entries). The label-only probe gets the last observed grid and path occupancy instead of features. Path entry is where the encoders help: AUROC about 0.81 against 0.66 for the label-only probe (FactorJEPA $+$0.157, 95\% CI $+$0.095 to $+$0.218, video clusters). For the grid, the residual probes sit 0.0004 below the label-only residual probe (FactorJEPA CI $-$0.0007 to $-$0.0002) and 0.0025 above persistence. Between encoders: the frozen backbone is higher at 1 s ($+$0.021 over FactorJEPA, CI $+$0.005 to $+$0.039) and LoRA lower at 2 s ($-$0.010, CI $-$0.020 to $-$0.002); every other gap includes zero. Labels are m10 road-user masks (no persistent identities); sampled frames are about 0.65 s apart.}
\label{tab:prev_forecast}
\end{table}
"""

CITY = r"""
% ---- v1 skeleton: city held-out retrain ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccc}
\hline
Model & Cities & Fut. L1 & Fwd. L1 & Mask sl. & Mot. cos \\
\hline
FactorJEPA & seen & \na & \na & \na & \na \\
 & held out & \na & \na & \na & \na \\
RAW & seen & \na & \na & \na & \na \\
 & held out & \na & \na & \na & \na \\
\hline
\end{tabular}
\caption{\pend{SKELETON.} City held-out retrain: models retrained without some cities and tested on those cities. Pending: not started; 35 to 90 h of GPU time.}
\label{tab:prev_city}
\end{table}
"""

FIG = r"""
\begin{figure}[t]
\centering
\fbox{\parbox[c][3.2cm][c]{0.92\columnwidth}{\centering \pend{FIGURE PLACEHOLDER}\\[4pt] Data ready (common/results/western\_1B10k\_paired.json);\\ figure not drawn yet. The reviewer suggests dropping it\\ in favour of the two tables.}}
\caption{\pend{SKELETON.} Cross-cultural gap of each model.}
\label{fig:prev_west}
\end{figure}
"""


def seeds(lora):
    # Only rows that can land before the venue's deadline (owner rule Sun Nov 29 ~11:25 PM PST). RAW seed 2 (third
    # try, training since 05:53 UTC, ~4:15 h like RAW seed 3, plus a ~37 min evaluation) lands about 2:45 AM PST Mon,
    # before Cog2Soc's 3:59 AM deadline, so every venue gets its row; LoRA seeds only where the draft has LoRA rows.
    s = SEEDS.replace("%LORA%", LORA_ROWS if lora else "")
    
    return s.replace("%LORACAP%", LORA_CAP if lora else "")


PREVIEWS = {
    # folder: (source draft, blocks)
    "preview_Cog2Soc_skeleton": ("v3_Cog2Soc_fixes", [seeds(False), DENSITY, DENSITY_SCENE, DENSITY_COUNT]),
    "preview_Data2AgentEx_skeleton": ("v4_Data2AgentEx", [seeds(True), DENSITY, DENSITY_SCENE, DENSITY_COUNT]),
    "preview_Continual_skeleton": ("v5_Continual_Causality", [seeds(True), DENSITY, DENSITY_SCENE, DENSITY_COUNT, STAGES, SWAP]),
    "preview_HumanCentric_skeleton": ("v1_Human_Centric", [seeds(True), DENSITY, DENSITY_SCENE, DENSITY_COUNT, FORECAST, CITY]),
}

for folder, (src, blocks) in PREVIEWS.items():
    out = W / folder
    out.mkdir(exist_ok=True)
    for f in ("venue.tex", "aaai2027.sty", "aaai2027.bst"):
        shutil.copy(W / src / f, out / f)
    tex = (W / src / "0_main.tex").read_text()
    # Cog2Soc only: no concurrent-venue footnote (owner pick Sun Nov 29 ~7:20 AM PST); v3 has none already.
    if folder == "preview_Cog2Soc_skeleton":
        tex = tex.replace(r"\footnote{\disclosure}", "")
    n_title = len(re.findall(r"^\\title\{", tex, flags=re.M))
    if n_title != 1:
        raise SystemExit(f"FATAL {src}: {n_title} title lines")
    tex = re.sub(r"^\\title\{", lambda m: r"\title{[PREVIEW with pending results, n/a = running] ", tex, flags=re.M)
    anchor = r"\input{../common/sec_scope}"
    if tex.count(anchor) != 1:
        raise SystemExit(f"FATAL {src}: scope anchor count {tex.count(anchor)}")
    tex = tex.replace(anchor, "\\input{preview_tables}  % PREVIEW: finished extra results and skeletons\n\n" + anchor)
    tex = tex.replace("\\begin{document}", HDR.replace("{src}", src) + "\n\\begin{document}", 1)
    (out / "0_main.tex").write_text(tex)
    (out / "preview_tables.tex").write_text(
        f"% preview_tables.tex for {folder} (from ../{src}); generated by the preview builder, Sun Nov 29 2026.\n"
        + "".join(blocks).replace("% ---- ", "% == ").replace(" ----\n", " ==\n")
        # every preview table fits one column (overfull boxes of up to 33 pt otherwise)
        .replace("\\begin{tabular}", "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}")
        .replace("\\end{tabular}", "\\end{tabular}}"))
    print("wrote", folder)
