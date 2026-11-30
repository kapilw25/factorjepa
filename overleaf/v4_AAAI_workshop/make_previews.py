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
% ../TODOs.md "GPU results per submission". Values: 1B 10k models on the video-disjoint set (1,702 clips, 136 videos),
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
%RAW2%RAW, seed 3 & \na & \na & \na & \na \\
RAW, mean (%NRAW% seeds) & \na & \na & \na & \na \\
RAW, SD & \na & \na & \na & \na \\
%LORA%\hline
\end{tabular}
\caption{Run variance (data seed only). \pend{Pending:} %RAWCAP%%LORACAP%. FactorJEPA's 3-seed mean Mask-ratio slope (0.0528) is above RAW seed 1 (0.0523): on 1B 10k the Mask-ratio edge over RAW does not hold across seeds unless RAW's own spread moves it; seeds 2 and 3 also ran on newer code than seed 1. Lower is better except Motion cosine.}
\label{tab:prev_seeds}
\end{table}
"""
LORA_ROWS = r"""\hline
LoRA, seed 1 & 0.5945 & 0.6163 & 0.0534 & 0.0746 \\
LoRA, seed 2 & \na & \na & \na & \na \\
LoRA, seed 3 & \na & \na & \na & \na \\
LoRA, mean (3 seeds) & \na & \na & \na & \na \\
LoRA, SD & \na & \na & \na & \na \\
"""
LORA_CAP = "; LoRA seeds 2 and 3 follow in the queue, time per run not yet measured"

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
% ---- v5 skeleton: stage checkpoints ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\hline
FactorJEPA, 1B 10k & Fut. L1 & Fwd. L1 & Mask sl. & Mot. cos \\
\hline
After stage 1 (layout) & \na & \na & \na & \na \\
After stage 2 (agents) & \na & \na & \na & \na \\
After stage 3 (interactions) & 0.5875 & 0.6122 & 0.0510 & 0.0534 \\
\hline
\end{tabular}
\caption{\pend{SKELETON.} The same diagnostics after each stage of one run, to show the stream adapting without losing earlier gains. Pending: no earlier run kept its stage snapshots, so one FactorJEPA rerun that keeps every stage is queued after the LoRA seeds (owner pick Sun Nov 29), about 5 h of training plus three evaluations; lands Mon about 10 PM PST. Lower is better except Motion cosine.}
\label{tab:prev_stages}
\end{table}
"""

SWAP = r"""
% ---- v5 skeleton: background swap test ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccc}
\hline
1B, 10k & Fut. L1, original & Fut. L1, swapped & Change \\
\hline
FactorJEPA & \na & \na & \na \\
RAW & \na & \na & \na \\
LoRA & \na & \na & \na \\
\hline
\end{tabular}
\caption{\pend{SKELETON.} Background swap test: the same road users over another clip's background. A model that relies on the scene shortcut degrades more. Pending: code being written now (owner pick Sun Nov 29); one evaluation pass per model, run after the stage rerun, Tue morning PST.}
\label{tab:prev_swap}
\end{table}
"""

FORECAST = r"""
% ---- v1 skeleton: road-user forecasting probe ----
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccc}
\hline
Frozen features, probe & Short horizon & Long horizon & Collisions \\
\hline
V-JEPA 2.1 (frozen) & \na & \na & \na \\
Plain & \na & \na & \na \\
RAW & \na & \na & \na \\
LoRA & \na & \na & \na \\
FactorJEPA & \na & \na & \na \\
\hline
\end{tabular}
\caption{\pend{SKELETON.} Road-user forecasting probe: a small head on frozen features predicts where tracked road users move next. Pending: code not started; planned in about two weeks.}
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


def seeds(lora, raw2=True):
    # Only rows that can land before the venue's deadline (owner pick Sun Nov 29 ~6:40 PM PST): Cog2Soc (Mon 3:59 AM
    # PST) gets RAW seeds 1 and 3 only; RAW seed 2 (third attempt) lands about 3:50 AM, after its revision window.
    s = SEEDS.replace("%LORA%", LORA_ROWS if lora else "")
    s = s.replace("%RAW2%", "RAW, seed 2 & \\na & \\na & \\na & \\na \\\\\n" if raw2 else "")
    s = s.replace("%NRAW%", "3" if raw2 else "2")
    cap = ("RAW seed 3 is training (lands Sun about 10 PM PST with its evaluation); RAW seed 2 follows "
           "(about 3:50 AM PST Mon)") if raw2 else ("RAW seed 3 is training (lands Sun about 10 PM PST with its "
                                                    "evaluation); this venue gets RAW seeds 1 and 3")
    s = s.replace("%RAWCAP%", cap)
    return s.replace("%LORACAP%", LORA_CAP if lora else "")


PREVIEWS = {
    # folder: (source draft, blocks)
    "preview_Cog2Soc_skeleton": ("v3_Cog2Soc_fixes", [seeds(False, raw2=False), DENSITY, WESTERN, FIG]),
    "preview_Data2AgentEx_skeleton": ("v4_Data2AgentEx", [seeds(True), DENSITY]),
    "preview_Continual_skeleton": ("v5_Continual_Causality", [seeds(True), DENSITY, WESTERN, STAGES, SWAP]),
    "preview_HumanCentric_skeleton": ("v1_Human_Centric", [seeds(True), DENSITY, WESTERN, FORECAST, CITY]),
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
