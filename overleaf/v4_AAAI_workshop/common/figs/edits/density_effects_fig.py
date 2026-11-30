"""Density figure for the Cog2Soc draft only (owner picks Mon Nov 30 2026 ~12:40 AM and ~1:15 AM PST, review Improvement 3):
replaces Figure 3 (the 115k separation chart) in Cog2Soc; the other drafts keep the chart. Built to pass the visual audit:
TrueType fonts (no Type 3), authored at print width (3.2 in) with 9 pt bold text, step count on every row, the sign
meaning on both axes, Unicode minus signs. Numbers are read straight from the two result JSONs (no hand-copied values).
(a) FactorJEPA minus RAW Mask-ratio slope gap per tagged crowd-density level, 1B 10k, video-disjoint set (1B*).
(b) How that gap changes with density, next to the same contrast for RAW minus plain (the staging control).
usage: python3 density_effects_fig.py --split <density_split_1B10k_heldout.json> --scene <density_scene_1B10k_heldout.json>
                                      --out <stem>      (writes <stem>.pdf and <stem>.png)"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = json.load(open(a.split))["fields"]["crowd_density"]["pairs"]["maskratio"]
s = json.load(open(a.scene))["pairs"]
FR, RP = "surgery_raw_encoder:surgical_3stage_DI_diheavy_encoder", "pretrain_encoder:surgery_raw_encoder"
k = lambda x: (x["mean"] * 1e3, x["ci_lo"] * 1e3, x["ci_hi"] * 1e3)  # noqa: E731
MINUS = "−"

panel_b = [("All clips\n(per level)", k(d[FR]["trend_slope_per_level"]), k(d[RP]["trend_slope_per_level"])),
           ("In scene type\n(per level)", k(s[FR]["pooled_scene_adjusted_per_level_step"]["estimate"]),
            k(s[RP]["pooled_scene_adjusted_per_level_step"]["estimate"])),
           ("Markets\n(1 level)", k(s[FR]["contrasts"]["med:high"]["pooled_scene_adjusted_did"]),
            k(s[RP]["contrasts"]["med:high"]["pooled_scene_adjusted_did"])),
           ("In videos\n(2 levels)", k(d[FR]["within_video_did_high_minus_low"]),
            k(d[RP]["within_video_did_high_minus_low"]))]

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.titleweight": "bold", "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.9, "axes.unicode_minus": True})
OURS, CTRL = "#1f4e9c", "#7a7a7a"
# Single panel: the per-level gaps already sit in the ladder table's density rows (all four diagnostics), so the figure
# shows only what no table has: how the gain changes with density under each control, next to the staging control.
fig, ax2 = plt.subplots(1, 1, figsize=(3.2, 3.15))
fig.subplots_adjust(left=0.38, right=0.96, top=0.865, bottom=0.295)  # fixed 3.2 in canvas = print size, no tight bbox
for i, (label, ours, ctrl) in enumerate(panel_b):
    y = len(panel_b) - 1 - i
    for (m, lo, hi), off, col, mk in ((ours, 0.17, OURS, "o"), (ctrl, -0.17, CTRL, "s")):
        ax2.errorbar(m, y + off, xerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=5, capsize=3, lw=1.4)
ax2.set_yticks(range(len(panel_b)))
ax2.set_yticklabels([r[0] for r in reversed(panel_b)])
ax2.axvline(0, color="black", lw=0.9, zorder=1)
ax2.set_xlim(-2.4, 1.9)
ax2.set_ylim(-0.6, len(panel_b) - 0.4)
ax2.set_xticks([-2, -1, 0, 1])
ax2.set_xlabel("Change in the gain\n(\u00d71000; < 0: gain grows)", fontsize=9)
ax2.set_title("Mask-ratio gain over RAW vs\ncrowd density (1B*, unseen videos)", fontsize=9, loc="right", pad=6)
ax2.plot([], [], "o", color=OURS, ms=5, label=f"Ours {MINUS} RAW")
ax2.plot([], [], "s", color=CTRL, ms=5, label=f"RAW {MINUS} plain")
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 0.005), bbox_transform=fig.transFigure, ncol=2, frameon=False,
           handletextpad=0.3, columnspacing=0.8, prop={"weight": "bold", "size": 9})
ax2.tick_params(axis="both", labelsize=9, length=3)
for tl in ax2.get_xticklabels() + ax2.get_yticklabels():
    tl.set_fontweight("bold")
ax2.grid(axis="x", color="#dddddd", lw=0.5)
ax2.set_axisbelow(True)
fig.savefig(a.out + ".pdf")
fig.savefig(a.out + ".png", dpi=300)
print("wrote", a.out + ".pdf", a.out + ".png")
