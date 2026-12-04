"""Figure 3 of the open drafts (label fig:forest): the 1B Full-115k separation forest, regenerated in ONE run with
Motion cosine on encoder features only (owner decision Thu Dec 3 2026 ~8:20 PM PST, plan row N32; the saved Motion
cosine appended the motion-aux head's outputs, and the frozen backbone has no head).

Replaces the old chain for this figure (src/utils/tmp/fig6_forest_3panel.py, a raster crop of its 115k panel by
overleaf/v3_AAAI27_student_abstract/figures/make_forest_115k.py, src/utils/tmp/relabel_pdf.py for the title, then
the four pixel edits in this folder). Their effects are built in here:
  forest_relabel_forward_l1.py   row label 'forward L1' (was 'causal-block L1')
  forest_numbers_9pt.py          value and x-tick labels at 8.7 pt (9.0 pt as printed at 0.97 columnwidth),
                                 no blank band above the title, no notch in the top frame line
  forest_tick_gap_and_nicks.py   neighbouring x-tick labels at least a word space apart (VM45); spines drawn
                                 above the bars, so a bar's white outline cannot nick the frame (VM46)
  forest_drop_times.py           value labels without the 'x' suffix
Value labels have one decimal, two when one decimal would cross a colour edge (value_label; temporal-order 0.98).
The canvas, axes box, fonts, colours and offsets match forest_115k_col.png (1842 x 2372 px at 600 dpi, 221 x 285 pt),
so every row whose number did not change sits where it was.

Numbers: the 13 diagnostics of the 1B Full-115k metrics_watch eval_metrics.json (as the old figure), with the Motion
cosine (mcos) mean and 95% interval half-width of every arm replaced by the encoder-only values of the results JSON
(sets.<set>.arms.<arm>.encoder_only). Rule, as m13 plot_forest mode ci: separation = (best OURS mean - best
competitor mean) / sqrt(h_o^2 + h_c^2), sign flipped for lower-is-better metrics; OURS and competitor arms are those
recorded in forest.<set> of the results JSON. Rows are sorted best to worst. Colours: green >= 1 width (FactorJEPA
ahead by at least one width), amber 0 to 1 (ahead within the interval), red < 0 (rival ahead).
Fails loud unless the saved Motion cosine in the metrics file equals the results JSON's saved values, and unless the
old and new Motion separations reproduce forest.<set>.old/new.separation of the results JSON.

usage (repo root, CPU):
  /workspace/cita_ecliptica/venv_CITA/bin/python -I overleaf/v4_AAAI_workshop/common/figs/edits/forest_115k_enc_fig.py \\
    --metrics 'iter/iter19_train_115kclips/result_outputs/full/vjepa_2_1_vitg_1B/eval/full/probe_plot/metrics_watch\\/vjepa_2_1_vitg_1B\\/eval_metrics.json' \\
    --motion-enc overleaf/v4_AAAI_workshop/common/results/motion_cos_encoder_only.json --set 1B115k \\
    --metric-names configs/metric_names.json --out overleaf/v4_AAAI_workshop/common/figs/forest_115k_col_enc
  (the metrics file is the HF copy outputs/full/vjepa_2_1_vitg_1B/eval/full/probe_plot/metrics_watch/vjepa_2_1_vitg/
  eval_metrics.json, same md5; writes <out>.png at 600 dpi and <out>.pdf)
"""
import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402
from PIL import Image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--metrics", required=True, help="eval_metrics.json of the 1B Full-115k metrics_watch")
ap.add_argument("--motion-enc", required=True, help="common/results/motion_cos_encoder_only.json")
ap.add_argument("--set", required=True, help="eval-set key in the results JSON (sets, forest), e.g. 1B115k")
ap.add_argument("--metric-names", required=True, help="configs/metric_names.json (forest rows, better-direction)")
ap.add_argument("--out", required=True, help="output stem; writes <out>.png and <out>.pdf")
a = ap.parse_args()

# ---- look of the current Figure 3 (forest_115k_col.png), measured on its 600-dpi raster -----------------------------
DPI, W_PX, H_PX = 600, 1842, 2372                     # canvas
AX_X0, AX_X1, AX_Y0, AX_Y1 = 766.5, 1816.5, 252.0, 2247.0   # spine centre lines, px from the top-left corner
TITLE = "vJEPA2.1 (1B)\nFull 115k"
SHORT = {"fut": "future-frame L1", "causal": "forward L1", "maskratio": "mask-ratio slope",
         "teacher_free": "exposure-bias", "rollout": "rollout drift", "tdist": "L1-vs-Δt",
         "act": "action top-1", "mcos": "motion-cos", "aot": "arrow-of-time",
         "tov": "temporal-order", "pace": "pace", "tcc_cycle": "TCC cycle", "tcc_tau": "TCC τ"}
GREEN, AMBER, RED = "#2E7D32", "#F9A825", "#B02C2C"
# the title was swapped line by line onto the serif title's baselines (relabel_pdf.py); pad and line spacing below put
# the sans lines back on those baselines
TITLE_COLOR, TITLE_FONT, TITLE_PT, TITLE_PAD, TITLE_LS = "#1B2A4A", "DejaVu Sans", 10.0, 5.6, 1.19
ROW_PT, VALUE_PT, TICK_PT = 9.0, 8.7, 8.7
ROW_PAD = 2.75                                         # pt; the crop splice set the row labels 0.75 pt nearer the ticks
VALUE_IN, VALUE_OUT = "white", "#1A1A1A"              # label inside a long bar / outside a short one
INSIDE_FROM = 2.0                                      # |separation| from which the label sits inside the bar
MIN_TICK_GAP_EM = 0.42                                 # VM45: neighbouring tick-label ink gap >= a word space

# ---- numbers ----------------------------------------------------------------------------------------------------------
mn = json.load(open(a.metric_names))["metrics"]
FOREST = [k for k, r in mn.items() if r["forest"]]
HIGHER = {k: mn[k]["dir"] != "lower" for k in FOREST}  # 'signed' counts as higher, as m13 _mn_hilo
if set(FOREST) != set(SHORT):
    raise SystemExit(f"FATAL: forest rows {sorted(FOREST)} differ from the figure's labels {sorted(SHORT)}")
enc = json.load(open(a.motion_enc))
eset, forest = enc["sets"][a.set], enc["forest"][a.set]
prefix = eset["arm_prefix"]

data = {}
for r in json.load(open(a.metrics)):
    if r["n_test"] in (None, "—", "", 0):              # arm not evaluated at this scale
        continue
    if not r["encoder"].startswith(prefix):
        raise SystemExit(f"FATAL: encoder {r['encoder']} lacks the set's arm prefix {prefix}")
    data[r["encoder"][len(prefix):]] = {k: (r[k]["mean"], r[k]["ci_half"]) for k in FOREST}
ours, comps = list(forest["ours"]), list(forest["competitors"])
if set(data) != set(ours) | set(comps) or set(ours) & set(comps):
    raise SystemExit(f"FATAL: evaluated arms {sorted(data)} are not split into OURS {ours} and competitors {comps}")


def separation(d, key):
    def best(arms):
        vals = [(s,) + d[s][key] for s in arms if d[s][key][0] is not None]
        if not vals:
            raise SystemExit(f"FATAL: no arm of {arms} has a mean for {key}")
        b = (max if HIGHER[key] else min)(vals, key=lambda t: t[1])
        if b[2] is None:
            raise SystemExit(f"FATAL: {b[0]} has no 95% interval for {key}")
        return b
    bo, bc = best(ours), best(comps)
    adv = (bo[1] - bc[1]) if HIGHER[key] else (bc[1] - bo[1])
    return adv / math.hypot(bo[2], bc[2]), bo[0], bc[0]


half_unit = 0.5 * 10 ** -2                             # the results JSON stores separations to 2 decimals
for arm, v in eset["arms"].items():                    # the metrics file must carry the saved (head-included) values
    sv = v["saved"]["summary_score_ci"]
    if data[arm]["mcos"] != (sv["mean"], sv["ci_half"]):
        raise SystemExit(f"FATAL: {arm} mcos {data[arm]['mcos']} != saved {sv['mean']}, {sv['ci_half']}")
old_mcos = separation(data, "mcos")[0]
if abs(old_mcos - forest["old"]["separation"]) > half_unit:
    raise SystemExit(f"FATAL: old motion separation {old_mcos:.3f} != results JSON {forest['old']['separation']}")
for arm, v in eset["arms"].items():                    # encoder-only Motion cosine
    data[arm]["mcos"] = (v["encoder_only"]["mean"], v["encoder_only"]["ci_half"])
rows = {k: separation(data, k) for k in FOREST}
if abs(rows["mcos"][0] - forest["new"]["separation"]) > half_unit:
    raise SystemExit(f"FATAL: new motion separation {rows['mcos'][0]:.3f} != results JSON {forest['new']['separation']}")
ORDER = sorted(FOREST, key=lambda k: rows[k][0], reverse=True)
vals = [rows[k][0] for k in ORDER]


def barcol(v):
    return GREEN if v >= 1.0 else (AMBER if v >= 0.0 else RED)


def value_label(v):
    """One decimal, or two when the one-decimal number would sit across a colour edge (0 or 1) from its bar
    (temporal-order 0.98 printed 1.0 on an amber bar; owner pick Fri Dec 4 2026: show 0.98)."""
    s = f"{v:.1f}"
    return s if barcol(float(s)) == barcol(v) else f"{v:.2f}"


# ---- figure -----------------------------------------------------------------------------------------------------------
plt.rcParams.update({"font.family": "serif", "font.weight": "bold", "text.color": "black", "pdf.fonttype": 42,
                     "axes.linewidth": 1.5, "axes.edgecolor": "black", "axes.unicode_minus": False,
                     "xtick.color": "black", "ytick.color": "black", "xtick.major.width": 1.2,
                     "ytick.major.width": 1.2, "ytick.major.size": 5, "grid.color": "#CCCCCC", "grid.linewidth": 0.8})
fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
ax = fig.add_axes([AX_X0 / W_PX, 1 - AX_Y1 / H_PX, (AX_X1 - AX_X0) / W_PX, (AX_Y1 - AX_Y0) / H_PX])
ys = list(range(len(ORDER)))[::-1]                     # best row at the top
ax.barh(ys, vals, color=[barcol(v) for v in vals], height=0.68, edgecolor="white", linewidth=0.4, zorder=3)
ax.axvline(1.0, ls="--", color="#37474F", lw=1.1, zorder=2)          # one interval width
ax.axvline(0.0, ls="-", color="#546E7A", lw=0.8, zorder=1)
for sp in ax.spines.values():
    sp.set_zorder(4)                                   # VM46: frame above the bars' white outline
ax.set_xscale("symlog", linthresh=1.0)
xlo, xhi = min(min(vals + [0.0]) * 1.10, -0.5), max(max(vals + [1.0]) * 1.10, 1.3)
ax.set_xlim(xlo, xhi)
hd = int(math.floor(math.log10(max(abs(xlo), abs(xhi), 1.0))))
ticks = [t for t in sorted({0} | {s * 10 ** e for e in range(hd + 1) for s in (1, -1)}) if xlo <= t <= xhi]
ax.set_ylim(-0.7, len(ORDER) - 0.3)
ax.set_title(TITLE, fontsize=TITLE_PT, fontweight="bold", pad=TITLE_PAD, color=TITLE_COLOR, linespacing=TITLE_LS,
             fontfamily=TITLE_FONT)
for y, v in zip(ys, vals):
    inside = abs(v) >= INSIDE_FROM
    dx = (5 if v < 0 else -5) if inside else (3 if v >= 0 else -3)
    ha = ("left" if v < 0 else "right") if inside else ("left" if v >= 0 else "right")
    ax.annotate(value_label(v), (v, y), xytext=(dx, 0), textcoords="offset points", va="center", ha=ha,
                fontsize=VALUE_PT, fontweight="bold", color=VALUE_IN if inside else VALUE_OUT)
ax.set_xticks(ticks)
ax.set_xticklabels(["0" if t == 0 else f"{t:g}" for t in ticks], fontsize=TICK_PT, fontweight="bold")
ax.tick_params(axis="x", length=2)
ax.tick_params(axis="y", pad=ROW_PAD)
ax.grid(axis="y", alpha=0.25, zorder=0)
ax.grid(axis="x", alpha=0.18, zorder=0)
ax.set_yticks(ys)
ax.set_yticklabels([SHORT[k] for k in ORDER], fontsize=ROW_PT, fontweight="bold")


def tick_ink(labels):
    """Ink column range of each x-tick label on the 600-dpi Agg canvas."""
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].min(-1)
    out = []
    for lab in labels:
        bb = lab.get_window_extent(fig.canvas.get_renderer())
        r0, r1 = int(H_PX - bb.y1) - 2, int(math.ceil(H_PX - bb.y0)) + 2
        c0, c1 = int(bb.x0) - 4, int(math.ceil(bb.x1)) + 4
        cols = np.where((img[r0:r1, c0:c1] < 250).any(0))[0]
        out.append((int(c0 + cols.min()), int(c0 + cols.max())))
    return out


labels = [lab for lab in ax.get_xticklabels() if lab.get_text()]
min_gap = MIN_TICK_GAP_EM * TICK_PT * DPI / 72.0
ink = tick_ink(labels)
shift = [0.0] * len(labels)
for i in range(len(labels) - 1):                       # VM45: push close neighbours apart, half each
    gap = ink[i + 1][0] - ink[i][1] - 1
    if gap < min_gap:
        shift[i] -= (min_gap - gap) / 2
        shift[i + 1] += (min_gap - gap) / 2
for lab, s in zip(labels, shift):
    if s:
        lab.set_transform(lab.get_transform() + ScaledTranslation(s / DPI, 0, fig.dpi_scale_trans))
ink = tick_ink(labels)
gaps = [ink[i + 1][0] - ink[i][1] - 1 for i in range(len(ink) - 1)]
if min(gaps) < math.floor(min_gap):
    raise SystemExit(f"FATAL: tick-label ink gaps {gaps} px, need >= {min_gap:.1f}")

fig.canvas.draw()                                      # RGB like the old raster (no alpha mask in pdflatex)
Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()).save(a.out + ".png", dpi=(DPI, DPI),
                                                                            optimize=True)
fig.savefig(a.out + ".pdf", facecolor="white")
print(f"Motion cosine separation, {a.set}: old {old_mcos:.2f} -> encoder-only {rows['mcos'][0]:.2f} "
      f"(results JSON {forest['old']['separation']} -> {forest['new']['separation']})")
for k, y, v in zip(ORDER, ys, vals):
    print(f"  row {len(ORDER) - y:2d}  {SHORT[k]:17s} {v:8.2f}  label {value_label(v)}  {barcol(v)}  "
          f"OURS {rows[k][1]} vs {rows[k][2]}")
print(f"tick-label shifts px {[round(float(s), 1) for s in shift]}, ink gaps px {gaps} (need >= {min_gap:.1f})")
print("wrote", a.out + ".png", a.out + ".pdf")
