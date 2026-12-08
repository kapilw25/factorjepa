"""G6 paper figure: prediction error vs prediction step, one line per method with its 95% band. CPU-only.

Built Mon Dec 7 2026 for plan row G6 (overleaf/TODOs.md). Reads the JSON of src/utils/g6_horizon_report.py and draws
one panel per entry of configs/pipeline.yaml plots.g6_horizon.panels (a metric of the report's "horizon"), panels
stacked vertically. Each method of the report (seeds pooled) is one line with its band = the report's "ci" (crossed
seed x source-video BCa; one-seed methods: source videos only). Line order, colours and markers come from
plots.g6_horizon.methods; a method listed there but absent from the report (frozen, unless it was evaluated) is not
drawn, and a report method with no style stops the run. Authored at print width (plots.g6_horizon.width_in), every
text at plots.g6_horizon.font_pt, TrueType fonts in the PDF; the run stops if any text runs off the figure.
Writes <out-stem>.png (plots.dpi) and <out-stem>.pdf.

USAGE (devbox, repo root):
  set -o pipefail; /workspace/cita_ecliptica/venv_CITA/bin/python -I -u src/utils/g6_horizon_plot.py \\
      --report knowledge-base/results/g6_horizon_1B10k_heldout.json \\
      --model-config configs/model/vjepa2_1_vitg.yaml --out-stem knowledge-base/figures/g6_horizon \\
      2>&1 | tee logs/g6_horizon_plot_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import get_model_config, get_pipeline_config  # noqa: E402


def check_layout(fig, legend, axes: list) -> None:
    """Stop when any visible text leaves the figure canvas (the figure is authored at print size) or the legend
    touches a panel or a panel title."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(r)
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            raise RuntimeError(f"text {t.get_text()!r} runs off the figure ({bb} vs {fb}); shorten it in "
                               f"pipeline.yaml plots.g6_horizon or widen the margins")
    lb = legend.get_window_extent(r)
    for ax in axes:
        for other in (ax.get_window_extent(r), ax.title.get_window_extent(r)):
            if lb.overlaps(other):
                raise RuntimeError(f"legend {lb} overlaps a panel or its title {other}; raise "
                                   f"plots.g6_horizon.margins_in.top or legend_row")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True, type=Path, help="JSON written by src/utils/g6_horizon_report.py")
    ap.add_argument("--model-config", required=True, help="model yaml of the evaluated arms (tubelet_size)")
    ap.add_argument("--out-stem", required=True, type=Path, help="writes <stem>.png and <stem>.pdf")
    a = ap.parse_args()

    pc = get_pipeline_config()["plots"]
    st = pc["g6_horizon"]
    tubelet = get_model_config(a.model_config)["model"]["tubelet_size"]
    if not a.report.is_file():
        raise FileNotFoundError(f"missing report {a.report}")
    rep = json.loads(a.report.read_text())
    styles = {m["name"]: m for m in st["methods"]}
    panels = st["panels"]
    for p in panels:
        if p["metric"] not in rep["horizon"]:
            raise RuntimeError(f"panel metric {p['metric']!r} not in the report's horizon ({sorted(rep['horizon'])})")
        unstyled = [m for m in rep["horizon"][p["metric"]]["methods"] if m not in styles]
        if unstyled:
            raise RuntimeError(f"report methods {unstyled} have no style in pipeline.yaml plots.g6_horizon.methods")
    have = set(rep["horizon"][panels[0]["metric"]]["methods"])
    for p in panels[1:]:
        if set(rep["horizon"][p["metric"]]["methods"]) != have:
            raise RuntimeError(f"panel {p['metric']} holds other methods than {panels[0]['metric']}")
    drawn = [m for m in styles if m in have]
    print(f"[g6-plot] lines {drawn}; not in the report (not drawn): {[m for m in styles if m not in have]}")
    for m in drawn:
        r = rep["horizon"][panels[0]["metric"]]["methods"][m]
        print(f"[g6-plot]   {m}: {r['n_seeds']} seed(s), band = {'source videos only' if r['n_seeds'] == 1 else 'seeds x source videos'}")

    fs = st["font_pt"]
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": fs,
                         "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                         "axes.titlesize": fs, "axes.labelsize": fs, "xtick.labelsize": fs, "ytick.labelsize": fs,
                         "legend.fontsize": fs, "axes.unicode_minus": True, "axes.linewidth": 0.9})
    mg, lg = st["margins_in"], st["legend"]
    w, ph, n = st["width_in"], st["panel_height_in"], len(panels)
    top = mg["top"] + (-(-len(drawn) // lg["ncol"]) - 1) * mg["legend_row"]
    h = top + n * ph + (n - 1) * mg["gap"] + mg["bottom"]
    fig = plt.figure(figsize=(w, h))
    handles, axes = [], []
    for i, p in enumerate(panels):
        y0 = h - top - (i + 1) * ph - i * mg["gap"]
        ax = fig.add_axes([mg["left"] / w, y0 / h, (w - mg["left"] - mg["right"]) / w, ph / h])
        axes.append(ax)
        hz = rep["horizon"][p["metric"]]
        x = hz["axis"]["values"]
        for m in drawn:
            r, sty = hz["methods"][m], styles[m]
            if len(r["mean"]) != len(x) or len(r["ci"]) != len(x):
                raise RuntimeError(f"{p['metric']}/{m}: {len(r['mean'])} means, {len(r['ci'])} intervals, {len(x)} steps")
            ax.fill_between(x, [c[0] for c in r["ci"]], [c[1] for c in r["ci"]], color=sty["color"],
                            alpha=st["band_alpha"], lw=0)
            ln, = ax.plot(x, r["mean"], color=sty["color"], marker=sty["marker"], ms=st["marker_size"],
                          lw=st["line_width"], label=m)
            if i == 0:
                handles.append(ln)
        ax.set_xticks(x)
        ax.set_title(f"({chr(ord('a') + i)}) {p['title']}", loc="left", pad=st["title_pad_pt"])
        ax.set_ylabel(st["ylabel"])
        if i == n - 1:
            ax.set_xlabel(st["xlabel"].format(tubelet=tubelet))
        ax.grid(axis="y", color=st["grid"]["color"], lw=st["grid"]["line_width"])
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=st["tick_length_pt"])
        for tl in ax.get_xticklabels() + ax.get_yticklabels():
            tl.set_fontweight("bold")
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=lg["ncol"],
                        frameon=False, handlelength=lg["handlelength"], columnspacing=lg["columnspacing"],
                        handletextpad=lg["handletextpad"], borderaxespad=0)
    check_layout(fig, legend, axes)
    a.out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out_stem.with_suffix(".pdf"))
    fig.savefig(a.out_stem.with_suffix(".png"), dpi=pc["dpi"])
    print(f"[g6-plot] wrote {a.out_stem.with_suffix('.png')} and .pdf ({w:.2f} x {h:.2f} in, {n} panels)")


if __name__ == "__main__":
    main()
