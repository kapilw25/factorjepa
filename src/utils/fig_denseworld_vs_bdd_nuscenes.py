"""Paper Figure 3 (fig:density) redrawn from measurements: DENSEWORLD-115k, BDD100K and nuScenes per scene type.

Plan row N35 (owner pick Wed Dec 23 2026). The printed Figure 3 pools a "Representative West" series whose values
were read off a provided raster (src/utils/fig_denseworld_vs_west_density.py only emboldens that raster). Here every
series is measured by one pipeline: m10 Grounding DINO + SAM 3 masks and src/utils/density_axes.py with one set of
thresholds, on scene-matched BDD100K and nuScenes clips (src/utils/driving_ref.py) and on DENSEWORLD-115k, each
reference set on its own. CPU only.

Panels (configs/driving_ref.yaml figure.panels, top to bottom): agents per clip and agent pixel share (m10
segments.json, the two panels of the printed figure), occluded agents and close pairs per frame (the per-clip table
of density_axes.py measure). One matching rule for all three series (match block): tagger scene_type in the six
Figure 3 scene types, capture mode, tagger time_of_day; the reference sets were selected with the same rule before
m10, and the rule is applied again here (DENSEWORLD-115k is filtered only here). Bars: clip means, or pooled agent
shares where a panel names [numerator, denominator] columns. Whiskers: 95% percentile intervals from resampling
whole clusters (DENSEWORLD-115k source video, BDD100K video, nuScenes log; utils.density_axes video_weights /
mean_ci / ratio_ci, n_resamples / ci_level / seed from configs/pipeline.yaml).

Fails loud before drawing when: the measure jsons differ in any threshold; a clip table does not hold the measure
json's clip count, the segments.json keys, or does not reproduce the json's overall pooled occluded share and
clip-mean close pairs (so table and json come from one run); a clip has no tag record or clips.csv row.

USAGE (paths as in overleaf/v7_ICWM_2027/notes/n35_runbook.md; --series NAME JSON NPZ SEGMENTS TAGS CLIPS_CSV):
  python -u src/utils/fig_denseworld_vs_bdd_nuscenes.py --config configs/driving_ref.yaml \\
      --series denseworld knowledge-base/results/density_axes_denseworld115k.json \\
          data/full_local/density_axes/clip_axes.npz data/full_local/m10_sam_segment/segments.json \\
          data/full_local/tags.json src/hf_denseworld_115k/clips.csv \\
      --series bdd100k knowledge-base/results/density_axes_bdd100k.json \\
          data/driving_ref/bdd100k/density_axes_crop/clip_axes.npz \\
          data/driving_ref/bdd100k/local_crop/m10_sam_segment/segments.json \\
          data/driving_ref/bdd100k/tags.json data/driving_ref/bdd100k/clips.csv \\
      --series nuscenes knowledge-base/results/density_axes_nuscenes.json \\
          data/driving_ref/nuscenes/density_axes/clip_axes.npz data/driving_ref/nuscenes/local/m10_sam_segment/segments.json \\
          data/driving_ref/nuscenes/tags.json data/driving_ref/nuscenes/clips.csv \\
      --out-stem knowledge-base/figures/denseworld_vs_bdd_nuscenes_density \\
      --data-out knowledge-base/results/density_by_scene_denseworld_bdd100k_nuscenes.json \\
      2>&1 | tee logs/n35_figure_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.bootstrap import CI_LEVEL, N_BOOTSTRAP, _DEFAULT_SEED  # noqa: E402
from utils.density_axes import mean_ci, ratio_ci, video_weights  # noqa: E402
from utils.plots import save_fig  # noqa: E402

_TOL = 1e-6        # measure jsons round to 6 decimals


def load_series(name: str, paths: list) -> dict:
    """One series: measure json, per-clip table, segments, tags and clusters, cross-checked against each other."""
    axes_json, table, seg_path, tags_path, csv_path = (Path(p) for p in paths)
    js = json.loads(axes_json.read_text())
    z = dict(np.load(table, allow_pickle=False))
    keys = [str(k) for k in z["keys"]]
    if len(keys) != js["n_clips"]:
        raise RuntimeError(f"{name}: {table} holds {len(keys)} clips, {axes_json} n_clips={js['n_clips']}")
    seg = json.loads(seg_path.read_text())
    if set(seg) != set(keys):
        raise RuntimeError(f"{name}: {seg_path} keys differ from {table} ({len(set(seg) ^ set(keys))} clips)")
    overall = js["summary"]["overall"]
    occ = z["occluded"].sum() / z["n_agents"].sum()
    occ_json = overall["pooled_agent_shares"]["occluded_share"]["value"]
    cp = float(np.mean(z["close_pairs"][np.isfinite(z["close_pairs"])]))
    cp_json = overall["clip_means"]["close_pairs"]["value"]
    if abs(occ - occ_json) > _TOL or abs(cp - cp_json) > _TOL:
        raise RuntimeError(f"{name}: {table} gives occluded share {occ:.6f} / close pairs {cp:.6f}, {axes_json} says "
                           f"{occ_json} / {cp_json}: table and json are not from one measure run")
    tags = {f"{r['section']}/{r['video_id']}/{r['source_file']}": r for r in json.loads(tags_path.read_text())}
    lacking = [k for k in keys if k not in tags]
    if lacking:
        raise RuntimeError(f"{name}: {len(lacking)} clips have no tag record in {tags_path}, e.g. {lacking[:3]}")
    with open(csv_path, newline="") as f:
        cl = {r["clip_key"]: r["base_video_id"] for r in csv.DictReader(f)}
    lacking = [k for k in keys if k not in cl]
    if lacking:
        raise RuntimeError(f"{name}: {len(lacking)} clips are not in {csv_path}, e.g. {lacking[:3]}")
    return {"name": name, "json": js, "z": z, "keys": keys, "seg": seg, "tags": tags,
            "vid": np.array([cl[k] for k in keys]),
            "inputs": {"measure_json": str(axes_json), "clip_table": str(table), "segments": str(seg_path),
                       "tags": str(tags_path), "clips_csv": str(csv_path)}}


def metric_values(S: dict, p: dict) -> tuple:
    """(per-clip values, None) for a clip-mean metric or (numerator, denominator) for a pooled agent share."""
    if p["source"] == "segments":
        return np.array([float(S["seg"][k][p["key"]]) for k in S["keys"]]), None
    if p["source"] != "clip_table":
        raise RuntimeError(f"panel {p['key']}: unknown source {p['source']!r}")
    if "pooled" in p:
        num, den = p["pooled"]
        return S["z"][num].astype(np.float64), S["z"][den].astype(np.float64)
    return S["z"][p["key"]].astype(np.float64), None


def scope_stats(S: dict, sel: np.ndarray, metrics: list) -> dict:
    """Statistics of the clips in sel; intervals resample the clusters of this scope only."""
    out = {"n_clips": int(sel.sum())}
    if not sel.any():
        out["n_clusters"] = 0
        out["metrics"] = {p["key"]: {"value": None, "note": "no clip"} for p in metrics}
        return out
    uniq, v = np.unique(S["vid"][sel], return_inverse=True)
    W = video_weights(len(uniq))
    out["n_clusters"] = int(len(uniq))
    out["metrics"] = {}
    for p in metrics:
        x, den = metric_values(S, p)
        if den is None:
            r = mean_ci(x[sel], v, len(uniq), W)
        elif den[sel].sum() <= 0:
            out["metrics"][p["key"]] = {"value": None, "note": "no agent in these clips"}
            continue
        else:
            r = ratio_ci(x[sel], den[sel], v, len(uniq), W)
        for f in ("value", "ci_lo", "ci_hi", "median", "p10", "p90"):
            if f in r:
                r[f] = round(r[f] * p["scale"], 6)
        r["scale"] = p["scale"]
        out["metrics"][p["key"]] = r
    return out


def draw(cfg: dict, data: dict, order: list, out_stem: Path) -> None:
    fc = cfg["figure"]
    scenes = cfg["match"]["scene_types"]
    panels = fc["panels"]
    plt.rcParams.update({"font.family": "serif", "font.size": fc["font_size"], "font.weight": "bold",
                         "axes.labelweight": "bold", "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "hatch.linewidth": 0.4})
    fig, axes = plt.subplots(len(panels), 1, sharex=True,
                             figsize=(fc["width_in"], fc["panel_height_in"] * len(panels)))
    axes = np.atleast_1d(axes)
    x = np.arange(len(scenes))
    bw = fc["bar_width"]
    for ax, p in zip(axes, panels):
        for i, name in enumerate(order):
            sty = fc["series"][name]
            off = (i - (len(order) - 1) / 2.0) * bw
            labelled = False                    # legend entry on the series' first drawn bar
            for j, st in enumerate(scenes):
                m = data["series"][name]["by_scene_type"][st]["metrics"][p["key"]]
                if m["value"] is None:          # no matched clip (or no agent): a dash on the baseline, no bar
                    ax.text(x[j] + off, 0, "-", ha="center", va="bottom", fontsize=fc["font_size"] * 0.8)
                    continue
                ax.bar(x[j] + off, m["value"], bw, color=sty["color"], hatch=sty["hatch"], edgecolor="black",
                       linewidth=0.4, label=None if labelled else sty["label"])
                labelled = True
                ax.errorbar(x[j] + off, m["value"], yerr=[[m["value"] - m["ci_lo"]], [m["ci_hi"] - m["value"]]],
                            color="black", lw=0.6, capsize=1.2, capthick=0.6)
        ax.set_ylabel(p["label"], fontsize=fc["font_size"])
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=fc["font_size"] * 0.9, length=2)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([fc["scene_labels"][s] for s in scenes], rotation=25, ha="right",
                             rotation_mode="anchor")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(order),
                   fontsize=fc["font_size"] * 0.9, frameon=False, handlelength=1.6, columnspacing=1.0)
    fig.align_ylabels(axes)
    fig.tight_layout(pad=0.3, h_pad=0.35)
    save_fig(fig, str(out_stem))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="configs/driving_ref.yaml")
    ap.add_argument("--series", nargs=6, action="append", required=True,
                    metavar=("NAME", "MEASURE_JSON", "CLIP_TABLE", "SEGMENTS", "TAGS", "CLIPS_CSV"),
                    help="one per series, NAME a key of figure.series; repeat for each series")
    ap.add_argument("--out-stem", type=Path, required=True, help="figure path without extension (.png + .pdf)")
    ap.add_argument("--data-out", type=Path, required=True, help="figure-data json (every bar and interval)")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    m, fc = cfg["match"], cfg["figure"]
    names = [s[0] for s in a.series]
    if sorted(names) != sorted(fc["series"]) or len(set(names)) != len(names):
        raise RuntimeError(f"--series names {names} must be the figure.series keys {list(fc['series'])}, once each")
    order = list(fc["series"])
    S = {s[0]: load_series(s[0], s[1:]) for s in a.series}
    th = {n: S[n]["json"]["thresholds"] for n in order}
    if any(th[n] != th[order[0]] for n in order):
        raise RuntimeError(f"thresholds differ between the measure runs: {th}")
    metrics = list(fc["panels"]) + list(fc["extra_metrics"])
    data = {"built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": str(a.config),
            "rule": {"scene_types": m["scene_types"], "capture_modes": m["capture_modes"],
                     "time_of_day": m["time_of_day"], "scene_type_source": "m04 tagger scene_type (tags.json)"},
            "thresholds": th[order[0]],
            "intervals": f"{100 * CI_LEVEL:.0f}% percentile intervals, whole clusters resampled ({N_BOOTSTRAP} "
                         f"resamples, seed {_DEFAULT_SEED}); cluster = clips.csv base_video_id",
            "metrics": [{k: p[k] for k in p} for p in metrics], "series": {}}
    for n in order:
        s = S[n]
        tg = [s["tags"][k] for k in s["keys"]]
        base = np.array([r["tour_type"] in m["capture_modes"] and r["time_of_day"] in m["time_of_day"] for r in tg])
        st_arr = np.array([r["scene_type"] for r in tg])
        matched = base & np.isin(st_arr, m["scene_types"])
        entry = {"label": fc["series"][n]["label"], "dataset": s["json"]["dataset"], "inputs": s["inputs"],
                 "n_clips_measured": len(s["keys"]), "all_matched": scope_stats(s, matched, metrics),
                 "by_scene_type": {st: scope_stats(s, base & (st_arr == st), metrics) for st in m["scene_types"]}}
        data["series"][n] = entry
        print(f"{n:10s} measured {len(s['keys']):6d}  matched {int(matched.sum()):6d}  " + "  ".join(
            f"{st}={entry['by_scene_type'][st]['n_clips']}" for st in m["scene_types"]))
    a.data_out.parent.mkdir(parents=True, exist_ok=True)
    a.data_out.write_text(json.dumps(data, indent=1))
    print(f"wrote {a.data_out}")
    draw(cfg, data, order, a.out_stem)


if __name__ == "__main__":
    main()
