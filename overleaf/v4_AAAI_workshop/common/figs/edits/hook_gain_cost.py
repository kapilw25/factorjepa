"""Page-1 hook for the ICML 2027 and Human-Centric drafts: what adapting V-JEPA 2.1 to dense street video gains and what
it costs, shown on two real test clips of the 10k set at 2B (owner pick Mon Dec 7 2026 ~5:05 AM PST: "New gains-vs-costs
hook"; the AAAI main hook's numbers came from an older evaluation and are not reused).

Row 1 (gain): the motion-class probe (Action top-1; class = optical-flow speed and dominant flow direction). On this clip
the frozen backbone answers wrong and FactorJEPA right.
Row 2 (cost): Arrow-of-Time accuracy. The frozen backbone tells the forward and the reversed copy of this clip apart;
FactorJEPA gets both wrong.

The script refuses clips that do not satisfy those conditions, recomputes both arms' means over every test clip, and
writes paired differences with a BCa interval over whole source videos (bootstrap settings from configs/pipeline.yaml).
The figure carries no numbers; the captions read them from common/numbers.tex, whose values come from --out-json.

Per-clip inputs are the eval outputs on the public HF repo anonymousML123/factorjepa-outputs, folder
outputs/poc/vjepa_2_1_vitG_2B/eval/eval_10k/: probe_action/vjepa_2_1_<arm>/{test_clip_keys,test_predictions}.npy,
encoder_temporal/vjepa_2_1_<arm>/{aot_test_clip_ids,per_clip_aot}.npy and probe_action/action_labels.json; the clips
come from data/eval_10k_local/m00d_download_subset/*.tar. Clip-key arrays are object arrays: they are read with an
unpickler that admits only numpy's array reconstruction.

USAGE (devbox, repo root; needs ffmpeg/ffprobe, numpy, scipy, Pillow):
    /workspace/.venv_tools/bin/python overleaf/v4_AAAI_workshop/common/figs/edits/hook_gain_cost.py \\
        --frozen-act <dir>/probe_action/vjepa_2_1_frozen --ours-act <dir>/probe_action/vjepa_2_1_surgical_3stage_DI_diheavy_encoder \\
        --frozen-aot <dir>/encoder_temporal/vjepa_2_1_frozen \\
        --ours-aot <dir>/encoder_temporal/vjepa_2_1_surgical_3stage_DI_diheavy_encoder \\
        --labels <dir>/probe_action/action_labels.json --pipeline-config configs/pipeline.yaml \\
        --gain-key tier1/bangalore/drive/f-52ntfv_Ns/f-52ntfv_Ns-134.mp4 --gain-mp4 <clips>/f-52ntfv_Ns-134.mp4 \\
        --cost-key tier2/thiruvananthapuram/drive/tlX3GGV9dPg/tlX3GGV9dPg-068.mp4 --cost-mp4 <clips>/tlX3GGV9dPg-068.mp4 \\
        --out-png knowledge-base/figures/hook_gain_cost.png --out-pdf knowledge-base/figures/hook_gain_cost.pdf \\
        --out-json knowledge-base/results/hook_gain_cost_2B10k.json
"""
import argparse
import io
import json
import pickle
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from numpy.lib import format as npf
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import bootstrap as scipy_bootstrap

ALLOWED_PICKLE = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                  ("numpy", "ndarray"), ("numpy", "dtype")}
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GREEN, RED, BANNER, ARROW = (60, 200, 90), (240, 80, 70), (24, 30, 48), (255, 196, 40)
GAIN_TAG, COST_TAG = (22, 130, 60), (190, 40, 40)   # tag fills; the word on the tag carries the meaning too
# What each motion-class direction word means on screen. src/m04d_motion_features.py bins the camera-compensated flow
# angle arctan2(dy, dx) into 8 bins over (-pi, pi), image y pointing down; src/utils/action_labels.py groups bins
# [0,1] [2,3] [4,5] [6,7] and names them rightward, upward, leftward, downward. Bins 2 and 3 span -pi/2 to 0, i.e. flow
# to the right and up, so each word names the quadrant below (visual audit, Mon Dec 7 2026). The figure prints the quadrant.
# The code now uses the quadrant names (owner pick, same day); label files written before keep the old words.
FLOW_QUADRANT = {"rightward": "UP-LEFT", "upward": "UP-RIGHT", "leftward": "DOWN-RIGHT", "downward": "DOWN-LEFT",
                 "up_left": "UP-LEFT", "up_right": "UP-RIGHT", "down_right": "DOWN-RIGHT", "down_left": "DOWN-LEFT"}


class ArrayOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED_PICKLE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to unpickle {module}.{name}")


def load_npy(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        version = npf.read_magic(fh)
        reader = npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0
        _, _, dtype = reader(fh)
        if dtype.hasobject:
            return np.asarray(ArrayOnly(io.BytesIO(fh.read())).load())
    return np.load(path, allow_pickle=False)


def video_of(key: str) -> str:
    parts = key.split("/")
    if not parts[-1].startswith(parts[-2] + "-"):
        raise RuntimeError(f"clip key {key} is not <...>/<video_id>/<video_id>-NNN.mp4; video clustering would be wrong")
    return parts[-2]


def per_clip_act(d: Path) -> dict:
    keys, correct = load_npy(d / "test_clip_keys.npy").tolist(), load_npy(d / "test_predictions.npy").astype(float)
    if len(keys) != len(correct):
        raise RuntimeError(f"{d}: {len(keys)} keys but {len(correct)} predictions")
    return dict(zip(keys, correct.tolist()))


def per_clip_aot(d: Path) -> dict:
    ids, score = load_npy(d / "aot_test_clip_ids.npy").tolist(), load_npy(d / "per_clip_aot.npy").astype(float)
    k = len(ids) // len(score)
    if k * len(score) != len(ids) or any(ids[i * k + j] != ids[i * k] for i in range(len(score)) for j in range(k)):
        raise RuntimeError(f"{d}: example ids are not grouped {k} per clip in clip order")
    return dict(zip(ids[::k], score.tolist()))


def paired(frozen: dict, ours: dict, n_boot: int, level: float, seed: int) -> dict:
    keys = sorted(frozen)
    if sorted(ours) != keys:
        raise RuntimeError("frozen and FactorJEPA were scored on different test clips")
    vids = np.array([video_of(k) for k in keys])
    uniq, inv = np.unique(vids, return_inverse=True)
    d = np.array([ours[k] - frozen[k] for k in keys])
    S, C = np.zeros(len(uniq)), np.zeros(len(uniq))
    np.add.at(S, inv, d)
    np.add.at(C, inv, 1.0)

    def stat(idx, axis=-1):
        idx = np.asarray(idx, dtype=np.int64)
        return S[idx].sum(axis=-1) / C[idx].sum(axis=-1)

    res = scipy_bootstrap((np.arange(len(uniq)),), statistic=stat, vectorized=True, n_resamples=n_boot,
                          confidence_level=level, method="BCa", random_state=np.random.default_rng(seed))
    lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    return {"frozen_mean": round(float(np.mean([frozen[k] for k in keys])), 6),
            "ours_mean": round(float(np.mean([ours[k] for k in keys])), 6),
            "ours_minus_frozen": round(float(d.mean()), 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6),
            "excludes_zero": bool(lo > 0 or hi < 0), "n_clips": len(keys), "n_videos": int(len(uniq)),
            "interval": f"BCa over source videos, {n_boot} resamples, level {level}, seed {seed}"}


def three_frames(mp4: Path):
    st = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=width,height,r_frame_rate", "-of", "json", str(mp4)],
                                   capture_output=True, text=True, check=True).stdout)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    if n < 3:
        raise RuntimeError(f"{mp4}: only {n} frames decoded")
    fr = np.frombuffer(raw, np.uint8)[: n * w * h * 3].reshape(n, h, w, 3)
    idx = [0, (n - 1) // 2, n - 1]
    return [Image.fromarray(fr[i].copy()) for i in idx], [i * den / num for i in idx]


def centered(d, y, parts, font, width):
    """Draw (text, colour) runs centred on one line; refuse a line wider than the figure."""
    total = sum(d.textlength(s, font=font) for s, _ in parts)
    if total > width - 20:
        raise RuntimeError(f"line {''.join(s for s, _ in parts)!r} is wider than the figure")
    x = (width - total) / 2
    for s, col in parts:
        d.text((x, y), s, font=font, fill=col)
        x += d.textlength(s, font=font)


def draw_row(frames, times, tag, tag_color, question, truth, verdicts, width):
    """Three frames side by side (GAIN or COST tag on the first, time stamps on each), then a dark banner: the question
    and its true answer, then whether each model was right. Every text is at least 68 px: 9 pt when the 1800 px figure
    prints one column (about 3.3 inches) wide. Marks are the heavy check and cross (U+2714, U+2718)."""
    gap = 10
    fw = (width - 2 * gap) // 3
    widths = [fw, fw, width - 2 * (fw + gap)]          # the last frame takes the rounding pixel
    fh = int(round(fw * frames[0].height / frames[0].width))
    font = ImageFont.truetype(FONT_BOLD, 68)
    banner_h = 200
    row = Image.new("RGB", (width, fh + banner_h), "white")
    d = ImageDraw.Draw(row)
    x = 0
    for i, (im, t, w) in enumerate(zip(frames, times, widths)):
        row.paste(im.resize((w, fh), Image.LANCZOS), (x, 0))
        label = f"{t:.1f} s"
        tw = d.textlength(label, font=font)
        d.rectangle([x, fh - 86, x + 24 + tw, fh], fill=(0, 0, 0))
        d.text((x + 12, fh - 82), label, font=font, fill="white")
        if i == 0:
            gw = d.textlength(tag, font=font)
            d.rounded_rectangle([x, 0, x + gw + 32, 86], 14, fill=tag_color)
            d.text((x + 16, 4), tag, font=font, fill="white")
        x += w + gap
    d.rectangle([0, fh, width, fh + banner_h], fill=BANNER)
    centered(d, fh + 14, [(f"{question}  true: ", "white"), (truth, ARROW)], font, width)
    parts = []
    for who, ok in verdicts:
        parts += [(f"{who}: {'right' if ok else 'wrong'} ", "white"), ("✔" if ok else "✘", GREEN if ok else RED),
                  ("    ", "white")]
    centered(d, fh + 104, parts[:-1], font, width)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("--frozen-act", "--ours-act", "--frozen-aot", "--ours-aot", "--labels", "--pipeline-config", "--gain-mp4",
              "--cost-mp4", "--out-png", "--out-pdf", "--out-json"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--gain-key", required=True)
    ap.add_argument("--cost-key", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.pipeline_config.read_text())
    n_boot, level, seed = cfg["bootstrap"]["n_iterations"], cfg["bootstrap"]["ci_level"], cfg["data_prep"]["default_seed"]
    act_f, act_o = per_clip_act(args.frozen_act), per_clip_act(args.ours_act)
    aot_f, aot_o = per_clip_aot(args.frozen_aot), per_clip_aot(args.ours_aot)
    labels = json.loads(args.labels.read_text())

    g, c = args.gain_key, args.cost_key
    if not (act_f[g] == 0 and act_o[g] == 1):
        raise RuntimeError(f"gain clip {g}: motion class frozen {act_f[g]}, FactorJEPA {act_o[g]}; need 0 and 1")
    if not (aot_f[c] == 1 and aot_o[c] == 0):
        raise RuntimeError(f"cost clip {c}: arrow of time frozen {aot_f[c]}, FactorJEPA {aot_o[c]}; need 1 and 0")
    if labels[g]["split"] != "test" or labels[c]["split"] != "test":
        raise RuntimeError("a hook clip is not in the test split")
    if Path(g).name != args.gain_mp4.name or Path(c).name != args.cost_mp4.name:
        raise RuntimeError("the mp4 files do not match the clip keys")

    speed, direction = labels[g]["class"].split("__")
    quadrant = FLOW_QUADRANT[direction]
    out = {"model": "V-JEPA 2.1 2B (vitG), 10k test set; FactorJEPA = surgical_3stage_DI_diheavy_encoder",
           "motion_class": paired(act_f, act_o, n_boot, level, seed),
           "arrow_of_time": paired(aot_f, aot_o, n_boot, level, seed),
           "gain_clip": {"key": g, "class": labels[g]["class"], "flow_quadrant_printed": quadrant, "frozen_correct": act_f[g], "ours_correct": act_o[g],
                         "frozen_aot": aot_f[g], "ours_aot": aot_o[g]},
           "cost_clip": {"key": c, "class": labels[c]["class"], "frozen_aot": aot_f[c], "ours_aot": aot_o[c],
                         "frozen_correct": act_f[c], "ours_correct": act_o[c]},
           "candidates": {"gain": sum(1 for k in act_f if act_f[k] == 0 and act_o[k] == 1),
                          "cost": sum(1 for k in aot_f if aot_f[k] == 1 and aot_o[k] == 0)}}
    args.out_json.write_text(json.dumps(out, indent=1) + "\n")

    width = 1800
    fr1, t1 = three_frames(args.gain_mp4)
    fr2, t2 = three_frames(args.cost_mp4)
    row1 = draw_row(fr1, t1, "GAIN", GAIN_TAG, "Motion class?", f"{speed.upper()}, {quadrant}",
                    [("frozen", False), ("FactorJEPA", True)], width)
    row2 = draw_row(fr2, t2, "COST", COST_TAG, "Played forward?", "YES", [("frozen", True), ("FactorJEPA", False)], width)
    sep = 26
    fig = Image.new("RGB", (width, row1.height + sep + row2.height), "white")
    fig.paste(row1, (0, 0))
    fig.paste(row2, (0, row1.height + sep))
    fig.save(args.out_png, dpi=(600, 600))
    # PDF through matplotlib so the raster is stored losslessly (Pillow writes RGB pages as JPEG)
    dpi = 600
    pf = plt.figure(figsize=(fig.width / dpi, fig.height / dpi), dpi=dpi)
    pf.figimage(np.asarray(fig), xo=0, yo=0, origin="upper")
    pf.savefig(args.out_pdf, dpi=dpi)
    plt.close(pf)
    print(json.dumps({k: out[k] for k in ("motion_class", "arrow_of_time")}, indent=1))
    print(f"wrote {args.out_png} {fig.size}, {args.out_pdf}, {args.out_json}")


if __name__ == "__main__":
    main()
