"""Taller-frame variant of the page-1 hook for the Continual draft (owner Tue Dec 8 2026 ~3:55 AM PST: "increase vertical
height of each video frame; currently videos are hardly visible"). Re-cuts the finished hook_gain_cost.png written by
hook_gain_cost.py: each row keeps its first and last frame (the middle one is dropped), each enlarged to half the figure
width, and keeps its banner unchanged. No data are recomputed; the numbers stay those of hook_gain_cost_2B10k.json.
Geometry is read from the source raster (3 frames per row, gap and banner as hook_gain_cost.py draws them, passed by CLI).

USAGE (devbox, repo root):
    /workspace/cita_ecliptica/venv_CITA/bin/python -I overleaf/v4_AAAI_workshop/common/figs/edits/hook_tall.py \\
        --src knowledge-base/figures/hook_gain_cost.png --out knowledge-base/figures/hook_gain_cost_tall.png \\
        --gap 10 --banner 200 --row-sep 26
"""
import argparse
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gap", type=int, required=True, help="pixels between frames in the source (hook_gain_cost.py: 10)")
    ap.add_argument("--banner", type=int, required=True, help="banner height under each frame row (hook_gain_cost.py: 200)")
    ap.add_argument("--row-sep", type=int, required=True, help="white band between the two rows (hook_gain_cost.py: 26)")
    a = ap.parse_args()
    src = Image.open(a.src).convert("RGB")
    W, H = src.size
    fh = (H - a.row_sep) // 2 - a.banner
    if 2 * (fh + a.banner) + a.row_sep != H:
        raise RuntimeError(f"source height {H} does not match 2 rows of frame + banner {a.banner} + separator {a.row_sep}")
    fw = (W - 2 * a.gap) // 3
    xs = [0, fw + a.gap, 2 * (fw + a.gap)]
    nw = (W - a.gap) // 2
    nh = int(round(nw * fh / fw))
    out = Image.new("RGB", (W, 2 * (nh + a.banner) + a.row_sep), "white")
    for r in range(2):
        y0 = r * (fh + a.banner + a.row_sep)
        oy = r * (nh + a.banner + a.row_sep)
        first = src.crop((xs[0], y0, xs[0] + fw, y0 + fh)).resize((nw, nh), Image.LANCZOS)
        last = src.crop((xs[2], y0, W, y0 + fh)).resize((W - nw - a.gap, nh), Image.LANCZOS)
        out.paste(first, (0, oy))
        out.paste(last, (nw + a.gap, oy))
        out.paste(src.crop((0, y0 + fh, W, y0 + fh + a.banner)), (0, oy + nh))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.save(a.out)
    print(f"wrote {a.out} {out.size}: frames {fw}x{fh} -> {nw}x{nh}")


if __name__ == "__main__":
    main()
