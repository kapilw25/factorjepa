"""Figure 3, step 4 after forest_tick_gap_and_nicks.py: drop the 'x' suffix from the 13 value labels ("43.3x" -> "43.3"),
because the suffix reads as 43-fold while the values are widths of the paired 95% interval (the caption says so).
Owner pick Sat Nov 28 2026 ~9 PM PST (reviewer audit): change only the label suffix.

Same method as forest_numbers_9pt.py, on the current 1842x2372 image (45 blank rows were cropped there, so every y
coordinate of that script is shifted by -45 here): the figure is a pdftoppm 600-dpi raster of a matplotlib PDF (serif
bold, values 8.7 pt after the 9 pt swap). Each OLD label is rendered at 10x10 sub-pixel phases and located by template
matching; it is replaced only if that render reproduces the figure's pixels (max abs diff <= TOL). The NEW label is
rendered at the SAME anchor, alignment and phase, as the plot script (src/utils/tmp/fig6_forest_3panel.py, f"{v:.1f}")
would place it, and composited over the exact background (solid bar colour, or white plus the flat grey gridlines).
usage: python -I forest_drop_times.py <in.png> <out.png> <workdir>
"""
import os, subprocess, sys
import numpy as np
os.environ["MPLCONFIGDIR"] = os.environ["TMPDIR"]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from PIL import Image

src, out, wd = sys.argv[1], sys.argv[2], sys.argv[3]
PT, TOL, DY = 8.7, 3, -45                                          # DY: the top crop made by forest_numbers_9pt.py
img = np.asarray(Image.open(src).convert("RGB")).astype(np.float64)
H, W, _ = img.shape
assert (W, H) == (1842, 2372), f"unexpected image size {W}x{H}"
res = img.copy()
plt.rcParams.update({"font.family": "serif", "font.weight": "bold"})
S = 600 / 72.0

def cov_render(text, pt, ha, va, dx, dy):
    """Coverage (0..1) of `text` rendered black on white, anchor at canvas px (1200+dx, 300+dy) from top-left."""
    fig = plt.figure(figsize=(4.0, 1.0))
    fig.text((2.0 * 72 + dx / S) / (4.0 * 72), 1 - (0.5 * 72 + dy / S) / (1.0 * 72), text, fontsize=pt, ha=ha, va=va)
    pdf = os.path.join(wd, "n.pdf"); fig.savefig(pdf); plt.close(fig)
    subprocess.run(["pdftoppm", "-r", "600", "-gray", "-singlefile", "-png", pdf, os.path.join(wd, "n")], check=True)
    a = np.asarray(Image.open(os.path.join(wd, "n.png")).convert("L")).astype(np.float64)
    return (255.0 - a) / 255.0

def ink(c):
    ys, xs = np.where(c > 0)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

VCOLS = [(799, 805), (971, 976), (1143, 1148), (1697, 1702)]      # flat grey-245 vertical gridlines (x, inclusive)
HROWS = {996 + DY: (993 + DY, 999 + DY), 1145 + DY: (1142 + DY, 1148 + DY), 1294 + DY: (1291 + DY, 1297 + DY)}

def bg_outside(y0, y1, x0, x1, hrow):
    b = np.full((y1 - y0, x1 - x0, 3), 255.0)
    for a, c in VCOLS:
        lo, hi = max(a, x0), min(c + 1, x1)
        if lo < hi: b[:, lo - x0:hi - x0] = 245.0
    r0, r1 = hrow
    lo, hi = max(r0, y0), min(r1 + 1, y1)
    if lo < hi:
        b[lo - y0:hi - y0] = 242.0
        for a, c in VCOLS:
            xl, xh = max(a, x0), min(c + 1, x1)
            if xl < xh: b[lo - y0:hi - y0, xl - x0:xh - x0] = XVAL
    return b

XVAL = float(img[996 + DY, 973, 0])
assert img[996 + DY, 973].std() == 0 and img[401 + DY, 1000, 0] == 242 and img[480 + DY, 973, 0] == 245, "gridline model off"

CENTRES = [401 + DY + round(k * 148.8) for k in range(13)]
GREEN, AMBER, RED = (46, 125, 50), (249, 168, 37), (176, 44, 44)
VALUES = [("43.3×", GREEN), ("33.2×", GREEN), ("20.0×", GREEN), ("13.9×", GREEN), ("1.0×", AMBER), ("-0.1×", RED),
          ("-0.6×", RED), ("-8.3×", RED), ("-9.9×", RED), ("-12.1×", RED), ("-14.5×", RED), ("-18.1×", RED), ("-146.5×", RED)]
items = []
for (txt, bar), cy in zip(VALUES, CENTRES):
    v = float(txt.rstrip("×"))
    inside = abs(v) >= 2.0
    ha = ("left" if v < 0 else "right") if inside else ("left" if v >= 0 else "right")
    items.append(dict(text=txt, new=txt.rstrip("×"), ha=ha, win=(cy - 70, cy + 70, 772, 1822),
                      kind="in" if inside else "out", bar=np.array(bar, float), color=255.0 if inside else 26.0,
                      hrow=HROWS.get(cy)))

def observed_cov(it, y0, y1, x0, x1):
    p = img[y0:y1, x0:x1]
    if it["kind"] == "in":
        ch = int(np.argmax(np.abs(255.0 - it["bar"])))
        return (p[..., ch] - it["bar"][ch]) / (255.0 - it["bar"][ch])
    b = bg_outside(y0, y1, x0, x1, it["hrow"])
    return (b[..., 0] - p[..., 0]) / (b[..., 0] - it["color"])

report, boxes = [], []
for it in items:
    y0, y1, x0, x1 = it["win"]
    obs = np.clip(observed_cov(it, y0, y1, x0, x1), 0, 1).astype(np.float32)
    best = None
    for dx in np.arange(0, 1.0, 0.1):
        for dy in np.arange(0, 1.0, 0.1):
            c = cov_render(it["text"], PT, it["ha"], "center", dx, dy)
            a0, a1, b0, b1 = ink(c)
            r = cv2.matchTemplate(obs, c[a0:a1, b0:b1].astype(np.float32), cv2.TM_SQDIFF)
            mn, _, loc, _ = cv2.minMaxLoc(r)
            if best is None or mn < best[0]:
                best = (mn, dx, dy, (y0 + loc[1] - a0, x0 + loc[0] - b0))
    mn, dx, dy, (ty, tx) = best
    old = cov_render(it["text"], PT, it["ha"], "center", dx, dy)
    new = cov_render(it["new"], PT, it["ha"], "center", dx, dy)
    a0, a1, b0, b1 = ink(old); n0, n1, m0, m1 = ink(new)
    Y0, Y1, X0, X1 = min(a0, n0) + ty - 2, max(a1, n1) + ty + 2, min(b0, m0) + tx - 2, max(b1, m1) + tx + 2
    bg = (np.broadcast_to(it["bar"], (Y1 - Y0, X1 - X0, 3)).copy() if it["kind"] == "in"
          else bg_outside(Y0, Y1, X0, X1, it["hrow"]))
    oc, nc = old[Y0 - ty:Y1 - ty, X0 - tx:X1 - tx, None], new[Y0 - ty:Y1 - ty, X0 - tx:X1 - tx, None]
    err = np.abs(np.rint(oc * it["color"] + (1 - oc) * bg) - img[Y0:Y1, X0:X1]).max()
    if err > TOL:
        sys.exit(f"FATAL: old '{it['text']}' does not reproduce the figure (max diff {err:.0f} > {TOL}); nothing written")
    assert (nc[..., 0] > 0).sum() < (oc[..., 0] > 0).sum(), f"{it['text']}: new label not smaller than old"
    res[Y0:Y1, X0:X1] = nc * it["color"] + (1 - nc) * bg
    boxes.append((Y0, Y1, X0, X1))
    report.append(f"{it['text']:>8s} -> {it['new']:>6s} {it['kind']:3s} ha={it['ha']:5s} phase ({dx:.1f},{dy:.1f}) "
                  f"old-reproduction max diff {err:.0f}; box y {Y0}-{Y1} x {X0}-{X1}")

final = np.rint(res).astype(np.uint8)
changed = np.abs(final.astype(int) - img.astype(int)).sum(-1) > 0
inside = np.zeros_like(changed)
for Y0, Y1, X0, X1 in boxes:
    inside[Y0:Y1, X0:X1] = True
assert not (changed & ~inside).any(), "pixels changed outside the label boxes"
Image.fromarray(final).save(out, dpi=(600, 600), optimize=True)
print("\n".join(report))
print(f"changed px: {int(changed.sum())}, all inside the 13 label boxes; out {W}x{H}")
