"""Check find_axes against the true axes box on generated plots, and save a picture of the crops for one of each style."""
import numpy as np
from PIL import Image

from common import DATA, ROOT, crops, find_axes, load_ink, load_labels

d = load_labels("val").iloc[:600]
print("checked", len(d))
errs, sizes = [], []
for r in d.itertuples():
    ink = load_ink(DATA / r.path)
    left, right, top, bottom = find_axes(ink)
    tl = r.ax_left * r.W
    tr = (r.ax_left + r.ax_w) * r.W
    tt = (1 - r.ax_bottom - r.ax_h) * r.H
    tb = (1 - r.ax_bottom) * r.H
    errs.append([left - tl, right - tr, top - tt, bottom - tb])
    sizes.append([left, r.H - bottom, top])
errs, sizes = np.array(errs), np.array(sizes)
print("max |error| px (left right top bottom):", np.abs(errs).max(axis=0).round(2))
print("max left margin, bottom margin, top margin:", sizes.max(axis=0), "min:", sizes.min(axis=0))
print("offset text present:", d.y_offset_text.notna().sum(), "y_step values:", sorted(d.y_step.round(6).unique()))

panels = []
for style in ("plain", "printout", "report"):
    r = d[d["style"] == style].iloc[0]
    c, x, y, t = crops(load_ink(DATA / r.path))
    canvas = np.ones((512 + 88 + 56 + 20, 160 + 1024 + 10))
    canvas[0:56, 170:1194] = 1 - t
    canvas[66:66 + 256, 170:1194] = 1 - c
    canvas[332:332 + 88, 170:1194] = 1 - x
    canvas[0:512, 0:160] = 1 - y
    panels.append(canvas)
Image.fromarray((np.vstack(panels) * 255).astype(np.uint8)).save(ROOT / "crops_preview.png")
