"""Does rendering here give the same pixels as the benchmark's committed PNGs? Uses dev curves only."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent / "dsc-read-bench"
sys.path.insert(0, str(REPO))
import render  # noqa: E402
from generator import make_curve  # noqa: E402

for p in sorted((REPO / "data/dev").glob("dev_*.meta.json")):
    m = json.loads(p.read_text(encoding="utf-8"))
    c = make_curve(m["noise"], m["baseline"], m["event"], m["seed"])
    T, y, tl, yl = render.convert(c, m["convention"], m["units"], m["sample_mass_mg"])
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.png"
        render.draw(T, y, tl, yl, m["convention"], m["style"],
                    f"Sample mass {m['sample_mass_mg']} mg, heating rate 10 K/min", out)
        a = np.asarray(Image.open(out).convert("RGB"), dtype=int)
    b = np.asarray(Image.open(REPO / "data/dev" / f"{m['name']}.png").convert("RGB"), dtype=int)
    same = a.shape == b.shape
    d = np.abs(a - b) if same else None
    print(m["name"], m["style"], a.shape, b.shape,
          f"differing px {(d.max(axis=2) > 0).mean():.5f} max diff {d.max()}" if same else "SIZE DIFFERS")
