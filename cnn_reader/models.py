"""The two CNN readers and how their outputs become benchmark values.

E2ENet reads the whole picture straight into values.
StructNet has one small CNN per region of the plot; the values follow from its readings by formula (decode_struct).
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from common import RATE, type_from_logic

T_CENTER, T_SCALE = 180.0, 120.0  # E2E temperatures: event temperatures span 60-300 °C
LOG_DH_CENTER = 1.0               # E2E log10 ΔH, J/g
LOG_AREA_CENTER = -1.0            # log10 of the area as a fraction of the axes box
BLANK = 10                        # digit class for "no digit here" (leading blanks of a tick label)
Y_STEPS = np.array([m * 10.0 ** n for n in range(-5, 3) for m in (1, 2, 2.5, 5)])  # Matplotlib's tick steps
N_POS = 256                       # positions along the x axis in the curve reader's heatmaps


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.skip(x) + self.b2(self.c2(y)))


class Res1D(nn.Module):
    def __init__(self, c, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation, bias=False), nn.BatchNorm1d(c), nn.ReLU(),
            nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation, bias=False), nn.BatchNorm1d(c))

    def forward(self, x):
        return F.relu(x + self.net(x))


def stem(c):
    return nn.Sequential(nn.Conv2d(1, c, 7, 2, 3, bias=False), nn.BatchNorm2d(c), nn.ReLU())


class E2ENet(nn.Module):
    """Whole picture (1 x 400 x 640) -> event type and all values. Flattening keeps where things are in the picture."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            stem(32), ResBlock(32, 32), ResBlock(32, 64, 2), ResBlock(64, 64), ResBlock(64, 128, 2), ResBlock(128, 128),
            ResBlock(128, 256, 2), ResBlock(256, 256), ResBlock(256, 384, 2), ResBlock(384, 384),
            nn.Conv2d(384, 32, 1), nn.ReLU(), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32 * 13 * 20, 1024), nn.ReLU(), nn.Dropout(0.1), nn.Linear(1024, 7))

    def forward(self, batch):
        o = self.head(self.features(batch["image"]))
        return {"type": o[:, :3], "onset": o[:, 3], "peak": o[:, 4], "log_dH": o[:, 5], "tg": o[:, 6]}


class CurveNet(nn.Module):
    """Plot area -> where the event is along x, its area, its shape and which way it goes on the picture."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            stem(32), ResBlock(32, 64, 2), ResBlock(64, 64), ResBlock(64, 96, (2, 1)), ResBlock(96, 128, (2, 1)),
            ResBlock(128, 160, (2, 1)), ResBlock(160, 160, (2, 1)))  # 4 rows x 256 columns remain
        self.to1d = nn.Sequential(nn.Conv1d(160 * 4, 256, 1, bias=False), nn.BatchNorm1d(256), nn.ReLU())
        self.res = nn.Sequential(*[Res1D(256, d) for d in (1, 2, 4, 8, 16, 32)])
        self.heat = nn.Conv1d(256, 3, 1)
        self.pool = nn.AdaptiveAvgPool1d(32)
        self.head = nn.Sequential(nn.Linear(256 * 32, 512), nn.ReLU(), nn.Linear(512, 3))
        self.register_buffer("pos", (torch.arange(N_POS) + 0.5) / N_POS)

    def forward(self, x):
        z = self.conv(x)
        z = self.res(self.to1d(z.flatten(1, 2)))
        # Soft-argmax readout, as in Schmidt et al. 2019: a distribution over positions, then its mean.
        frac = (F.softmax(self.heat(z), dim=2) * self.pos).sum(dim=2)
        g = self.head(self.pool(z).flatten(1))
        return {"onset_frac": frac[:, 0], "peak_frac": frac[:, 1], "tg_frac": frac[:, 2],
                "log_area": g[:, 0], "is_step": g[:, 1], "visual_up": g[:, 2]}


def strip_net(grid, n_out):
    """A small CNN for a strip of text and tick marks. The grid keeps where each label sits."""
    return nn.Sequential(
        stem(32), ResBlock(32, 64, 2), ResBlock(64, 96, 2), ResBlock(96, 128, 2), nn.AdaptiveAvgPool2d(grid),
        nn.Conv2d(128, 16, 1), nn.ReLU(), nn.Flatten(), nn.Linear(16 * grid[0] * grid[1], 512), nn.ReLU(),
        nn.Linear(512, n_out))


class StructNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.curve = CurveNet()
        self.x = strip_net((6, 64), 2 * 3 * 11 + 2 + 1)      # left and right tick: 3 digits; their positions; is K
        self.y = strip_net((32, 10), len(Y_STEPS) + 1 + 2)   # tick step; tick spacing; exo down, W/g
        self.title = strip_net((4, 64), 4 * 10)              # mass digits: tens, units, tenths, hundredths

    def forward(self, batch):
        out = self.curve(batch["curve"])
        x = self.x(batch["xstrip"])
        out["x_digits"] = x[:, :66].view(-1, 2, 3, 11)
        out["x_fracs"] = x[:, 66:68]
        out["is_K"] = x[:, 68]
        y = self.y(batch["ystrip"])
        n = len(Y_STEPS)
        out["y_step"] = y[:, :n]
        out["log_spacing"] = y[:, n]
        out["exo_down"] = y[:, n + 1]
        out["is_Wg"] = y[:, n + 2]
        out["mass_digits"] = self.title(batch["title"]).view(-1, 4, 10)
        return out


def digits_of(value):
    """Tick value 0..999 as 3 digit classes, with blanks in front: 20 -> [BLANK, 2, 0]."""
    v = int(round(value))
    if not 0 <= v <= 999:
        raise ValueError(f"tick value out of range: {value}")
    d = [v // 100, v // 10 % 10, v % 10]
    if d[0] == 0:
        d[0] = BLANK
        if d[1] == 0:
            d[1] = BLANK
    return d


def value_of(d):
    """Inverse of digits_of, for arrays of shape (..., 3). A blank counts as 0."""
    d = np.where(d == BLANK, 0, d)
    return d[..., 0] * 100 + d[..., 1] * 10 + d[..., 2]


def struct_targets(r):
    """Reader targets from one row of labels: what each CNN should read off the plot."""
    step = r.x_step
    left = np.ceil(r.xlim0 / step - 1e-9) * step
    right = np.floor(r.xlim1 / step + 1e-9) * step
    i_step = int(np.argmin(np.abs(np.log(Y_STEPS / r.y_step))))
    if not np.isclose(Y_STEPS[i_step], r.y_step, rtol=1e-6):
        raise ValueError(f"tick step {r.y_step} is not in Y_STEPS")
    cents = int(round(r.mass_mg * 100))
    return {
        "x_digits": np.array([digits_of(left), digits_of(right)], dtype=np.int64),
        "x_fracs": np.array([(left - r.xlim0) / r.xspan, (right - r.xlim0) / r.xspan], dtype=np.float32),
        "is_K": float(r.is_K), "is_Wg": float(r.is_K), "exo_down": float(r.exo_down),
        "y_step": i_step, "log_spacing": float(np.log10(r.y_step / r.yspan)),
        "mass_digits": np.array([cents // 1000, cents // 100 % 10, cents // 10 % 10, cents % 10], dtype=np.int64),
        "is_step": float(r.is_step), "visual_up": float(r.visual_up),
        "onset_frac": float(np.nan_to_num(r.onset_frac)), "peak_frac": float(np.nan_to_num(r.peak_frac)),
        "tg_frac": float(np.nan_to_num(r.tg_frac)),
        "log_area": float(np.log10(r.area_frac)) if r.is_step == 0 else 0.0,
    }


def e2e_targets(r):
    return {"type_id": int(r.type_id), "is_step": float(r.is_step),
            "onset": float(np.nan_to_num((r.onset_C - T_CENTER) / T_SCALE)),
            "peak": float(np.nan_to_num((r.peak_C - T_CENTER) / T_SCALE)),
            "tg": float(np.nan_to_num((r.tg_C - T_CENTER) / T_SCALE)),
            "log_dH": float(np.log10(r.dH)) - LOG_DH_CENTER if r.is_step == 0 else 0.0}


def huber(pred, target, scale, mask=None):
    """Huber loss on an error measured in units that make 1 a borderline miss (see the scales at the calls)."""
    loss = F.smooth_l1_loss(pred * scale, target * scale, reduction="none")
    if mask is None:
        return loss.mean()
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def struct_loss(o, t):
    peak = 1 - t["is_step"]
    bce = F.binary_cross_entropy_with_logits
    terms = {
        # 110 turns an axes fraction into K. 25: 10 % of area is about 0.04 decades.
        "peak": huber(o["peak_frac"], t["peak_frac"], 110, peak),
        "onset": huber(o["onset_frac"], t["onset_frac"], 110, peak),
        "tg": huber(o["tg_frac"], t["tg_frac"], 110, t["is_step"]),
        "area": huber(o["log_area"] + LOG_AREA_CENTER, t["log_area"], 25, peak),
        "shape": bce(o["is_step"], t["is_step"]) + bce(o["visual_up"], t["visual_up"]),
        "x_digits": F.cross_entropy(o["x_digits"].reshape(-1, 11), t["x_digits"].reshape(-1)),
        "x_fracs": huber(o["x_fracs"], t["x_fracs"], 110),
        "labels": bce(o["is_K"], t["is_K"]) + bce(o["exo_down"], t["exo_down"]) + bce(o["is_Wg"], t["is_Wg"]),
        "y_step": F.cross_entropy(o["y_step"], t["y_step"]),
        "spacing": huber(o["log_spacing"], t["log_spacing"], 100),
        "mass": F.cross_entropy(o["mass_digits"].reshape(-1, 10), t["mass_digits"].reshape(-1)),
    }
    return sum(terms.values()), terms


def e2e_loss(o, t):
    peak = 1 - t["is_step"]
    terms = {
        "type": F.cross_entropy(o["type"], t["type_id"]),
        "peak": huber(o["peak"], t["peak"], T_SCALE, peak),
        "onset": huber(o["onset"], t["onset"], T_SCALE, peak),
        "tg": huber(o["tg"], t["tg"], T_SCALE, t["is_step"]),
        "area": huber(o["log_dH"], t["log_dH"], 25, peak),
    }
    return sum(terms.values()), terms


def decode_struct(o):
    """Benchmark values from StructNet's readings, as numpy arrays of the same names (digits as class ids).

    Temperature axis: two read ticks fix the line T(frac). Heat-flow axis: step / spacing gives its span.
    ΔH = area fraction x x span x y span / rate, and per mg when the axis is in mW (W/g x mg = mW).
    """
    left, right = value_of(o["x_digits"][:, 0]), value_of(o["x_digits"][:, 1])
    f_left, f_right = o["x_fracs"][:, 0], o["x_fracs"][:, 1]
    xspan = (right - left) / np.maximum(f_right - f_left, 0.1)
    xlim0 = left - f_left * xspan
    to_C = 273.15 * (o["is_K"] > 0)
    yspan = Y_STEPS[o["y_step"]] / 10.0 ** o["log_spacing"]
    d = o["mass_digits"]
    mass = d[:, 0] * 10 + d[:, 1] + d[:, 2] / 10 + d[:, 3] / 100
    area = 10.0 ** (o["log_area"] + LOG_AREA_CENTER) * xspan * yspan
    dH = area / np.where(o["is_Wg"] > 0, 1.0, np.maximum(mass, 0.01)) / RATE
    return pd.DataFrame({
        "type_id": type_from_logic(o["is_step"] > 0, o["visual_up"] > 0, o["exo_down"] > 0),
        "onset_C": xlim0 + o["onset_frac"] * xspan - to_C,
        "peak_C": xlim0 + o["peak_frac"] * xspan - to_C,
        "tg_C": xlim0 + o["tg_frac"] * xspan - to_C,
        "dH": dH, "xlim0": xlim0, "xspan": xspan, "yspan": yspan, "mass_mg": mass})


def decode_e2e(o):
    return pd.DataFrame({
        "type_id": o["type"].argmax(axis=1),
        "onset_C": o["onset"] * T_SCALE + T_CENTER, "peak_C": o["peak"] * T_SCALE + T_CENTER,
        "tg_C": o["tg"] * T_SCALE + T_CENTER, "dH": 10.0 ** (o["log_dH"] + LOG_DH_CENTER)})


MODELS = {"e2e": (E2ENet, e2e_loss, decode_e2e, e2e_targets),
          "struct": (StructNet, struct_loss, decode_struct, struct_targets)}


def to_numpy_readings(o):
    """Network output to the plain arrays decode_* expects: class ids instead of logits, where a head has classes."""
    out = {}
    for k, v in o.items():
        if k in ("x_digits", "mass_digits", "y_step"):
            v = v.argmax(dim=-1)
        out[k] = v.detach().float().cpu().numpy() if v.is_floating_point() else v.detach().cpu().numpy()
    return out
