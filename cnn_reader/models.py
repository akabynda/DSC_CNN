"""The two CNN readers and how their outputs become benchmark values.

StructNet finds what is drawn: event positions and area as fractions of the axes box, shape and way up, and where the
first and last labeled ticks sit. What is written on the plot comes from the VLM's readings (common.ORACLE_COLUMNS),
and common.values combines the two.
DirectNet finds the same things on the whole picture, as fractions of the picture, without an axes box or a mask.
E2ENet is the reference that reads everything itself: the whole picture straight into values.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from common import values

T_CENTER, T_SCALE = 180.0, 120.0  # E2E temperatures: event temperatures span 60-300 °C
LOG_DH_CENTER = 1.0               # E2E log10 ΔH, J/g
LOG_AREA_CENTER = -1.0            # log10 of the area as a fraction of the axes box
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
    """A small CNN for an axis strip. The grid keeps where each tick sits."""
    return nn.Sequential(
        stem(32), ResBlock(32, 64, 2), ResBlock(64, 96, 2), ResBlock(96, 128, 2), nn.AdaptiveAvgPool2d(grid),
        nn.Conv2d(128, 16, 1), nn.ReLU(), nn.Flatten(), nn.Linear(16 * grid[0] * grid[1], 512), nn.ReLU(),
        nn.Linear(512, n_out))


class StructNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.curve = CurveNet()
        self.x = strip_net((6, 64), 2)   # f_a, f_b
        self.y = strip_net((32, 10), 2)  # g_a, g_b

    def forward(self, batch):
        out = self.curve(batch["curve"])
        out["x_ticks"] = self.x(batch["xstrip"])
        out["y_ticks"] = self.y(batch["ystrip"])
        return out


def attend(w, f):
    """Pool features f (b, c, a, l) with attention w (b, h, a, l) summing to 1 along a.
    Returns the pooled features (b, h, c, l), and each head's mean position and spread along a, in 0..1 (b, h, l)."""
    pos = ((torch.arange(f.shape[2], device=f.device) + 0.5) / f.shape[2]).view(1, 1, -1, 1)
    center = (w * pos).sum(dim=2)
    spread = ((w * pos**2).sum(dim=2) - center**2).clamp(min=1e-6).sqrt()
    return torch.einsum("bhal,bcal->bhcl", w, f), center, spread


class Project(nn.Module):
    """Collapse a feature map to one row per position along the last axis, with learned attention across the other.

    Attention stands in for a curve mask, and it is learned from the final targets alone. Its mean position and
    spread across the collapsed axis go along, so the 1D layers can see how high the curve runs in each column.
    """

    def __init__(self, channels, heads, out):
        super().__init__()
        self.score = nn.Conv2d(channels, heads, 1)
        self.to1d = nn.Sequential(nn.Conv1d(heads * (channels + 2), out, 1, bias=False), nn.BatchNorm1d(out), nn.ReLU())

    def forward(self, f):
        pooled, center, spread = attend(F.softmax(self.score(f), dim=2), f)
        return self.to1d(torch.cat([pooled.flatten(1, 2), center, spread], dim=1))


class DirectNet(nn.Module):
    """Whole picture (1 x 384 x 640) -> fractions of the picture, shape and way up.

    The convolutions and the soft-argmax use the same weights at every position, so a layout shift is not new to them.
    """

    def __init__(self):
        super().__init__()
        self.e1 = nn.Sequential(stem(32), ResBlock(32, 48, 2), ResBlock(48, 48))        # 1/4
        self.e2 = nn.Sequential(ResBlock(48, 96, 2), ResBlock(96, 96))                  # 1/8
        self.e3 = nn.Sequential(ResBlock(96, 192, 2), ResBlock(192, 192))               # 1/16
        self.e4 = nn.Sequential(ResBlock(192, 256, 2), ResBlock(256, 256))              # 1/32
        self.d3 = ResBlock(256 + 192, 128)
        self.d2 = ResBlock(128 + 96, 96)
        self.d1 = nn.Sequential(ResBlock(96 + 48, 64), ResBlock(64, 64))
        self.project_x = Project(64, 4, 192)  # one row per column
        self.project_y = Project(64, 4, 192)  # one row per image row
        self.res_x = nn.Sequential(*[Res1D(192, d) for d in (1, 2, 4, 8, 16)])
        self.res_y = nn.Sequential(*[Res1D(192, d) for d in (1, 2, 4, 8)])
        self.heat_x = nn.Conv1d(192, 5, 1)  # onset, peak, Tg, tick a, tick b
        self.heat_y = nn.Conv1d(192, 2, 1)  # tick a, tick b
        self.pool_x, self.pool_y = nn.AdaptiveAvgPool1d(32), nn.AdaptiveAvgPool1d(16)
        self.head = nn.Sequential(nn.Linear(192 * 48, 512), nn.ReLU(), nn.Linear(512, 3))

    def forward(self, batch):
        e1 = self.e1(batch["image"])
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        up = lambda a, b: F.interpolate(a, size=b.shape[2:], mode="bilinear", align_corners=False)  # noqa: E731
        f = self.d3(torch.cat([up(self.e4(e3), e3), e3], dim=1))
        f = self.d2(torch.cat([up(f, e2), e2], dim=1))
        f = self.d1(torch.cat([up(f, e1), e1], dim=1))
        zx = self.res_x(self.project_x(f))
        zy = self.res_y(self.project_y(f.transpose(2, 3)))
        n_x, n_y = zx.shape[2], zy.shape[2]
        pos_x = (torch.arange(n_x, device=zx.device) + 0.5) / n_x
        pos_y = 1 - (torch.arange(n_y, device=zy.device) + 0.5) / n_y  # y counts from the bottom, rows from the top
        fx = (F.softmax(self.heat_x(zx), dim=2) * pos_x).sum(dim=2)
        fy = (F.softmax(self.heat_y(zy), dim=2) * pos_y).sum(dim=2)
        g = self.head(torch.cat([self.pool_x(zx).flatten(1), self.pool_y(zy).flatten(1)], dim=1))
        return {"onset_frac": fx[:, 0], "peak_frac": fx[:, 1], "tg_frac": fx[:, 2], "x_ticks": fx[:, 3:5], "y_ticks": fy,
                "log_area": g[:, 0], "is_step": g[:, 1], "visual_up": g[:, 2]}


def struct_targets(r):
    """StructNet's targets from one row of labels."""
    return {
        "x_ticks": np.array([r.f_a, r.f_b], dtype=np.float32), "y_ticks": np.array([r.g_a, r.g_b], dtype=np.float32),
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
        # 110 turns a fraction of the box into K. 25: 10 % of area is about 0.04 decades.
        # 100 on y: 1 % of the box between the two ticks moves the axis span by about 1 %.
        "peak": huber(o["peak_frac"], t["peak_frac"], 110, peak),
        "onset": huber(o["onset_frac"], t["onset_frac"], 110, peak),
        "tg": huber(o["tg_frac"], t["tg_frac"], 110, t["is_step"]),
        "area": huber(o["log_area"] + LOG_AREA_CENTER, t["log_area"], 25, peak),
        "shape": bce(o["is_step"], t["is_step"]) + bce(o["visual_up"], t["visual_up"]),
        "x_ticks": huber(o["x_ticks"], t["x_ticks"], 110),
        "y_ticks": huber(o["y_ticks"], t["y_ticks"], 100),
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


def decode_struct(o, oracle):
    """Benchmark values from StructNet's outputs and the VLM's readings of the same plots, row by row."""
    geometry = pd.DataFrame({
        "onset_frac": o["onset_frac"], "peak_frac": o["peak_frac"], "tg_frac": o["tg_frac"],
        "area_frac": 10.0 ** (o["log_area"].astype(np.float64) + LOG_AREA_CENTER),
        "is_step": o["is_step"] > 0, "visual_up": o["visual_up"] > 0,
        "f_a": o["x_ticks"][:, 0], "f_b": o["x_ticks"][:, 1], "g_a": o["y_ticks"][:, 0], "g_b": o["y_ticks"][:, 1]})
    return pd.concat([values(geometry, oracle), geometry], axis=1)


def decode_e2e(o, oracle=None):
    """E2ENet reads everything itself, so it takes nothing from the VLM."""
    return pd.DataFrame({
        "type_id": o["type"].argmax(axis=1),
        "onset_C": o["onset"] * T_SCALE + T_CENTER, "peak_C": o["peak"] * T_SCALE + T_CENTER,
        "tg_C": o["tg"] * T_SCALE + T_CENTER, "dH": 10.0 ** (o["log_dH"] + LOG_DH_CENTER)})


MODELS = {"e2e": (E2ENet, e2e_loss, decode_e2e, e2e_targets),
          "struct": (StructNet, struct_loss, decode_struct, struct_targets),
          "direct": (DirectNet, struct_loss, decode_struct, struct_targets)}


def to_numpy_readings(o):
    """Network output as plain float32 arrays."""
    return {k: v.detach().float().cpu().numpy() for k, v in o.items()}
