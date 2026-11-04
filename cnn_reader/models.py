"""The two CNN readers and how their outputs become benchmark values.

StructNet finds what is drawn: event positions and area as fractions of the axes box, shape and way up, and where the
first and last labeled ticks sit. What is written on the plot comes from the VLM's readings (common.ORACLE_COLUMNS),
and common.values combines the two.
DirectNet finds the same things on the whole picture, as fractions of the picture, without an axes box or a mask.
SetNet does that for up to MAX_CURVES curves at once, in no set order, and says how many there are.
E2ENet is the reference that reads everything itself: the whole picture straight into values.
"""
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from common import MAX_CURVES, values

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


def stem(c, cin=1):
    return nn.Sequential(nn.Conv2d(cin, c, 7, 2, 3, bias=False), nn.BatchNorm2d(c), nn.ReLU())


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

    def __init__(self, cin=1, heads=4, width=192):
        super().__init__()
        self.e1 = nn.Sequential(stem(32, cin), ResBlock(32, 48, 2), ResBlock(48, 48))   # 1/4
        self.e2 = nn.Sequential(ResBlock(48, 96, 2), ResBlock(96, 96))                  # 1/8
        self.e3 = nn.Sequential(ResBlock(96, 192, 2), ResBlock(192, 192))               # 1/16
        self.e4 = nn.Sequential(ResBlock(192, 256, 2), ResBlock(256, 256))              # 1/32
        self.d3 = ResBlock(256 + 192, 128)
        self.d2 = ResBlock(128 + 96, 96)
        self.d1 = nn.Sequential(ResBlock(96 + 48, 64), ResBlock(64, 64))
        self.project_x = Project(64, heads, width)  # one row per column
        self.project_y = Project(64, heads, width)  # one row per image row
        self.res_x = nn.Sequential(*[Res1D(width, d) for d in (1, 2, 4, 8, 16)])
        self.res_y = nn.Sequential(*[Res1D(width, d) for d in (1, 2, 4, 8)])
        self.heat_x = nn.Conv1d(width, 5, 1)  # onset, peak, Tg, tick a, tick b
        self.heat_y = nn.Conv1d(width, 2, 1)  # tick a, tick b
        self.pool_x, self.pool_y = nn.AdaptiveAvgPool1d(32), nn.AdaptiveAvgPool1d(16)
        self.head = nn.Sequential(nn.Linear(width * 48, 512), nn.ReLU(), nn.Linear(512, 3))

    def profiles(self, image):
        """The picture as one feature row per column and one per image row, with each position's place in the picture."""
        e1 = self.e1(image)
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
        return zx, zy, pos_x, pos_y

    def forward(self, batch):
        zx, zy, pos_x, pos_y = self.profiles(batch["image"])
        fx = (F.softmax(self.heat_x(zx), dim=2) * pos_x).sum(dim=2)
        fy = (F.softmax(self.heat_y(zy), dim=2) * pos_y).sum(dim=2)
        g = self.head(torch.cat([self.pool_x(zx).flatten(1), self.pool_y(zy).flatten(1)], dim=1))
        return {"onset_frac": fx[:, 0], "peak_frac": fx[:, 1], "tg_frac": fx[:, 2], "x_ticks": fx[:, 3:5], "y_ticks": fy,
                "log_area": g[:, 0], "is_step": g[:, 1], "visual_up": g[:, 2]}


class SetNet(DirectNet):
    """Whole picture in color (3 x 384 x 640) -> up to k curves at once, in no set order, and the ticks they share.

    Each slot gives one curve: where its event is along x (the peak top or Tg), its onset, area, shape and way up, and
    whether the slot holds a curve at all, so the net counts the curves itself. A head shared by the slots reads the
    features at the slot's own event and onset; the slot's id and all the event positions let it tell apart two slots
    on one curve.
    """

    def __init__(self, k=MAX_CURVES, width=256):
        super().__init__(cin=3, heads=8, width=width)
        self.k = k
        self.heat_x = nn.Conv1d(width, 2 * k + 2, 1)  # event of each slot, onset of each slot, tick a, tick b
        self.summary = nn.Sequential(nn.Linear(width * 48, 512), nn.ReLU())
        self.slot_id = nn.Parameter(torch.randn(k, 32))
        self.head = nn.Sequential(nn.Linear(2 * width + 512 + 32 + k, 512), nn.ReLU(), nn.Linear(512, 4))

    def forward(self, batch):
        zx, zy, pos_x, pos_y = self.profiles(batch["image"])
        k = self.k
        heat = F.softmax(self.heat_x(zx), dim=2)
        fx = (heat * pos_x).sum(dim=2)
        fy = (F.softmax(self.heat_y(zy), dim=2) * pos_y).sum(dim=2)
        at = torch.einsum("bsn,bcn->bsc", heat[:, :2 * k], zx)
        b = zx.shape[0]
        summary = self.summary(torch.cat([self.pool_x(zx).flatten(1), self.pool_y(zy).flatten(1)], dim=1))
        g = self.head(torch.cat([at[:, :k], at[:, k:], summary[:, None].expand(-1, k, -1),
                                 self.slot_id[None].expand(b, -1, -1), fx[:, None, :k].expand(-1, k, -1)], dim=2))
        return {"event_frac": fx[:, :k], "onset_frac": fx[:, k:2 * k], "x_ticks": fx[:, 2 * k:], "y_ticks": fy,
                "log_area": g[:, :, 0], "is_step": g[:, :, 1], "visual_up": g[:, :, 2], "exists": g[:, :, 3]}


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


def set_targets(d, k=MAX_CURVES):
    """SetNet's targets from labels with one row per curve, the rows of a plot together. Arrays per plot: the curves'
    values (plots, k), padded after the last curve, with `present` saying which are curves, and the ticks (plots, 2)."""
    plot = d.seed.ne(d.seed.shift()).cumsum().to_numpy() - 1
    curve = d.groupby("seed", sort=False).cumcount().to_numpy()
    first = np.flatnonzero(curve == 0)

    def per_curve(v):
        a = np.zeros((len(first), k), dtype=np.float32)
        a[plot, curve] = v
        return a

    peak = d.is_step.to_numpy() == 0
    log_area = np.zeros(len(d))
    log_area[peak] = np.log10(d.area_frac.to_numpy()[peak])
    return {"present": per_curve(1.0), "event_frac": per_curve(d.peak_frac.fillna(d.tg_frac).to_numpy()),
            "onset_frac": per_curve(d.onset_frac.fillna(0).to_numpy()), "log_area": per_curve(log_area),
            "is_step": per_curve(d.is_step.to_numpy()), "visual_up": per_curve(d.visual_up.to_numpy()),
            "x_ticks": d[["f_a", "f_b"]].to_numpy(dtype=np.float32)[first],
            "y_ticks": d[["g_a", "g_b"]].to_numpy(dtype=np.float32)[first]}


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


def pair_terms(o, t):
    """Each loss term of every slot against every true curve, (plots, slots, curves), in the scales of struct_loss."""
    def h(q, scale, center=0.0):
        e = (o[q][:, :, None] + center - t[q][:, None, :]).abs() * scale
        return torch.where(e < 1, 0.5 * e * e, e - 0.5)

    def bce(q):
        logit, target = torch.broadcast_tensors(o[q][:, :, None], t[q][:, None, :])
        return F.binary_cross_entropy_with_logits(logit, target, reduction="none")

    peak = 1 - t["is_step"][:, None, :]
    return {"event": h("event_frac", 110), "onset": h("onset_frac", 110) * peak,
            "area": h("log_area", 25, LOG_AREA_CENTER) * peak, "shape": bce("is_step") + bce("visual_up") * peak}


def assign_slots(cost, present):
    """Which slot answers which true curve, at the least total cost of each plot. cost is (plots, slots, curves), present
    is (plots, curves). Returns a boolean array of the shape of cost, with one True per true curve."""
    chosen = np.zeros(cost.shape, dtype=bool)
    for b, (c, p) in enumerate(zip(cost, present)):
        slots, curves = linear_sum_assignment(c[:, p > 0])
        chosen[b, slots, np.flatnonzero(p > 0)[curves]] = True
    return chosen


def set_loss(o, t):
    """The loss of a set: slots are matched to true curves first, so no order of the curves is imposed on the net.
    A slot left without a curve only learns to switch off."""
    bce = F.binary_cross_entropy_with_logits
    o = {q: v.float() for q, v in o.items()}
    pairs = pair_terms(o, t)
    switch = bce(o["exists"], torch.ones_like(o["exists"]), reduction="none") - bce(
        o["exists"], torch.zeros_like(o["exists"]), reduction="none")
    cost = sum(pairs.values()) + switch[:, :, None]
    chosen = torch.as_tensor(assign_slots(cost.detach().cpu().numpy(), t["present"].cpu().numpy()), device=cost.device)
    peak = (chosen * (1 - t["is_step"][:, None, :])).sum().clamp(min=1)
    terms = {"event": (pairs["event"] * chosen).sum() / chosen.sum(), "onset": (pairs["onset"] * chosen).sum() / peak,
             "area": (pairs["area"] * chosen).sum() / peak, "shape": (pairs["shape"] * chosen).sum() / chosen.sum(),
             "exists": bce(o["exists"], chosen.any(dim=2).float()),
             "x_ticks": huber(o["x_ticks"], t["x_ticks"], 110), "y_ticks": huber(o["y_ticks"], t["y_ticks"], 100)}
    return sum(terms.values()), terms


def decode_set(o, oracle):
    """One row per slot, in plot order: benchmark values from SetNet's outputs and the VLM's readings of each plot (one
    row per plot), and `plot_id`, `slot`, `exists`. The event is the peak top on a peak and Tg on a step."""
    plots, k = o["exists"].shape
    event = o["event_frac"].ravel()
    geometry = pd.DataFrame({
        "plot_id": np.repeat(np.arange(plots), k), "slot": np.tile(np.arange(k), plots), "exists": o["exists"].ravel() > 0,
        "onset_frac": o["onset_frac"].ravel(), "peak_frac": event, "tg_frac": event,
        "area_frac": 10.0 ** (o["log_area"].ravel().astype(np.float64) + LOG_AREA_CENTER),
        "is_step": o["is_step"].ravel() > 0, "visual_up": o["visual_up"].ravel() > 0,
        "f_a": np.repeat(o["x_ticks"][:, 0], k), "f_b": np.repeat(o["x_ticks"][:, 1], k),
        "g_a": np.repeat(o["y_ticks"][:, 0], k), "g_b": np.repeat(o["y_ticks"][:, 1], k)})
    each = oracle.iloc[geometry.plot_id].reset_index(drop=True)
    return pd.concat([values(geometry, each), geometry], axis=1)


def answer_costs(truth, pred):
    """How far each answer is from each true curve of one plot, (curves, answers), in pass marks: 2 K and 10 %.
    A step never answers for a peak or the other way around unless nothing else is left."""
    peak_t = truth.is_step.to_numpy()[:, None] == 0
    peak_p = ~pred.is_step.to_numpy()[None, :]
    event_t = truth.peak_C.fillna(truth.tg_C).to_numpy()[:, None]
    c = np.abs(pred.peak_C.to_numpy()[None, :] - event_t) / 2
    onset = np.abs(pred.onset_C.to_numpy()[None, :] - truth.onset_C.to_numpy()[:, None]) / 2
    dh = np.abs(pred.dH.to_numpy()[None, :] / truth.dH.to_numpy()[:, None] - 1) / 0.1
    c = c + np.where(peak_t & peak_p, onset + dh, 0.0) + np.where(peak_t == peak_p, 0.0, 1e3)
    return np.nan_to_num(c, nan=1e6, posinf=1e6)


def align_answers(truth, pred):
    """The answer the reader gave for each true curve, in the rows of truth, matched plot by plot at the least total
    cost, since the reader's slots have no order. A curve with no answer has NaN values, which count as misses.
    truth has one row per curve, the rows of a plot together, and `plot_id`; pred has decode_set's rows."""
    kept = {b: g for b, g in pred[pred.exists].groupby("plot_id")}
    rows = np.full(len(truth), -1)
    position = 0
    for b, t in truth.groupby("plot_id", sort=False):
        if b in kept:
            curves, answers = linear_sum_assignment(answer_costs(t, kept[b]))
            rows[position + curves] = kept[b].index.to_numpy()[answers]
        position += len(t)
    out = pred.reindex(rows).reset_index(drop=True)
    out.loc[rows < 0, "type_id"] = np.nan
    return out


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
