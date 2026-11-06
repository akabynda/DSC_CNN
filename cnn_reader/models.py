"""The two CNN readers and how their outputs become benchmark values.

StructNet finds what is drawn: event positions and area as fractions of the axes box, shape and way up, and where the
first and last labeled ticks sit. What is written on the plot comes from the VLM's readings (common.ORACLE_COLUMNS),
and common.values combines the two.
DirectNet finds the same things on the whole picture, as fractions of the picture, without an axes box or a mask.
SetNet does that for up to MAX_CURVES curves at once, in no set order, and says how many there are.
PointNet finds events as points on a map, with no limit on their number, and tags the points of one curve alike.
E2ENet is the reference that reads everything itself: the whole picture straight into values.
"""
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from torch import nn
from torch.nn import functional as F

from common import MAX_CURVES, MAX_EVENTS, values

T_CENTER, T_SCALE = 180.0, 120.0  # E2E temperatures: event temperatures span 60-300 °C
LOG_DH_CENTER = 1.0               # E2E log10 ΔH, J/g
LOG_AREA_CENTER = -1.0            # log10 of the area as a fraction of the axes box
N_POS = 256                       # positions along the x axis in the curve reader's heatmaps
MAX_ANSWERS = MAX_CURVES * MAX_EVENTS  # events on one plot in the multi-event data, and slots of the readers of it
TAG_SIZE = 8                      # length of the tag that says which curve an event is on
TAG_SHARPNESS = 5.0               # logit of "same curve" = TAG_SHARPNESS (1 - squared distance of two tags)
POINT_SIGMA = 1.0                 # width of a point on the target map, in cells
MIN_SCORE = 0.05                  # points scored lower than this are not read from the map at all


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

    def features(self, image):
        """The feature map at 1/4 of the picture's size."""
        e1 = self.e1(image)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        up = lambda a, b: F.interpolate(a, size=b.shape[2:], mode="bilinear", align_corners=False)  # noqa: E731
        f = self.d3(torch.cat([up(self.e4(e3), e3), e3], dim=1))
        f = self.d2(torch.cat([up(f, e2), e2], dim=1))
        return self.d1(torch.cat([up(f, e1), e1], dim=1))

    def collapse(self, f):
        """A feature map as one feature row per column and one per image row, with each position's place in the picture."""
        zx = self.res_x(self.project_x(f))
        zy = self.res_y(self.project_y(f.transpose(2, 3)))
        n_x, n_y = zx.shape[2], zy.shape[2]
        pos_x = (torch.arange(n_x, device=zx.device) + 0.5) / n_x
        pos_y = 1 - (torch.arange(n_y, device=zy.device) + 0.5) / n_y  # y counts from the bottom, rows from the top
        return zx, zy, pos_x, pos_y

    def profiles(self, image):
        return self.collapse(self.features(image))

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
    on one curve. With `tag` > 0, each slot also gives a tag of that length, for telling which curve its event is on.
    """

    def __init__(self, k=MAX_CURVES, width=256, tag=0):
        super().__init__(cin=3, heads=8, width=width)
        self.k = k
        self.heat_x = nn.Conv1d(width, 2 * k + 2, 1)  # event of each slot, onset of each slot, tick a, tick b
        self.summary = nn.Sequential(nn.Linear(width * 48, 512), nn.ReLU())
        self.slot_id = nn.Parameter(torch.randn(k, 32))
        self.head = nn.Sequential(nn.Linear(2 * width + 512 + 32 + k, 512), nn.ReLU(), nn.Linear(512, 4 + tag))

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
        o = {"event_frac": fx[:, :k], "onset_frac": fx[:, k:2 * k], "x_ticks": fx[:, 2 * k:], "y_ticks": fy,
             "log_area": g[:, :, 0], "is_step": g[:, :, 1], "visual_up": g[:, :, 2], "exists": g[:, :, 3]}
        if g.shape[2] > 4:
            o["tag"] = g[:, :, 4:]
        return o


class PointNet(DirectNet):
    """Whole picture in color (3 x 384 x 640) -> a map at 1/4 of the picture's size, and the ticks the curves share.

    Objects as points, as in Zhou et al. 2019: each cell says whether an event's point is there, the peak top or the
    middle of the step, and reads that event: where exactly the point is, its onset, area, shape and way up. The number
    of events is not fixed. A cell also gives a tag, and events of one curve should get close tags, as in Newell et al.
    2017. Each cell sees its own features, its place, and the profiles of its column and row, which span the picture.
    """

    def __init__(self, width=256, tag=TAG_SIZE):
        super().__init__(cin=3, heads=8, width=width)
        del self.head
        self.heat_x = nn.Conv1d(width, 2, 1)  # tick a, tick b
        self.column, self.row = nn.Conv1d(width, 64, 1), nn.Conv1d(width, 64, 1)
        self.map_head = nn.Sequential(nn.Conv2d(3 * 64 + 2, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
                                      ResBlock(128, 128), ResBlock(128, 128), nn.Conv2d(128, 7 + tag, 1))
        with torch.no_grad():
            self.map_head[-1].bias[0] = -2.19  # few cells hold a point: start at a score of 0.1 everywhere

    def forward(self, batch):
        f = self.features(batch["image"])
        zx, zy, pos_x, pos_y = self.collapse(f)
        h, w = f.shape[2:]
        where_x = pos_x[None, None, None].expand(f.shape[0], 1, h, w)
        where_y = pos_y[None, None, :, None].expand(f.shape[0], 1, h, w)
        m = self.map_head(torch.cat([f, self.column(zx)[:, :, None].expand(-1, -1, h, -1),
                                     self.row(zy)[:, :, :, None].expand(-1, -1, -1, w), where_x, where_y], dim=1))
        return {"map": m, "x_ticks": (F.softmax(self.heat_x(zx), dim=2) * pos_x).sum(dim=2),
                "y_ticks": (F.softmax(self.heat_y(zy), dim=2) * pos_y).sum(dim=2)}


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


def slot_costs(o, pairs):
    """The cost of giving each slot each true row: its loss terms, and what switching the slot on costs."""
    bce = F.binary_cross_entropy_with_logits
    switch = bce(o["exists"], torch.ones_like(o["exists"]), reduction="none") - bce(
        o["exists"], torch.zeros_like(o["exists"]), reduction="none")
    return (sum(pairs.values()) + switch[:, :, None]).detach().cpu().numpy()


def slot_terms(o, t, pairs, chosen):
    """The loss terms of the slots, once `chosen` (plots, slots, true rows) says which slot answers which row."""
    peak = (chosen * (1 - t["is_step"][:, None, :])).sum().clamp(min=1)
    return {"event": (pairs["event"] * chosen).sum() / chosen.sum(), "onset": (pairs["onset"] * chosen).sum() / peak,
            "area": (pairs["area"] * chosen).sum() / peak, "shape": (pairs["shape"] * chosen).sum() / chosen.sum(),
            "exists": F.binary_cross_entropy_with_logits(o["exists"], chosen.any(dim=2).float()),
            "x_ticks": huber(o["x_ticks"], t["x_ticks"], 110), "y_ticks": huber(o["y_ticks"], t["y_ticks"], 100)}


def set_loss(o, t):
    """The loss of a set: slots are matched to true curves first, so no order of the curves is imposed on the net.
    A slot left without a curve only learns to switch off."""
    o = {q: v.float() for q, v in o.items()}
    pairs = pair_terms(o, t)
    chosen = torch.as_tensor(assign_slots(slot_costs(o, pairs), t["present"].cpu().numpy()), device=o["exists"].device)
    terms = slot_terms(o, t, pairs, chosen)
    return sum(terms.values()), terms


def event_targets(d, k=MAX_ANSWERS):
    """set_targets for labels with one row per event, with each event's `curve` and `point_y`, the height of its point."""
    plot = d.seed.ne(d.seed.shift()).cumsum().to_numpy() - 1
    number = d.groupby("seed", sort=False).cumcount().to_numpy()
    curve = np.zeros((plot.max() + 1, k), dtype=np.int64)
    point_y = np.zeros((plot.max() + 1, k), dtype=np.float32)
    curve[plot, number] = d.curve.to_numpy()
    point_y[plot, number] = d.point_y.to_numpy()
    return {**set_targets(d, k), "curve": curve, "point_y": point_y}


def tag_loss(tag, curve, on):
    """Are two events on one curve? Asked of every pair of events of a plot, from the distance of their tags, so tags
    need no set values, and the number of curves is free. tag is (plots, events, size); curve and on are (plots, events)."""
    distance = (tag[:, :, None] - tag[:, None]).pow(2).sum(dim=3)
    same = (curve[:, :, None] == curve[:, None]).float()
    pairs = on[:, :, None] & on[:, None] & ~torch.eye(on.shape[1], dtype=torch.bool, device=on.device)
    loss = F.binary_cross_entropy_with_logits(TAG_SHARPNESS * (1 - distance), same, reduction="none")
    return (loss * pairs).sum() / pairs.sum().clamp(min=1)


def flat_loss(o, t):
    """Slots answer events in any order, and tags say which curve each event is on."""
    o = {q: v.float() for q, v in o.items()}
    pairs = pair_terms(o, t)
    chosen = torch.as_tensor(assign_slots(slot_costs(o, pairs), t["present"].cpu().numpy()), device=o["exists"].device)
    curve = (chosen * t["curve"][:, None]).sum(dim=2)
    terms = {**slot_terms(o, t, pairs, chosen), "tag": tag_loss(o["tag"], curve, chosen.any(dim=2))}
    return sum(terms.values()), terms


def assign_nested(cost, present, curve, n_events=MAX_EVENTS):
    """Which slot answers which true event, when slots come in blocks of n_events and a block answers the events of one
    curve, at the least total cost of each plot. Within a block and between blocks no order is imposed.
    cost is (plots, slots, events); present and curve are (plots, events). Returns a boolean array of the shape of cost."""
    chosen = np.zeros(cost.shape, dtype=bool)
    for b, (c, p, g) in enumerate(zip(cost, present, curve)):
        events = np.flatnonzero(p > 0)
        curves = [events[g[events] == q] for q in np.unique(g[events])]
        blocks = [np.arange(i, i + n_events) for i in range(0, c.shape[0], n_events)]
        inner = {}
        outer = np.zeros((len(blocks), len(curves)))
        for i, slots in enumerate(blocks):
            for j, rows in enumerate(curves):
                sub = c[np.ix_(slots, rows)]
                s, e = linear_sum_assignment(sub)
                outer[i, j] = sub[s, e].sum()
                inner[i, j] = slots[s], rows[e]
        for i, j in zip(*linear_sum_assignment(outer)):
            chosen[b, inner[i, j][0], inner[i, j][1]] = True
    return chosen


def nested_loss(o, t):
    """Blocks of slots answer curves, and the slots of a block answer the events of its curve."""
    o = {q: v.float() for q, v in o.items()}
    pairs = pair_terms(o, t)
    chosen = assign_nested(slot_costs(o, pairs), t["present"].cpu().numpy(), t["curve"].cpu().numpy())
    terms = slot_terms(o, t, pairs, torch.as_tensor(chosen, device=o["exists"].device))
    return sum(terms.values()), terms


def point_cells(t, h, w):
    """The cell of each true point on a map of h x w cells: rows and columns, (plots, events)."""
    col = (t["event_frac"] * w).long().clamp(0, w - 1)
    row = ((1 - t["point_y"]) * h).long().clamp(0, h - 1)
    return row, col


def read_cells(m, plot, row, col):
    """What the map m (plots, channels, h, w) says at the given cells. The index tensors share one shape."""
    h, w = m.shape[2:]
    v = m[plot, :, row, col]
    return {"event_frac": (col + 0.5 + v[..., 1]) / w, "point_y": 1 - (row + 0.5 + v[..., 2]) / h,
            "onset_frac": (col + 0.5) / w - 0.1 * v[..., 3], "log_area": v[..., 4], "is_step": v[..., 5],
            "visual_up": v[..., 6], "tag": v[..., 7:]}


def point_heat(row, col, present, h, w):
    """The target map of points (plots, h, w): 1 at the cell of a point, and falling off around it."""
    y = torch.arange(h, device=row.device).view(1, 1, h, 1)
    x = torch.arange(w, device=row.device).view(1, 1, 1, w)
    g = torch.exp(-((y - row[:, :, None, None]) ** 2 + (x - col[:, :, None, None]) ** 2) / (2 * POINT_SIGMA ** 2))
    return (g * present[:, :, None, None]).amax(dim=1)


def focal_loss(logit, target):
    """The focal loss of Zhou et al. 2019, per point: most cells hold nothing, and cells near a point are forgiven."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    point = target > 0.999
    loss = torch.where(point, -(1 - p) ** 2 * torch.log(p), -(1 - target) ** 4 * p ** 2 * torch.log(1 - p))
    return loss.sum() / point.sum().clamp(min=1)


def point_loss(o, t):
    """The loss of the map. Each true event is read at its own cell, so nothing has to be matched."""
    bce = F.binary_cross_entropy_with_logits
    m = o["map"].float()
    h, w = m.shape[2:]
    row, col = point_cells(t, h, w)
    plot = torch.arange(m.shape[0], device=m.device)[:, None].expand_as(row)
    v = read_cells(m, plot, row, col)
    on = t["present"]
    peak = on * (1 - t["is_step"])
    shape = bce(v["is_step"], t["is_step"], reduction="none") * on + bce(v["visual_up"], t["visual_up"], reduction="none") * peak
    terms = {"heat": focal_loss(m[:, 0], point_heat(row, col, on, h, w)),
             "event": huber(v["event_frac"], t["event_frac"], 110, on), "point_y": huber(v["point_y"], t["point_y"], 100, on),
             "onset": huber(v["onset_frac"], t["onset_frac"], 110, peak),
             "area": huber(v["log_area"] + LOG_AREA_CENTER, t["log_area"], 25, peak),
             "shape": shape.sum() / on.sum().clamp(min=1), "tag": tag_loss(v["tag"], t["curve"], on > 0),
             "x_ticks": huber(o["x_ticks"].float(), t["x_ticks"], 110), "y_ticks": huber(o["y_ticks"].float(), t["y_ticks"], 100)}
    return sum(terms.values()), terms


def find_points(o, min_score=MIN_SCORE):
    """The points on a map: cells scoring above min_score and no lower than their neighbors. Index tensors per point."""
    m = o["map"].float()
    score = torch.sigmoid(m[:, 0])
    top = F.max_pool2d(score[:, None], 3, stride=1, padding=1)[:, 0] == score
    plot, row, col = torch.nonzero(top & (score > min_score), as_tuple=True)
    return {"plot": plot, "score": score[plot, row, col], **read_cells(m, plot, row, col)}


def answers_to_values(plot_id, exists, event, onset, log_area, is_step, visual_up, x_ticks, y_ticks, oracle):
    """One row per answer: benchmark values from what a reader found and the VLM's readings of each plot (one row per
    plot). The event is the peak top on a peak and Tg on a step. Ticks are (plots, 2), and all else has one value per answer."""
    geometry = pd.DataFrame({
        "plot_id": plot_id, "exists": exists, "onset_frac": onset, "peak_frac": event, "tg_frac": event,
        "area_frac": 10.0 ** (log_area.astype(np.float64) + LOG_AREA_CENTER), "is_step": is_step > 0, "visual_up": visual_up > 0,
        "f_a": x_ticks[plot_id, 0], "f_b": x_ticks[plot_id, 1], "g_a": y_ticks[plot_id, 0], "g_b": y_ticks[plot_id, 1]})
    each = oracle.iloc[plot_id].reset_index(drop=True)
    return pd.concat([values(geometry, each), geometry], axis=1)


def decode_set(o, oracle):
    """One row per slot, in plot order: benchmark values from SetNet's outputs and the VLM's readings of each plot,
    and `plot_id`, `slot`, `exists`."""
    plots, k = o["exists"].shape
    d = answers_to_values(np.repeat(np.arange(plots), k), o["exists"].ravel() > 0, o["event_frac"].ravel(),
                          o["onset_frac"].ravel(), o["log_area"].ravel(), o["is_step"].ravel(), o["visual_up"].ravel(),
                          o["x_ticks"], o["y_ticks"], oracle)
    d["slot"] = np.tile(np.arange(k), plots)
    return d


def decode_points(points, x_ticks, y_ticks, oracle, threshold):
    """One row per point of find_points scoring at least threshold, in plot order, in the form of decode_set."""
    keep = np.flatnonzero(points["score"] >= threshold)
    keep = keep[np.argsort(points["plot"][keep], kind="stable")]
    return answers_to_values(points["plot"][keep], np.ones(len(keep), dtype=bool), points["event_frac"][keep],
                             points["onset_frac"][keep], points["log_area"][keep], points["is_step"][keep],
                             points["visual_up"][keep], x_ticks, y_ticks, oracle), keep


def group_by_tags(plot_id, tags, exists):
    """Which group each answer is in, within its plot: answers join while the average squared distance of their tags
    is below 1, where a pair is as likely as not to be on one curve. Answers switched off get -1."""
    out = np.full(len(plot_id), -1)
    on = np.flatnonzero(exists)
    for rows in pd.Series(on).groupby(plot_id[on]).groups.values():
        rows = on[rows]
        out[rows] = 0 if len(rows) == 1 else fcluster(linkage(pdist(tags[rows], "sqeuclidean"), "average"), 1.0, "distance") - 1
    return out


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
