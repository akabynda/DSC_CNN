"""PointNet and the conversion from detected events to DSC values."""
import math

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from torch import nn
from torch.nn import functional as F

from .common import BOUNDARY_COLUMNS, MAP_H, MAP_W, boundaries, boundary_error, values

LOG_AREA_CENTER = -1.0            # log10 of the area as a fraction of the whole image
TAG_SIZE = 8                      # length of the tag that says which curve an event is on
TAG_SHARPNESS = 5.0               # logit of "same curve" = TAG_SHARPNESS (1 - squared distance of two tags)
POINT_SIGMA = 1.0                 # width of a point on the target map, in cells
MIN_SCORE = 0.05                  # points scored lower than this are not read from the map at all
X_SCALE, Y_SCALE = 110, 100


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


def stem(c, cin):
    return nn.Sequential(nn.Conv2d(cin, c, 7, 2, 3, bias=False), nn.BatchNorm2d(c), nn.ReLU())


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


class PointNet(nn.Module):
    """Whole RGB picture (3 x 384 x 640) -> a point map (96 x 160 or 192 x 320) and shared ticks.

    Objects as points, as in Zhou et al. 2019: each cell says whether an event's point is there, the peak top or the
    middle of the step, and reads its precise position, two unordered boundaries, area, shape and way up. The number
    of events is not fixed. A cell also gives a tag, and events of one curve should get close tags, as in Newell et al.
    2017. Each cell sees its own features, its place, and the profiles of its column and row, which span the picture.
    """

    def __init__(self, width=256, tag=TAG_SIZE, *, map_scale=1):
        super().__init__()
        if type(map_scale) is not int or map_scale not in (1, 2):
            raise ValueError("map_scale must be 1 or 2")
        self.map_scale = map_scale
        self.e1 = nn.Sequential(stem(32, 3), ResBlock(32, 48, 2), ResBlock(48, 48))   # 1/4
        self.e2 = nn.Sequential(ResBlock(48, 96, 2), ResBlock(96, 96))                  # 1/8
        self.e3 = nn.Sequential(ResBlock(96, 192, 2), ResBlock(192, 192))               # 1/16
        self.e4 = nn.Sequential(ResBlock(192, 256, 2), ResBlock(256, 256))              # 1/32
        self.d3 = ResBlock(256 + 192, 128)
        self.d2 = ResBlock(128 + 96, 96)
        self.d1 = nn.Sequential(ResBlock(96 + 48, 64), ResBlock(64, 64))
        self.project_x = Project(64, 8, width)  # one row per column
        self.project_y = Project(64, 8, width)  # one row per image row
        self.res_x = nn.Sequential(*[Res1D(width, d) for d in (1, 2, 4, 8, 16)])
        self.res_y = nn.Sequential(*[Res1D(width, d) for d in (1, 2, 4, 8)])
        self.heat_y = nn.Conv1d(width, 2, 1)  # tick a, tick b
        self.heat_x = nn.Conv1d(width, 2, 1)  # tick a, tick b
        self.column, self.row = nn.Conv1d(width, 64, 1), nn.Conv1d(width, 64, 1)
        subcells = map_scale ** 2
        self.map_head = nn.Sequential(nn.Conv2d(3 * 64 + 2, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
                                      ResBlock(128, 128), ResBlock(128, 128), nn.Conv2d(128, 10 + tag, 1))
        if subcells > 1:
            # Preserve the baseline's CPU random stream for the subsequent plot shuffles.
            with torch.random.fork_rng(devices=[]):
                self.map_head[-1] = nn.Conv2d(128, (10 + tag) * subcells, 1)
        with torch.no_grad():
            # Pixel shuffle packs the subcells of each channel consecutively, starting with the heat logits.
            self.map_head[-1].bias[:subcells] = -2.19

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

    def forward(self, batch):
        f = self.features(batch["image"])
        zx, zy, pos_x, pos_y = self.collapse(f)
        h, w = f.shape[2:]
        where_x = pos_x[None, None, None].expand(f.shape[0], 1, h, w)
        where_y = pos_y[None, None, :, None].expand(f.shape[0], 1, h, w)
        m = self.map_head(torch.cat([f, self.column(zx)[:, :, None].expand(-1, -1, h, -1),
                                     self.row(zy)[:, :, :, None].expand(-1, -1, -1, w), where_x, where_y], dim=1))
        if self.map_scale > 1:
            m = F.pixel_shuffle(m, self.map_scale)
        return {"map": m, "x_ticks": (F.softmax(self.heat_x(zx), dim=2) * pos_x).sum(dim=2),
                "y_ticks": (F.softmax(self.heat_y(zy), dim=2) * pos_y).sum(dim=2)}


def event_targets(d):
    """Pad labels to the largest event count in this split. Ticks are shared across each plot."""
    plot = d.plot_id.to_numpy()
    number = d.groupby("plot_id", sort=False).cumcount().to_numpy()
    first = np.flatnonzero(number == 0)
    k = number.max(initial=-1) + 1

    def per_event(v, dtype=np.float32):
        a = np.zeros((len(first), k, *np.shape(v)[1:]), dtype=dtype)
        a[plot, number] = v
        return a

    peak = d.is_step.to_numpy() == 0
    log_area = np.zeros(len(d))
    log_area[peak] = np.log10(d.area_frac.to_numpy()[peak])
    return {"present": per_event(1.0), "event_frac": per_event(d.peak_frac.fillna(d.tg_frac).to_numpy()),
            "boundaries": per_event(boundaries(d)), "log_area": per_event(log_area),
            "is_step": per_event(d.is_step.to_numpy()), "visual_up": per_event(d.visual_up.to_numpy()),
            "curve": per_event(d.curve.to_numpy(), np.int64), "point_y": per_event(d.point_y.to_numpy()),
            "x_ticks": d[["f_a", "f_b"]].to_numpy(dtype=np.float32)[first],
            "y_ticks": d[["g_a", "g_b"]].to_numpy(dtype=np.float32)[first]}


def huber(pred, target, scale, mask=None):
    """Huber loss on an error measured in units that make 1 a borderline miss (see the scales at the calls)."""
    loss = F.smooth_l1_loss(pred * scale, target * scale, reduction="none")
    if mask is None:
        return loss.mean()
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def boundary_loss(pred, target, present, endpoint_valid=None):
    """One loss per eligible event. A single observed point may match either prediction."""
    if endpoint_valid is not None:
        valid = endpoint_valid.bool()
        present = present * valid.any(dim=-1)
        target = torch.where(valid.unsqueeze(-1), target, 0.)
    scale = pred.new_tensor([X_SCALE, Y_SCALE])
    direct = F.smooth_l1_loss(pred * scale, target * scale, reduction="none")
    swapped = F.smooth_l1_loss(pred * scale, target.flip(-2) * scale, reduction="none")
    best = torch.minimum(direct.mean(dim=(-2, -1)), swapped.mean(dim=(-2, -1)))
    if endpoint_valid is not None:
        # Compare whole points. Equal costs choose the lexicographically first prediction.
        first = torch.where(valid[..., 0], direct[..., 0, :].mean(-1), swapped[..., 0, :].mean(-1))
        second = torch.where(valid[..., 0], swapped[..., 1, :].mean(-1), direct[..., 1, :].mean(-1))
        a, b = pred.unbind(dim=-2)
        left = (a[..., 0] < b[..., 0]) | ((a[..., 0] == b[..., 0]) & (a[..., 1] <= b[..., 1]))
        single = torch.where((first < second) | ((first == second) & left), first, second)
        best = torch.where(valid.all(dim=-1), best, single)
    return (best * present).sum() / present.sum().clamp(min=1)


def tag_loss(tag, curve, on):
    """Are two events on one curve? Asked of every pair of events of a plot, from the distance of their tags, so tags
    need no set values, and the number of curves is free. tag is (plots, events, size); curve and on are (plots, events)."""
    distance = (tag[:, :, None] - tag[:, None]).pow(2).sum(dim=3)
    same = (curve[:, :, None] == curve[:, None]).float()
    pairs = on[:, :, None] & on[:, None] & ~torch.eye(on.shape[1], dtype=torch.bool, device=on.device)
    loss = F.binary_cross_entropy_with_logits(TAG_SHARPNESS * (1 - distance), same, reduction="none")
    return (loss * pairs).sum() / pairs.sum().clamp(min=1)


def point_cells(t, h, w):
    """The cell of each true point on a map of h x w cells: rows and columns, (plots, events)."""
    col = (t["event_frac"] * w).long().clamp(0, w - 1)
    row = ((1 - t["point_y"]) * h).long().clamp(0, h - 1)
    return row, col


def read_cells(m, plot, row, col):
    """What the map m (plots, channels, h, w) says at the given cells. The index tensors share one shape."""
    h, w = m.shape[2:]
    v = m[plot, :, row, col]
    center = torch.stack(((col + 0.5) / w, 1 - (row + 0.5) / h), dim=-1)
    pair = center.unsqueeze(-2) + 0.1 * v[..., 3:7].unflatten(-1, (2, 2))
    return {"event_frac": (col + 0.5 + v[..., 1]) / w, "point_y": 1 - (row + 0.5 + v[..., 2]) / h,
            "boundaries": pair, "log_area": v[..., 7], "is_step": v[..., 8],
            "visual_up": v[..., 9], "tag": v[..., 10:]}


def point_heat(row, col, present, h, w):
    """Place each Gaussian in a padded map and take the maximum at overlapping cells."""
    # Beyond this radius exp(-d² / (2σ²)) < 2**-150, which rounds to zero in float32.
    radius = math.ceil(POINT_SIGMA * math.sqrt(2 * 150 * math.log(2)))
    span = torch.arange(2 * radius + 1, device=row.device)
    sq = (span - radius) ** 2
    kernel = torch.exp(-(sq[:, None] + sq[None, :]).float() / (2 * POINT_SIGMA ** 2))
    stride = w + 2 * radius
    offsets = (span[:, None] * stride + span[None, :]).flatten()
    indices = (row * stride + col)[:, :, None] + offsets
    values = present[:, :, None] * kernel.flatten()
    heat = values.new_zeros((len(row), (h + 2 * radius) * stride))
    heat.scatter_reduce_(1, indices.flatten(1), values.flatten(1), "amax")
    return heat.view(len(row), h + 2 * radius, stride)[:, radius:radius+h, radius:radius+w]


def ignored_cells(row, col, ignored, h, w):
    """Exclude the square around each hidden anchor, scaled to one 160 x 96 map cell on each axis."""
    cells = ignored.new_zeros((len(row), h * w), dtype=torch.float32)
    cells.scatter_reduce_(1, row * w + col, ignored.float(), "amax")
    ry, rx = max(1, h // MAP_H), max(1, w // MAP_W)
    return F.max_pool2d(cells.view(len(row), h, w), (2 * ry + 1, 2 * rx + 1), stride=1, padding=(ry, rx)) > 0


def focal_loss(logit, target, ignored=None):
    """The focal loss of Zhou et al. 2019, per point: most cells hold nothing, and cells near a point are forgiven."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    point = target > 0.999
    loss = torch.where(point, -(1 - p) ** 2 * torch.log(p), -(1 - target) ** 4 * p ** 2 * torch.log(1 - p))
    if ignored is not None:
        loss = loss.masked_fill(ignored & ~point, 0)  # a visible anchor in the region still contributes
    return loss.sum() / point.sum().clamp(min=1)


def point_loss(o, t):
    """Read each event at its own cell and match the two boundaries within it."""
    bce = F.binary_cross_entropy_with_logits
    m = o["map"].float()
    h, w = m.shape[2:]
    row, col = point_cells(t, h, w)
    plot = torch.arange(m.shape[0], device=m.device)[:, None].expand_as(row)
    v = read_cells(m, plot, row, col)
    on = t["present"]
    ignore = ignored_cells(row, col, t["ignored"], h, w) if "ignored" in t else None
    peak = on * (1 - t["is_step"])
    endpoints = t.get("endpoint_valid")
    pair_mask = on if endpoints is not None else on * t.get("boundary_valid", 1)
    area_mask = peak * t.get("area_valid", 1)
    shape = bce(v["is_step"], t["is_step"], reduction="none") * on + bce(v["visual_up"], t["visual_up"], reduction="none") * peak
    terms = {"heat": focal_loss(m[:, 0], point_heat(row, col, on, h, w), ignore),
             "event": huber(v["event_frac"], t["event_frac"], X_SCALE, on),
             "point_y": huber(v["point_y"], t["point_y"], Y_SCALE, on),
             "boundary": boundary_loss(v["boundaries"], t["boundaries"], pair_mask, endpoints),
             "area": huber(v["log_area"] + LOG_AREA_CENTER, t["log_area"], 25, area_mask),
             "shape": shape.sum() / on.sum().clamp(min=1), "tag": tag_loss(v["tag"], t["curve"], on > 0)}
    # Only the single-scale reader supervises a shared pair of ticks per axis.
    if "x_ticks" in t or "y_ticks" in t:
        terms["x_ticks"] = huber(o["x_ticks"].float(), t["x_ticks"], X_SCALE)
        terms["y_ticks"] = huber(o["y_ticks"].float(), t["y_ticks"], Y_SCALE)
    return sum(terms.values()), terms


def match_centers(events, answers):
    """Match (x, y, ...) rows one-to-one within one map cell before reading any physical values."""
    error = np.abs(events[:, None, :2] - answers[None, :, :2]) * [MAP_W, MAP_H]
    distance = error.max(axis=2)
    within = distance <= 1 + np.finfo(np.float32).eps * max(MAP_W, MAP_H)
    # Losing a valid match costs more than the sum of all possible in-gate distances.
    t, p = linear_sum_assignment(np.where(within, distance, 2 + len(events)))
    valid = within[t, p]
    return t[valid], p[valid]


def find_points(o, min_score=MIN_SCORE):
    """The points on a map: cells scoring above min_score and no lower than their neighbors. Index tensors per point."""
    m = o["map"].float()
    score = torch.sigmoid(m[:, 0])
    top = F.max_pool2d(score[:, None], 3, stride=1, padding=1)[:, 0] == score
    plot, row, col = torch.nonzero(top & (score > min_score), as_tuple=True)
    return {"plot": plot, "score": score[plot, row, col], **read_cells(m, plot, row, col)}


def answers_to_values(plot_id, event, pair, log_area, is_step, visual_up, x_ticks, y_ticks, oracle):
    """Convert each detected point using its plot's predicted ticks and axis metadata."""
    geometry = pd.DataFrame({
        "plot_id": plot_id, "peak_frac": event, "tg_frac": event,
        "area_frac": 10.0 ** (log_area.astype(np.float64) + LOG_AREA_CENTER), "is_step": is_step > 0, "visual_up": visual_up > 0,
        "f_a": x_ticks[plot_id, 0], "f_b": x_ticks[plot_id, 1], "g_a": y_ticks[plot_id, 0], "g_b": y_ticks[plot_id, 1]})
    geometry[BOUNDARY_COLUMNS] = pair.reshape(len(plot_id), 4)
    each = oracle.iloc[plot_id].reset_index(drop=True)
    return pd.concat([values(geometry, each), geometry], axis=1)


def decode_points(points, x_ticks, y_ticks, oracle, threshold):
    """One row per point of find_points scoring at least threshold, in plot order, with the indices kept."""
    keep = np.flatnonzero(points["score"] >= threshold)
    keep = keep[np.argsort(points["plot"][keep], kind="stable")]
    return answers_to_values(points["plot"][keep], points["event_frac"][keep],
                             points["boundaries"][keep], points["log_area"][keep], points["is_step"][keep],
                             points["visual_up"][keep], x_ticks, y_ticks, oracle), keep


def group_by_tags(plot_id, tags):
    """Group detected points within each plot by the average squared distance between their tags."""
    out = np.empty(len(plot_id), dtype=int)
    for rows in pd.Series(plot_id).groupby(plot_id, sort=False).indices.values():
        out[rows] = 0 if len(rows) == 1 else fcluster(linkage(pdist(tags[rows], "sqeuclidean"), "average"), 1.0, "distance") - 1
    return out


def answer_costs(truth, pred):
    """Distance between events and answers in pass marks (one cell, 2 K and 10%).
    A step never answers for a peak or the other way around unless nothing else is left."""
    peak_t = truth.is_step.to_numpy()[:, None] == 0
    peak_p = ~pred.is_step.to_numpy()[None, :]
    event_t = truth.peak_C.fillna(truth.tg_C).to_numpy()[:, None]
    c = np.abs(pred.peak_C.to_numpy()[None, :] - event_t) / 2
    pair = boundary_error(boundaries(truth)[:, None], boundaries(pred)[None, :])
    predicted_dh = pred.dH.to_numpy()[None, :]
    dh = np.abs(predicted_dh / truth.dH.to_numpy()[:, None] - 1) / 0.1
    # A missing scale affects the whole plot. It must not favor an extra step over a peak.
    area = np.where(peak_t & peak_p, dh, 0.0)
    if not np.isfinite(predicted_dh[peak_p]).any():
        area.fill(0.0)
    else:
        area[:, (peak_p & ~np.isfinite(predicted_dh))[0]] = 1e6
    cost = sum(np.where(np.isfinite(term), term, 1e6) for term in (c, pair, area))
    return cost + np.where(peak_t == peak_p, 0.0, 1e3)


def align_answers(truth, pred):
    """Match predictions to true events at minimum total cost within each plot.
    The returned rows follow the order of truth. Unmatched events count as misses."""
    kept = {b: g for b, g in pred.groupby("plot_id")}
    rows = np.full(len(truth), -1)
    position = 0
    for b, t in truth.groupby("plot_id", sort=False):
        if b in kept:
            events, answers = linear_sum_assignment(answer_costs(t, kept[b]))
            rows[position + events] = kept[b].index.to_numpy()[answers]
        position += len(t)
    out = pred.reindex(rows).reset_index(drop=True)
    out.loc[rows < 0, "type_id"] = np.nan
    return out


def to_numpy_readings(o):
    """Network output as plain float32 arrays."""
    return {k: v.detach().float().cpu().numpy() for k, v in o.items()}
