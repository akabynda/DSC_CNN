"""Score image readers by the benchmark's own rules (score.py, imported) and compare them with its saved readers.

The unit of analysis is one curve. Pass rates get Wilson 95 % intervals. Comparisons with another reader on the same
curves use the exact McNemar test, Holm-corrected over all comparisons made in one call of compare().
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

from common import REPO, TYPES

sys.path.insert(0, str(REPO))
import score  # noqa: E402

TEST_DIR = REPO / "data" / "test"
# Quantity in the errors table -> how many true values it has in the 108 curves
QUANTITY_N = {"onset_C": 72, "peak_C": 72, "enthalpy_J_per_g": 72, "tg_mid_C": 36}


def wilson(k, n, z=1.959964):
    """Wilson score interval for k successes in n trials, as fractions."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def exact_mcnemar(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts (binomial with p = 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm(p_values):
    """Holm-adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    out, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        out[i] = running
    return out


def reply_text(row):
    """One curve's values as the benchmark's answer JSON (SPEC.md part 4). row has type_id, onset_C, peak_C, dH, tg_C."""
    event = TYPES[int(row.type_id)]
    is_glass = event == "glass_transition"
    return json.dumps({"events": [{
        "type": event,
        "direction": "exo" if event == "crystallization" else "endo",
        "onset_C": None if is_glass else float(row.onset_C),
        "peak_C": None if is_glass else float(row.peak_C),
        "enthalpy_J_per_g": None if is_glass else float(row.dH),
        "tg_mid_C": float(row.tg_C) if is_glass else None,
        "confidence": None}]})


def score_replies(reader, replies, test_dir=TEST_DIR):
    """Score {curve name: reply text} against the frozen test set; stops if that set changed (score.check_frozen).
    Returns (curves frame, errors frame) with the columns of score.py's two tables."""
    curves = score.load_curves(test_dir)
    if set(replies) != set(curves):
        raise ValueError(f"replies must cover the {len(curves)} curves exactly, got {len(replies)}")
    curve_rows, error_rows = [], []
    for name, (truth, knobs) in curves.items():
        curve, rows = score.score_reply(replies[name], truth)
        first = {"reader": reader, "curve": name, **knobs}
        curve_rows.append({**first, **curve})
        error_rows += [{**first, **r} for r in rows]
    return pd.DataFrame(curve_rows), pd.DataFrame(error_rows)


def pass_table(curves, errors):
    """One row per reader: type and direction right, then pass count and interval per quantity, with ΔH's median error."""
    rows = []
    for reader, c in curves.groupby("reader", sort=False):
        e = errors[errors.reader == reader]
        row = {"reader": reader, "type_right": int(c.type_ok.fillna(False).astype(bool).sum()),
               "direction_right": int(c.direction_ok.fillna(False).astype(bool).sum())}
        for q, n in QUANTITY_N.items():
            ok = e[(e.quantity == q) & (e["status"] == "ok")]
            k = int(ok["pass"].fillna(False).astype(bool).sum())
            lo, hi = wilson(k, n)
            row[q] = k
            row[q + "_ci"] = f"{100 * lo:.0f}-{100 * hi:.0f}%"
            row[q + "_median_abs"] = ok.rel_error_pct.abs().median() if q == "enthalpy_J_per_g" else ok.abs_error.median()
        row["dH_median_error_pct"] = e[(e.quantity == "enthalpy_J_per_g") & (e["status"] == "ok")].rel_error_pct.median()
        rows.append(row)
    return pd.DataFrame(rows)


def compare(errors, reader, others):
    """Exact McNemar of `reader` against each of `others`, per quantity, on the pass/fail of the same curves.
    A value not read counts as a fail, as in the benchmark."""
    rows = []
    for other in others:
        for q in QUANTITY_N:
            a = errors[(errors.reader == reader) & (errors.quantity == q)].set_index("curve")["pass"]
            b = errors[(errors.reader == other) & (errors.quantity == q)].set_index("curve")["pass"]
            names = sorted(set(a.index) | set(b.index))
            pa = a.reindex(names).fillna(False).astype(bool)
            pb = b.reindex(names).fillna(False).astype(bool)
            only_a, only_b = int((pa & ~pb).sum()), int((pb & ~pa).sum())
            rows.append({"reader": reader, "other": other, "quantity": q, "pass_reader": int(pa.sum()),
                         "pass_other": int(pb.sum()), "only_reader": only_a, "only_other": only_b,
                         "p": exact_mcnemar(only_a, only_b)})
    d = pd.DataFrame(rows)
    d["p_holm"] = holm(d.p.tolist())
    return d


def saved_readers():
    """Curves and errors tables the benchmark ships for its own readers (results/ in the repository, read only)."""
    return pd.read_csv(REPO / "results" / "test_curves.csv"), pd.read_csv(REPO / "results" / "test_errors.csv")


def test_png_paths(test_dir=TEST_DIR):
    return {p.stem: p for p in sorted(Path(test_dir).glob("test_*.png"))}
