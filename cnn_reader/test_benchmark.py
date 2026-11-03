"""Statistics against known answers, and scoring through the benchmark's own rules on made-up replies."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from scipy import stats

import benchmark as bm


def test_wilson_known_value():
    # Wilson 95 % interval for 72 of 72: lower limit = n / (n + z^2)
    lo, hi = bm.wilson(72, 72)
    assert lo == pytest.approx(72 / (72 + 1.959964**2))
    assert hi == pytest.approx(1.0)
    assert bm.wilson(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("b,c", [(0, 0), (5, 0), (3, 7), (20, 25)])
def test_mcnemar_matches_scipy_binomial(b, c):
    expected = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    assert bm.exact_mcnemar(b, c) == pytest.approx(expected)


def test_holm_known_values():
    assert bm.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert bm.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # 2 x 0.5, and Holm never lets a later one fall below it


def test_reply_text_follows_the_answer_format():
    glass = json.loads(bm.reply_text(SimpleNamespace(type_id=2, onset_C=1.0, peak_C=2.0, dH=3.0, tg_C=120.5)))["events"][0]
    assert glass["type"] == "glass_transition" and glass["direction"] == "endo"
    assert glass["tg_mid_C"] == 120.5 and glass["onset_C"] is None and glass["enthalpy_J_per_g"] is None
    cold = json.loads(bm.reply_text(SimpleNamespace(type_id=1, onset_C=1.0, peak_C=2.0, dH=3.0, tg_C=120.5)))["events"][0]
    assert cold["direction"] == "exo" and cold["peak_C"] == 2.0 and cold["tg_mid_C"] is None


def make_test_dir(tmp_path):
    """A tiny split without SHA256SUMS: one melting curve and one glass transition."""
    knobs = dict(noise="low", baseline="flat", event="melting", convention="exo_up", units="C_mW", style="plain")
    m = {"type": "melting", "direction": "endo", "onset_C": 100.0, "peak_C": 105.0, "enthalpy_J_per_g": 50.0,
         "tg_mid_C": None}
    g = {"type": "glass_transition", "direction": "endo", "onset_C": None, "peak_C": None, "enthalpy_J_per_g": None,
         "tg_mid_C": 80.0}
    for name, truth in (("test_001", m), ("test_002", g)):
        (tmp_path / f"{name}.truth.json").write_text(json.dumps({"events": [truth]}), encoding="utf-8")
        (tmp_path / f"{name}.meta.json").write_text(json.dumps(knobs), encoding="utf-8")
    return tmp_path


def test_perfect_replies_pass_everything(tmp_path):
    d = make_test_dir(tmp_path)
    replies = {"test_001": bm.reply_text(SimpleNamespace(type_id=0, onset_C=100.0, peak_C=105.0, dH=50.0, tg_C=0.0)),
               "test_002": bm.reply_text(SimpleNamespace(type_id=2, onset_C=0.0, peak_C=0.0, dH=0.0, tg_C=80.0))}
    curves, errors = bm.score_replies("x", replies, d)
    assert curves.type_ok.all() and curves.direction_ok.all()
    assert (errors["status"] == "ok").all() and errors["pass"].all()
    assert len(errors) == 4


def test_score_replies_needs_every_curve(tmp_path):
    with pytest.raises(ValueError):
        bm.score_replies("x", {"test_001": "{}"}, make_test_dir(tmp_path))


def test_compare_counts_a_missing_value_as_a_fail():
    e = pd.DataFrame([
        dict(reader="a", curve="c1", quantity="peak_C", **{"pass": True}),
        dict(reader="a", curve="c2", quantity="peak_C", **{"pass": True}),
        dict(reader="b", curve="c1", quantity="peak_C", **{"pass": False}),
    ])
    d = bm.compare(e, "a", ["b"])
    row = d[d.quantity == "peak_C"].iloc[0]
    assert (row.pass_reader, row.pass_other, row.only_reader, row.only_other) == (2, 0, 2, 0)
    assert row.p == pytest.approx(0.5)


def test_saved_scores_reproduce_the_published_table():
    """The published README counts, from the benchmark's committed results: an independent check of pass_table."""
    curves, errors = bm.saved_readers()
    t = bm.pass_table(curves, errors).set_index("reader")
    opus = t.loc["claude-opus-5-5"]
    assert (opus.type_right, opus.onset_C, opus.peak_C, opus.enthalpy_J_per_g, opus.tg_mid_C) == (108, 70, 72, 48, 36)
    assert t.loc["claude-haiku-5-5"].tg_mid_C == 31 and t.loc["standard"].enthalpy_J_per_g == 72
