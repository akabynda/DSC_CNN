"""The digitizer on drawings whose answer is known, and the boosted readers end to end on rendered plots."""
import numpy as np
import pandas as pd
import pytest

import classical
import common
import gen_data


def line_image(rows_of_column, h=100, w=200, thick=1):
    a = np.zeros((h, w), dtype=np.float32)
    for c, r in enumerate(rows_of_column):
        a[max(0, r - thick):r + thick, c] = 1
    return a


def test_trace_of_a_flat_line():
    f = classical.trace_features(line_image([25] * 200), n_bins=4)
    centers, spreads = f[::2], f[1::2]
    assert centers == pytest.approx([0.25] * 4, abs=0.01)
    assert (spreads < 0.02).all()


def test_trace_follows_a_ramp():
    f = classical.trace_features(line_image(np.linspace(10, 90, 200).astype(int)), n_bins=2)
    assert f[0] == pytest.approx(0.3, abs=0.02)  # mean of the first half of the ramp, 0.1 to 0.5
    assert f[2] == pytest.approx(0.7, abs=0.02)


def test_trace_ignores_faint_grid_lines():
    a = line_image([25] * 200)
    b = a.copy()
    b[70, :] = 0.2  # a grid line
    assert classical.trace_features(a, 4) == pytest.approx(classical.trace_features(b, 4))


def test_margins_take_the_nearest_value_instead_of_zero():
    a = line_image([40] * 200)
    a[:, :20] = 0
    a[:, -20:] = 0
    f = classical.trace_features(a, 4)
    assert f[::2] == pytest.approx([0.4] * 4, abs=0.01)


def test_empty_view_is_an_error():
    with pytest.raises(ValueError):
        classical.trace_features(np.zeros((10, 10), dtype=np.float32))


def test_fit_and_predict_recover_the_training_plots(tmp_path, monkeypatch):
    """Both readers on a small rendered set: the whole chain runs, and on plots it was fitted on the values are close."""
    monkeypatch.setattr(gen_data, "ROOT", tmp_path)
    monkeypatch.setattr(classical, "DATA", tmp_path / "data")
    monkeypatch.setattr(classical, "features", lambda paths, fn, workers=1: np.stack([fn(p) for p in paths]))
    monkeypatch.setattr(classical, "reg", lambda seed: classical.HistGradientBoostingRegressor(
        max_iter=30, min_samples_leaf=2, random_state=seed))
    monkeypatch.setattr(classical, "clf", lambda seed: classical.HistGradientBoostingClassifier(
        max_iter=20, min_samples_leaf=2, random_state=seed))
    monkeypatch.setattr(classical, "PCA", lambda n, **kw: classical_pca(n, **kw))
    rows = [gen_data.make_one(("t", 7000 + i)) for i in range(40)]
    d = common.add_targets(common.add_oracle(pd.DataFrame(rows)))
    paths = [tmp_path / "data" / p for p in d.path]
    for fit in (classical.fit_whole, classical.fit_trace):
        pred = classical.predict_paths(fit(d, 0), paths, d)
        assert len(pred) == len(d) and pred.dH[d.is_step == 0].notna().mean() > 0.9
        # A sanity bound on fitted plots, not a measure of skill: the event is within 30 K
        assert (pred.peak_C - d.peak_C)[d.is_step == 0].abs().median() < 30


def classical_pca(n, **kw):
    from sklearn.decomposition import PCA
    return PCA(min(n, 20), **kw)  # 40 plots cannot carry 200 components
