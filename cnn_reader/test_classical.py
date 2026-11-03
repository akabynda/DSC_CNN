"""The digitizer on drawings whose answer is known."""
import numpy as np
import pytest

import classical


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
