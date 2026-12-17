"""Point annotations on transformed panels, without reading a generated split."""
import json

import pytest

from cnn_reader import pilot
from cnn_reader.pilot import map_cell, point, project


def rotated_panel():
    # Top edge: (10, 30) -> (90, 10). Left edge: (10, 30) -> (20, 70).
    return dict(path="example.png", x_unit="K", units="K_Wg", xlim0=273.15, xlim1=373.15,
                ylim0=-5, ylim1=5, box_tl_x=10, box_tl_y=30, box_tr_x=90, box_tr_y=10,
                box_bl_x=20, box_bl_y=70, panel=2, curve=1, branch=0, event_number=0, mass_mg=5.1)


def test_project_kelvin_and_y_up_on_rotated_panel():
    row = rotated_panel()
    assert project(row, 0, 5) == pytest.approx((10, 30))
    assert project(row, 100, -5) == pytest.approx((100, 50))
    assert project(row, 25, 0) == pytest.approx((35, 45))


def with_boundaries(row, points):
    for role, temp, level, xy, covered in (("start", 10, 2.5, [20.5, 38], True),
                                          ("end", 40, -2.5, [49.5, 52], False)):
        row.update({role + "_x": str(xy[0]), role + "_y": str(xy[1]), role + "_C": str(temp),
                    role + "_inside_image": "True", role + "_inside_box": "True",
                    role + "_covered": str(int(covered))})
        points[role] = dict(temperature_C=temp, xy_px=xy, plot_xy=[temp + 273.15, level],
                            covered=covered, inside_image=True, inside_box=True)
    return {"reference": {"points": points}}


def test_step_center_keeps_curve_and_panel_without_an_onset():
    row = dict(rotated_panel(), event="glass_transition", event_y=0, tg_C=25, tg_x=35, tg_y=45,
               tg_covered="1", tg_inside_image="True")
    event = with_boundaries(row, {"tg": {"xy_px": [35, 45]}})
    p = point(row, event, 100, 75)
    assert (p["panel"], p["curve"], p["mass_mg"]) == (2, 1, 5.1)
    assert p["covered"] and p["dH"] is None
    assert (p["a_x"], p["a_y"], p["b_x"], p["b_y"]) == (20.5, 38, 49.5, 52)
    assert (p["b_x_frac"], p["b_y_frac_bottom"]) == pytest.approx((0.495, 1 - 52 / 75))
    assert (p["x_frac"], p["y_frac_bottom"]) == pytest.approx((0.35, 0.4))


def test_peak_onset_uses_its_own_height_and_checks_final_pixels():
    row = dict(rotated_panel(), event="melting", event_y=0, peak_C=25, peak_x=35, peak_y=45,
               peak_covered="0", peak_inside_image="True", onset_C=10, onset_x=20.5, onset_y=38,
               onset_covered="1", dH=20)
    event = with_boundaries(row, {"peak": {"xy_px": [35, 45]},
                                  "onset": {"xy_px": [20.5, 38], "plot_xy": [283.15, 2.5]}})
    p = point(row, event, 100, 75)
    assert not p["covered"] and p["a_covered"] and not p["b_covered"] and p["error_px"] < 1e-6
    with pytest.raises(ValueError, match="projected point"):
        point(dict(row, event_y=1), event, 100, 75)
    with pytest.raises(ValueError, match="onset differs"):
        point(dict(row, onset_x=21), event, 100, 75)
    with pytest.raises(ValueError, match="missing end"):
        point(dict(row, end_x=""), event, 100, 75)
    with pytest.raises(ValueError, match="end differs"):
        point(dict(row, end_y=50), event, 100, 75)
    event["reference"]["points"]["end"]["plot_xy"][1] = -2
    with pytest.raises(ValueError, match="projected end"):
        point(row, event, 100, 75)


def test_map_cell_uses_top_left_origin_and_final_size():
    assert map_cell({"x": 0, "y": 0}, 640, 384) == (0, 0)
    assert map_cell({"x": 3.9, "y": 3.9}, 640, 384) == (0, 0)
    assert map_cell({"x": 4.0, "y": 4.0}, 640, 384) == (1, 1)
    assert map_cell({"x": 799.9, "y": 399.9}, 800, 400) == (159, 95)


def test_pilot_exports_only_point_table_and_counts(monkeypatch, tmp_path):
    p = tmp_path / "empty.png"
    p.touch()
    item = dict(path=p.name, seed=7, points=[], panels=1, warnings=[], angle=0, keys=[],
                multi_mass=False, mw_mass=False, collisions=0)
    monkeypatch.setattr(pilot, "read_part", lambda folder: ([item], []))
    pilot.build(tmp_path, 1)
    assert {f.name for f in tmp_path.iterdir()} == {p.name, "points.csv", "inspection.json"}
    counts = json.loads((tmp_path / "inspection.json").read_bytes())
    assert counts["images"] == 1 and counts["events"] == 0
