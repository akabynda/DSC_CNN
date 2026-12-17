"""Independent final-raster examples for geometric labels and per-line calibration."""
import csv
import json
import math
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from cnn_reader.geometry import AREA_FIELDS, iter_plots, make_plot, pad_targets


def example(seed=7, step=False, panel=0, axis="main"):
    # Orthogonal edge vectors (80, -20) and (10, 40), enclosing 3400 pixels².
    corners = dict(tl=(10, 30), tr=(90, 10), br=(100, 50), bl=(20, 70))
    name = "tg" if step else "peak"
    kind = "glass_transition" if step else "melting"
    areas = dict.fromkeys(AREA_FIELDS) if step else dict(area_px2=68, area_frac=0.0068, area_axes_frac=0.02)
    truth = dict(peak_C=None if step else 25, tg_C=25 if step else None, dH=None if step else 20)
    row = dict(seed=seed, path=f"{seed}.png", img_W=100, img_H=100, panel=panel, axis=axis, curve=0, branch=0,
               event=kind, event_index=2, event_number=0, event_sign=-1, mass_mg=4, rate_K_per_min=15,
               direction="heating", x_unit="K", y_unit="mW", xlim0=273.15, xlim1=373.15, ylim0=5, ylim1=-5,
               convention="exo_down", **truth, **areas)
    points = {}
    for k, temp, x, y in ((name, 25, 35, 45), ("start", 10, 20.5, 38), ("end", 40, 49.5, 52)):
        points[k] = dict(temperature_C=temp, xy_px=[x, y], inside_box=True, inside_image=True, covered=k == "end")
        row.update({k + "_C": temp, k + "_x": x, k + "_y": y, k + "_inside_image": True,
                    k + "_inside_box": True, k + "_covered": int(k == "end")})
    boxes = []
    for k, (x, y) in corners.items():
        row["box_" + k + "_x"], row["box_" + k + "_y"] = x, y
        boxes.append(dict(name="box_" + k + ("" if axis == "main" else "_" + axis), x=x, y=y, axis=axis))
    event = dict(drawn=True, type=kind, sign=-1, index=2, event_number=0, truth=truth,
                 reference=dict(points=points, **areas))
    line = dict(index=0, panel=panel, axis=axis, branch=0, branches=[], events=[event], mass_mg=4,
                rate_K_per_min=15, direction="heating")
    axes = dict(xlim=[273.15, 373.15], ylim=[5, -5], rows=True)
    units = dict(x="K", y="mW", per_mass=True, y_factor=1, exo_up=False)
    return dict(seed=seed, path=row["path"], image=dict(W=100, H=100), units=units,
                geometry=dict(axes={axis: axes}), points=boxes, curves=[line]), row


def write_split(folder, records, rows):
    with (folder / "plots.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            print(json.dumps(rec), file=f)
    with (folder / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_rotated_frame_kelvin_inverted_y_and_image_area():
    record, row = example()
    plot = make_plot(record, [row])
    t, o = plot.targets, plot.oracle[0]
    assert (t["event_frac"][0], t["point_y"][0]) == pytest.approx((0.35, 0.55))
    np.testing.assert_allclose(t["boundaries"][0], [[0.205, 0.62], [0.495, 0.48]])
    assert o.temperature(t["event_frac"][0], t["point_y"][0]) == pytest.approx(25)
    assert [o.temperature(*p) for p in t["boundaries"][0]] == pytest.approx([10, 40])
    assert t["covered"].tolist() == [[False, False, True]]
    assert t["boundary_valid"].item() == t["present"].item() == 1
    assert t["area_valid"].item() == 1
    assert t["log_area"].item() == pytest.approx(math.log10(0.0068))
    assert abs(o.determinant) == pytest.approx(0.34)
    assert o.enthalpy(t["area_frac"][0]) == pytest.approx(20)
    assert t["visual_up"].item() == 1
    assert o.type_id(False, True) == 0
    assert o.type_id(False, False) == 1
    assert o.type_id(True, True) == 2
    assert not ({"dH", "peak_C", "start_C", "xlim", "mass_mg", "rate_K_per_min"} & t.keys())
    assert not hasattr(o, "dH")


@pytest.mark.parametrize("unit,factor,expected", [("W/g", 1, 80), ("mW/mg", 1, 80), ("µV/mg", 2, 40),
                                                   ("a.u.", 4, 20)])
def test_normalized_units_ignore_mass_and_scale_the_signal(unit, factor, expected):
    record, row = example()
    o = make_plot(record, [row]).oracle[0]
    o = replace(o, y_unit=unit, per_mass=False, y_factor=factor, x_unit="°C", xlim=(200, 300))
    assert o.temperature(0.35, 0.55) == pytest.approx(225)
    assert o.enthalpy(0.0068) == pytest.approx(expected)
    assert replace(o, mass_mg=15).enthalpy(0.0068) == pytest.approx(expected)
    assert replace(o, rate_K_per_min=30).enthalpy(0.0068) == pytest.approx(expected / 2)


def test_branch_reuses_curve_but_another_panel_has_its_own_oracle():
    record, row = example()
    returned = deepcopy(record["curves"][0])
    returned.update(direction="cooling", branch=1)
    record["curves"][0]["branches"].append(returned)
    other, row2 = example(panel=1, axis="right")
    other["curves"][0]["mass_mg"] = row2["mass_mg"] = 8
    other["curves"][0]["events"][0]["truth"]["dH"] = row2["dH"] = 10
    record["panels"] = [other]
    plot = make_plot(record, [row, dict(row, branch=1, direction="cooling"), row2])
    assert plot.targets["curve"].tolist() == [0, 0, 1]
    assert plot.oracle[1].direction == "cooling"
    assert [o.enthalpy(0.0068) for o in plot.oracle] == pytest.approx([20, 20, 10])
    assert plot.truth[2]["axis"] == "right" and plot.truth[1]["branch"] == 1


def test_missing_pixel_and_outside_pixel_have_distinct_masks():
    record, row = example(step=True)
    points = record["curves"][0]["events"][0]["reference"]["points"]
    points["tg"].update(xy_px=[100, 0], inside_image=False, inside_box=False)
    points["start"].update(xy_px=[0, 0], inside_box=False)
    points["end"].update(xy_px=None, inside_image=None, inside_box=None, covered=None)
    row.update(tg_x=100, tg_y=0, tg_inside_image=False, tg_inside_box=False, start_x=0, start_y=0,
               start_inside_box=False, end_x=None, end_y=None, end_inside_image=None, end_inside_box=None,
               end_covered=None)
    plot = make_plot(record, [row])
    t = plot.targets
    assert t["known"].tolist() == [[True, True, False]]
    assert t["inside_image"].tolist() == [[False, True, False]]
    assert t["drawn"].item()
    assert t["present"].item() == t["boundary_valid"].item() == t["area_valid"].item() == 0
    assert t["is_step"].item() == 1 and t["boundaries"][0, 0].tolist() == [0, 1]
    assert plot.truth[0]["end_C"] == 40 and plot.truth[0]["area_frac"] is None


def test_area_targets_never_use_dh_even_in_legacy_mode():
    record, row = example()
    event = record["curves"][0]["events"][0]
    event["truth"]["dH"] = row["dH"] = 50
    assert make_plot(record, [row]).targets["area_frac"].item() == 0.0068
    for key in AREA_FIELDS:
        del row[key], event["reference"][key]
    with pytest.raises(ValueError, match="missing generator area"):
        make_plot(record, [row])
    t = make_plot(record, [row], allow_missing_area=True).targets
    assert t["area_valid"].item() == 0 and t["log_area"].item() == 0
    row["area_frac"] = 0.0068
    with pytest.raises(ValueError, match="missing generator area"):
        make_plot(record, [row], allow_missing_area=True)


def test_crop_preserves_outside_coordinates_and_area_larger_than_frame():
    record, row = example()
    record["image"].update(W=5, H=5)
    row.update(img_W=5, img_H=5, area_frac=68 / 25)
    ref = record["curves"][0]["events"][0]["reference"]
    ref["area_frac"] = row["area_frac"]
    for name, point in ref["points"].items():
        point["inside_image"] = row[name + "_inside_image"] = False
    plot = make_plot(record, [row])
    t = plot.targets
    assert t["known"].all() and not t["inside_image"].any()
    assert t["present"].item() == t["boundary_valid"].item() == 0
    assert t["area_valid"].item() == 1 and t["area_frac"].item() == 68 / 25
    assert plot.oracle[0].temperature(t["event_frac"][0], t["point_y"][0]) == pytest.approx(25)
    assert plot.oracle[0].enthalpy(t["area_frac"][0]) == pytest.approx(20)


def test_zero_area_has_no_log_target_but_remains_in_truth():
    record, row = example()
    event = record["curves"][0]["events"][0]
    for key in AREA_FIELDS:
        row[key] = event["reference"][key] = 0
    row["dH"] = event["truth"]["dH"] = 0
    plot = make_plot(record, [row])
    assert plot.truth[0]["area_frac"] == 0
    assert plot.targets["present"].item() == 1
    assert plot.targets["area_valid"].item() == plot.targets["log_area"].item() == 0


def test_sparse_stream_keeps_empty_images_and_pads_each_batch(tmp_path):
    first, row = example()
    empty, _ = example(seed=8)
    empty["curves"][0]["events"][0]["drawn"] = False
    last, row2 = example(seed=11)
    write_split(tmp_path, [first, empty, last], [row, row2])
    plots = list(iter_plots(tmp_path))
    assert [p.seed for p in plots] == [7, 8, 11]
    assert plots[1].truth == plots[1].oracle == ()
    assert plots[1].targets["boundaries"].shape == (0, 2, 2)
    padded = pad_targets(plots)
    assert padded["present"].tolist() == [[1], [0], [1]]
    assert padded["drawn"].tolist() == [[True], [False], [True]]
    assert padded["curve"].dtype == np.int64
    assert padded["boundaries"].dtype == np.float32
    only_empty = pad_targets([plots[1]])
    assert only_empty["present"].shape == (1, 1) and not any(a.any() for a in only_empty.values())
    write_split(tmp_path, [first, empty], [row, row2])
    with pytest.raises(ValueError, match="extra label"):
        list(iter_plots(tmp_path))
    write_split(tmp_path, [first, first], [row])
    with pytest.raises(ValueError, match="seed order"):
        list(iter_plots(tmp_path))
    for rows in ([row], [row, row, row2]):
        write_split(tmp_path, [first, last], rows)
        with pytest.raises(ValueError):
            list(iter_plots(tmp_path))


@pytest.mark.parametrize("field,bad", [("end_x", 0), ("event_index", 0), ("branch", 2), ("mass_mg", 7),
                                       ("area_frac", 0.1), ("end_covered", 0), ("box_bl_y", 8)])
def test_reject_inconsistent_csv_and_record(field, bad):
    record, row = example()
    row[field] = bad
    with pytest.raises(ValueError, match="inconsistent"):
        make_plot(record, [row])


@pytest.mark.parametrize("bad", [dict(mass_mg=0), dict(y_factor=0), dict(rate_K_per_min=-1),
                                 dict(xlim=(1, 1)), dict(ylim=(0, math.nan)), dict(corners=((0, 0),) * 4),
                                 dict(corners=((0, 1), (1, 1), (1, 0.2), (0, 0)))])
def test_invalid_calibration(bad):
    record, row = example()
    with pytest.raises(ValueError):
        replace(make_plot(record, [row]).oracle[0], **bad)
