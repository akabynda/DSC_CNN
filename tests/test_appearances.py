"""Point targets on repeated DSC views of one event, using the pinned renderer."""
import json
from collections import Counter, defaultdict

import numpy as np
import pytest

from cnn_reader import dataset_audit, geometry, relabel, synthesis as gen
from cnn_reader.corpus import LOSS_KEYS


def render(cfg, seed):
    scene = gen.make_plot(cfg, seed, strict=False)
    rec = gen.record(scene, "example.png")
    rows = gen.rows(scene, "example.png", gen.COLUMNS)
    plot = geometry.make_plot(rec, rows)
    return scene, rec, rows, plot


def test_zoom_panel_retains_every_visible_center():
    keys = ["base-slope", "name-place", "zoom-panel", "event-letter", "letter-case"]
    cfg = gen.load().only([*gen.FIXED, *keys]).set("curve-count", count=11).set("event-number", count=[0, 4])
    seed = 400120000
    scene, rec, rows, plot = render(cfg, seed)
    physical = gen.labels.record(scene, "example.png")
    measured = gen.labels.rows(scene, "example.png", gen.COLUMNS)
    assert measured == rows[:23]
    assert physical["appearances"] == rec["appearances"]
    assert len(geometry.make_plot(physical, measured).truth) == 23
    assert rec["n_curves"] == len(rec["curves"]) == 11
    assert sum(r["axis"] == "main" for r in rows) == 23
    assert sum(r["axis"] == "zoom" for r in rows) == 7
    assert all(r["n_curves"] == 11 for r in rows)
    assert plot.targets["present"].sum() == 30
    assert set(plot.targets["curve"][:23]).isdisjoint(plot.targets["curve"][23:])
    assert (plot.targets["point_y"][:23] > .5).all()
    assert (plot.targets["point_y"][23:] < .5).all()
    axes = rec["geometry"]["axes"]["zoom"]
    left, bottom, width, height = axes["pos"]
    lo, hi = axes["xlim"]
    times = [r["peak_C"] if r["peak_C"] is not None else r["tg_C"] for r in rows[23:]]
    assert sorted(times) == pytest.approx([39.89, 40.82, 45.97, 46.19, 46.50, 58.11, 59.23], abs=.006)
    for t, x, y in zip(times, plot.targets["event_frac"][23:], plot.targets["point_y"][23:], strict=True):
        assert x == pytest.approx(left + width * (t - lo) / (hi - lo), abs=1e-6)
        assert bottom <= y <= bottom + height

    assert plot.targets["endpoint_valid"][23:].sum() == 13
    single = np.flatnonzero(plot.targets["endpoint_valid"][23:].sum(axis=1) == 1) + 23
    assert len(single) == 1 and not plot.targets["area_valid"][single[0]]

    # Reading an archived visual CSV, replaying it and auditing it must count the same rows.
    legacy = dict(rec, image={k: v for k, v in rec["image"].items() if k != "table"})
    assert len(geometry.make_plot(legacy, rows).truth) == 30
    assert relabel._additional_rows(legacy, rec) == set()
    assert len(relabel._additional_rows(physical, rec)) == len(rec["appearances"])
    for record, expected in ((rec, 7), (legacy, 7), (physical, 0)):
        counts = Counter()
        dataset_audit.record_stats(dict(record, selected_extra=keys), counts, defaultdict(Counter),
                                   dict(curves=[11, 11], events=[0, 4]))
        assert counts["additional_events"] == expected


def test_unknown_table_or_appearance_policy_is_rejected():
    for meta in ({"table": "unknown"}, {"appearances": "future"}, {"table": "all"}):
        with pytest.raises(ValueError, match="appearance policy"):
            geometry.includes_appearances(dict(image=meta, path="example.png"))


def test_synthesis_keeps_signal_links_outside_the_target_cache(tmp_path, monkeypatch):
    keys = ["calculated-curve", "zoom-panel"]
    cfg = (gen.load().only([*gen.FIXED, *keys]).set("curve-count", count=1).set("event-number", count=1)
           .set("base", event="melting").set("calculated-curve", height=.8, shift=.2).set("zoom-panel", length=4))
    monkeypatch.setattr(gen, "BASE", cfg, raising=False)
    monkeypatch.setattr(gen, "PLAN", {}, raising=False)
    monkeypatch.setattr(gen, "selection", lambda plan, seed: keys)
    shard = tmp_path / "shard"
    summary = gen.write_shard(shard, iter([gen.render((1002, False))]), 1002, 1)
    assert summary["events"] == summary["anchors"] == 4
    raw = json.loads((shard / "plots.jsonl").read_bytes())
    assert raw["image"]["table"] == "all"
    links = [line["events"][0]["provenance"] for line in [*raw["curves"], *raw["appearances"]]]
    assert Counter(link["event_id"] for link in links) == {"measured/0/0/0/0": 2, "calculated/0/0/0/0": 2}
    with np.load(shard / "targets.npz", allow_pickle=False) as cache:
        assert cache["curve"].tolist() == [0, 1, 2, 3]
        assert set(LOSS_KEYS) <= set(cache.files)
        assert {"provenance", "event_id", "derived_from", "signal", "view"}.isdisjoint(cache.files)
    monkeypatch.setattr(gen, "record", gen.labels.record)
    with pytest.raises(ValueError, match="label policy"):
        gen.render((1002, False))


def test_calculated_peak_and_its_zoom_have_independent_profiles_and_scales():
    cfg = (gen.load().only(["calculated-curve", "zoom-panel", "rotation", "signal-strength"])
           .set("base", event="crystallization", convention="exo_up", noise="medium", baseline="flat")
           .set("calculated-curve", height=.72, shift=.3).set("zoom-panel", length=4)
           .set("signal-strength", factor=2).set("rotation", angle=13))
    _, rec, rows, plot = render(cfg, 1002)
    assert [r["axis"] for r in rows] == ["main", "main", "zoom", "zoom"]
    source, model, copy, second = rows
    assert model["noise"] == "none" and model["noise_sigma"] == 0
    assert second["label"] == model["label"] == "Calculated"
    assert len(set(plot.targets["curve"])) == 4
    dx = rec["curves"][0]["events"][0]["width_K"] * .3
    for field in ("peak_C", "start_C", "end_C"):
        # The truth construction samples the isolated signal at 0.01 K.
        assert model[field] == pytest.approx(source[field] + dx, abs=.011)
        assert second[field] == model[field]
    assert model["area_frac"] / source["area_frac"] == pytest.approx(.72, rel=1e-5)
    assert second["area_frac"] / copy["area_frac"] == pytest.approx(.72, rel=1e-5)
    assert second["area_frac"] != model["area_frac"]
    for row, oracle in zip(rows, plot.oracle, strict=True):
        assert oracle.enthalpy(row["area_frac"]) == pytest.approx(row["dH"])
        assert oracle.temperature(row["peak_x"]/plot.width, 1-row["peak_y"]/plot.height) == pytest.approx(row["peak_C"])


def test_primary_curve_metadata_is_unchanged_by_views():
    cfg = (gen.load().only([*gen.FIXED, "calculated-curve", "zoom-panel", "scan-rate"])
           .set("curve-count", count=4).set("event-number", count=1)
           .set("scan-rate", scope="per curve", rate=[2, 5, 10, 20, 30, 40]))
    _, rec, rows, _ = render(cfg, 105)
    assert rec["rate_K_per_min"] == [5, 40, 5, 40]
    assert rec["rate_K_per_min"] == [c["rate_K_per_min"] for c in rec["curves"]]
    assert len(rec["appearances"]) > 1
    assert all(r["n_curves"] == 4 for r in rows)


@pytest.mark.parametrize("view", ["inset", "zoom-fragment"])
def test_standalone_view_and_independent_masks(view):
    cfg = (gen.load().only([view, "rotation"]).set("base", event="melting")
           .set(view, length=1.1).set("rotation", angle=11))
    _, rec, rows, plot = render(cfg, 1002)
    assert len(rec["appearances"]) == 1 and len(rows) == 2
    assert rows[1]["axis"] == view
    assert rows[1]["peak_C"] == rows[0]["peak_C"]
    assert rows[1]["peak_x"] != rows[0]["peak_x"]
    assert plot.targets["present"][1] and not plot.targets["ignored"][1]
    assert not plot.targets["area_valid"][1]
    assert not plot.targets["boundary_valid"][1]
    assert rows[1]["noise_sigma"] == rows[0]["noise_sigma"]


def test_insets_keep_distinct_panel_and_curve_identities():
    cfg = (gen.load().only(["panels", "inset", "return-loop"])
           .set("panels", rows=2, cols=1).set("inset", length=60)
           .set("base", event="crystallization"))
    _, rec, rows, plot = render(cfg, 124)
    assert len(rec["panels"]) == 1
    assert {(r["panel"], r["axis"]) for r in rows} == {
        (0, "main"), (0, "inset"), (1, "main"), (1, "inset")}
    assert len(set(plot.targets["curve"])) == 4
    assert {r["branch"] for r in rows if r["axis"] == "inset"} == {0, 1}


def test_different_quantity_and_empty_curve_create_no_extra_targets():
    _, rec, rows, plot = render(gen.load().only(["inset-other", "second-quantity"]), 3)
    assert not rec["appearances"] and len(rows) == len(plot.truth) == 1
    assert all(r["axis"] == "main" for r in rows)
    cfg = (gen.load().only(["event-number", "zoom-panel", "calculated-curve"])
           .set("event-number", count=[0, 1]))
    _, rec, rows, plot = render(cfg, 400840000)
    assert not rec["appearances"] and not rows and not plot.truth
