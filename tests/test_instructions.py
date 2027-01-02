"""The trigger is an observed location. The turn is relative to the aircraft."""

import hashlib
import json
from math import pi

import numpy as np
import pytest

pytest.importorskip("PIL")
from bevflight.command import Request
from bevflight.instructions import CuePilot, parse, project_boxes
from bevflight.mapping import Observation, Posterior
from bevflight.model import FlightState, Grid, Land
from bevflight.vision.chart import Chart, Ribbon
from bevflight.zurich import IDS, INDEX


def test_chinese_english_orders_are_equivalent_and_reject_unknown_clauses():
    a = parse("沿着河飞，看到建筑向右转飞行120米，然后左转160米")
    b = parse(
        "Follow the river, when you see a building, turn right and fly 120 m, then turn left and fly 160 metres."
    )
    assert a == b and a.cue == Land.BUILDING and a.prefer == Land.WATER
    assert a == parse(a.describe()) == parse(a.describe("zh"))
    assert [leg.turn for leg in a.legs] == [-1, 1]
    for command in (
        "看到树不要右转",
        "看到树右转，下降5米",
        "看到树右转40米",
        "turn left",
        "when you see a building, don't turn right",
    ):
        with pytest.raises(ValueError):
            parse(command)
    with pytest.raises(ValueError, match="destination"):
        Request.from_json(dict(tile="2680-1248", goal=(0.0, 0.0, 0.0)))


def frame(g, confidence=0.9, count=4, visible=True):
    p = np.zeros((*g.shape, len(Land)), np.float32)
    p[..., 0] = 1.0
    p[18:23, 28:33, Land.BUILDING] = confidence
    p[18:23, 28:33, 0] -= confidence
    z = np.full(g.shape, 12.0)
    return Observation(
        np.full(g.shape, visible),
        z - 12,
        z + 1,
        p,
        posterior=Posterior(z, z * 0.01, np.full(g.shape, count), z - 0.1),
    )


def pilot(chart=None, **kwargs):
    return CuePilot(
        parse("看到楼房右转80米，然后左转100米"),
        Grid(100, 65),
        FlightState((100.0, 100.0, 45.0)),
        220.0,
        8.0,
        chart=chart,
        **kwargs,
    )


def test_cue_requires_actual_movement_and_three_matching_observations():
    x = pilot()
    g = x.grid
    obs = frame(g)
    p = FlightState((100.0, 100.0, 45.0))
    for t in range(3):
        x.observe(p, t, obs)
        assert x.hits == 1
    q = FlightState((115.0, 100.0, 45.0), (7.0, 0.0, 0.0))
    x.observe(q, 3.0, obs)
    assert x.hits == 2
    assert x.update(q, 3.0, None, False) is None
    r = FlightState((128.0, 100.0, 45.0), (7.0, 0.0, 0.0))
    x.observe(r, 4.0, obs)
    assert x.update(r, 4.0, None, False) == "turn right"
    assert x.goal[0] > 128 and x.goal[1] == pytest.approx(20.0)
    assert not x.locked and x.bearing == pytest.approx(-pi / 2)
    assert x.update(FlightState(x.goal), 18.0, None, True) == "turn left"
    assert x.locked and x.bearing == pytest.approx(0)
    assert x.triggers[0]["landmark"]["cue"] == "building"
    assert x.triggers[1]["landmark"] is None


def test_chart_is_only_a_corroborator_never_a_standalone_trigger():
    g = Grid(100, 65)
    prior = np.ones(g.shape, np.float32)
    for obs in (frame(g, count=1), frame(g, confidence=0.01), frame(g, visible=False)):
        x = pilot(prior)
        for t in range(6):
            state = FlightState((100.0 + 5 * t, 100.0, 45.0))
            original = x.observe(state, t, obs)
            assert original is obs and x.hits == 0
        assert x.update(state, 6.0, None, True) == "search_exhausted"
        assert not x.triggers
    x = pilot(prior)
    for t in range(4):
        x.observe(FlightState((100.0 + 8 * t, 100.0, 45.0)), t, frame(g, 0.68))
    assert x.hits == 3 and x.candidate["chart"] == 1
    assert x.candidate["observed"] == pytest.approx(0.68)
    # Votes age out without new observations.
    x.observe(FlightState((132.0, 100.0, 45.0)), 12.0, frame(g, 0.68))
    assert x.hits == 1


def test_boxes_need_a_positive_projection_and_cannot_stack_duplicates():
    class Camera:
        width = 200
        height = 150

        def project(self, points):
            return points[:, :2], points[:, 2]

    pts = np.array([[22.0, 25.0, 20.0], [22.0, 25.0, -20.0], [180.0, 55.0, 5.0]])
    camera = Camera()
    box = (0.8, 15.0, 20.0, 30.0, 40.0)
    a = project_boxes(camera, pts, [box])
    b = project_boxes(
        camera,
        pts,
        [
            box,
            box,
            (0.01, 0, 0, 199, 149),
            (1.0, 15.0, 0.0, -1.0, 20.0),
            (1.0, 0.0, 0.0, 200.0, 150.0),
        ],
    )
    np.testing.assert_array_equal(a, b)
    assert 0 < a[0] < 0.8 and np.all(a[1:] == 0)


def test_box_requirement_rejects_nonmatching_detection():
    class Camera:
        width = 200
        height = 150

        def project(self, points):
            return points[:, :2], points[:, 2]

    for xx, hits in ((10, 0), (150, 3)):
        x = pilot(
            detector=lambda _, xx=xx: [(0.75, xx - 8, 85.0, xx + 8, 115.0)], require_box=True
        )
        for t in range(4):
            x.observe(
                FlightState((100.0 + 8 * t, 100.0, 45.0)), t, frame(x.grid), Camera(), b"frame"
            )
        assert x.hits == hits
        if hits:
            assert x.candidate["peak_box"] > 0.5 and x.updated > 0


def test_ribbon_pays_for_bending_around_a_low_support_gap():
    pytest.importorskip("cv2")
    g = Grid(60, 31)
    a, b = (20.0, 40.0, 35.0), (270.0, 40.0, 35.0)
    p = np.zeros(g.shape, np.float32)
    p[8:21, 4] = 1
    p[20, 4:55] = 1
    p[8:21, 54] = 1
    ribbon = Ribbon.build(g, a, b, p)
    assert ribbon.length > 300.0
    assert ribbon.distance[8, 28] > 45
    assert ribbon.progress[8, 54] == pytest.approx(ribbon.length)
    assert np.isfinite(ribbon.distance).all()
    p.fill(0)
    direct = Ribbon.build(g, a, b, p)
    assert direct.length == 250.0


def test_aerial_posterior_mosaic_stitching_and_tamper_detection(tmp_path):
    parts = {"2680-1247": 0.1, "2681-1247": 0.3, "2680-1248": 0.5, "2681-1248": 0.8}
    meta = dict(source="aerial RGB alone", class_ids=IDS.tolist(), tiles={})
    for key, p in parts.items():
        data = np.zeros((200, 200, len(IDS)), np.uint8)
        data[..., INDEX[Land.ROAD]] = round(p * 255)
        data[..., 0] = 255 - round(p * 255)
        path = tmp_path / (key + ".npz")
        np.savez_compressed(path, prob=data)
        meta["tiles"][key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path / "tiles.json").write_text(json.dumps(meta))
    chart = Chart(tmp_path)
    bounds = (995, 995, 1005, 1005)
    p = chart.probability("2680-1247+2", bounds, Land.ROAD)
    np.testing.assert_allclose(p, [[0.1, 0.3], [0.5, 0.8]], atol=0.002)
    (tmp_path / "2681-1248.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        chart.probability("2680-1247+2", bounds, Land.ROAD)


@pytest.mark.parametrize("cue", [Land.ROAD, Land.WATER])
def test_surface_cues_require_both_live_views_and_a_neighbourhood(cue):
    from bevflight.vision.cue_geometry import surface_gate

    g = Grid(20, 15)
    obs = frame(g)
    a = np.ones(g.shape, np.float32)
    z = np.zeros_like(a)
    alive = surface_gate(cue, obs, a * 100, a * 76, a * 0.45, a * 0.7, a * 0.42)[0]
    assert alive.all()
    for args in (
        (obs, a * 100, a * 92, a, a, a),
        (obs, a * 100, z, z, a, a),
        (obs, a * 90, z, a, z, z),
        (obs, a * 90, z, a, a, z),
        (frame(g, visible=False), a * 85, z, a, a, a),
        (frame(g, count=1), a * 85, z, a, a, a),
    ):
        assert not surface_gate(cue, *args)[0].any()


def test_topology_resists_missing_patch_but_is_not_a_new_view():
    from bevflight.vision.cue_geometry import axial_evidence

    line = np.zeros((21, 21), np.float32)
    line[10, 5:16] = 0.8
    line[10, 10] = 0.0
    copy = line.copy()
    score = axial_evidence(line)
    assert score[10, 10] > 0.7 and score[4, 10] < 0.1
    np.testing.assert_array_equal(line, copy)
