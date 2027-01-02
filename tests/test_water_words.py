"""Check cue specificity, negative controls and the distance convention."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")

from bevflight.model import Land
from bevflight.water import WaterGuide, WaterOrder, evidence
from bevflight.water_cli import grade

RAW = dict(tile="2679-1250", start=[300.0, 300.0, 70.0], yaw_deg=0, scan_m=180.0)


def order(prompt):
    return WaterOrder.from_json(dict(RAW, prompt=prompt))


def test_independent_noun_same_scan():
    a = order("当看到河流后向右转飞行120米，再左转飞行150米")
    b = order("当看到游泳池后向右转飞行120米，再左转飞行150米")
    assert a.kind == "river" and b.kind == "pool"
    assert a.request == b.request
    assert a.request.route() == b.request.route()
    for item in [
        a,
        b,
        order("When you see a lake, turn right and fly 120 m, then turn left and fly 150 m"),
    ]:
        for lang in ("zh", "en"):
            other = order(item.describe(lang))
            assert other.request.order == a.request.order and item.kind == other.kind
    pref = order("沿河飞行，看到湖面后左转")
    assert pref.kind == "lake" and pref.request.order.prefer == Land.WATER
    assert order(pref.describe("en")).kind == "lake"


def test_only_supported_cues_no_hidden_coordinates():
    for prompt in [
        "看到水体后左转",
        "不要看到湖面后左转",
        "when you see a riverbed, turn left",
        "after seeing a river, turn right and land",
        "发现河流或湖面后右转",
    ]:
        with pytest.raises(ValueError):
            order(prompt)
    with pytest.raises(ValueError):
        WaterOrder.from_json(dict(RAW, prompt="看见湖面右转", goal=[10, 20, 30]))


def test_wrong_water_type_never_proposes_or_creates_a_cell():
    pytest.importorskip("cv2")
    cover = np.zeros((20, 20, 7), np.float32)
    cover[8:13, 8:13, 1] = 0.5
    rgb = np.ones(cover.shape[:2], np.float32)
    for name in ("pool", "lake"):
        assert not evidence(name, cover, rgb).any()
    wet = evidence("river", cover, rgb)
    assert wet[10, 10] > 0.9 and not wet[:7].any()
    assert 0 < wet[7, 10] < wet[8, 10]
    assert np.all(rgb == 1)
    cover[8, 9, 1] = np.nan
    with pytest.raises(ValueError):
        evidence("river", cover, rgb)


def test_different_charts_stay_separate():
    pytest.importorskip("cv2")

    class Provider:
        digest = "a" * 64

        def probability(self, key, crop, kind):
            return np.ones((8, 8), np.float32)

        def read(self, key, crop):
            cover = np.zeros((8, 8, 7), np.float32)
            cover[:, :, 3] = 0.85
            return cover

    chart = Provider()
    lake, pool = (WaterGuide(t, chart, chart) for t in ("lake", "pool"))
    assert lake.digest != pool.digest
    assert not lake.probability("test", None, Land.WATER).any()
    assert pool.probability("test", None, Land.WATER).min() > 0.5
    with pytest.raises(ValueError):
        lake.probability("test", None, Land.TREE)


def test_a_pool_match_does_not_pass_a_river_command():
    item = order("看到河流后左转")
    scene = np.zeros((200, 200), np.uint8)
    scene[60, 70] = 3
    record = dict(
        legs=[dict(landmark=dict(point=[352.5, 302.5, 0]))],
        reference_distance_m=0.0,
        safe=True,
        followed=True,
    )
    assert grade(item, record, scene, absent=False)["outcome"] == "wrong_cell"
    assert grade(item, record, scene, absent=True)["outcome"] == "false_turn"
    scene[60, 72] = 1
    assert grade(item, record, scene, absent=False)["typed_gap_m"] == 7.5
    assert grade(item, record, scene, absent=False)["passed"]
    assert not grade(item, dict(record, safe=False), scene, absent=False)["passed"]
    scene[60, 72] = 0
    scene[60, 73] = 1
    assert not grade(item, record, scene, absent=False)["passed"]
    for stopped in [True, False]:
        r = dict(record, legs=[], stopped_without_trigger=stopped)
        assert grade(item, r, scene, absent=True)["passed"] == stopped
        assert not grade(item, r, scene, absent=False)["passed"]


def test_matched_phrases_never_change_a_motion_setting():
    path = Path(__file__).resolve().parents[1] / "reports/hydro/pairs.json"
    cases = json.loads(path.read_text())
    assert len(cases) == 72
    for example in cases.values():
        a, b = (WaterOrder.from_json(example[v]) for v in ("asked", "foil"))
        assert a.request == b.request and a.kind != b.kind
        assert a.describe("zh").split("后", 1)[1] == b.describe("zh").split("后", 1)[1]
