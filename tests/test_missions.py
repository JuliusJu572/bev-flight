"""Online rules, motion, replay isolation and semantic search regressions."""

from dataclasses import replace
from math import pi
from types import SimpleNamespace

import numpy as np
import pytest

from bevflight import FlightState, Grid, Land
from bevflight.city import box_target, prompt_words
from bevflight.comfort import axes, reversals, transition_cost
from bevflight.exploration import Detection, Search, sweep
from bevflight.mission import Mission, Rule, footprint_distance
from bevflight.navigation import Policy
from bevflight.report import write_replay, write_tables
from bevflight.simulation import simulate
from bevflight.vision.camera import rig
from bevflight.world import Footprint, load_scene


def test_exponential_buffer_and_flat_corridor():
    mask = np.zeros((3, 4), bool)
    mask[1, 1] = True
    d = footprint_distance(mask, 5)
    assert d[1, 2] == 2.5
    assert d[0, 2] == pytest.approx(np.sqrt(12.5))
    blocked, cost = Rule(Land.BUILDING, "exclude", 3.0, 5.0, 2.5).apply(d)
    assert blocked[1, 2] and not blocked[1, 3]
    assert cost[1, 3] == pytest.approx(3 / np.e)
    no, follow = Rule(Land.WATER, "follow", 2.0, 7.0, 2.5).apply(d)
    assert not no.any() and follow[1, 1] == follow[1, 2] == 0 < follow[1, 3]
    assert np.isinf(footprint_distance(~np.ones_like(mask), 5)).all()


@pytest.mark.parametrize("yaw", [0.0, pi / 2, pi, -pi / 2])
def test_heading_aligned_footprint(yaw):
    g = Grid(101, 101, 5, -250, -250)
    state = FlightState((0.0, 0.0, 30.0), yaw=yaw)
    visible = Footprint().mask(g, state)
    assert visible.sum() == 60 * 40
    x, y = np.meshgrid(*g.axes())
    along = x * np.cos(yaw) + y * np.sin(yaw)
    across = y * np.cos(yaw) - x * np.sin(yaw)
    assert np.allclose([along[visible].min(), along[visible].max()], [-100, 195])
    assert np.allclose([across[visible].min(), across[visible].max()], [-100, 95])


def test_comfort_is_directional_and_yaw_relative():
    x = np.array([7.0, 0.0, 0.0])
    y = np.array([0.0, 7.0, 0.0])
    np.testing.assert_allclose(axes(y, pi / 2), x, atol=1e-8)
    assert transition_cost(x, x, 0, 1, 7) == 0
    assert transition_cost(x, y, 0, 1, 7) == pytest.approx(transition_cost(y, -x, pi / 2, 1, 7))
    assert transition_cost(x, y, 0, 1, 7) < transition_cost(x, -x, 0, 1, 7)
    assert reversals([6.8, 7, 7.2, 7, 6.8]) == 0
    assert reversals([7, 5, 7, 5, 7]) == 3


def test_controlled_handoff_beats_raw_in_same_scene():
    scene = load_scene("crossing")
    smooth = simulate(scene)
    raw = simulate(scene, policy=Policy(smooth_handoff=False))
    assert raw.status == smooth.status == "arrived"
    metrics = smooth.metrics()
    assert metrics["peak_switch_command_step_mps"] < raw.metrics()["peak_switch_command_step_mps"]
    assert metrics["tracking_rmse_m"] < raw.metrics()["tracking_rmse_m"]
    for a, b in zip(smooth.revisions, smooth.revisions[1:], strict=False):
        old = a.reference.sample(b.time - a.time)
        new = b.reference.sample(0)
        for left, right in zip(old, new, strict=True):
            np.testing.assert_allclose(left, right, atol=2e-6)


def test_target_requires_new_poses_and_consistency():
    points = sweep(0, 150, 0, 100, 100, 30.0)
    assert points == [(150.0, 0.0, 30.0), (150.0, 100.0, 30.0), (0.0, 100.0, 30.0)]
    search = Search("足球场", points)
    observer = SimpleNamespace(detection=Detection((2, 4), (80, 8, 1), 0.9, "test"))
    state = FlightState((0.0, 0.0, 30.0))
    for i in range(3):
        assert search.update(state, i, observer, False) is None
    assert len(search.votes) == 1
    observer.detection = Detection((3, 7), (30.0, 10.0, 0.0), 0.8, "test")
    for x in (5, 10, 15):
        search.update(FlightState((x, 0, 30.0 - 2e-12)), 2 + x / 5, observer, False)
    assert search.locked and search.goal == (30.0, 10.0, 30.0)
    assert search.events[0]["goal"] == points[0] and not search.events[0]["locked"]
    assert search.events[-1]["reason"] == "target confirmed"
    miss = Search("school", points[:1])
    observer.detection = None
    assert miss.update(state, 0, observer, True) == "search_exhausted"
    assert not miss.locked


def test_detector_box_geometry_and_invalid_range():
    c = rig(FlightState((10.0, 20.0, 30.0)), 101, 101)[1]
    image = SimpleNamespace(depth=np.full((101, 101), 20.0))
    hit = box_target(c, image, [(0.9, 30.0, 30.0, 70.0, 70.0)])
    assert hit is not None
    np.testing.assert_allclose(hit.point, [10, 20, 10], atol=1e-6)
    image.depth.fill(0)
    assert box_target(c, image, [(0.9, 30.0, 30.0, 70.0, 70.0)]) is None
    assert prompt_words("帮我找到足球场")[0] == "soccer field"
    assert prompt_words("school")[0] == "school"


def test_replay_is_offline_and_escapes_input(tmp_path):
    scene = replace(load_scene("clear"), name="</script><script>alert(1)</script>")
    run = simulate(scene)
    write_replay(tmp_path / "replay.html", {"main": run}, "zh")
    doc = (tmp_path / "replay.html").read_text()
    assert doc.count("</script>") == 1 and scene.name not in doc
    assert "__FLIGHT_DATA__" not in doc and "makeChase" in doc
    assert "<script src=" not in doc
    write_tables(tmp_path, run)
    assert {p.name for p in tmp_path.iterdir()} >= {
        "flight.csv",
        "references.csv",
        "comfort.csv",
        "events.json",
        "settings.json",
        "metrics.json",
    }


def test_mission_no_fly_is_column_wide():
    scene = load_scene("campus")
    field = scene.mission.field(scene.grid, scene.semantic, np.ones(scene.grid.shape, bool))
    assert field.blocked[scene.semantic == Land.BUILDING].all()
    bare = Mission().field(scene.grid, scene.semantic, np.ones(scene.grid.shape, bool))
    assert not bare.blocked.any()
