"""A plant overshoot must not turn into an expanded flight envelope."""

from types import SimpleNamespace

import numpy as np
import pytest

from bevflight.geometry import Envelope
from bevflight.model import Grid, Limits
from bevflight.navigation import Policy
from bevflight.planner import NoPath, _anchor
from bevflight.vision.arrival import Arrival, Connected, approach
from bevflight.vision.terrain_route import Readings


@pytest.mark.parametrize("z,expected", [(55, 55.10), (105, 104.90), (72, 72), (104.95, 104.90)])
def test_guard_only_near_limit(z, expected):
    assert approach((23, 21, z), 55, 105, 0.10, 1.75) == (23, 21, expected)
    assert approach((23, 21, z), 55, 105, 0, 1.75) == (23, 21, z)


def test_strict_endpoint_not_silently_reinterpreted():
    with pytest.raises(ValueError):
        approach((23, 21, 105.0001), 55, 105, 0.1, 1.75)
    assert approach((23, 21, 55), 55, 55, 0.1, 1.75) == (23, 21, 55)
    assert approach((23, 21, 105), 55, 105, 0.1, 0.04) == (23, 21, 104.99)


def test_reproduce_anchor_rejection_at_ceiling():
    g = Grid(5, 5)
    env = Envelope(g, np.full(g.shape, 78.0), Limits(z_min=55, z_max=105))
    v = SimpleNamespace(
        grid=g,
        known=np.ones(g.shape, bool),
        z=env.limits.levels,
        free=np.ones((11, 5, 5), bool),
        envelope=env,
    )
    for dz in (0.00004645682581, 0.00008163275149):
        with pytest.raises(NoPath, match="height"):
            _anchor(v, (10, 10, 105 + dz))
        assert _anchor(v, (10, 10, 105)) == (2, 2, 10)
        assert _anchor(v, (10, 10, 104.9 + dz)) == (2, 2, 10)


@pytest.mark.parametrize("source", ["none", "range", "observation", "fence"])
def test_ceiling_descent_requires_a_clear_proposal(monkeypatch, source):
    if source == "none":
        pytest.importorskip("cv2", reason="The accepted 3D proposal uses the city altitude filter")
    g = Grid(62, 21)
    nav = Arrival.__new__(Arrival)
    nav.motion_limits = Limits(z_min=55, z_max=105, cruise=21, nominal=20)
    nav.goal = (245, 50, 105)
    nav.policy = Policy(altitude_reserve=0.10)
    nav.readings = Readings(np.full(g.shape, 400, np.int16), np.ones(g.shape, np.uint8))
    nav.fence = np.zeros(g.shape, bool)
    nav.route_record = {}
    nav.corridor_guide = None
    nav.course = SimpleNamespace(
        points=np.c_[np.arange(20, 246, 5), np.full(46, 50.0)], length=225.0
    )
    m = SimpleNamespace(grid=g, known=np.ones(g.shape, bool), top=np.full(g.shape, 40.0))
    if source == "range":
        nav.readings.surface_dm[10, 49] = 1050
    if source == "observation":
        m.top[10, 49] = 104.95
    if source == "fence":
        nav.fence[10, 49] = True
    old = (SimpleNamespace(duration=35.0), None)
    monkeypatch.setattr(Connected, "_propose", lambda *args: old)
    left = (np.array([20.0, 50.0, 60.0]), np.zeros(3), np.zeros(3))
    proposal = nav._propose(None, 0.0, m, left)
    assert nav.goal == (245, 50, 105)
    if source == "none":
        assert proposal[0].position[-1, 2] == pytest.approx(104.9)
        assert np.linalg.norm(proposal[0].velocity[-1]) < 1e-6
        assert nav.route_record["tracking_room"]["requested"] == nav.goal
    else:
        assert proposal is old
        assert nav.route_record == {}
