"""Tests for the fixed-height terminal penalty and the short stop fallback."""

import numpy as np
import pytest

from bevflight.geometry import Envelope
from bevflight.model import FlightState, Grid, Limits
from bevflight.navigation import Policy, occlusion_cost
from bevflight.stitch import brake, short_stop
from bevflight.tracking import Plant, Tracker


def test_frontier_density_penalises_holes_without_excluding_them():
    unknown = np.zeros((20, 20), bool)
    unknown[10, 10] = True
    hole = occlusion_cost(unknown)
    assert hole.shape == unknown.shape
    assert 0.85 < hole[10, 10] < 1.0
    unknown[:, 10:] = True
    wide = occlusion_cost(unknown)
    assert wide[10, 9] < hole[10, 9]
    assert np.isfinite(wide).all()
    assert wide.min() >= 0 and wide.max() <= 1
    assert wide[10, 0] == 1.0
    with pytest.raises(ValueError):
        Policy(occlusion_penalty=-0.1)


def test_short_stop_is_jerk_limited_and_checks_full_sweep():
    env = Envelope(Grid(9, 9, 5, 2.5, 2.5), np.zeros((9, 9)), Limits(z_min=25, z_max=100))
    env.required[5, :] = 40
    p = np.array([22.5, 22.5, 30.0])
    v = np.array([0.2, np.sqrt(4 - 0.2**2), 0.0])
    state = FlightState(tuple(p), tuple(v))
    left = p, v, np.zeros(3)
    assert brake(left, env) is None
    ref = short_stop(left, env)
    assert ref is not None and ref.clear(env)
    np.testing.assert_allclose(ref.sample(0)[1], v)
    assert np.linalg.norm(ref.velocity[-1]) < 1e-9
    assert (
        np.max(np.linalg.norm(np.diff(ref.acceleration, axis=0), axis=1))
        <= ref.dt * env.limits.jerk + 1e-7
    )
    vehicle = Plant(state, env.limits)
    tracker = Tracker(env.limits)
    for i in range(len(ref.position) + 5):
        before = vehicle.state.position
        vehicle.step(tracker.command(vehicle.state, ref, i * ref.dt), ref.dt)
        assert env.clear(before, vehicle.state.position)
    assert np.linalg.norm(vehicle.state.velocity) < 0.05
    assert short_stop((p, v * 2, np.zeros(3)), env) is None
    assert short_stop((p, v, np.array([0.5, 0.0, 0.0])), env) is None


def test_level_policy_applies_without_scene_names_or_clearance_changes():
    wide = Limits()
    base = Policy(detail_radius=225, heuristic_weight=1.18, altitude_reserve=0.1)
    assert base.for_limits(wide) is base
    for height in (10, 25, 30):
        level = Limits(z_min=height, z_max=height, clearance=5)
        assert base.for_limits(level, search=True) is base
        policy = base.for_limits(level)
        assert policy.for_limits(level) == policy
        assert policy.heuristic_weight == 1
        assert policy.weights.detour_setback == 1
        assert policy.horizon_penalty == 10
        assert policy.horizon_distance == 50
        assert policy.occlusion_penalty == 6
        assert policy.altitude_reserve == 0.1 and policy.detail_radius == 225
        assert level.clearance == 5 and level.levels.tolist() == [height]


def test_progress_window_ignores_hover_and_resets_when_the_objective_changes():
    from bevflight.navigation import ProgressWindow

    window = ProgressWindow(80.0)
    goal = (200.0, 0.0, 20.0)
    for x in range(0, 90, 10):
        assert not window.add((x, 0.0, 20.0), goal)
    # No phantom travelled distance when hovering or changing altitude.
    for _ in range(100):
        assert not window.add((80.0, 0.0, 30.0), goal)
    assert len(window.samples) == 9
    for x in (70.0, 60.0, 50.0, 40.0):
        window.add((x, 0.0, 20.0), goal)
    assert window.active
    g = Grid(40, 1)
    price = window.price(g, (40.0, 0.0, 20.0), goal, 7.0)
    assert np.isfinite(price).all()
    assert price[0, 3] > price[0, 8] > price[0, 12] > price[0, 20] == 0
    # Just enough forward motion to clear the activation threshold, but
    # not the recovery threshold. Avoid on/off oscillations.
    for x in range(50, 110, 10):
        window.add((x, 0.0, 20.0), goal)
    assert window.active
    assert not window.add((110.0, 0.0, 20.0), goal)
    assert not window.add((90.0, 0.0, 20.0), (0.0, 0.0, 20.0))
    assert len(window.samples) == 1
    with pytest.raises(ValueError):
        Policy(progress_window=-1)
    with pytest.raises(ValueError):
        ProgressWindow(0)


def test_experimental_renewal_is_optional_and_only_extends_verified_frontiers():
    from types import SimpleNamespace

    from bevflight.navigation import Navigator

    g = Grid(14, 14)
    lim = Limits()
    p = np.array([20.0, 20.0, 30.0])
    state = FlightState(tuple(p), (6.0, 0.0, 0.0))
    change = SimpleNamespace(new=np.zeros(g.shape, bool), changed=np.zeros(g.shape, bool))
    known = SimpleNamespace(grid=g)
    flyer = SimpleNamespace(
        goal=(60.0, 20.0, 30.0),
        new_goal_reason="",
        policy=Policy(),
        revision=SimpleNamespace(
            time=0.0,
            plan=SimpleNamespace(frontier=True),
            reference=SimpleNamespace(
                method="line",
                duration=6.0,
                position=np.array([p, p + [20, 0, 0]]),
                sample=lambda t: (p,),
                clear=lambda *a: True,
            ),
        ),
    )
    volume = SimpleNamespace(limits=lim, envelope=None)

    def why(time):
        return Navigator._reason(flyer, state, time, known, change, volume)

    change.new[0, 0] = True
    assert why(2.0) is None
    flyer.policy = Policy(renewal_lead=2.15, renewal_delay=2.0, renewal_speed=3.0)
    assert why(1.0) is None
    assert why(2.0) == "new cells"
    change.new[:] = False
    assert why(2.0) is None
    change.new[0, 0] = True
    flyer.revision.plan.frontier = False
    assert why(2.0) is None
    flyer.revision.reference.clear = lambda *a: False
    assert why(2.0) == "blocked"
    for kwargs in (
        {"renewal_speed": -3},
        {"renewal_lead": np.inf},
        {"renewal_delay": np.nan},
        {"peak_window_scale": 0},
    ):
        with pytest.raises(ValueError):
            Policy(**kwargs)


def test_brake_normal_to_closure_when_diagonal_launch_cannot_stop_on_tangent():
    """Narrow launch from a measured roof-ban test. Follow the whole brake."""
    from bevflight.airframe import vehicle_limits
    from bevflight.bezier import dynamic_mask
    from bevflight.stitch import side_stop

    lim = vehicle_limits((45.0, 65.0), 12.0)
    g = Grid(9, 9, 5, 2.5, 2.5)
    h = np.zeros(g.shape)
    h[:, :4] = np.inf
    h[6:, :6] = np.inf
    env = Envelope(g, h, lim)
    p = np.array([22.5, 22.5, 45.0])
    v = np.array([-1.97, 2.893, 0.0])
    initial = p, v, np.zeros(3)
    assert brake(initial, env) is None and short_stop(initial, env) is None
    ref = side_stop(initial, env)
    assert ref is not None and ref.clear(env)
    assert dynamic_mask(ref._hulls, np.full(len(ref._hulls), ref.dt), lim).all()
    np.testing.assert_allclose(ref.sample(0), initial)
    vehicle = Plant(FlightState(tuple(p), tuple(v)), lim)
    tracker = Tracker(lim, follow_course=True)
    for i in range(len(ref.position) + 6):
        begin = vehicle.state.position
        vehicle.step(tracker.command(vehicle.state, ref, i * ref.dt), ref.dt)
        assert env.clear(begin, vehicle.state.position)
    assert np.linalg.norm(vehicle.state.velocity) < 0.05
    h[5, :] = np.inf
    assert side_stop(initial, env) is None
