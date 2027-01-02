"""Event selection, provable free space and C² reference changes."""

from math import pi

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.bezier import dynamic_mask
from bevflight.continuity import Horizon, directional_prices
from bevflight.costs import CostVolume, Weights
from bevflight.mapping import Observation, WorldMap
from bevflight.mission import Mission, Rule
from bevflight.model import FlightState, Grid, Land
from bevflight.rays import RayMemory, visible_tops
from bevflight.stitch import retain_prefix
from bevflight.trajectory import Trajectory, make_trajectory


def straight(length=320):
    t = np.arange(length * 10 // 8 + 1) * 0.1
    z = np.zeros_like(t)
    return Trajectory(
        0.1,
        np.column_stack((10 + 8 * t, z + 30, z + 25)),
        np.column_stack((z + 8, z, z)),
        np.zeros((len(t), 3)),
        "straight",
    )


def surface(speed=8):
    g = Grid(75, 15)
    m = WorldMap(g)
    m.update(
        Observation(
            np.ones(g.shape, bool),
            np.zeros(g.shape),
            np.zeros(g.shape),
            np.full(g.shape, Land.OTHER),
        ),
        0.0,
    )
    return m, CostVolume(m, vehicle_limits((25, 25), speed))


def test_direction_and_progress_without_forbidding_retreat():
    g = Grid(31, 31)
    s = FlightState((75, 75, 20), (8, 0, 0))
    price, terminal = directional_prices(g, s, (150, 75, 20), 180, 140)
    assert 0 == price[15, 19] < price[19, 15] < price[15, 11]
    assert price[15, 15] == 0
    assert terminal[15, 26] < terminal[15, 18] < terminal[15, 11]
    assert np.isfinite(terminal).all() and np.min(terminal) >= 0
    reverse = FlightState(s.position, (-8, 0, 0), pi)
    costs, _ = directional_prices(g, reverse, (0, 75, 20), 180, 140)
    np.testing.assert_allclose(price[:, ::-1], costs, atol=1.0e-8)


def test_renew_by_distance_or_need_to_brake_not_every_frame():
    m, v = surface()
    old = straight()
    h = Horizon.start(old, m, v)
    for i in range(1, 25):
        state = FlightState(tuple(old.sample(i)[0]), (8, 0, 0))
        assert h.trigger(old, i, True, state, m, v, 200) is None
    state = FlightState(tuple(old.sample(25)[0]), (8, 0, 0))
    assert h.trigger(old, 25, True, state, m, v, 200) == "horizon"
    assert h.trigger(old, 25, False, state, m, v, 200) is None
    short = straight(128)
    h = Horizon.start(short, m, v)
    assert (
        h.trigger(short, 13, True, FlightState((114, 30, 25), (8, 0, 0)), m, v, 200) == "frontier"
    )


def test_new_risk_is_local_and_does_not_repeat():
    m, v = surface()
    old = straight()
    state = FlightState((26, 30, 25), (8, 0, 0))
    h = Horizon.start(old, m, v)
    m.top[6, 51] = 24.0
    m.top[6, 9] = 20.1
    assert h.trigger(old, 2, True, state, m, v, 200) is None
    m.top[6, 9] = 23.5
    assert h.trigger(old, 2, True, state, m, v, 200) == "new risk"
    assert h.trigger(old, 3, True, state, m, v, 200) is None
    # Even a risk below the next debounce threshold can be a hard block.
    m.top[6, 9] = 25.0
    assert not old.clear(CostVolume(m, v.limits).envelope, 2.0)


def test_match_old_reference_then_validate_whole_path():
    m, v = surface()
    old = straight()
    route = make_trajectory(
        [[26, 30, 25], [86, 30, 25], [145, 45, 25], [230, 50, 25]],
        v.envelope,
        (8, 0, 0),
        flowing=True,
    )
    ref, seam = retain_prefix(old, 2.0, route, v.envelope)
    assert seam.retained >= 1.5 and max(seam.after) < 1.0e-7
    for t in np.linspace(0, seam.retained, 19):
        np.testing.assert_allclose(ref.sample(t), old.sample(2.0 + t), atol=1.0e-6)
    assert ref.clear(v.envelope)
    np.testing.assert_allclose(ref.position[-1], route.position[-1])
    assert dynamic_mask(ref._hulls, np.full(len(ref._hulls), ref.dt), v.limits).all()
    m.top[6, 7] = 40.0
    assert retain_prefix(old, 2.0, route, CostVolume(m, v.limits).envelope) is None


def test_static_ray_bounds_never_erase_tall_intervening_cells():
    g = Grid(47, 29, 5.0, 2.5, 2.5)
    rng = np.random.default_rng(724)
    memory = RayMemory(g, 70)
    top = rng.uniform(0, 76, g.shape)
    x, y = g.axes()
    evidence = 0
    for i in range(25):
        a, b = rng.uniform((12, 10), (200, 133))
        if i % 2 == 0:
            a, b = g.centre(*g.index(a, b))
        eye = (a, b, 80.0)
        visible = visible_tops(g, top, eye, rng.random(g.shape) < 0.4)
        bounds = memory.update(
            eye, visible, np.where(visible, top + rng.random(g.shape) * 0.35, np.nan)
        )
        assert np.all(bounds >= top)
        keep = np.hypot(x[None, :] - a, y[:, None] - b) <= 70.0
        assert np.isinf(bounds[~keep | visible]).all()
        evidence += np.isfinite(bounds).sum()
    assert evidence > 100 and memory.nbytes < top.nbytes * 2
    with pytest.raises(ValueError):
        memory.update(eye, visible, np.full(g.shape, np.nan))


def test_a_ray_alone_cannot_clear_a_semantic_prohibition():
    m, v = surface()
    ix = (3, 5)
    m.weight[ix] = 0
    m.free_above[ix] = 23.0
    m.probs[ix] = 0
    volume = CostVolume(m, v.limits)
    assert volume.known[ix] and volume.free[0, 3, 5] and not m.known[ix]
    assert not CostVolume(m, v.limits, Weights(forbidden=(Land.BUILDING,))).free[0, 3, 5]
    ban = Mission((Rule(Land.BUILDING, "exclude"),))
    assert not CostVolume(m, v.limits, mission=ban).free[0, 3, 5]
    m.free_above[ix] = 25.0
    assert not CostVolume(m, v.limits).free[0, 3, 5]


def test_branch_price_is_soft_and_independent_of_the_land_class():
    from bevflight.continuity import continuation_price

    g = Grid(25, 21)
    goal = (100, 50, 30)
    first = FlightState((25, 50, 30), yaw=0.0)
    assert np.max(continuation_price(g, first, goal, 3.2)) == 0.0
    misaligned = FlightState(first.position, yaw=pi / 6)
    prices = continuation_price(g, misaligned, goal, 3.2)
    assert prices[10, 9] == 0
    assert 0 < prices[12, 9] < prices[20, 9]
    assert prices[20, 9] == pytest.approx(prices[0, 9])
    assert np.isfinite(prices).all()
    assert not continuation_price(g, misaligned, goal, 0).any()
    assert not continuation_price(g, misaligned, first.position, 1.0).any()


def test_speed_ripple_observes_interior_not_just_the_two_endpoints():
    from bevflight.stitch import speed_ripple

    # Same initial and final speed. A dip between the ends costs more.
    points = np.zeros((3, 6, 3))
    polygon = np.array([[12] * 5, [12, 11.5, 10, 11.5, 12], [12, 10, 7, 10, 12]])
    points[:, 1:, 0] = np.cumsum(polygon, axis=1)
    costs = speed_ripple(points, np.full((3, 1, 1), 5.0), 12.0)
    assert costs[0] == pytest.approx(0.0) and costs[0] < costs[1] < costs[2]


@pytest.mark.parametrize("target", [12.0, 20.0])
def test_high_speed_joins_accept_only_checked_curves(target):
    m, v = surface(target)
    old = straight()
    raw = make_trajectory(
        [[26, 30, 25], [90, 30, 25], [150, 45, 25], [295, 50, 25]],
        v.envelope,
        (8, 0, 0),
        flowing=True,
    )
    ref, seam = retain_prefix(old, 2.0, raw, v.envelope, lead=1.0)
    assert ref.clear(v.envelope) and max(seam.after) < 1.0e-6
    assert dynamic_mask(ref._hulls, np.full(len(ref._hulls), ref.dt), v.limits).all()


def test_retarget_brakes_instead_of_rejecting_the_same_splice(monkeypatch):
    import bevflight.navigation as n
    from bevflight.mapping import Change
    from bevflight.planner import Plan

    old = straight()
    m, v = surface()
    nav = n.Navigator(m.grid, (330.0, 30.0, 25.0), v.limits)
    nav.revision = n.Revision(
        0.0, "initial", Plan(old.position, [], 0.0, 0, 1, True, nav.goal, 0.0), old
    )
    nav.horizon = Horizon.start(old, m, v)
    nav.retarget((37.0, 30.0, 25.0), "target confirmed")
    state = FlightState((26.0, 30.0, 25.0), (8.0, 0.0, 0.0))
    empty = Change(m.visible, m.visible)
    monkeypatch.setattr(n, "stitch", lambda *args, **kw: None)
    change = nav.decide(state, 2.0, m, empty)
    assert change.reference.method == "C2 stop" and change.seam.method == "brake"
    assert max(change.seam.after) < 1.0e-7
    assert change.reference.clear(v.envelope)
    assert nav._reason(state, 2.0, m, empty, v) is None
    ref = change.reference
    end = FlightState(tuple(ref.position[-1]))
    assert nav._reason(end, 2.0 + ref.duration + 0.01, m, empty, v) == "after braking"


def test_retry_hold_never_delays_a_new_hazard():
    from bevflight.mapping import Change
    from bevflight.navigation import Navigator, Revision
    from bevflight.planner import Plan

    m, v = surface()
    nav = Navigator(m.grid, (330.0, 30.0, 25.0), v.limits)
    old = straight()
    nav.revision = Revision(
        0.0, "initial", Plan(old.position, [], 0.0, 0, 1, True, nav.goal, 0.0), old
    )
    nav.horizon = Horizon.start(old, m, v)
    state = FlightState((210.0, 30.0, 25.0), (8.0, 0.0, 0.0))
    empty = Change(m.visible, m.visible)
    nav.retry_after = 27.0
    assert nav._reason(state, 25.0, m, empty, v) is None
    m.top[6, 46] = 23.5
    assert nav._reason(state, 25.0, m, empty, v) == "new risk"
    m.top[6, 46] = 26.0
    assert nav._reason(state, 25.0, m, empty, CostVolume(m, v.limits)) == "blocked"
    nav.retarget((250.0, 30.0, 25.0), "checkpoint")
    assert nav.retry_after == 0.0


def test_direct_return_cannot_discard_a_compatible_certified_shadow():
    from dataclasses import replace

    from bevflight.mapping import Posterior

    g = Grid(9, 5, 5.0, 2.5, 2.5)
    ray = RayMemory(g, 120.0)
    mask = np.zeros(g.shape, bool)
    mask[2, 7] = True
    old = ray.update((2.5, 12.5, 35.0), mask, np.full(g.shape, 33.8))
    target = (2, 5)
    assert 33.8 <= old[target] < 35.0
    hit = np.zeros(g.shape, bool)
    hit[target] = True
    z = np.full(g.shape, 35.11)
    p = Posterior(z - 0.6, np.ones(g.shape), hit.astype(int), z - 1.5)
    obs = Observation(hit, z - 1.0, z, np.zeros(g.shape, int), posterior=p)
    clipped = ray.intersect(obs)
    assert clipped.top[target] == old[target]
    assert clipped.posterior.mean[target] <= clipped.top[target]
    assert obs.top[target] == 35.11
    assert clipped.semantic is obs.semantic and clipped.visible is hit
    high = replace(obs, posterior=replace(p, lower=z - 0.01))
    assert ray.intersect(high).top[target] == 35.11
    assert ray.intersect(replace(obs, posterior=None)).top[target] == 35.11
    ray.update((2.5, 12.5, 35.0), hit, z)
    assert ray.intersect(obs).top[target] == 35.11


@pytest.mark.parametrize("speed", [12.0, 20.0])
def test_analytic_cruise_respects_hulls_and_preserves_a_moving_prefix(speed):
    from bevflight.cruise import carry

    _, volume = surface(speed)
    points = np.asarray([[10.0, 30.0, 25.0], [188.0, 30.0, 25.0]])
    launch = (points[0], np.array([2.0, 0.0, 0.0]), np.zeros(3))
    first, seam = carry(points, volume, launch)
    assert seam is None and first.clear(volume.envelope)
    # Observe a new frontier while still accelerating.
    elapsed = 2.3
    here = first.sample(elapsed)
    assert np.linalg.norm(here[2]) > 1.0
    goal = np.array([215.0, 37.0, 25.0])
    result = carry(np.vstack((here[0], goal)), volume, here, first, elapsed)
    assert result is not None
    curve, seam = result
    assert max(seam.after) < 1.0e-8 and seam.retained >= 0.3
    for dt in np.linspace(0.0, seam.retained, 31):
        np.testing.assert_allclose(curve.sample(dt), first.sample(elapsed + dt), atol=1.0e-7)
    assert curve.clear(volume.envelope)
    assert dynamic_mask(curve._hulls, np.full(len(curve._hulls), curve.dt), volume.limits).all()
    np.testing.assert_allclose(curve.position[-1], goal, atol=1.0e-8)
    assert np.max(abs(curve.velocity[-1])) < 1.0e-8
    assert np.max(abs(curve.acceleration[-1])) < 1.0e-8


def test_cruise_cannot_shortcut_an_obstacle_corner_or_vertical_plan():
    from bevflight.cruise import carry

    m, v = surface(20.0)
    m.top[6, 22] = 28.0
    volume = CostVolume(m, v.limits)
    a = np.array([10.0, 30.0, 25.0])
    b = np.array([200.0, 30.0, 25.0])
    here = (a, np.array([5.0, 0.0, 0.0]), np.zeros(3))
    assert carry(np.vstack((a, [110.0, 41.0, 25.0], b)), volume, here) is None
    _, clear = surface(20.0)
    assert carry(np.vstack((a, [110.0, 41.0, 30.0], b)), clear, here) is None
    assert carry(np.vstack((a, [110.0, 62.0, 25.0], b)), clear, here) is None
    assert carry(np.vstack((a, b)), clear, (a, -here[1], here[2])) is None


def test_unseen_top_below_ray_offers_a_stop_but_no_executable_edge():
    from bevflight.planner import NoPath, plan

    m, v = surface(12)
    goal = (210.0, 30.0, 25.0)
    m.weight[6, 42] = 0.0
    m.free_above[6, 42] = 29.0
    vol = CostVolume(m, v.limits)
    p = FlightState((100.0, 30.0, 25.0), (12.0, 0.0, 0.0))
    assert not vol.envelope.clear(p.position, goal)
    with pytest.raises(NoPath):
        plan(vol, p, goal, terminal_view=False)
    route = plan(vol, p, goal, terminal_view=True)
    assert route.frontier and route.tail_cost > 0
    assert 0 < np.linalg.norm(route.points[-1] - goal) < 8.0
    assert all(
        vol.envelope.clear(a, b) for a, b in zip(route.points[:-1], route.points[1:], strict=True)
    )
    assert not vol.envelope.clear(route.points[-1], goal)
    # Real positive obstacle evidence cannot be erased by this rule.
    m.weight[6, 42] = 1.0
    m.top[6, 42] = 30.0
    with pytest.raises(NoPath):
        plan(CostVolume(m, v.limits), p, goal, terminal_view=True)


def test_last_frontier_waits_for_terminal_view_and_still_checks_risk():
    from bevflight.mapping import Change
    from bevflight.navigation import Navigator, Revision
    from bevflight.planner import Plan

    m, v = surface()
    goal = (145.0, 30.0, 25.0)
    ref = straight(128)
    nav = Navigator(m.grid, goal, v.limits)
    nav.revision = Revision(
        0.0, "initial", Plan(ref.position, [], 0.0, 0, 1, True, goal, 0.0), ref
    )
    nav.horizon = Horizon.start(ref, m, v)
    state = FlightState((114.0, 30.0, 25.0), (8.0, 0.0, 0.0))
    empty = Change(m.visible, m.visible)
    m.weight[6, 29] = 0
    m.free_above[6, 29] = 30.0
    pending = CostVolume(m, v.limits)
    assert nav._reason(state, 13.0, m, empty, pending) is None
    m.top[6, 25] = 23.7
    assert nav._reason(state, 13.0, m, empty, pending) == "new risk"
    m.top[6, 25] = 0
    m.weight[6, 29] = 1
    assert nav._reason(state, 13.0, m, empty, CostVolume(m, v.limits)) == "frontier"


def test_goal_revealed_in_front_of_a_long_detour_prompts_early_approach():
    from bevflight.mapping import Change
    from bevflight.navigation import Navigator, Revision
    from bevflight.planner import Plan

    m, vol = surface(12)
    goal = (90.0, 45.0, 25.0)
    ref = straight()
    nav = Navigator(m.grid, goal, vol.limits)
    nav.revision = Revision(
        0.0, "initial", Plan(ref.position, [], 0.0, 0, 1, True, goal, 0.0), ref
    )
    nav.horizon = Horizon.start(ref, m, vol)
    state = FlightState((74.0, 30.0, 25.0), (8.0, 0.0, 0.0))
    empty = Change(m.visible, m.visible)
    assert nav._reason(state, 8.0, m, empty, vol) == "goal visible"
    m.top[8, 17] = 40.0
    assert nav._reason(state, 8.0, m, empty, CostVolume(m, vol.limits)) is None
    m.top[6, 17] = 40.0
    assert nav._reason(state, 8.0, m, empty, CostVolume(m, vol.limits)) == "blocked"
