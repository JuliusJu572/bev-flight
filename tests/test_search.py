from dataclasses import replace
from math import pi

import numpy as np
import pytest

from bevflight import FlightState, Grid, Land, Limits
from bevflight.costs import CostVolume, Weights
from bevflight.geometry import crossed_cells
from bevflight.mapping import Observation, WorldMap
from bevflight.planner import NoPath, plan
from bevflight.world import load_scene, observe


def mapped(top, *, limits=None, known=None):
    g = Grid(top.shape[1], top.shape[0])
    m = WorldMap(g)
    mask = known if known is not None else np.ones(g.shape, bool)
    m.update(Observation(mask, np.zeros(g.shape), top, np.zeros(g.shape, dtype=int)), 0.0)
    return CostVolume(m, limits or Limits())


def test_closed_slabs_and_diagonal_corner_cutting():
    top = np.array([[0.0, 90.0], [90.0, 0.0]])
    v = mapped(top, limits=Limits(radius=0.0))
    a, b = (0, 0, 20), (5, 5, 20)
    assert len(list(crossed_cells(v.grid, a, b))) == 4
    assert not v.envelope.clear(a, b)
    with pytest.raises(NoPath):
        plan(v, FlightState(a), b)


def test_sloped_segment_can_collide_even_with_valid_endpoints():
    # The footprint reaches the 18 m roof while still climbing at 16.5 m.
    v = mapped(np.array([[0.0, 18.0]]))
    a, b = (0.0, 0.0, 15.0), (5.0, 0.0, 20.0)
    assert v.envelope.clear(a, a) and v.envelope.clear(b, b)
    assert not v.envelope.clear(a, b)
    assert not v.envelope.clear(b, a)
    route = plan(v, FlightState(a), b)
    assert len(route.nodes) > 2
    assert v.envelope.clear_path(route.points)


@pytest.mark.parametrize("radius", [0.0, 1.0, 3.0])
def test_precomputed_actions_match_continuous_sweep(radius):
    rng = np.random.default_rng(90)
    top = rng.integers(0, 30, (7, 8))
    v = mapped(top, limits=Limits(radius=radius, z_max=35.0))
    for _ in range(550):
        x, y, k = rng.integers([8, 7, len(v.z)])
        action = v.moves[int(rng.integers(len(v.moves)))]
        if not 0 <= k + action.dk < len(v.z):
            continue
        a = (*v.grid.centre(x, y), v.z[k])
        b = (*v.grid.centre(x + action.dx, y + action.dy), v.z[k + action.dk])
        assert v.envelope.clear(a, b) == (v.z[k] + 1e-8 >= action.minimum[y, x])


def test_reverse_heuristic_preserves_optimal_cost_on_random_maps():
    rng = np.random.default_rng(7)
    for _ in range(15):
        top = rng.choice([0.0, 5.0, 10.0, 15.0, 50.0], size=(6, 7))
        top[0, 0] = top[-1, -1] = 0
        v = mapped(top, limits=Limits(z_max=30.0, climb=4.0, descend=2.0))
        state = FlightState((0.0, 0.0, 15.0), yaw=float(rng.uniform(-pi, pi)))
        goal = (30.0, 25.0, 20.0)
        try:
            ref = plan(v, state, goal, heuristic=False)
        except NoPath:
            with pytest.raises(NoPath):
                plan(v, state, goal)
            continue
        out = plan(v, state, goal)
        assert out.cost == pytest.approx(ref.cost, abs=1e-7)
        assert out.expanded <= ref.expanded
        assert v.envelope.clear_path(out.points)


def test_heading_asymmetry_and_simultaneous_climb():
    v = mapped(np.zeros((3, 4)))
    a = (0.0, 5.0, 15.0)
    b = (5.0, 5.0, 20.0)
    rise = plan(v, FlightState(a), b)
    opposite = plan(v, FlightState(a, yaw=pi), b)
    fall = plan(v, FlightState(b, yaw=pi), a)
    assert rise.cost < opposite.cost
    assert rise.cost < fall.cost
    assert len(rise.nodes) == 2
    assert v.travel_time(5.0, 5.0) == pytest.approx(5.0 / v.limits.climb)
    assert v.travel_time(5.0, -5.0) == pytest.approx(5.0 / v.limits.descend)


def test_same_building_different_ceiling_changes_route():
    s = load_scene("crossing")
    m = WorldMap(s.grid)
    m.update(observe(s, s.initial, "global"), 0.0)
    over = plan(CostVolume(m, s.limits), s.initial, s.goal)
    around = plan(CostVolume(m, replace(s.limits, z_max=30.0)), s.initial, s.goal)
    assert over.points[:, 2].max() >= 35.0
    assert np.ptp(over.points[:, 1]) < 5.0
    assert around.points[:, 2].max() <= 30.0
    assert np.ptp(around.points[:, 1]) >= 70.0


def test_semantic_constraint_and_nonnegative_cost_contract():
    g = Grid(7, 3)
    m = WorldMap(g)
    labels = np.zeros(g.shape, dtype=int)
    labels[1, 3] = Land.WATER
    m.update(
        Observation(np.ones(g.shape, bool), np.zeros(g.shape), np.zeros(g.shape), labels), 0.0
    )
    v = CostVolume(m, Limits(), Weights(forbidden=(Land.WATER,)))
    assert not v.free[:, 1, 3].any()
    with pytest.raises(ValueError):
        Weights(unknown=-0.3)
    with pytest.raises(NoPath, match="budget"):
        plan(v, FlightState((0, 5, 20)), (30, 5, 20), max_expansions=1)


def test_frontier_counts_prices_and_cannot_execute_tail():
    observed = np.ones((7, 13), bool)
    observed[:, 7:] = False
    v = mapped(np.zeros(observed.shape), known=observed)
    state, goal = FlightState((5.0, 15.0, 20.0)), (60.0, 15.0, 20.0)
    p = plan(v, state, goal)
    assert p.frontier and p.candidates > 1 and p.tail_cost > 0
    assert p.cost == pytest.approx(plan(v, state, goal, heuristic=False).cost)
    assert p.points[-1, 0] == 30.0
    assert not v.envelope.clear(p.points[-1], goal)
    assert v.envelope.clear_path(p.points)


def test_unseen_obstacles_do_not_influence_decisions():
    s = load_scene("clear")
    alt = replace(s, top=s.top.copy(), semantic=s.semantic.copy())
    alt.top[:, 32] = 120.0
    alt.semantic[:, 32] = Land.TOWER
    outputs = []
    for scene in (s, alt):
        m = WorldMap(scene.grid)
        m.update(observe(scene, scene.initial), 0.0)
        outputs.append(plan(CostVolume(m, s.limits), s.initial, s.goal))
    assert outputs[0].nodes == outputs[1].nodes
    assert outputs[0].cost == outputs[1].cost


@pytest.mark.parametrize("partial", [False, True])
def test_tightening_keeps_exact_cost_and_never_changes_executable_limits(partial):
    from bevflight.planner import SearchBudget

    known = np.ones((6, 11), bool)
    if partial:
        known[:, 8:] = False
    top = np.zeros_like(known, dtype=float)
    top[:, 4] = 19
    top[3, 4] = 60
    v = mapped(top, limits=Limits(z_max=35), known=known)
    initial = FlightState((5, 15, 10), velocity=(2, 0, 0))
    goal = (45, 15, 15)
    exact = plan(v, initial, goal, heuristic=False)
    tight = plan(v, initial, goal, refine_after=1)
    assert tight.frontier == partial
    assert tight.cost == pytest.approx(exact.cost, abs=1e-9)
    assert v.envelope.clear_path(tight.points)
    with pytest.raises(SearchBudget):
        plan(v, initial, goal, refine_after=1, max_expansions=2)


def test_five_metre_band_is_crossable_but_surface_contact_is_not():
    # A single row and a single level. There is no way around the centre.
    limits = Limits(z_min=20.0, z_max=20.0)
    state = FlightState((0.0, 0.0, 20.0))
    goal = (20.0, 0.0, 20.0)
    v = mapped(np.array([[0.0, 0.0, 19.9, 0.0, 0.0]]), limits=limits)
    assert v.free.all()
    assert v.weights.influence == 5
    assert v.extra[0, 0, 0] == 0
    assert 0 < v.extra[0, 0, 1] < v.extra[0, 0, 2] < v.weights.proximity
    assert v.extra[0, 0, 2] == pytest.approx(v.weights.proximity * (1 - 0.1 / 5) ** 2)
    p = plan(v, state, goal)
    assert v.envelope.clear_path(p.points)
    assert any(x == 2 for x, *_ in p.nodes)
    # Removing the penalty must leave exactly the same feasible cells.
    floor = mapped(np.zeros((1, 5)), limits=limits)
    assert p.cost > plan(floor, state, goal).cost
    v = mapped(np.array([[0.0, 0.0, 20.0, 0.0, 0.0]]), limits=limits)
    assert not v.free[0, 0, 2]
    with pytest.raises(NoPath):
        plan(v, state, goal)


def test_unknown_class_does_not_remove_the_contact_barrier():
    from bevflight.model import Land

    g = Grid(5, 1)
    z = np.array([[0.0, 0.0, 21.0, 0.0, 0.0]])
    prob = np.zeros((*g.shape, len(Land)))
    prob[..., Land.OTHER] = 1
    world = WorldMap(g)
    world.update(Observation(np.ones(g.shape, bool), z * 0, z, prob), 0.0)
    volume = CostVolume(world, Limits(z_min=20, z_max=20))
    assert not volume.free[0, 0, 2]
    assert volume.free[0, 0, 1]
    assert volume.extra[0, 0, 1] == pytest.approx(0.85 * (1 - 1.5 / 5) ** 2)
    assert volume.extra[0, 0, 0] == 0


@pytest.mark.parametrize("partial", [True, False])
def test_native_sparse_search_matches_reference_path_and_budget(partial):
    pytest.importorskip("_bevflight_astar")
    from bevflight.airframe import vehicle_limits
    from bevflight.planner import SearchBudget, reverse_dijkstra

    rng = np.random.default_rng(81174)
    for k in range(22):
        top = rng.uniform(0, 32, (15, 23))
        visible = np.ones_like(top, bool)
        if partial:
            visible[:, 15:] = False
        top[7, 1] = top[7, -2] = 0.0
        speed = (8.0, 12.0, 20.0)[k % 3]
        v = mapped(top, limits=vehicle_limits((15.0, 40.0), speed), known=visible)
        launch = FlightState((5.0, 35.0, 20.0), (float(k % 4), 0.0, 0.0), 0.18 * k)
        target = (105.0, 35.0, 15.0 + 5 * (k % 6))
        penalty = rng.uniform(size=top.shape)
        kwargs = dict(
            refine_after=(0, 2, 32)[k % 3],
            frontier_penalty=penalty,
            heuristic_weight=(1.0, 1.12)[k % 2],
        )
        seeds = np.where(visible, np.inf, penalty)
        seeds[0, 0] = 0.0
        np.testing.assert_array_equal(
            reverse_dijkstra(v, seeds, 2), reverse_dijkstra(v, seeds, 2, fused=False)
        )
        try:
            expected = plan(v, launch, target, native=False, **kwargs)
        except NoPath:
            with pytest.raises(NoPath):
                plan(v, launch, target, native=True, **kwargs)
        else:
            actual = plan(v, launch, target, native=True, **kwargs)
            assert actual.nodes == expected.nodes
            assert actual.cost == expected.cost and actual.expanded == expected.expanded
            assert (
                actual.tail_cost == expected.tail_cost
                and actual.comfort_cost == expected.comfort_cost
            )
            np.testing.assert_array_equal(actual.points, expected.points)
            with pytest.raises(SearchBudget):
                plan(
                    v, launch, target, native=True, max_expansions=expected.expanded - 1, **kwargs
                )
