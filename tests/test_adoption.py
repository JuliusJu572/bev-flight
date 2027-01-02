"""Regression tests for actual hazards found during the district runs."""

from __future__ import annotations

from math import atan2

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.bezier import dynamic_mask
from bevflight.costs import CostVolume
from bevflight.geometry import Envelope
from bevflight.mapping import Observation, Posterior, WorldMap
from bevflight.mission import footprint_distance
from bevflight.model import FlightState, Grid
from bevflight.planner import NoPath, _pending_footprint, plan
from bevflight.rays import RayMemory
from bevflight.sightline import level_profile
from bevflight.stitch import side_stop, turning_stop


def volume(g, top, visible=None, speed=20.0):
    if visible is None:
        visible = np.ones(g.shape, bool)
    m = WorldMap(g)
    m.update(Observation(visible, np.zeros(g.shape), top, np.zeros(g.shape, np.uint8)), 0.0)
    return CostVolume(m, vehicle_limits((25.0, 25.0), speed))


@pytest.mark.parametrize("shape", [(1, 10), (30, 1), (41, 25), (301, 44)])
def test_nearest_occupied_square_against_geometry(shape):
    rng = np.random.default_rng(234)
    for density in (0.0, 0.025, 0.65, 1.0):
        mask = rng.random(shape) < density
        actual = footprint_distance(mask, 5.0)
        cells = np.argwhere(mask)
        if not len(cells):
            assert np.isinf(actual).all()
            continue
        for _ in range(13):
            i, j = rng.integers((0, 0), shape)
            offsets = np.maximum(0.0, abs(cells - [i, j]) - 0.5)
            assert actual[i, j] == pytest.approx(np.linalg.norm(offsets, axis=1).min() * 5.0)


def test_new_direct_interval_intersects_only_defensible_static_ray_evidence():
    g = Grid(9, 7)
    ray = RayMemory(g)
    # One intersecting measurement, one incompatible return, one shadow.
    ray.ids = np.array([10, 11, 12])
    ray.bounds = np.array([34.7, 30.0, 28.0])
    top = np.full(g.shape, 35.11)
    seen = np.ones(g.shape, bool)
    seen.flat[12] = False
    post = Posterior(top - 0.05, np.ones(g.shape), np.full(g.shape, 3), top - 1.5)
    frame = Observation(seen, top - 12.0, top, np.zeros(g.shape, np.uint8), posterior=post)
    tightened = ray.intersect(frame)
    assert tightened.top.flat[10] == 34.7 and tightened.posterior.mean.flat[10] == 34.7
    assert np.all(tightened.top.flat[[11, 12, 13]] == 35.11)
    assert tightened.visible is seen and tightened.posterior.count is post.count
    assert tightened.semantic is frame.semantic
    assert np.all(frame.top == 35.11)
    raw = Observation(seen, top - 12.0, top, np.zeros(g.shape, np.uint8))
    assert ray.intersect(raw) is raw


def test_goal_near_cell_boundary_needs_a_view_of_the_neighbour():
    grid = Grid(31, 19)
    start = FlightState((15.0, 40.0, 25.0))
    goal = (102.1, 40.0, 25.0)
    terrain = np.zeros(grid.shape)
    visible = np.indices(grid.shape)[1] <= 20
    cropped = volume(grid, terrain, visible)
    assert _pending_footprint(cropped, goal)
    leg = plan(cropped, start, goal, sightlines=True)
    assert leg.frontier and cropped.envelope.clear_path(leg.points)
    assert np.linalg.norm(leg.points[-1] - goal) > 1.0
    terrain[8, 21] = 30.0
    blocked = volume(grid, terrain)
    assert not _pending_footprint(blocked, goal)
    with pytest.raises(NoPath):
        plan(blocked, start, goal, sightlines=True)
    terrain[8, 21] = 0.0
    final = plan(volume(grid, terrain), start, goal, sightlines=True)
    assert not final.frontier
    np.testing.assert_allclose(final.points[-1], goal)


def test_any_angle_terminal_edge_still_sweeps_the_full_body():
    g = Grid(75, 29)
    start = FlightState((20.0, 15.0, 25.0), yaw=atan2(80, 265))
    goal = (285.0, 95.0, 25.0)
    terrain = np.zeros(g.shape)
    v = volume(g, terrain)
    leg = plan(v, start, goal, sightlines=True)
    assert leg.sightline and len(leg.points) == 2
    terrain[10, 27] = 30.0
    obstacle = volume(g, terrain)
    assert not obstacle.envelope.clear(start.position, goal)
    bypass = plan(obstacle, start, goal, sightlines=True)
    assert not bypass.sightline and obstacle.envelope.clear_path(bypass.points)
    terrain[10, 27] = 0.0
    terrain[:, 27] = 30.0
    with pytest.raises(NoPath):
        plan(volume(g, terrain), start, goal, sightlines=True)


@pytest.mark.parametrize(
    ("target", "incoming", "length"),
    [(12, 0.0, 132.0), (20, 2.0, 200.0), (20, 19.0, 185.0), (20, 20.0, 255.0)],
)
def test_cruise_profile_reserves_a_real_stop(target, incoming, length):
    g = Grid(70, 21)
    env = Envelope(g, np.zeros(g.shape), vehicle_limits((25.0, 25.0), target))
    points = np.array([[30.0, 45.0, 25.0], [30.0 + length, 45.0, 25.0]])
    v = np.array([incoming, 0.0, 0.0])
    ref = level_profile(points, env, v)
    assert ref is not None and ref.clear(env)
    np.testing.assert_allclose(ref.velocity[0], v, atol=1.0e-8)
    np.testing.assert_allclose(ref.position[-1], points[1])
    np.testing.assert_allclose(ref.velocity[-1], 0.0, atol=1.0e-8)
    assert np.all(np.diff(ref.position[:, 0]) >= -1.0e-8)
    assert ref.velocity[:, 0].max() <= target + 1.0e-7
    assert dynamic_mask(ref._hulls, np.full(len(ref._hulls), ref.dt), env.limits).all()
    env.required[9, 17] = np.inf
    assert level_profile(points, env, v) is None


def test_brake_for_a_diagonal_launch_next_to_hard_boundary():
    g = Grid(25, 25)
    required = np.zeros(g.shape)
    required[:, 11:] = np.inf
    env = Envelope(g, required, vehicle_limits((25.0, 25.0), 8.0))
    p = np.array([50.0, 50.0, 25.0])
    v = np.array([1.7, 3.0, 0.0])
    a = np.zeros(3)
    assert not env.clear(p, p + v)
    ref = side_stop((p, v, a), env)
    assert ref is not None and ref.clear(env)
    np.testing.assert_allclose(ref.velocity[-1], 0.0, atol=1.0e-8)
    np.testing.assert_allclose(ref.acceleration[[0, -1]], 0.0, atol=1.0e-8)
    assert dynamic_mask(ref._hulls, np.full(len(ref._hulls), ref.dt), env.limits).all()
    assert side_stop((p, np.array([8.0, 0.0, 0.0]), a), env) is None


def test_accelerating_turn_to_standstill_is_continuous():
    g = Grid(40, 40)
    env = Envelope(g, np.zeros(g.shape), vehicle_limits((25.0, 25.0), 12.0))
    x = (np.array([60.0, 60.0, 25.0]), np.array([7.0, 2.0, 0.0]), np.array([0.3, -1.2, 0.0]))
    stop = turning_stop(x, env)
    assert stop is not None and stop.clear(env)
    for i in range(3):
        np.testing.assert_allclose(stop.sample(0.0)[i], x[i], atol=1.0e-7)
    for arr in (stop.acceleration, stop.velocity):
        np.testing.assert_allclose(arr[-1], 0.0, atol=1.0e-7)
    assert dynamic_mask(stop._hulls, np.full(len(stop._hulls), stop.dt), env.limits).all()
