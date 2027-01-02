"""The departure and control checks must be independent of map labels."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.bezier import dynamic_mask
from bevflight.comfort import reversals
from bevflight.departure import forced_entry, reachable_band
from bevflight.geometry import Envelope
from bevflight.glide import equivalent, retime
from bevflight.interval import IntervalTracker
from bevflight.model import FlightState, Grid
from bevflight.tracking import Command, Plant, Tracker
from bevflight.trajectory import Trajectory

LIMIT = vehicle_limits((40, 40), 12)
GRID = Grid(70, 24, 5.0, 2.5, 2.5)


def test_reachable_band_covers_bang_bang_and_lagged_plant_controls():
    initial = FlightState((72.5, 62.5, 40), (-2.4, 2.54, 0))
    q, r = reachable_band(initial, LIMIT, 0.1, 30)
    assert r[7] == pytest.approx(0.245)
    rng = np.random.default_rng(180)
    for k in range(30):
        plant = Plant(initial, LIMIT)
        for i in range(1, 31):
            u = np.array([0.0, -10.0, 0.0]) if k == 0 else rng.uniform(-12, 12, size=3)
            s = plant.step(Command(u, 0.0), 0.1)
            assert np.linalg.norm(q[i] - s.position[:2]) <= r[i] + 1e-8


def test_impossible_moving_start_is_distinct_from_the_rest_retry():
    initial = FlightState((72.5, 62.5, 40), (-2.4, 2.54, 0))
    mask = np.zeros(GRID.shape, bool)
    mask[13, 14] = True
    conflict = forced_entry(GRID, mask, initial, LIMIT)
    assert conflict.cell == (14, 13)
    assert conflict.time_s == pytest.approx(0.7)
    assert conflict.inset_m > conflict.max_deflection_m
    assert forced_entry(GRID, mask, replace(initial, velocity=(0.0, 0.0, 0.0)), LIMIT) is None
    # A coasting chord that touches a corner is not enough to prove that
    # every possible manoeuvre does. It must contain the entire disk.
    slower = replace(initial, velocity=(0.0, 1.0, 0.0))
    assert forced_entry(GRID, mask, slower, LIMIT) is None
    assert forced_entry(GRID, mask, replace(initial, position=(72.5, 67.5, 40)), LIMIT).time_s == 0


def test_controller_uses_plant_period_across_nonuniform_reference_releases():
    # Constant jerk of 3 m/s³ on a reference sampled 0.25 s apart.
    t = np.arange(5) * 0.25
    vec = np.array([1.0, 0.0, 0.0])
    p = np.array([20.0, 15.0, 40.0]) + (2 * t + 0.5 * t**3)[:, None] * vec
    v = (2 + 1.5 * t * t)[:, None] * vec
    a = (3 * t)[:, None] * vec
    ref = Trajectory(0.25, p, v, a, "pulse")
    s = FlightState(tuple(p[0]), tuple(v[0]))
    periodic = IntervalTracker(LIMIT, follow_course=True, period=0.1)
    original = Tracker(LIMIT, follow_course=True)
    u = periodic.command(s, ref, 0.0)
    assert u.yaw_rate == original.command(s, ref, 0.0).yaw_rate
    assert original.command(s, ref, 0.0).velocity[0] == pytest.approx(2.0)
    assert u.velocity[0] == pytest.approx(2.0 + 0.5 * 0.15)
    plane = Plant(s, LIMIT)
    np.testing.assert_allclose(plane.step(u, 0.1).velocity, ref.sample(0.1)[1], atol=1.0e-8)
    with pytest.raises(ValueError):
        IntervalTracker(LIMIT, period=np.inf)


def sample():
    t = np.arange(241) * 0.1
    # One fully controlled dip between ascent to cruise and final braking.
    p, v, a = np.zeros((3, len(t), 3))
    p[:] = [27.5, 52.5, 40.0]
    distance = 0.0
    for start, stop, first, last in (
        (0, 6, 0, 9),
        (6, 10, 9, 5),
        (10, 14, 5, 9),
        (14, 18, 9, 9),
        (18, 24, 9, 0),
    ):
        n = (t >= start) & (t <= stop)
        span = stop - start
        u = (t[n] - start) / span
        dv = last - first
        p[n, 0] = 27.5 + distance + span * (first * u + dv * (u**3 - 0.5 * u**4))
        v[n, 0] = first + dv * (3 * u**2 - 2 * u**3)
        a[n, 0] = dv * (6 * u - 6 * u**2) / span
        distance += span * (first + last) * 0.5
    env = Envelope(GRID, np.zeros(GRID.shape), LIMIT)
    volume = SimpleNamespace(
        grid=GRID, extra=np.zeros((1, *GRID.shape)), z=LIMIT.levels, limits=LIMIT, envelope=env
    )
    return Trajectory(0.1, p, v, a, "nominal"), volume


def test_remove_speed_dip_while_preserving_promised_prefix_and_rest():
    ref, volume = sample()
    previous = ref.position.copy()
    result = retime(ref, volume, keep=3.0)
    assert result is not ref
    assert reversals(result.velocity[:, 0]) < reversals(ref.velocity[:, 0])
    for array in ("position", "velocity", "acceleration"):
        orig, new = getattr(ref, array), getattr(result, array)
        np.testing.assert_array_equal(orig[:31], new[:31])
        np.testing.assert_array_equal(orig[-1], new[-1])
    np.testing.assert_array_equal(ref.position, previous)
    assert result.clear(volume.envelope)
    assert dynamic_mask(result._hulls, np.full(len(result._hulls), result.dt), LIMIT).all()
    assert retime(ref, volume, ref.duration) is ref
    stop = replace(ref, method="C2 stop")
    assert retime(stop, volume) is stop


def test_same_geometry_can_have_different_semantic_costs():
    ref, volume = sample()
    shift = np.array([0.0, 4.0, 0.0])
    alternate = ref.position + shift
    assert equivalent(ref.position, alternate, volume)
    volume.extra[0, 11] = 2.0
    assert not equivalent(ref.position, alternate, volume)
    assert not equivalent(ref.position, ref.position + 2 * shift, volume)
