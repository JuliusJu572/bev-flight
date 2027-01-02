"""Clock, closed-loop and adverse sensor tests for the sight-distance study."""

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.bezier import dynamic_mask, hull_clear
from bevflight.costs import CostVolume
from bevflight.mapping import Observation, WorldMap
from bevflight.mission import Mission
from bevflight.model import FlightState, Grid
from bevflight.navigation import Policy
from bevflight.planner import NoPath
from bevflight.tracking import Plant
from bevflight.trajectory import Trajectory
from bevflight.vision.occlusion import STEP, Sightline, phase, retime, sight_distance
from bevflight.vision.terrain_route import quantize


def analytic(t):
    """Exact quintic with nonzero climb and turn at the insertion point."""
    p = np.stack((t, t**2 / 25, t**3 / 500), axis=-1)
    v = np.stack((np.ones_like(t), t * 2 / 25, 3 * t**2 / 500), axis=-1)
    a = np.stack((np.zeros_like(t), np.full_like(t, 2 / 25), 6 * t / 500), axis=-1)
    return p, v, a


@pytest.mark.parametrize("ratio", (0.0, 0.3, 0.47, 0.8))
def test_exact_time_derivatives_and_no_turn_jump(ratio):
    before = Trajectory(STEP, *analytic(np.arange(301) * STEP), "curve")
    k = 33
    clock, rate, slope, loss = phase(300 - k, 27, ratio, 46)
    assert np.all(np.diff(clock) >= -1e-10)
    assert rate.min() == pytest.approx(ratio) and np.max(rate) <= 1.00001
    after = retime(before, k, 27, ratio, 46)
    np.testing.assert_array_equal(after.sample(0), before.sample(k * STEP))
    p, v, a = analytic((clock + k) * STEP)
    n = len(clock)
    np.testing.assert_allclose(after.position[:n], p, atol=1e-9)
    np.testing.assert_allclose(after.velocity[:n], v * rate[:, None], atol=1e-9)
    np.testing.assert_allclose(
        after.acceleration[:n], a * rate[:, None] ** 2 + v * slope[:, None], atol=1e-8
    )
    for attr in ("position", "velocity", "acceleration"):
        np.testing.assert_array_equal(
            getattr(after, attr)[n:], getattr(before, attr)[k + n - loss :]
        )
    assert after.duration == pytest.approx(before.duration + (loss - k) * STEP)


def test_warp_never_wraps_behind_the_start_or_retimes_too_short_an_arrival():
    ref = Trajectory(STEP, *analytic(np.arange(101) * STEP), "curve")
    assert retime(ref, 85, 20, 0.5, 40) is None
    for args in [(-1, 20, 0.2, 40), (1, 0, 0.3, 30), (1, 20, 1.0, 30), (1, 20, -0.5, 30)]:
        with pytest.raises(ValueError):
            retime(ref, *args)


def test_speed_and_braking_budget_change_the_lookahead():
    low, high = (vehicle_limits((80.0, 80.0), s) for s in (8.0, 20.0))
    assert sight_distance(low.cruise, low) < 100 < sight_distance(high.cruise, high)
    assert sight_distance(0.0, high) == 0.0
    assert sight_distance(17.0, high) > 2 * sight_distance(8.0, high)


def simulated(view, *, loss=False, prior_gap=False):
    pytest.importorskip("cv2")
    g = Grid(164, 70, 5, 2.5, 2.5)
    z = 65.0
    start = (42.5, 162.5, z)
    soil = np.zeros(g.shape)
    limits = vehicle_limits((z, z), 20.0)
    hits = np.full(g.shape, 5, dtype=np.uint8)
    if prior_gap:
        hits[31:34, 80:84] = 0
    actor = Sightline(
        g,
        (757.5, start[1], z),
        limits,
        Policy().rolling(),
        Mission(),
        readings=quantize(np.where(hits, soil, np.nan), hits),
    )
    plant = Plant(FlightState(start), limits)
    m = WorldMap(g)
    x, _ = g.axes()
    stop = None
    for tick in range(440 if loss else 225):
        t = tick * STEP
        state = plant.state
        if tick % 10 == 0 and not (loss and stop is not None):
            visible = np.broadcast_to(
                (x >= state.position[0] - 100) & (x <= state.position[0] + view), g.shape
            )
            edit = m.update(
                Observation(visible, np.zeros(g.shape), soil.copy(), np.zeros(g.shape, np.int32)),
                t,
            )
            current, age = actor.released(t)
            try:
                event = actor.decide(state, t, m, edit)
            except NoPath:
                assert actor.allow is None
                break
            if not actor.allow:
                break
            motion = actor.allow.motion
            env = CostVolume(m, actor.motion_limits, defer_soft=True).envelope
            assert hull_clear(env, motion._hulls)
            if current:
                np.testing.assert_allclose(motion.sample(0), current.sample(age), atol=1e-6)
            if event is not None and actor.route_record.get("retime"):
                assert dynamic_mask(
                    event.reference._hulls,
                    np.full(len(event.reference._hulls), STEP),
                    actor.motion_limits,
                ).all()
                assert (
                    actor.route_record["retime"]["risk_s"]
                    < actor.route_record["retime"]["switch_s"]
                )
                stop = motion.position[-1].copy()
        plant.step(actor.control(state, t), STEP)
    return actor, plant, stop


def test_open_sight_keeps_the_original_clock():
    op, _, stop = simulated(200)
    assert op.allow and stop is None and op.adjustments == 0


def test_missing_patrol_patch_can_guide_a_detour_but_not_a_release():
    op, _, _ = simulated(200, prior_gap=True)
    assert op.orders[0]["measured_bend"]["suspects"] >= 1
    assert op.orders[0]["checks"]


def test_retimed_release_still_stops_after_a_sensor_cut():
    op, plant, stop = simulated(105, loss=True)
    assert op.adjustments == 1 and stop is not None
    np.testing.assert_allclose(plant.state.position, stop, atol=0.06)
    assert np.linalg.norm(plant.state.velocity) < 0.01
