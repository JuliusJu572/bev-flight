"""Exercise successive physical decisions, not just the alert classifier."""

from __future__ import annotations

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.bezier import hull_clear
from bevflight.costs import CostVolume
from bevflight.mapping import Observation, WorldMap
from bevflight.mission import Mission
from bevflight.model import FlightState, Grid
from bevflight.navigation import Policy
from bevflight.planner import NoPath
from bevflight.tracking import Plant
from bevflight.vision.renewal import Renewal, consider, exposure
from bevflight.vision.terrain_route import quantize


def test_soft_cost_decays_and_stays_distinct_from_a_hard_veto():
    # 4.9 m still has a price. There is no new exclusion at that value.
    values = [exposure(np.full(50, d), 5) for d in [0, 0.5, 2.0, 4.9, 5.0, 5.1]]
    assert values[0] > values[1] > values[2] > values[3] > values[4] == values[5] == 0
    assert consider(None, 50, 0, values[3], 0.9) == "priced"
    assert consider(None, 50, 0, values[0], 0.9) == "exposure"
    assert consider(45, 50, 1, 0, 0.9) == "near"
    assert consider(155, 50, 4, 0, 0.9) == "persistent"
    assert exposure([1], 0) == 0
    with pytest.raises(ValueError):
        exposure([np.nan], 5)


def run_until(speed, distance, duration, *, cut=False):
    pytest.importorskip("cv2")
    g = Grid(164, 70, 5, 2.5, 2.5)
    z = 65.0
    start = (42.5, 162.5, z)
    soil = np.zeros(g.shape)
    limits = vehicle_limits((z, z), speed)
    operator = Renewal(
        g,
        (757.5, start[1], z),
        limits,
        Policy().rolling(),
        Mission(),
        readings=quantize(soil, np.full(g.shape, 5, dtype=np.uint8)),
    )
    plant = Plant(FlightState(start), limits)
    m = WorldMap(g)
    x, _ = g.axes()
    for n in range(320 if cut else 151):
        t = n * 0.1
        state = plant.state
        if n % 10 == 0 and (not cut or n <= 110):
            if n == 110:
                i, j = g.index(state.position[0] + distance, start[1])
                soil[j - 1 : j + 2, i : i + 3] = z + 10.0
            if n == 110 + 10 * duration:
                soil[:] = 0.0
            view = np.broadcast_to(
                (x >= state.position[0] - 100) & (x <= state.position[0] + 200), g.shape
            )
            edit = m.update(
                Observation(view, np.zeros(g.shape), soil.copy(), np.zeros(g.shape, np.int32)), t
            )
            previous, age = operator.released(t)
            if previous:
                jet = previous.sample(age)
            try:
                event = operator.decide(state, t, m, edit)
            except NoPath:
                assert operator.allow is None
                return operator, plant, None
            if not operator.allow:
                if event:
                    np.testing.assert_allclose(event.reference.sample(0), jet, atol=1.0e-6)
                return operator, plant, event
            release = operator.allow.motion
            if previous:
                np.testing.assert_allclose(release.sample(0), jet, atol=1.0e-6)
            env = CostVolume(m, operator.motion_limits, defer_soft=True).envelope
            assert hull_clear(env, release._hulls)
            np.testing.assert_allclose(release.velocity[-1], 0, atol=1.0e-7)
            np.testing.assert_allclose(release.acceleration[-1], 0, atol=1.0e-7)
        plant.step(operator.control(state, t), 0.1)
    return operator, plant, None


def test_three_transient_alerts_do_not_kink_the_curve():
    actor, _, _ = run_until(8, 170, 3)
    assert actor.allow and not actor.breaks
    states = [r["decision"] for r in actor.orders[0]["alerts"]]
    assert states == ["recheck"] * 3 + ["cleared"]
    assert len(actor.ledger) == 16


def test_persistent_alert_forces_local_replan_while_it_is_still_distant():
    actor, _, event = run_until(8, 170, 5)
    assert actor.allow is None and event is not None
    last = actor.orders[0]["alerts"][-1]
    assert last["decision"] == "persistent" and last["alert_m"] > 120
    assert actor.breaks == [(14.0, "new risk")]


@pytest.mark.parametrize(("offset", "reason"), [(105, "blocked"), (135, "near")])
def test_fast_flight_needs_more_response_distance(offset, reason):
    low, _, _ = run_until(8, offset, 1)
    fast, _, _ = run_until(20, offset, 1)
    assert low.allow and not fast.allow
    assert fast.breaks[0][0] == 11.0
    assert fast.orders[0]["alerts"][0]["decision"] == reason
    if reason == "near":
        report = fast.orders[0]["alerts"][0]
        assert report["stop_s"] > 0 and 0 < report["alert_m"] < report["response_m"] < 200


def test_distant_alert_still_permits_rechecking_at_speed():
    fast, _, _ = run_until(20, 180, 1)
    assert fast.allow and not fast.breaks
    assert fast.orders[0]["alerts"][0]["decision"] == "recheck"


def test_wall_intersecting_brake_is_never_renewed():
    actor, _, _ = run_until(20, 53, 1)
    assert actor.allow is None
    assert actor.orders[0]["alerts"][0]["decision"] == "blocked"


def test_lost_camera_still_stops_on_the_last_grant_during_recheck():
    actor, plant, _ = run_until(8, 175, 1, cut=True)
    assert actor.orders[0]["alerts"][-1]["decision"] == "recheck"
    assert np.linalg.norm(plant.state.velocity) < 0.05
    np.testing.assert_allclose(plant.state.position, actor.allow.motion.position[-1], atol=0.14)
