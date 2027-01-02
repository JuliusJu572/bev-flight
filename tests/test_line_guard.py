"""Tests for an interrupted level mapping leg, including the actual plant."""

from dataclasses import replace

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.bezier import dynamic_mask
from bevflight.geometry import Envelope
from bevflight.mapping import Observation, WorldMap
from bevflight.mission import Mission
from bevflight.model import FlightState, Grid
from bevflight.navigation import Policy
from bevflight.planner import NoPath
from bevflight.tracking import Plant
from bevflight.vision.line_guard import STEP, GuardedNavigator, intent, reserve

GRID = Grid(200, 24, 5, 2.5, 2.5)
START = FlightState((82.5, 52.5, 180))
GOAL = (917.5, 52.5, 180)
LIMIT = vehicle_limits((180, 180), 20)


def visibility(x, front=200, roof=0):
    axis, _ = GRID.axes()
    seen = np.broadcast_to((axis >= x - 100) & (axis <= x + front), GRID.shape)
    return Observation(
        seen, np.zeros(GRID.shape), np.full(GRID.shape, roof), np.zeros(GRID.shape, np.int32)
    )


def clock(limits=LIMIT):
    return intent((np.array(START.position), np.zeros(3), np.zeros(3)), GOAL, limits)


@pytest.mark.parametrize("speed", [8, 12, 20])
def test_every_released_prefix_stops_inside_the_last_window(speed):
    limits = vehicle_limits((180, 180), speed)
    ref = clock(limits)
    previous = None
    for sec in range(int(np.ceil(ref.duration)) + 2):
        jet = ref.sample(sec)
        frame = visibility(jet[0][0])
        env = Envelope(GRID, np.where(frame.visible, 0, np.inf), limits)
        permit = reserve(ref, sec, env)
        assert permit is not None
        cmd = permit.motion
        assert cmd.clear(env)
        assert dynamic_mask(cmd._hulls, np.full(len(cmd._hulls), STEP), limits).all()
        np.testing.assert_allclose(cmd.velocity[-1], 0, atol=1e-7)
        np.testing.assert_allclose(cmd.acceleration[-1], 0, atol=1e-7)
        if previous is not None:
            np.testing.assert_allclose(previous.sample(1), cmd.sample(0), atol=1e-7)
        if not permit.terminal:
            assert 1 <= permit.shared < cmd.duration
            np.testing.assert_allclose(cmd.sample(0.55), ref.sample(sec + 0.55), atol=1e-7)
        previous = cmd
    np.testing.assert_allclose(previous.position[-1], GOAL, atol=1e-7)


@pytest.mark.parametrize("last", [2, 5, 15, 44])
def test_loss_of_frames_tracks_the_stop_and_never_the_blind_intent(last):
    plane = Plant(START, LIMIT)
    actor = GuardedNavigator(GRID, GOAL, LIMIT, Policy().rolling(), Mission())
    m = WorldMap(GRID)
    for tick in range((last + 18) * 10):
        s = plane.state
        t = tick * STEP
        if tick % 10 == 0 and t <= last:
            frame = visibility(s.position[0])
            c = m.update(frame, t)
            actor.decide(s, t, m, c)
            assert actor.allow is not None
            approved, age = actor.released(t)
            assert age == 0 and approved is not actor.revision.reference
            border = s.position[0] + 200
        cmd = actor.control(s, t)
        plane.step(cmd, STEP)
        assert plane.state.position[0] < border
        assert np.linalg.norm(plane.acceleration) <= LIMIT.accel + 1e-7
    assert len(actor.checks) == last + 1 and not actor.failures
    assert np.linalg.norm(plane.state.velocity) < 0.05
    np.testing.assert_allclose(plane.state.position, approved.position[-1], atol=0.12)


def test_an_occluded_stop_is_rejected_even_if_first_second_is_clear():
    ref = clock()
    sec = 14
    a, _, _ = ref.sample(sec)
    first, _, _ = ref.sample(sec + 1)
    mask = visibility(a[0], 45).visible
    for blocked in (np.inf, 185.0):
        env = Envelope(GRID, np.where(mask, 0, blocked), LIMIT)
        assert env.clear(a, first)
        assert reserve(ref, sec, env) is None
    with pytest.raises(ValueError, match="control-clock"):
        reserve(ref, sec + 0.05, env)


def test_risk_hands_the_leg_to_astar_with_only_the_previous_stop():
    actor = GuardedNavigator(GRID, GOAL, LIMIT, Policy().rolling(), Mission())
    m = WorldMap(GRID)
    f = visibility(START.position[0])
    actor.decide(START, 0, m, m.update(visibility(START.position[0], 5), 0))
    old = actor.allow.motion
    p, v, _ = old.sample(1)
    s = FlightState(tuple(p), tuple(v))
    # A new high surface above our planned strip. The motion already
    # authorised for one second still fits. No restart from the blind intent.
    obstacle = np.zeros(GRID.shape)
    obstacle[:, 18:20] = 190
    change = m.update(replace(f, top=obstacle), 1)
    try:
        revision = actor.decide(s, 1, m, change)
    except NoPath:
        assert actor.released(1)[0] is old
    else:
        assert revision is not None
        np.testing.assert_allclose(revision.reference.sample(0), old.sample(1), atol=1e-5)
    assert not actor.next_strip and actor.allow is None
    assert actor.failures == [(1, "blocked")]


def test_unreliable_observations_fences_or_altitude_changes_are_not_authority():
    actor = GuardedNavigator(GRID, GOAL, LIMIT, Policy().rolling(), Mission())
    m = WorldMap(GRID)
    m.update(visibility(START.position[0]), 0)
    jet = clock().sample(0)
    m.hold_reason = "bad depth"
    assert actor._admit(START, 0, m, jet) == (None, "sensor hold")
    m.hold_reason = ""
    far = replace(START, position=(82.5, 82.5, 180))
    assert actor._admit(far, 0, m, jet) == (None, "deviation")
    fenced = GuardedNavigator(
        GRID, GOAL, LIMIT, Policy().rolling(), Mission(no_fly_boxes=((85, 50, 105, 55),))
    )
    assert fenced._admit(START, 0, m, jet)[0] is None
    with pytest.raises(ValueError, match="fixed altitude"):
        clock(replace(LIMIT, z_max=195))
    with pytest.raises(ValueError, match="level"):
        GuardedNavigator(GRID, GOAL, replace(LIMIT, z_min=150), Policy(), Mission())
