"""Repeated permission for a curved 3D intent must fail safely."""

from __future__ import annotations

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
from bevflight.vision.chart import Ribbon
from bevflight.vision.line_guard import reserve
from bevflight.vision.passages import Passage, clock
from bevflight.vision.terrain_route import quantize

pytest.importorskip("cv2")
G = Grid(160, 90, 5, 2.5, 2.5)
S = (62.5, 122.5, 65.0)
E = (707.5, 232.5, 80.0)
L = vehicle_limits((40, 90), 12)


def observe(p, top=0):
    x, _ = G.axes()
    near = np.broadcast_to((x >= p[0] - 100) & (x <= p[0] + 200), G.shape)
    return Observation(
        near, np.zeros(G.shape), np.broadcast_to(top, G.shape), np.zeros(G.shape, np.int32)
    )


def course():
    start = np.array(S)
    end = np.array(E)
    frame = np.zeros(G.shape)
    env = Envelope(G, frame, L)
    u = np.linspace(0, 1, 140)
    xy = start[:2] + u[:, None] * (end[:2] - start[:2])
    xy[:, 1] += 60 * np.sin(np.pi * u)
    ribbon = Ribbon(frame, frame, frame, 690.0, xy)
    return clock(ribbon, (start, np.array([2.0, 0.0, 0.0]), np.zeros(3)), end, env, corridor=True)


def test_rolling_release_preserves_a_curved_climb_and_original_derivatives():
    ref, bridge = course()
    assert max(bridge.after) < 1e-6
    np.testing.assert_allclose(ref.position[[0, -1]], [S, E], atol=1e-7)
    np.testing.assert_allclose(ref.velocity[0], [2, 0, 0], atol=1e-7)
    assert ref.position[:, 1].max() > 235 and ref.velocity[:, 2].max() > 0.12
    assert dynamic_mask(ref._hulls, np.full(len(ref._hulls), ref.dt), L).all()
    last = None
    for i in range(int(ref.duration) + 1):
        frame = observe(ref.sample(i)[0])
        env = Envelope(G, np.where(frame.visible, 0, np.inf), L)
        permit = reserve(ref, i, env)
        assert permit and permit.motion.clear(env)
        if last is not None:
            np.testing.assert_allclose(last.sample(1), permit.motion.sample(0), atol=1e-7)
        np.testing.assert_allclose(permit.motion.velocity[-1], 0, atol=1e-7)
        last = permit.motion


def flat():
    top = np.zeros(G.shape)
    forecast = quantize(top, np.full(G.shape, 4, np.uint8))
    limits = vehicle_limits((65.0, 65.0), 20)
    start = FlightState(S)
    actor = Passage(
        G, (E[0], S[1], S[2]), limits, Policy().rolling(), Mission(), readings=forecast
    )
    return Plant(start, limits), actor, WorldMap(G)


def test_sensor_stops_prevent_following_a_survey_into_unknown_space():
    aircraft, actor, m = flat()
    for n in range(320):
        state = aircraft.state
        t = n * 0.1
        if n % 10 == 0 and n <= 130:
            edit = m.update(observe(state.position), t)
            actor.decide(state, t, m, edit)
            assert actor.allow and not actor.allow.terminal
            limit = state.position[0] + 200
        command = actor.control(state, t)
        aircraft.step(command, 0.1)
        assert aircraft.state.position[0] < limit
    assert len(actor.ledger) == 14 and len(actor.orders) == 1
    assert np.linalg.norm(aircraft.state.velocity) < 0.05
    np.testing.assert_allclose(aircraft.state.position, actor.allow.motion.position[-1], atol=0.14)


@pytest.mark.parametrize("offset", [53, 133])
def test_fresh_obstacle_overrides_the_earlier_survey_without_state_jump(offset):
    aircraft, actor, m = flat()
    roof = np.zeros(G.shape)
    for n in range(111):
        state = aircraft.state
        t = 0.1 * n
        if n % 10 == 0:
            if n == 110:
                k, j = G.index(state.position[0] + offset, S[1])
                roof[j - 2 : j + 3, k : k + 4] = 75
            edit = m.update(observe(state.position, roof), t)
            if n == 110:
                last = actor.released(t)
                jet = last[0].sample(last[1])
            if n == 110 and offset == 53:
                # A sudden solid wall inside the braking envelope cannot be
                # declared survivable. Verification must fail explicitly.
                with pytest.raises(NoPath):
                    actor.decide(state, t, m, edit)
                assert actor.allow is None and actor.breaks[-1][1] == "new risk"
                return
            rev = actor.decide(state, t, m, edit)
            if n == 110:
                assert actor.allow is None and actor.breaks
                assert rev is not None
                np.testing.assert_allclose(rev.reference.sample(0), jet, atol=1e-6)
                assert rev.reference.clear(
                    Envelope(G, np.where(m.known, m.top, np.inf), actor.motion_limits)
                )
            else:
                assert actor.allow
        aircraft.step(actor.control(state, t), 0.1)


def test_vertical_filter_preserves_single_ridge_and_leaves_uniform_grade_alone():
    from bevflight.vision.passages import altitude

    xy = np.c_[np.arange(S[0], E[0] + 1, G.cell), np.full(130, S[1])]
    ground = np.zeros(G.shape)
    env = Envelope(G, ground, L)
    finish = (E[0], S[1], E[2])
    simple = altitude(xy, env, S, finish)
    np.testing.assert_allclose(simple[:, 2], np.linspace(S[2], finish[2], len(xy)), atol=1e-7)
    x, y = G.index(*xy[68])
    ground[y, x] = 84
    over = altitude(xy, env, S, finish)
    assert over[68, 2] > 85.75
    assert over[50, 2] > simple[50, 2]
    assert over[:, 2].max() <= L.z_max
    np.testing.assert_allclose(over[[0, -1]], [S, finish])


def test_interrupted_release_uses_the_last_checked_stop_on_resumption():
    vehicle, actor, m = flat()
    for step in range(171):
        state, t = vehicle.state, step / 10
        if step % 10 == 0 and (step <= 60 or step == 170):
            prior, age = actor.released(t)
            edit = m.update(observe(state.position), t)
            changed = actor.decide(state, t, m, edit)
            if step == 170:
                assert actor.allow is None
                assert actor.breaks[-1][1] == "missed renewal"
                assert changed is not None
                np.testing.assert_allclose(
                    changed.reference.sample(0), prior.sample(age), atol=1e-6
                )
        vehicle.step(actor.control(state, t), 0.1)
