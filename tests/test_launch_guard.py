"""Reproduce a tight launch with finite acceleration and swept boundaries."""

from dataclasses import replace

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.geometry import Envelope
from bevflight.model import FlightState, Grid
from bevflight.stitch import side_stop
from bevflight.tracking import Command, Plant, Tracker
from bevflight.vision.launch_guard import screened_stop

GRID = Grid(24, 24, 5.0, 2.5, 2.5)
LIMITS = replace(vehicle_limits((40.0, 65.0), 8.0), cruise=9.0, nominal=8.0, radius=1.0)


def problem(angle):
    # The moving launch in roofs-07, translated and rotated by quarter turns.
    speed = np.array([-0.3662491112874008, -1.966179439542889])
    p = (52.5, 52.5, 45.0)
    c, s = round(np.cos(angle)), round(np.sin(angle))
    v = np.array([[c, -s], [s, c]]) @ speed
    start = FlightState(p, (*v, 0.0), np.arctan2(v[1], v[0]))
    y, x = np.indices(GRID.shape)
    mask = (y - 10) * c - (x - 10) * s < 0
    physical = Envelope(GRID, np.where(mask, np.inf, 0.0), LIMITS)
    padded = replace(physical, limits=replace(LIMITS, radius=1.18))
    return start, physical, padded


class TrackerCopy:
    def __init__(self):
        self.tracker = Tracker(LIMITS, follow_course=True)
        self.calls = 0

    def track(self, state, t, ref, start):
        self.calls += 1
        return self.tracker.command(state, ref, t - start)


@pytest.mark.parametrize("k", range(4))
def test_closed_loop_braking_preserves_the_physical_fence(k):
    start, physical, padded = problem(k * np.pi / 2)
    jet = (np.asarray(start.position), np.asarray(start.velocity), np.zeros(3))
    assert side_stop(jet, padded) is None

    # A command of zero velocity leaves the simulated craft in motion.
    plant = Plant(start, LIMITS)
    path = [start.position]
    for _ in range(30):
        path.append(plant.step(Command(np.zeros(3), 0.0), 0.1).position)
    assert not physical.clear_path(path)

    tracker = TrackerCopy()
    result = screened_stop(start, LIMITS, padded, tracker)
    assert result is not None and tracker.calls == 0
    ref = result.trajectory
    assert ref.clear(physical)
    assert 0 < result.peak_error < result.pad - 0.005
    assert result.ending_speed < 0.005
    assert padded.clear(ref.position[-1], ref.position[-1])
    np.testing.assert_allclose(ref.sample(0), jet, atol=1e-7)
    np.testing.assert_allclose(ref.sample(ref.duration)[1:], 0, atol=1e-7)

    plant = Plant(start, LIMITS)
    for i in range(result.steps):
        v = plant.state
        cmd = tracker.track(v, i * ref.dt, ref, 0.0)
        next_state = plant.step(cmd, ref.dt)
        assert physical.clear(v.position, next_state.position)
    assert np.linalg.norm(plant.state.velocity) == pytest.approx(result.ending_speed)


def test_never_override_an_unobserved_or_occupied_start():
    start, _, padded = problem(0.0)
    obstacle = padded.required.copy()
    obstacle[10, 10] = np.inf
    assert screened_stop(start, LIMITS, replace(padded, required=obstacle), TrackerCopy()) is None


def test_velocity_lag_and_actual_controller_are_part_of_the_screen():
    start, _, padded = problem(0.0)

    class Stuck:
        def track(self, *args):
            return Command(np.asarray(start.velocity), 0.0)

    assert screened_stop(start, LIMITS, padded, Stuck()) is None


def test_never_change_vehicle_limits_or_launch_from_vertical_motion():
    start, physical, padded = problem(0.0)
    assert screened_stop(start, LIMITS, physical, TrackerCopy()) is None
    assert screened_stop(start, replace(LIMITS, jerk=1.0), padded, TrackerCopy()) is None
    rising = replace(start, velocity=(0.0, -2.0, 0.15))
    assert screened_stop(rising, LIMITS, padded, TrackerCopy()) is None
