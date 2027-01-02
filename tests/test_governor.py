"""The mission speed budget must constrain commands before integration."""

from dataclasses import replace

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.governor import governed
from bevflight.model import FlightState
from bevflight.tracking import Command, Plant


def test_governor_does_not_override_cruise_or_airframe():
    limits = vehicle_limits((20, 60), 8)
    assert governed(limits, 12, 2) == limits
    assert governed(limits, 9, 8.5) == replace(limits, cruise=9)
    for cap, initial in [(12.1, 2), (7.9, 2), (9, 9.1), (float("nan"), 2), (9, -1), (9, np.nan)]:
        with pytest.raises(ValueError):
            governed(limits, cap, initial)


def test_leaves_room_to_brake_in_a_turn_without_a_jerk_spike():
    limits = governed(vehicle_limits((5, 200), 8.0), 9.0, 8.8)
    craft = Plant(FlightState((0, 0, 65), (8.8, 0, 0), 0), limits)
    samples = [np.array(craft.state.velocity)]
    for target in ((15, 0, 0), (13, 10, 3), (0, 15, -3), (-14, 0, 0)):
        for _ in range(65):
            state = craft.step(Command(np.array(target, float), 0.6), 0.1)
            samples.append(state.velocity)
    v = np.asarray(samples)
    assert 8.99 < np.linalg.norm(v[:, :2], axis=1).max() <= 9.000001
    assert v[-1, 0] < -4.0
    a = np.diff(v, axis=0) / 0.1
    j = np.diff(a, axis=0) / 0.1
    assert np.linalg.norm(a, axis=1).max() <= limits.accel + 1e-7
    assert np.linalg.norm(j, axis=1).max() <= limits.jerk + 1e-6
