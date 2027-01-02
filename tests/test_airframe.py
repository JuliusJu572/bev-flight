"""Exercise the simulated envelope with discontinuous commands and wrapped angles."""

from math import degrees, pi, radians

import numpy as np
import pytest

from bevflight.airframe import AIR3, body_angles, profile_name, vehicle_limits, within_limits
from bevflight.heading import airframe_metrics, heading_metrics
from bevflight.model import FlightState
from bevflight.tracking import Command, Plant


@pytest.mark.parametrize(
    ("target", "mode", "cap", "tilt", "radius"),
    [(8, "cruise", 12, 30, 25.6), (12, "rapid", 12, 30, 57.6), (20, "external", 21, 35, 160)],
)
def test_modes_and_turn_geometry(target, mode, cap, tilt, radius):
    lim = vehicle_limits((20, 65), target, takeoff_elevation=456.0)
    assert profile_name(target) == mode and lim.body_model
    assert lim.target == target and lim.cruise == cap
    assert degrees(lim.tilt) == pytest.approx(tilt)
    assert (lim.climb, lim.descend) == (3.5, 2.5)
    assert target**2 / lim.turn_accel == pytest.approx(radius)
    assert lim.accel <= lim.turn_accel
    assert lim.jerk == 3.5
    assert lim.climb <= min(AIR3.ascent, AIR3.vertical_sensing)
    assert lim.descend <= min(AIR3.descent, AIR3.vertical_sensing)
    assert AIR3.endurance_test_kmh / 3.6 == 8
    if mode != "external":
        assert cap <= min(AIR3.forward_sensing, AIR3.rear_sensing, AIR3.side_sensing)


def test_bad_launch_and_altitude_datum():
    for target in (0, -1, 20.001, np.nan, np.inf):
        with pytest.raises(ValueError):
            vehicle_limits((25, 45), target)
    for height in (6000.5, np.inf, np.nan):
        with pytest.raises(ValueError):
            vehicle_limits((25, 45), takeoff_elevation=height)
    lim = vehicle_limits((25, 45), takeoff_elevation=6000)
    assert lim.z_max == 45
    for vel, angle in [
        ((0, 12.01, 0), 0),
        ((10, 9, 0), 0),
        ((0, 0, 3.51), 0),
        ((0, 0, -2.51), 0),
        ((0, 0, 0), 31),
    ]:
        with pytest.raises(ValueError):
            Plant(FlightState((0, 0, 30), vel, pitch=radians(angle)), lim)


def test_tilt_is_based_on_thrust_not_slope():
    assert body_angles((0, 0, 1.2), 1.1) == (0, 0)
    pitch, roll = body_angles((1.0, 0, 0), 0)
    assert pitch < 0 and abs(roll) < 1.0e-9
    pitch2, roll2 = body_angles((1.0, 0, 0), pi / 2)
    assert abs(pitch2) < 1.0e-8 and roll2 == pytest.approx(-pitch)


def test_heading_wrap_and_switch_window():
    t = np.arange(4) * 0.1
    yaw = np.deg2rad([179.0, 179.2, -180.4, -179.8])
    v = np.array([(4, 0, 0), (4, 0, 0), (4.1, 0, 0), (4.1, 0, 0)])
    z = np.zeros(4)
    m = heading_metrics(t, yaw, v)
    assert m["yaw_travel_deg"] == pytest.approx(1.2)
    assert m["yaw_rate_peak_dps"] == pytest.approx(6.0)
    assert m["yaw_reversals_10deg"] == 0
    m = airframe_metrics(t, yaw, z, z, v, np.zeros_like(v), [1])
    assert m["switch_yaw_step_deg"] == pytest.approx(0.4)
    assert m["switch_velocity_step_mps"] == pytest.approx(0.1)
    assert m["switch_course_samples"] == 2
    assert m["yaw_accel_peak_dps2"] == pytest.approx(20)
    with pytest.raises(ValueError):
        heading_metrics(np.zeros(4), yaw, v)


@pytest.mark.parametrize(("target", "dt"), [(8, 0.1), (12, 0.04), (20, 0.1)])
def test_hard_reversals_and_viability(target, dt):
    lim = vehicle_limits((0, 500), target)
    rng = np.random.default_rng(1205)
    plant = Plant(FlightState((0, 0, 80), (lim.cruise, 0, lim.climb), radians(179)), lim)
    states = [plant.state]
    acc = [np.zeros(3)]
    demands = [(80, 0, 80), (0, 80, -80), (-80, 0, 80), (-80, -80, -80), (80, 0, 0), (0, 0, 0)]
    for j, cmd in enumerate([*demands, *rng.normal(size=(30, 3)) * 30]):
        for _ in range(round((15 if j < len(demands) else 2) / dt)):
            states.append(plant.step(Command(np.asarray(cmd), (-1) ** j * 3.0), dt))
            acc.append(plant.acceleration.copy())
    t = np.arange(len(acc)) * dt
    yaw = [s.yaw for s in states]
    v = np.array([s.velocity for s in states])
    a = np.array(acc)
    m = airframe_metrics(
        t, yaw, [s.pitch for s in states], [s.roll for s in states], v, a, range(0, len(acc), 7)
    )
    m.update(heading_metrics(t, yaw, v))
    m.update(
        horizontal_peak_mps=np.max(np.linalg.norm(v[:, :2], axis=1)),
        climb_peak_mps=np.max(v[:, 2]),
        descent_peak_mps=-np.min(v[:, 2]),
        peak_accel_mps2=np.linalg.norm(a, axis=1).max(),
        peak_jerk_mps3=np.linalg.norm(np.diff(a, axis=0), axis=1).max() / dt,
        cruise_target_mps=target,
    )
    assert np.allclose(np.diff(v, axis=0), dt * a[1:], atol=1e-10)
    assert within_limits(m, lim)
    assert m["switch_yaw_step_deg"] <= dt * 18 + 1e-8
    assert m["switch_velocity_step_mps"] <= dt * lim.accel + 1e-8
    assert m["switch_accel_step_mps2"] <= dt * lim.jerk + 1e-8
    for key in [
        "horizontal_peak_mps",
        "climb_peak_mps",
        "descent_peak_mps",
        "lateral_peak_mps2",
        "peak_accel_mps2",
        "peak_jerk_mps3",
        "yaw_rate_peak_dps",
        "yaw_accel_peak_dps2",
        "tilt_peak_deg",
    ]:
        for value in (1000.0, np.nan):
            assert not within_limits({**m, key: value}, lim)
