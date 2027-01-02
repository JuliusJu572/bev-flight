"""Heading statistics from recorded yaw and measured horizontal velocity."""

from __future__ import annotations

import numpy as np

from .comfort import reversals


def heading_metrics(time, yaw, velocity) -> dict:
    """Use a 10 degree Schmitt band, including turns across +/- pi.

    The course statistic uses only neighbouring samples above 1 m/s.
    This prevents hover direction noise from being counted as a track turn.
    The yaw statistic includes the entire flight, even stationary turns.
    """
    dt = np.diff(time)
    if not np.all(dt > 0):
        raise ValueError("expected strictly increasing sample times")
    angle = np.degrees(np.unwrap(yaw))
    increments = np.abs(np.diff(angle))
    rate = increments / dt
    v = np.asarray(velocity)[:, :2]
    moving = np.linalg.norm(v, axis=1) >= 1
    course = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    track_change = np.degrees(np.abs(np.diff(course)))[moving[:-1] & moving[1:]]
    return {
        "yaw_travel_deg": float(increments.sum()),
        "yaw_rate_p95_dps": float(np.percentile(rate, 95)) if len(dt) else 0.0,
        "yaw_rate_peak_dps": float(rate.max(initial=0)),
        "yaw_reversals_10deg": int(reversals(angle, 10.0)),
        "course_travel_deg": float(track_change.sum()),
    }


def airframe_metrics(time, yaw, pitch, roll, velocity, acceleration, switches) -> dict:
    """Measure the simulated body, independently of the reference curve.

    A switch sample i is the first tick using the new trajectory. Evaluate
    both adjacent steps [i-1,i] and [i,i+1], including the response to the
    first new command. Never infer course from near-zero speed.
    """
    dt = np.diff(time)
    if not np.all(dt > 0):
        raise ValueError("expected strictly increasing sample times")
    dyaw = np.degrees(np.diff(np.unwrap(yaw)))
    rates = dyaw / dt
    slew = np.diff(rates, prepend=0.0) / dt
    tilt = np.degrees(np.arccos(np.clip(np.cos(pitch) * np.cos(roll), -1.0, 1.0)))
    v = np.asarray(velocity)[:, :2]
    a = np.asarray(acceleration)
    speed = np.linalg.norm(v, axis=1)
    course = np.degrees(np.diff(np.unwrap(np.arctan2(v[:, 1], v[:, 0]))))
    valid = (speed[:-1] >= 1) & (speed[1:] >= 1)
    lateral = np.abs(v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]) / np.maximum(speed, 1.0e-10)
    switched = np.zeros(len(dt), dtype=bool)
    for i in switches:
        switched[max(i - 1, 0) : min(len(dt), i + 1)] = True

    def peak(series):
        return float(np.max(np.abs(series), initial=0.0))

    return dict(
        yaw_accel_peak_dps2=peak(slew),
        lateral_peak_mps2=peak(lateral),
        tilt_peak_deg=peak(tilt),
        switch_velocity_step_mps=peak(np.linalg.norm(np.diff(velocity, axis=0), axis=1)[switched]),
        switch_speed_step_mps=peak(np.diff(speed)[switched]),
        switch_yaw_step_deg=peak(dyaw[switched]),
        switch_course_step_deg=peak(course[switched & valid]),
        switch_course_samples=int((switched & valid).sum()),
        switch_accel_step_mps2=peak(np.linalg.norm(np.diff(a, axis=0), axis=1)[switched]),
    )
