"""Transparent engineering proxies for smooth flight. All scales are illustrative."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import FlightState


@dataclass(frozen=True)
class Comfort:
    """Normalisers in forward, lateral (left) and vertical axes.

    The yaw frame is level. Project inertial derivatives into it *after*
    differentiating. These are optimisation weights, not exposure standards.
    """

    speed: tuple[float, float, float] = (2.5, 3.0, 2.5)
    acceleration: tuple[float, float, float] = (2.2, 1.9, 1.6)
    jerk: tuple[float, float, float] = (3.2, 2.8, 2.2)
    weights: tuple[float, float, float] = (0.18, 0.46, 0.36)
    transition: float = 3.2

    def __post_init__(self):
        for p in (self.speed, self.acceleration, self.jerk, self.weights):
            if len(p) != 3 or not np.isfinite(p).all() or min(p) <= 0:
                raise ValueError("expected three positive finite comfort scales")
        if (
            not np.isfinite(self.transition)
            or self.transition <= 0
            or not np.isclose(sum(self.weights), 1)
        ):
            raise ValueError("invalid transition time or mixture weights")


def axes(values, yaw):
    """World ENU vectors -> forward, left, up in a level heading frame."""
    x, y, z = np.moveaxis(np.asarray(values), -1, 0)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * x + s * y, -s * x + c * y, z), axis=-1)


def transition_cost(incoming, outgoing, yaw, duration, target, settings=Comfort()):
    """Score a proposed velocity change analytically, including its derivatives.

    Let v = v0 + (3u² - 2u³) Δv over a response window T, u in [0,1].
    The exact integrals of squared acceleration and jerk are respectively
    6 Δv² / (5 T) and 12 Δv² / T³ componentwise. The velocity term uses
    the mean error of the same blend, weighted by primitive duration.
    This local proxy never claims to predict the complete tracked trajectory.
    """
    v0 = axes(incoming, yaw)
    change = axes(np.asarray(outgoing) - incoming, yaw)
    error = v0 - np.array([target, 0.0, 0.0])
    t = settings.transition
    mu = error**2 + error * change + (13 / 35) * change**2
    vel = np.sum(mu / np.square(settings.speed), axis=-1) * duration
    acc = np.sum((change / settings.acceleration) ** 2, axis=-1) * 6 / (5 * t)
    jerk = np.sum((change / settings.jerk) ** 2, axis=-1) * 12 / t**3
    wv, wa, wj = settings.weights
    return wv * vel + wa * acc + wj * jerk


def transition_table(volume, state: FlightState):
    """Cost by incoming yaw bin and previous velocity class, then outgoing action.

    Codes are level, rising, descending, vertical up, vertical down, and
    measured launch velocity. The incoming direction plus this code uniquely
    determines the previous primitive velocity, so merging states is sound.
    """
    moves = volume.moves
    g, lim = volume.grid, volume.limits
    if not volume.weights.comfort:
        return [0] * len(moves), [[0.0] * len(moves) for _ in range(48)]
    codes = [
        (0 if a.dk == 0 else (1 if a.dk > 0 else 2) + (2 if a.heading is None else 0))
        for a in moves
    ]
    vel = np.array([(a.dx * g.cell, a.dy * g.cell, a.dk * lim.dz) for a in moves])
    t = np.array([a.duration for a in moves])
    vel = vel / t[:, None]
    previous = np.zeros((8, 6, 3))
    for a, code, v in zip(moves, codes, vel, strict=True):
        if a.heading is None:
            previous[:, code] = v
        else:
            previous[a.heading, code] = v
    previous[:, 5] = state.velocity
    angle = np.broadcast_to(np.arange(8)[:, None] * np.pi / 4, (8, 6)).copy()
    angle[:, 5] = state.yaw
    costs = transition_cost(
        previous.reshape(48, 1, 3),
        vel[None],
        angle.reshape(48, 1),
        t[None],
        volume.speed,
        volume.weights.scales,
    )
    return codes, (costs * volume.weights.comfort).tolist()


def reversals(speed, threshold=0.6):
    """Count directional changes after a speed excursion larger than deadband."""
    if not len(speed):
        return 0
    highest = lowest = speed[0]
    direction = count = 0
    for value in speed[1:]:
        highest = max(highest, value)
        lowest = min(lowest, value)
        if direction <= 0 and value - lowest >= threshold:
            count += int(direction < 0)
            highest = value
            direction = 1
        elif direction >= 0 and highest - value >= threshold:
            count += int(direction > 0)
            lowest = value
            direction = -1
    return count


def signals(time, velocity, acceleration, yaw, target, settings=Comfort()):
    """Signals used by both the exported traces and the summary score."""
    v = axes(velocity, yaw)
    a = axes(acceleration, yaw)
    derivative = np.diff(acceleration, axis=0) / np.diff(time)[:, None]
    j = axes(np.vstack((np.zeros(3), derivative)), yaw)
    dv = v - np.array([target, 0.0, 0.0])
    wv, wa, wj = settings.weights
    normal = (
        wv * (dv / settings.speed) ** 2
        + wa * (a / settings.acceleration) ** 2
        + wj * (j / settings.jerk) ** 2
    )
    index = np.sqrt(normal.sum(axis=1))
    return v, a, j, index


def measured(time, velocity, acceleration, yaw, target, settings=Comfort()):
    """Score all ticks. Report cruise statistics separately, trimming 4 s per end."""
    v, a, j, index = signals(time, velocity, acceleration, yaw, target, settings)
    dv = v - np.array([target, 0.0, 0.0])
    keep = (time >= time[0] + 4) & (time <= time[-1] - 4)
    speed = np.linalg.norm(velocity[keep, :2], axis=1)
    out = dict(
        comfort_rms=float(np.sqrt(np.mean(index**2))),
        comfort_p95=float(np.percentile(index, 95)),
        cruise_target_mps=target,
        cruise_std_mps=float(speed.std()) if len(speed) > 1 else None,
        cruise_share=float(np.mean(abs(speed - target) <= 0.75)) if len(speed) > 1 else None,
        speed_reversals=reversals(speed),
        speed_variation_mps=float(abs(np.diff(speed)).sum()),
    )
    for k, z in (("speed_error", dv), ("accel", a), ("jerk", j)):
        for axis, rms in zip(
            ("forward", "left", "up"), np.sqrt(np.mean(z * z, axis=0)), strict=True
        ):
            out[f"{k}_{axis}_rms"] = float(rms)
    return out
