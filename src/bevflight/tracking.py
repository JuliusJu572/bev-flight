"""A low-rate reference tracker and a deliberately simple point-mass plant."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, isfinite

import numpy as np

from .model import FlightState, Limits, limit, wrap
from .trajectory import Trajectory


@dataclass(frozen=True)
class Command:
    velocity: np.ndarray
    yaw_rate: float


@dataclass(frozen=True)
class Tracker:
    limits: Limits
    lag: float = 0.50
    gain: float = 0.85

    def __post_init__(self):
        if not all(isfinite(t) and t > 0 for t in (self.lag, self.gain)):
            raise ValueError("lag and feedback gain must be positive")

    def command(self, state: FlightState, ref: Trajectory, t: float) -> Command:
        p, v, a = ref.sample(t)
        # v + tau*a compensates a first-order velocity response, away from limits.
        request = v + self.lag * a + self.gain * (p - state.position)
        request[:2] = limit(request[:2], self.limits.cruise)
        request[2] = np.clip(request[2], -self.limits.descend, self.limits.climb)
        ahead = ref.sample(t + self.lag)[1]
        direction = ahead if np.linalg.norm(ahead[:2]) > 0.25 else request
        error = 0.0
        if np.linalg.norm(direction[:2]) > 0.25:
            error = wrap(atan2(direction[1], direction[0]) - state.yaw)
        yaw_rate = float(np.clip(2.0 * error, -self.limits.yaw_rate, self.limits.yaw_rate))
        return Command(request, yaw_rate)


class Plant:
    """World-frame velocity lag, slew-limited acceleration and yaw integration.

    No actuator model, autopilot protocol, or hardware connection is involved.
    """

    def __init__(self, initial: FlightState, limits: Limits, lag: float = 0.50):
        if not isfinite(lag) or lag <= 0:
            raise ValueError("lag must be positive")
        self.state = initial
        self.limits = limits
        self.lag = lag
        self.acceleration = np.zeros(3)

    def step(self, cmd: Command, dt: float) -> FlightState:
        if not isfinite(dt) or dt <= 0:
            raise ValueError("step duration must be positive")
        lim = self.limits
        old = self.state
        velocity = np.asarray(old.velocity, dtype=float)
        desired = limit((cmd.velocity - velocity) / self.lag, lim.accel)
        self.acceleration += limit(desired - self.acceleration, lim.jerk * dt)
        velocity_next = velocity + dt * self.acceleration
        p = np.asarray(old.position) + 0.5 * dt * (velocity + velocity_next)
        yaw = wrap(old.yaw + dt * float(np.clip(cmd.yaw_rate, -lim.yaw_rate, lim.yaw_rate)))
        # A visual pose approximation, not an attitude controller.
        pitch = atan2(velocity_next[2], max(1.0, float(np.linalg.norm(velocity_next[:2]))))
        self.state = FlightState(
            tuple(map(float, p)), tuple(map(float, velocity_next)), yaw, pitch, old.roll
        )
        return self.state
