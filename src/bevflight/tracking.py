"""A low-rate reference tracker and a deliberately simple point-mass plant."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, isfinite

import numpy as np

from .airframe import body_angles, feasible_acceleration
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
    follow_course: bool = False

    def __post_init__(self):
        if not all(isfinite(t) and t > 0 for t in (self.lag, self.gain)):
            raise ValueError("lag and feedback gain must be positive")

    def command(self, state: FlightState, ref: Trajectory, t: float) -> Command:
        p, v, a = ref.sample(t)
        # v + tau*a compensates a first-order velocity response, away from limits.
        if ref.integrate_velocity:
            # A short stop uses the interval mean acceleration, avoiding a
            # one-tick lag on the first jerk ramp of the launch manoeuvre.
            a = (ref.sample(t + ref.dt)[1] - v) / ref.dt
        request = v + self.lag * a + self.gain * (p - state.position)
        request[:2] = limit(request[:2], self.limits.cruise)
        request[2] = np.clip(request[2], -self.limits.descend, self.limits.climb)
        if self.follow_course:
            # Point the nose along a short chord instead of chasing tiny
            # corrections to the feedback velocity at a stop. Position
            # tracking and yaw are separate channels in the point plant.
            lead = ref.sample(t + 2.4)[0][:2] - ref.sample(max(0, t - 0.6))[0][:2]
            if np.linalg.norm(lead) < 1:
                return Command(request, 0.0)
            error = wrap(atan2(lead[1], lead[0]) - state.yaw)
            cap = min(0.50, self.limits.yaw_rate)
            return Command(request, float(np.clip(1.30 * error, -cap, cap)))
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
        self.yaw_rate = 0.0
        if limits.body_model:
            if (
                np.linalg.norm(initial.velocity[:2]) > limits.cruise + 1e-8
                or not -limits.descend <= initial.velocity[2] <= limits.climb
            ):
                raise ValueError("launch outside speed envelope")
            if np.cos(initial.pitch) * np.cos(initial.roll) < np.cos(limits.tilt) - 1.0e-9:
                raise ValueError("launch outside attitude envelope")

    def step(self, cmd: Command, dt: float) -> FlightState:
        if not isfinite(dt) or dt <= 0:
            raise ValueError("step duration must be positive")
        lim = self.limits
        old = self.state
        velocity = np.asarray(old.velocity, dtype=float)
        desired = limit((cmd.velocity - velocity) / self.lag, lim.accel)
        candidate = self.acceleration + limit(desired - self.acceleration, lim.jerk * dt)
        self.acceleration = (
            feasible_acceleration(velocity, self.acceleration, candidate, dt, lim)
            if lim.body_model
            else candidate
        )
        velocity_next = velocity + dt * self.acceleration
        p = np.asarray(old.position) + 0.5 * dt * (velocity + velocity_next)
        rate = float(np.clip(cmd.yaw_rate, -lim.yaw_rate, lim.yaw_rate))
        if lim.body_model:
            slew = dt * lim.yaw_accel
            rate = float(np.clip(rate, self.yaw_rate - slew, self.yaw_rate + slew))
        self.yaw_rate = rate
        yaw = wrap(old.yaw + dt * rate)
        if lim.body_model:
            pitch, roll = body_angles(self.acceleration, yaw)
        else:
            # Reproducibility of the original point-mass regression.
            pitch = atan2(velocity_next[2], max(1.0, float(np.linalg.norm(velocity_next[:2]))))
            roll = old.roll
        self.state = FlightState(
            tuple(map(float, p)), tuple(map(float, velocity_next)), yaw, pitch, roll
        )
        return self.state
