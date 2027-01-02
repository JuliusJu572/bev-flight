"""Track the velocity change over the controller's own integration interval.

The original Tracker evaluates acceleration at one instant on most references.
Near the jerk limit, the plant may be unable to catch up at the next tick.
On this simulator the lag gain is known. Keep the same velocity caps, yaw
law and position feedback and change only the acceleration feedforward.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .model import FlightState, limit
from .tracking import Command, Tracker
from .trajectory import Trajectory


@dataclass(frozen=True)
class IntervalTracker(Tracker):
    period: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        if not isfinite(self.period) or self.period <= 0:
            raise ValueError("the control interval must be positive")

    def command(self, state: FlightState, ref: Trajectory, t: float) -> Command:
        yaw = super().command(state, ref, t).yaw_rate
        p, v, _ = ref.sample(t)
        # The knot separation ref.dt changes under time scaling. Neither
        # that spacing nor the one-second image period is the plant clock.
        mean = (ref.sample(t + self.period)[1] - v) / self.period
        request = v + self.lag * mean + self.gain * (p - state.position)
        request[:2] = limit(request[:2], self.limits.cruise)
        request[2] = np.clip(request[2], -self.limits.descend, self.limits.climb)
        return Command(request, yaw)
