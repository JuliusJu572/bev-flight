"""Screen an exceptional moving start without changing the airframe or geofence.

A survey-guided course reserves extra space for tracking error. At launch the
known velocity can make that *additional* space unavailable even when a stop
with the full vehicle footprint is possible. A zero velocity request is not a
stopping trajectory. Test a closed-loop rollout of a complete brake instead.

This is a simulation-only supplement. Only an initial, failed splice can use
the alternative. It never relaxes the vehicle's physical footprint, accepts
an unknown column, changes a sensor measurement or moves the initial state.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from math import ceil

import numpy as np

from ..geometry import Envelope
from ..model import FlightState, Limits
from ..planner import NoPath
from ..stitch import side_stop
from ..tracking import Plant
from ..trajectory import Trajectory
from .lookahead import Lookahead
from .passages import Passage


@dataclass(frozen=True)
class BrakeTrial:
    trajectory: Trajectory
    pad: float
    peak_error: float
    ending_speed: float
    steps: int


def screened_stop(
    start: FlightState, physical: Limits, padded: Envelope, controller
) -> BrakeTrial | None:
    """Certify a 10 Hz simulation through rest and the next sensor tick.

    The rollout controller is a copy of the same tracker, including its yaw
    limits. A candidate must return to a point where the full survey reserve
    fits. All swept segments must be clear with the full physical footprint.
    The nominal curve must reserve more than the observed tracking error.
    """
    slack = padded.limits.radius - physical.radius
    if (
        slack <= 0.02
        or replace(physical, radius=padded.limits.radius) != padded.limits
        or abs(start.velocity[2]) > 1e-8
        or np.linalg.norm(start.velocity) < 1e-6
        or not padded.clear(start.position, start.position)
    ):
        return None
    pose = np.asarray(start.position), np.asarray(start.velocity), np.zeros(3)
    occupied = replace(padded, limits=physical)
    for pad in (0.15, 0.10, 0.075, 0.05, 0.025):
        if pad >= slack:
            continue
        allowed = replace(padded, limits=replace(physical, radius=physical.radius + pad))
        ref = side_stop(pose, allowed)
        if ref is None or not padded.clear(ref.position[-1], ref.position[-1]):
            continue
        trial = copy(controller)
        aircraft = Plant(start, physical)
        error = 0.0
        steps = int(round((ceil(ref.duration) + 1) / ref.dt))
        for i in range(steps):
            now = i * ref.dt
            previous = aircraft.state
            cmd = trial.track(previous, now, ref, 0.0)
            state = aircraft.step(cmd, ref.dt)
            if not occupied.clear(previous.position, state.position):
                break
            error = max(error, float(np.linalg.norm(state.position - ref.sample(now + ref.dt)[0])))
            if not error + 0.005 < pad:
                break
        else:
            rest = aircraft.state
            speed = float(np.linalg.norm(rest.velocity))
            if speed < 0.005 and padded.clear(rest.position, rest.position):
                return BrakeTrial(ref, pad, error, speed, steps)
    return None


class LaunchGuard:
    """Mix in ahead of a navigator that uses a larger reference footprint."""

    launch_trial: BrakeTrial | None = None

    def _replacement(self, state, time, reason, route, points, volume):
        try:
            return super()._replacement(state, time, reason, route, points, volume)
        except NoPath:
            if self.revision is not None or time != 0.0 or reason != "initial":
                raise
            trial = screened_stop(state, self.tracker.limits, volume.envelope, self)
            if trial is None:
                raise
            self.launch_trial = trial
            return trial.trajectory, None

    def _reason(self, state, time, m, change, volume):
        trial = self.launch_trial
        current = self.revision
        if (
            trial is not None
            and current is not None
            and current.reference is trial.trajectory
            and time < trial.trajectory.duration
        ):
            # Recheck the certified curve with the latest sensor data. A
            # new obstruction invalidates it. Any replacement A* search
            # still uses the ordinary enlarged envelope.
            env = replace(
                volume.envelope,
                limits=replace(self.tracker.limits, radius=self.tracker.limits.radius + trial.pad),
            )
            reference = trial.trajectory.sample(time)[0]
            error = np.linalg.norm(np.asarray(state.position) - reference)
            if (
                error + 0.005 < trial.pad
                and trial.trajectory.clear(env, time)
                and replace(env, limits=self.tracker.limits).clear(state.position, reference)
            ):
                return None
        return super()._reason(state, time, m, change, volume)


class GuardedLookahead(LaunchGuard, Lookahead):
    """Survey search with an explicitly verified lateral stop at launch."""


class GuardedPassage(LaunchGuard, Passage):
    """Continuous intent with the same departure rule as the survey search."""
