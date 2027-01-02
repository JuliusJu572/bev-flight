"""Recheck distant alerts while keeping a fully swept local stopping option.

This is a simulation experiment on the survey-enabled navigator. A warning
on the long intent can come from a single distant observation. It can ask
for further evidence but can never make an unknown cell usable by the
tracker. Both the prefix and a complete brake must still pass the normal
local envelope. The method stops renewing when the warning is close,
persistent, or the reserve cannot be verified.
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from ..bezier import hull_clear
from ..costs import CostVolume, point_distances
from ..geometry import Envelope
from .detour import SubcellStudy
from .line_guard import PERIOD, STEP, reserve


def first_alert(envelope, ref, index, reach=200.0):
    """Arc length to the start of the first suspect interval, or None."""
    spans = ref._hulls[index:]
    lengths = np.linalg.norm(np.diff(ref.position[index:, :2], axis=0), axis=1)
    progress = np.r_[0.0, np.cumsum(lengths)]
    right = min(len(spans), int(np.searchsorted(progress, reach, side="right")))
    if not right or hull_clear(envelope, spans[:right]):
        return None
    left = 0
    while right > left + 1:
        middle = (left + right) // 2
        if hull_clear(envelope, spans[left:middle]):
            left = middle
        else:
            right = middle
    return float(progress[left])


def response_range(limits, stop):
    """Trigger lead, in metres. Safety comes from the actual swept stop."""
    speed = limits.cruise
    acceleration = limits.accel
    lead = speed * (2 * PERIOD + acceleration / limits.jerk) + speed**2 / (2 * acceleration)
    stop_length = np.linalg.norm(np.diff(stop.position[:, :2], axis=0), axis=1).sum()
    return min(200.0, max(float(lead), float(stop_length) + 2 * PERIOD * speed))


def exposure(distance, band, dt=STEP):
    """Cost in seconds for staying near the surface for one more tick.

    Charge the next observation interval in full and progressively discount
    later samples of the braking alternative. The full stop is checked for
    contact without a discount, including its final sample.
    """
    values = np.asarray(distance, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("invalid proximity samples")
    if band <= 0:
        return 0.0
    position = (np.arange(len(values)) + 0.5) * dt
    price = np.expm1(3 * np.maximum(0.0, 1.0 - values / band)) / np.expm1(3)
    return float(np.sum(price * np.exp(-np.maximum(0.0, position - PERIOD) / PERIOD)) * dt)


def consider(distance, response, streak, cost, switch):
    """A fourth consecutive distant alert forces a new route immediately."""
    if distance is not None:
        if distance <= response:
            return "near"
        if streak >= 4:
            return "persistent"
    if cost >= switch:
        return "exposure"
    return "recheck" if distance is not None else "priced"


class Renewal(SubcellStudy):
    """Let verified short motion survive a transient, distant veto."""

    def _propose(self, state, time, m, left):
        self.warning_streak = 0
        return super()._propose(state, time, m, left)

    def _verify(self, state, time, m, left):
        pair, why = super()._verify(state, time, m, left)
        if pair is not None or self.fresh or why != "new risk":
            if pair is not None and self.warning_streak:
                self.route_record.setdefault("alerts", []).append(
                    dict(t=float(time), decision="cleared")
                )
            self.warning_streak = 0
            return pair, why
        # The parent has already checked sensor state, time and tracking
        # deviation. Repeat all local geometry checks in case the parent
        # returned early on a predicted intersection in the remote suffix.
        lim = self.motion_limits
        volume = CostVolume(
            m,
            lim,
            self.policy.weights,
            self.mission,
            self.hazard,
            topology=bool(self.policy.event_horizon),
            defer_soft=True,
            observer_position=state.position,
        )
        env = volume.envelope
        age = time - self.revision.time
        ref = self.revision.reference
        event = dict(t=float(time), decision="blocked")
        self.route_record.setdefault("alerts", []).append(event)
        if not env.clear(state.position, left[0]):
            event["decision"] = "tracking"
            return None, "tracking offset"
        grant = reserve(ref, age, env)
        if grant is None or not hull_clear(env, grant.motion._hulls):
            return None, "blocked"
        # A far alert cannot certify any cell in the grant. Even the
        # stopping alternative must remain inside currently measured space.
        screen = Envelope(m.grid, np.where(m.known | volume.excluded, env.required, -np.inf), lim)
        distance = first_alert(screen, ref, round(age / STEP))
        self.warning_streak = self.warning_streak + 1 if distance is not None else 0
        response = response_range(lim, grant.motion)
        band = self.policy.weights.influence
        clear = point_distances(
            m.grid,
            np.where(m.known, m.top, -np.inf),
            grant.motion.position,
            radius=lim.radius,
            span=band,
        )
        cost = exposure(clear, band)
        # A lateral acceleration from rest needs sqrt(2 d / a) seconds
        # to displace the vehicle by one radius. This is a price for a
        # change of course, never a test for geometric feasibility.
        switch = sqrt(2 * max(lim.radius, 0.1) / lim.turn_accel)
        decision = consider(distance, response, self.warning_streak, cost, switch)
        event.update(
            decision=decision,
            alert_m=distance,
            response_m=response,
            streak=self.warning_streak,
            risk_s=cost,
            switch_s=switch,
            closest_sample_m=float(clear.min()),
            stop_s=grant.motion.duration,
        )
        if decision not in ("priced", "recheck"):
            return None, "new risk"
        return (ref, None, grant), ""
