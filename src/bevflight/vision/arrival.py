"""Leave tracking room when the requested hover is on a height limit.

The local A* follower already uses a tracking reserve. A long course fitted
directly to a ceiling waypoint used to omit that reserve. A tiny overshoot
could then make the measured starting point of the next leg inadmissible.
"""

from __future__ import annotations

from .connected import Connected
from .occlusion import forecast
from .passages import clock


def approach(goal, floor, ceiling, margin, tolerance):
    """Choose a nominal stopping height, never change a mission coordinate."""
    if floor > ceiling or not floor <= goal[2] <= ceiling:
        raise ValueError("requested waypoint outside altitude limits")
    reserve = min(margin, 0.25 * tolerance)
    if reserve <= 0 or ceiling - floor <= 2 * reserve:
        return goal
    altitude = min(ceiling - reserve, max(floor + reserve, goal[2]))
    return (*goal[:2], altitude)


class Arrival(Connected):
    """Refit in the interior. A blocked descent to the stop must fail closed."""

    def _propose(self, state, time, m, left):
        original = super()._propose(state, time, m, left)
        lim = self.motion_limits
        target = approach(
            self.goal,
            lim.z_min,
            lim.z_max,
            self.policy.altitude_reserve,
            self.policy.arrival_radius,
        )
        if target[2] == self.goal[2] or original is None:
            return original
        env = forecast(m.grid, self.readings, m, lim, self.fence)
        if not env.clear(self.goal, target):
            return original
        pair = clock(self.course, left, target, env, corridor=self.corridor_guide is not None)
        if pair is None:
            return original
        self.route_record["tracking_room"] = dict(
            requested=self.goal,
            nominal=target,
            previous_s=original[0].duration,
            fitted_s=pair[0].duration,
        )
        # No change to the target, left derivative, physical limits or
        # arrival test. The usual short permit and stop checks follow.
        return pair
