"""Speed-dependent heading costs for the static Zürich point-mass study.

The optional preflight line uses only a probability grid and declared
exclusions. It cannot grant a flight permission. WorldMap, the local 3-D
sweep, the tracker and all urgent replanning triggers remain unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from math import pi, sin

import numpy as np

from .vision.chart import CorridorGuide, Ribbon, _band, _path


def turn_time(limits):
    """Lower bound on time to rotate heading and change velocity by 45°.

    Both processes can occur together. Speed is the requested set point.
    Slowing down can make sharper corners practical, so use this number
    to price a turn, never to reject one.
    """
    return max((pi / 4) / limits.yaw_rate, 2 * limits.target * sin(pi / 8) / limits.turn_accel)


def priced_policy(policy, limits):
    """Make sharp heading reversals dearer on faster routes in all families."""
    seconds = turn_time(limits)
    weights = replace(policy.weights, turn=max(policy.weights.turn, 0.30 * seconds))
    return replace(policy, weights=weights, peak_window_scale=1.25 * policy.peak_window_scale)


def route_cost(strength, fence, gap):
    """Cost per metre of a global hint, before local visibility and height.

    Prices near a declared closure encourage choosing the side of the
    detour early. Even a disconnected hint graph must give a finite answer.
    Hard exclusions live separately in the navigation volume.
    """
    import cv2

    if (
        strength.ndim != 2
        or fence.dtype != bool
        or fence.shape != strength.shape
        or not np.isfinite(strength).all()
        or np.any((strength < 0) | (strength > 1.00001))
        or not (0 <= gap <= 100)
    ):
        raise ValueError("expected aligned probabilities, legal gap and boolean exclusions")
    weak = np.maximum(0.0, 1.0 - strength / 0.76)
    unit = 1.0 + gap * weak**1.6
    if fence.any():
        distance = cv2.distanceTransform((~fence).astype(np.uint8), cv2.DIST_L2, 5)
        # 5 m cells. The extra one-cell shoulder decays with an 8 m scale.
        unit += (gap + 1.0) * (32.0 * fence + 0.52 * np.exp(-np.maximum(distance - 1, 0) / 1.6))
    return unit.astype(float), weak


def index_line(grid, chain, weak):
    """Rasterize a speed-priced chain with along-track and side distances."""
    import cv2

    marks = np.ones(grid.shape, np.uint8)
    i, j = chain.T
    marks[j, i] = 0
    dist, label = cv2.distanceTransformWithLabels(
        marks, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1)) * grid.cell]
    lut = np.zeros(len(station) + 1, np.float32)
    lut[label[j, i]] = station
    return Ribbon(
        lut[label],
        dist * grid.cell,
        weak.astype(np.float32),
        float(station[-1]),
        np.array([grid.centre(x, y) for x, y in chain]),
    )


class HeadingGuide(CorridorGuide):
    """Choose an early side of a closure on a measured, task-independent map."""

    def __init__(self, grid, rule, posterior, mission, limits):
        super().__init__(grid, rule, posterior)
        if grid.cell != 5 or posterior is None or limits.target <= 0:
            raise ValueError("heading guide expects 5 m preflight probabilities")
        self.fence = mission.geofences(grid)
        # Meters of straight travel to trade for a 45 degree bend. This is
        # a soft preference, scaled down because the 3-D search prices it too.
        self.turn_metres = 0.14 * turn_time(limits) * limits.target

    @property
    def nbytes(self):
        return super().nbytes + self.fence.nbytes

    def prices(self, m, state, goal, speed):
        if self.ribbon is None or tuple(goal) != self.goal:
            grid = self.grid
            support = _band(self.posterior, self.rule.buffer, grid.cell)
            unit, weak = route_cost(support, self.fence, self.cost.gap)
            chain = _path(
                unit,
                grid.index(*state.position[:2]),
                grid.index(*goal[:2]),
                yaw=state.yaw,
                turn=self.turn_metres / grid.cell,
            )
            self.ribbon = index_line(grid, chain, weak)
            self.goal = tuple(goal)
        return super().prices(m, state, goal, speed)
