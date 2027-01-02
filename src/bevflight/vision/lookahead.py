"""Cost a global survey hint independently of the rolling 3-D flight search.

Used only by tasks that explicitly permit a prior survey. This class is not
imported by the front/down target detector. Proximity to a road or river
reduces a soft cost. It cannot create traversable cells or defeat a closure.
"""

from __future__ import annotations

import numpy as np

from ..intent import index_line, route_cost, turn_time
from .chart import _band
from .course import course
from .terrain_route import TerrainNavigator, terrain_cost


def field(grid, position, heading, goal, limits, fence, readings, follow, *, gap=14.0):
    barrier = terrain_cost(readings, (limits.z_min, limits.z_max), fence)
    if follow is None:
        weak = np.zeros(grid.shape, np.float32)
        cost = 1.0 + barrier
    else:
        if follow.posterior is None:
            raise ValueError("a distinct prior is required for this guide")
        support = _band(follow.posterior, follow.rule.buffer, grid.cell)
        cost, weak = route_cost(support, fence, gap)
        cost += barrier
    start = grid.index(*position[:2])
    end = grid.index(*goal[:2])
    price = 0.14 * turn_time(limits) * limits.target / grid.cell
    return (cost, start, end, heading, price), weak


def axis(grid, state, goal, limits, fence, readings, follow, *, gap=14.0):
    job, weak = field(
        grid, state.position, state.yaw, goal, limits, fence, readings, follow, gap=gap
    )
    result = course(*job)
    return index_line(grid, result.chain, weak), result


class Lookahead(TerrainNavigator):
    """Use the direction prior at a horizon, never as a reference trajectory."""

    gap = 14.0
    elasticity = 0.65

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.orders = []

    def _reason(self, state, time, m, change, volume):
        link = self.corridor_guide
        if self.guide is None and (self.course is None or self.course_goal != self.goal):
            line, answer = axis(
                m.grid,
                state,
                self.goal,
                self.motion_limits,
                self.fence,
                self.readings,
                link,
                gap=self.gap,
            )
            self.course = line
            self.course_goal = self.goal
            self.orders.append(
                dict(
                    time=float(time),
                    cost=answer.price,
                    points=len(answer.chain),
                    length=line.length,
                    heading_pops=answer.heading_pops,
                    relaxed_pops=answer.reverse_pops,
                )
            )
            if link is not None:
                link.goal = tuple(self.goal)
                link.ribbon = line
            else:
                self.guide_bytes = self.readings.nbytes + self.fence.nbytes + line.nbytes
        reason = super()._reason(state, time, m, change, volume)
        if reason and link is not None and self.guide is None and self.elasticity > 0:
            # The original corridor terms already price the local posterior.
            # Apply only an additional finite departure price. The first 10 m
            # are free; a 50 m detour approaches the asymptotic surcharge.
            delta = np.maximum(self.course.distance - 10.0, 0.0)
            broad = delta**2 / (delta**2 + 18.0**2)
            volume.prepare()
            volume.extra += self.elasticity * 2.65 * (volume.speed / 8.0) ** 0.7 * broad
            self.recent *= np.exp(-max(0.0, time - self.last_attempt) / 14.0)
            self.last_attempt = time
            self.temporary = self.elasticity * (31.0 * broad + 0.19 * delta)
            self.recent += self.temporary
        return reason
