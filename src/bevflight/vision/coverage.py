"""Move a survey aim point while preserving every real stop on the patrol.

A distant corner may already be reachable through an earlier, fully observed
row. A local flight planner can then prefer that long detour over mapping a
new strip. Request a nearer point on the same leg and advance it only when
the preceding one is close. A look point never counts as a checkpoint.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..rays import RayMemory
from ..simulation import simulate
from ..zurich_flights import Patrol, scenario, urban_policy
from .swath import Swath
from .sweep import Recorder
from .urban import UrbanSensor

LEAD = 275.0
RENEW = 100.0


class Timeline(Recorder):
    """Keep the first observation number as a diagnostic outside the pilot."""

    def __init__(self, grid):
        super().__init__(grid)
        self.first = np.zeros(grid.shape, dtype=np.uint16)

    def mark(self, n):
        self.first[(self.first == 0) & (self.mosaic.hits.reshape(self.first.shape) > 0)] = n

    def __call__(self, scene, state, time, sensor):
        before = len(self.rows)
        super().__call__(scene, state, time, sensor)
        if len(self.rows) != before:
            self.mark(len(self.rows))


class RollingPatrol(Patrol):
    def __init__(self, start, points):
        super().__init__(points)
        self.guide = Swath(start, self.goal)
        self.pending = False
        self.renewals = 0
        self._extend(np.array(start, float))

    def _extend(self, position):
        a = np.array(self.guide.start, float)
        b = np.array(self.guide.end, float)
        axis = b - a
        length = float(np.linalg.norm(axis))
        if not length or abs(axis[2]) > 1e-5:
            raise ValueError("survey legs must be level and nonzero")
        tangent = axis / length
        covered = max(0.0, float((np.array(position) - a) @ tangent))
        self.pending = covered + LEAD + 0.5 * RENEW < length
        self.goal = tuple(a + (covered + LEAD) * tangent) if self.pending else self.guide.end
        self.locked = not self.pending and self.leg == len(self.waypoints) - 1

    def update(self, state, time, sensor, reached):
        at_corner = reached and not self.pending
        reason = super().update(state, time, sensor, at_corner)
        if reason:
            self.guide = Swath(self.guide.end, self.waypoints[self.leg])
            self._extend(state.position)
        elif len(self.events) == 1:
            reason = "start swath"
        elif self.pending and (
            reached or np.linalg.norm(np.subtract(state.position, self.goal)) <= RENEW
        ):
            self._extend(state.position)
            reason = "advance survey"
            self.renewals += 1
        self.events[-1].update(
            goal=self.goal, reason=reason, locked=self.locked, pending=self.pending
        )
        return reason


def execute(root, models, route, seed, recorder):
    """Independent comparison with the same five-frame sensor and ray memory."""
    scene = scenario(root, "sweep-" + route.tile, viewer=False, route=route)
    policy = urban_policy(route, scene.limits)
    sensor = UrbanSensor(scene, models, frames=5, seed=seed)
    rays = RayMemory(scene.grid, policy.detail_radius)

    def observe(state, time):
        frame = sensor(state, time)
        recorder(scene, state, time, sensor)
        observe.history_bytes = sensor.history.nbytes + rays.nbytes
        if policy.event_horizon:
            frame = replace(
                rays.intersect(frame),
                free_above=rays.update(state.position, frame.visible, frame.top),
            )
        return frame

    return simulate(
        scene,
        "urban-five",
        policy=policy,
        seed=seed,
        sensor=observe,
        search=RollingPatrol(route.start, (*route.via, route.end)),
        keep_maps=False,
    )
