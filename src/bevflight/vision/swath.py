"""A coverage patrol with a soft price for drifting between scan lines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..rays import RayMemory
from ..simulation import simulate
from ..zurich_flights import Patrol, scenario, urban_policy
from .urban import UrbanSensor


@dataclass(frozen=True)
class Swath:
    start: tuple
    end: tuple

    def prices(self, grid):
        """Cross-track error on a finite leg. Each row can still be abandoned."""
        x, y = grid.axes()
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        u, v = x[None, :] - self.start[0], y[:, None] - self.start[1]
        t = np.clip((u * dx + v * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        distance = np.hypot(u - t * dx, v - t * dy)
        excess = np.maximum(distance - 0.5 * grid.cell, 0.0)
        return 4.2 * (1.0 - np.exp(-((excess / 14.0) ** 2))), 0.8 * excess


class MappingPatrol(Patrol):
    """Keep the full stop at every corner. Change the price on a completed leg."""

    def __init__(self, start, points):
        super().__init__(points)
        self.guide = Swath(start, self.goal)

    def update(self, state, time, sensor, reached):
        before = self.goal
        change = super().update(state, time, sensor, reached)
        if change:
            self.guide = Swath(before, self.goal)
        if not change and len(self.events) == 1:
            # Navigator installs an optional guide on the first goal message.
            self.events[-1]["reason"] = "start swath"
            return "start swath"
        return change


def execute(root, models, route, seed, recorder):
    from dataclasses import replace

    scene = scenario(root, "sweep-" + route.tile, viewer=False, route=route)
    policy = urban_policy(route, scene.limits)
    sensor = UrbanSensor(scene, models, frames=5, seed=seed)
    rays = RayMemory(scene.grid, policy.detail_radius)

    def observe(state, t):
        frame = sensor(state, t)
        recorder(scene, state, t, sensor)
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
        search=MappingPatrol(route.start, (*route.via, route.end)),
        keep_maps=False,
    )
