"""Shared event gates and heading costs for local, receding-horizon A*."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, pi, sin

import numpy as np

from .costs import CostVolume, point_distances
from .mapping import WorldMap
from .model import XYZ, FlightState, Grid
from .trajectory import Trajectory


def directional_prices(
    grid: Grid, state: FlightState, goal: XYZ, span: float, shortfall: float
) -> tuple[np.ndarray, np.ndarray]:
    """Price short heading deviations and unproductive observation boundaries.

    Compare *continuous* bearings in world space, including off-grid starts.
    With all else equal the current forward ray is cheapest. A small heading
    change is cheaper than reversing, and long bends are cheaper than swerves.
    A distance-only horizon reward can accidentally favour a long retreat.
    """
    a, b, _ = state.position
    x, y = grid.axes()
    dx = x[None, :] - a
    dy = y[:, None] - b
    d = np.hypot(dx, dy)
    along = cos(state.yaw) * dx + sin(state.yaw) * dy
    cosine = np.divide(along, d, out=np.ones_like(d), where=d > 1.0e-8)
    # Extra duration per second of travel. Decays before the far horizon.
    direction = (5 * np.exp(-d / 35.0) + 4.2 * np.exp(-d / 72.0)) * np.maximum(0, 1 - cosine)
    gx, gy, _ = goal
    left = np.hypot(gx - a, gy - b)
    progress = left - np.hypot(x[None, :] - gx, y[:, None] - gy)
    length = min(span, max(grid.cell, left))
    useful = 0.30 * d + 0.50 * progress + 0.20 * along
    # All terminals remain legal, even when the only route heads backward.
    frontier = shortfall * np.maximum(0, 1 - useful / length) ** 2
    lateral = abs(-sin(state.yaw) * dx + cos(state.yaw) * dy)
    frontier += 0.19 * np.maximum(0.0, d - progress) + 0.085 * lateral
    return direction, frontier


def continuation_price(grid: Grid, state: FlightState, goal: XYZ, weight: float) -> np.ndarray:
    """Cost of following a tempting branch away from the destination.

    Estimate the triangle excess |AB| + |BG| - |AG| at each proposed
    frontier B. A is the aircraft and G the goal. Activate gradually as
    the current heading diverges from the goal, saturating at 30 degrees.
    This only competes with a follow preference. It cannot make an
    unobserved virtual tail executable, alter risk or remove a ban.
    """
    x, y = grid.axes()
    a, b, _ = state.position
    gx, gy, _ = goal
    distance = np.hypot(x[None, :] - a, y[:, None] - b)
    to_goal = np.hypot(x[None, :] - gx, y[:, None] - gy)
    direct = np.hypot(gx - a, gy - b)
    if direct < 1.0e-8:
        return np.zeros(grid.shape)
    angle = atan2(gy - b, gx - a) - state.yaw
    swing = min(1.0, (1.0 - cos(angle)) / (1.0 - cos(pi / 6)))
    return 0.25 * weight * swing * np.maximum(0.0, distance + to_goal - direct)


def _distance(m: WorldMap, volume: CostVolume, points: np.ndarray):
    return point_distances(
        m.grid,
        np.where(m.known, m.top, -np.inf),
        points,
        radius=volume.limits.radius,
        span=volume.weights.influence,
    )


@dataclass
class Horizon:
    """Evidence at adoption, compared with the same part of the same path."""

    distance: np.ndarray
    separation: np.ndarray

    @classmethod
    def start(cls, ref: Trajectory, m: WorldMap, volume: CostVolume):
        lengths = np.linalg.norm(np.diff(ref.position[:, :2], axis=0), axis=1)
        return cls(np.r_[0.0, np.cumsum(lengths)], _distance(m, volume, ref.position))

    def trigger(
        self,
        ref: Trajectory,
        elapsed: float,
        frontier: bool,
        state: FlightState,
        m: WorldMap,
        volume: CostVolume,
        lookahead: float,
        *,
        renew: bool = True,
    ) -> str | None:
        """The hard sweep, tracking and mission checks always run before this.

        A new cell by itself never starts a search. Recheck soft risk only on
        the incoming path and require a material change since its adoption.
        Already known close passes (including a legal 4.9 m pass) do not fire.
        """
        i = min(int(elapsed / ref.dt), len(self.distance) - 1)
        travelled = self.distance[i]
        left = self.distance[-1] - travelled
        v = np.linalg.norm(state.velocity[:2])
        fast = volume.limits.target > 9
        decel = (
            min(2.65, 0.90 * volume.limits.accel) if fast else min(1.6, 0.63 * volume.limits.accel)
        )
        lead = v * v / (2 * decel) + (2.05 if fast else 3.1) * v
        if frontier and renew:
            if elapsed >= ref.duration - 0.2:
                return "frontier"
            if travelled >= lookahead:
                return "horizon"
            # A short occlusion-limited prefix cannot support a 200 m wait.
            # Avoid renewing it again at the very next observation.
            if travelled >= min(
                (0.43 if fast else 0.58) * self.distance[-1], 0.75 * lookahead
            ) and left <= max(3 * m.grid.cell, lead):
                return "frontier"
        if elapsed >= 1 and volume.weights.proximity and left > m.grid.cell:
            stop = int(
                self.distance.searchsorted(
                    travelled + max(6 * m.grid.cell, lead + 2 * m.grid.cell), side="right"
                )
            )
            now = _distance(m, volume, ref.position[i:stop])
            band = volume.weights.influence
            newly_close = (now < 0.4 * band) & (self.separation[i:stop] - now > 0.35 * band)
            if np.any(newly_close):
                # One proposal per event, even if no better splice fits.
                self.separation[i:stop] = np.minimum(self.separation[i:stop], now)
                return "new risk"
        return None
