"""A soft global course from a separate simulated survey flight.

A 5 m tile stores height in decimetres plus a reading count. Blanks are
explicit. This process does not import the city renderer, collision grid,
labels or evaluator. A coarse course may influence costs and frontier
selection, never the local observation mask or swept permission.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..glide import Glide
from ..intent import index_line, route_cost, turn_time
from ..model import Grid
from .chart import _band, _path


@dataclass(frozen=True)
class Readings:
    surface_dm: np.ndarray
    count: np.ndarray

    def __post_init__(self):
        z, n = self.surface_dm, self.count
        if z.ndim != 2 or z.shape != n.shape or z.dtype != np.int16 or n.dtype != np.uint8:
            raise ValueError("expected aligned decimetre returns and byte counts")
        if np.any((n == 0) & (z != 0)):
            raise ValueError("unobserved cells must not carry a height")

    @property
    def nbytes(self):
        return self.surface_dm.nbytes + self.count.nbytes


def quantize(z, hits, shift=0.0):
    """Shift each source tile to the southwest datum before quantising."""
    if (
        z.shape != hits.shape
        or z.ndim != 2
        or not np.issubdtype(hits.dtype, np.integer)
        or (hits < 0).any()
    ):
        raise ValueError("invalid capture")
    if not np.array_equal(hits > 0, np.isfinite(z)) or not np.isfinite(shift):
        raise ValueError("unknown return")
    dm = np.where(hits > 0, np.rint(10 * (z.astype(float) + shift)), 0)
    if np.any(abs(dm) > 32767):
        raise ValueError("height overflow")
    return Readings(dm.astype(np.int16), np.minimum(hits, 255).astype(np.uint8))


def read_surface(folder: Path, meta, tile, crop, datum):
    """Assemble the same crop as the live estimator using survey data alone."""
    west, south, east, north = crop
    if tile.endswith("+2"):
        from .mosaic import slices

        pieces = slices(tile, crop)
    else:
        if (
            not 0 <= west < east <= 1000
            or not 0 <= south < north <= 1000
            or any(n % 5 for n in crop)
        ):
            raise ValueError("invalid 5 m crop")
        pieces = [(tile, np.s_[south // 5 : north // 5, west // 5 : east // 5], np.s_[:, :])]
    zero = datum[tile.removesuffix("+2")]
    shape = (int((north - south) // 5), int((east - west) // 5))
    z = np.zeros(shape, np.int16)
    count = np.zeros(shape, np.uint8)
    for key, src, dst in pieces:
        if key not in meta:
            raise ValueError("unregistered tile")
        path = folder / key / "returns.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[key]["range_sha256"]:
            raise ValueError("sweep measurements changed")
        with np.load(path, allow_pickle=False) as pack:
            surface = quantize(pack["top"][src], pack["hits"][src], datum[key] - zero)
        z[dst], count[dst] = surface.surface_dm, surface.count
    return Readings(z, count)


def terrain_cost(readings, band, fence):
    """Continuous risk, allowing for a climb up to the declared flight ceiling.

    A missing return cannot be treated as a zero-height surface. Avoiding a
    possible collision costs more than a detour, but all terms remain finite.
    Explicit exclusion and live clearance are enforced by the local planner.
    """
    import cv2

    if readings.count.shape != fence.shape or fence.dtype != bool or band[0] > band[1]:
        raise ValueError("unaligned forecast or unphysical altitude band")
    n = readings.count.astype(np.float32)
    z = readings.surface_dm.astype(np.float32) * 0.1
    uncertainty = 0.72 + 1.55 / np.sqrt(np.maximum(n, 1))
    difference = band[1] - z
    likelihood = 1 / (1 + np.exp(np.clip((difference - 0.55) / uncertainty, -18, 18)))
    occupied = (n > 0) & (difference <= 1.0)
    mask = occupied | fence
    if mask.any():
        distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        side = 2.8 * np.exp(-np.maximum(distance - 1.0, 0.0) / 1.6)
    else:
        side = np.zeros(z.shape, np.float32)
    return np.where(n > 0, 36 * likelihood, 6.0) + side + 180.0 * fence


def guide_line(grid: Grid, state, goal, lim, fence, readings, follow=None):
    """Pick the side of a closure with the same height and turn costs."""
    field = terrain_cost(readings, (lim.z_min, lim.z_max), fence)
    if follow is None:
        weak = np.zeros(grid.shape, np.float32)
        unit = 1.0 + field
    else:
        support = _band(follow.posterior, follow.rule.buffer, grid.cell)
        unit, weak = route_cost(support, fence, follow.cost.gap)
        unit += field
    quote = 0.14 * turn_time(lim) * lim.target / grid.cell
    path = _path(
        unit, grid.index(*state.position[:2]), grid.index(*goal[:2]), yaw=state.yaw, turn=quote
    )
    return index_line(grid, path, weak)


class TerrainNavigator(Glide):
    """Use preflight motion intent to avoid short, oscillatory local detours.

    Guidance is computed once per stop. New returns over the aircraft's
    progress always go through the ordinary cost volume and trajectory checks.
    The frontier penalty is temporary. It must not be charged again as a
    previously rejected frontier on the next cycle.
    """

    def __init__(self, grid, goal, limits, policy, mission, *, readings):
        super().__init__(grid, goal, limits, policy, mission)
        if readings.count.shape != grid.shape or grid.cell != 5.0:
            raise ValueError("expected the registered forecast for this request")
        self.readings = readings
        self.fence = self.mission.geofences(grid)
        self.course = None
        self.course_goal = None
        self.temporary = None
        self.guide_bytes = readings.nbytes + self.fence.nbytes
        # For the reference check over an explicitly closed area, allow
        # for the finite tracking error of the velocity-lag simulation.
        # The physical vehicle and evaluator always retain the original
        # radius. The ordinary 5 m proximity price is still entirely soft.
        self.motion_limits = (
            replace(limits, radius=limits.radius + 0.18) if self.fence.any() else limits
        )

    def retarget(self, goal, reason, *, guide=None):
        limits = self.motion_limits
        super().retarget(goal, reason, guide=guide)
        self.motion_limits = limits

    def _reason(self, state, time, m, change, volume):
        reason = super()._reason(state, time, m, change, volume)
        if not reason or self.guide is not None:
            return reason
        follow = self.corridor_guide
        if follow is not None and follow.posterior is None:
            raise ValueError("the independent survey is required for this comparison")
        if self.course is None or self.course_goal != self.goal:
            self.course = guide_line(
                m.grid, state, self.goal, self.motion_limits, self.fence, self.readings, follow
            )
            self.course_goal = self.goal
            if follow is not None:
                follow.goal = tuple(self.goal)
                follow.ribbon = self.course
            else:
                self.guide_bytes = self.readings.nbytes + self.fence.nbytes + self.course.nbytes
        if follow is None:
            self._price(time, state, volume)
        return reason

    def _price(self, time, state, volume):
        line = self.course
        x, y = volume.grid.index(*state.position[:2])
        advance = line.progress - line.progress[y, x]
        ahead = min(170.0, max(0.0, line.length - line.progress[y, x]))
        deviation = np.maximum(line.distance - 5.0, 0.0)
        wide = deviation**2 / (deviation**2 + 16**2)
        volume.prepare()
        volume.extra += (2.65 * (volume.speed / 8.0) ** 0.7) * wide
        charge = (
            22.0 * wide
            + 0.3 * deviation
            + 0.26 * np.maximum(0.0, ahead - advance)
            + 0.5 * np.maximum(0.0, -advance)
        )
        # Advance the same 14 s decay used by Navigator. Only the prior
        # charge is removed after selection. New revisit charges survive.
        self.recent *= np.exp(-max(0.0, time - self.last_attempt) / 14.0)
        self.last_attempt = time
        self.temporary = charge
        self.recent += charge

    def decide(self, state, time, m, change):
        try:
            return super().decide(state, time, m, change)
        finally:
            if self.temporary is not None:
                self.recent -= self.temporary
                self.recent.clip(0.0, None, out=self.recent)
                self.temporary = None
