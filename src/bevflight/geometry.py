"""Continuous segment checks against square, piecewise-constant height columns."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil, floor, inf

import numpy as np

from .model import EPS, Grid, Limits


def crossed_cells(grid: Grid, a, b, radius: float = 0) -> Iterator[tuple[int, int, float, float]]:
    """Yield cells touched by an axis-aligned square swept along a segment.

    The last two values are entry and exit fractions in [0,1]. Closed slabs
    include both cells on an edge, and all four cells at a diagonal corner.
    Cells outside the map are yielded too, so the caller can reject them.
    """
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    ax, ay = float(a[0]), float(a[1])
    half = grid.cell * 0.5 + radius
    x0 = ceil((min(ax, ax + dx) - half - grid.x0) / grid.cell - EPS)
    x1 = floor((max(ax, ax + dx) + half - grid.x0) / grid.cell + EPS)
    y0 = ceil((min(ay, ay + dy) - half - grid.y0) / grid.cell - EPS)
    y1 = floor((max(ay, ay + dy) + half - grid.y0) / grid.cell + EPS)
    for y in range(y0, y1 + 1):
        cy = grid.y0 + grid.cell * y
        if abs(dy) > EPS:
            p, q = (cy - ay - half) / dy, (cy - ay + half) / dy
            lo, hi = max(0.0, min(p, q)), min(1.0, max(p, q))
        else:
            lo, hi = 0.0, 1.0
        if lo > hi + EPS:
            continue
        left, right = x0, x1
        if x1 - x0 > 3:
            # Restrict x to the portion of the segment inside this expanded
            # y slab. A long diagonal now visits a narrow strip of cells.
            a0, a1 = ax + dx * lo, ax + dx * hi
            margin = EPS * (1 + abs(dx) / grid.cell)
            left = max(x0, ceil((min(a0, a1) - half - grid.x0) / grid.cell - margin))
            right = min(x1, floor((max(a0, a1) + half - grid.x0) / grid.cell + margin))
        for x in range(left, right + 1):
            if abs(dx) > EPS:
                cx = grid.x0 + grid.cell * x
                p, q = (cx - ax - half) / dx, (cx - ax + half) / dx
                enter, leave = max(lo, min(p, q)), min(hi, max(p, q))
            else:
                enter, leave = lo, hi
            if enter <= leave + EPS:
                yield x, y, enter, leave


@dataclass
class Envelope:
    grid: Grid
    required: np.ndarray  # minimum z by column; +inf means non-traversable
    limits: Limits

    def clear(self, a, b) -> bool:
        """Check the whole 3D segment, including the sloped entry to each column."""
        if not (
            self.limits.z_min - EPS <= min(a[2], b[2])
            and max(a[2], b[2]) <= self.limits.z_max + EPS
        ):
            return False
        dz = float(b[2] - a[2])
        for x, y, u, v in crossed_cells(self.grid, a, b, self.limits.radius):
            if not self.grid.contains(x, y):
                return False
            if a[2] + dz * (u if dz >= 0 else v) + EPS < self.required[y, x]:
                return False
        return True

    def clear_path(self, points) -> bool:
        if len(points) == 0:
            return False
        if len(points) == 1:
            return self.clear(points[0], points[0])
        return all(self.clear(a, b) for a, b in zip(points, points[1:], strict=False))


def min_gap(grid: Grid, top: np.ndarray, a, b, radius: float = 0.0) -> float:
    """Minimum vertical distance to truth over the swept footprint, for evaluation."""
    dz = b[2] - a[2]
    gap = inf
    for x, y, u, v in crossed_cells(grid, a, b, radius):
        if not grid.contains(x, y):
            return -inf
        gap = min(gap, a[2] + dz * (u if dz >= 0 else v) - top[y, x])
    return float(gap)
