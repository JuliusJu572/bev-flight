"""Cross-check isolated high side hits against the interior seen from above."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..mapping import Observation
from ..model import Grid, Land, Limits
from .camera import Camera


def check_surface(
    grid: Grid,
    limits: Limits,
    frame: Observation,
    camera: Camera,
    depth: np.ndarray,
    labels: np.ndarray,
    free: np.ndarray,
) -> Observation:
    """Resolve local occlusion edges without using scene labels or range truth.

    Only a 2.5D column is supported. A cropped, oblique or mixed interior, a
    missing free-space ray, or any structural pixel keeps the original maximum.
    The subsequent learned correction can raise this conservative estimate.
    """
    n = grid.width * grid.height
    p = camera.rays() * depth[..., None] + camera.origin
    xy = (p[..., :2] - (grid.x0, grid.y0)) / grid.cell
    xy = np.where(np.isfinite(xy), xy, -1)
    ij = np.rint(xy).astype(np.int64)
    dx, dy = np.moveaxis(xy - ij, -1, 0)
    x, y = np.moveaxis(ij, -1, 0)
    valid = (depth > 0) & (x >= 0) & (y >= 0) & (x < grid.width) & (y < grid.height)
    valid &= (np.abs(dx) < 0.34) & (np.abs(dy) < 0.34)
    ids = y[valid] * grid.width + x[valid]
    quadrants = 2 * (dy[valid] > 0) + (dx[valid] > 0)
    votes = np.bincount(ids * 4 + quadrants, minlength=4 * n).reshape(n, 4)
    best = np.full(n, -np.inf)
    np.maximum.at(best, ids, p[..., 2][valid])
    flat = np.isin(
        labels[valid], [Land.ROAD, Land.SOIL, Land.GRASS, Land.FIELD, Land.PAVEMENT, Land.PARKING]
    )
    bad = np.bincount(ids[~flat], minlength=n)
    z = camera.origin[2]
    supported = (votes.min(1) >= 4) & (bad == 0) & np.isfinite(free)
    supported &= frame.visible.ravel() & (frame.top.ravel() + limits.clearance >= z - 1)
    candidates = np.flatnonzero(supported)
    if not len(candidates):
        return frame
    y, x = np.divmod(candidates, grid.width)
    close = (
        np.hypot(
            grid.x0 + x * grid.cell - camera.origin[0], grid.y0 + y * grid.cell - camera.origin[1]
        )
        <= 2 * grid.cell
    )
    # Preserve the highest central pixel plus a margin. All four quadrants
    # must agree on the dominant class in both the projected and dense views.
    cls = frame.semantic[y, x].argmax(1)
    consistent = np.array(
        [np.all(labels[valid][ids == i] == c) for c, i in zip(cls, candidates, strict=True)]
    )
    upper = np.maximum(best[candidates], free[candidates]) + 0.3 * grid.cell
    use = close & consistent & (upper + limits.clearance + 0.5 * grid.cell <= z)
    use &= upper + 0.5 * grid.cell < frame.top[y, x]
    if not use.any():
        return frame
    mask = np.zeros(n, dtype=bool)
    mask[candidates[use]] = True
    change = mask.reshape(grid.shape)
    top = frame.top.copy()
    top[change] = upper[use]
    return replace(frame, ground=np.minimum(frame.ground, top), top=top, refresh=change)
