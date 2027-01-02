"""Batch visibility against a solid height field on a regular grid."""

from __future__ import annotations

import numpy as np

from .model import EPS, Grid


def visible_tops(grid: Grid, top: np.ndarray, origin, candidates: np.ndarray) -> np.ndarray:
    """Check each segment at every x and y grid boundary.

    The lowest point over a column occurs at one of its two boundary
    crossings. A corner touches all four neighbours, including both side
    cells. Ignore the observer's and destination's own columns.
    """
    mask = np.zeros(grid.shape, dtype=bool)
    y, x = np.nonzero(candidates)
    if not len(x):
        return mask
    sx, sy = grid.index(*origin[:2])
    ax = (origin[0] - grid.x0) / grid.cell
    ay = (origin[1] - grid.y0) / grid.cell
    dz = top[y, x] - origin[2]
    hidden = np.zeros(len(x), dtype=bool)

    def inspect(rows, cols, ids, altitude):
        valid = (cols >= 0) & (rows >= 0) & (cols < grid.width) & (rows < grid.height)
        valid &= ((rows != sy) | (cols != sx)) & ((rows != y[ids]) | (cols != x[ids]))
        idx = np.flatnonzero(valid)
        high = top[rows[idx], cols[idx]] > altitude[idx] + EPS
        hidden[ids[idx[high]]] = True

    for transpose in (False, True):
        u, v, du, dv, begin = (ay, ax, y, x, sy) if transpose else (ax, ay, x, y, sx)
        length = abs(du - begin)
        ii, jj = np.nonzero(np.arange(length.max(initial=0))[None, :] < length[:, None])
        if not len(ii):
            continue
        sign = np.sign(du[ii] - begin)
        edge = begin + sign * (jj + 0.5)
        ratio = (edge - u) / (du[ii] - u)
        other = v + ratio * (dv[ii] - v)
        # A nearly exact tie should behave like a closed slab.
        eps = EPS * (1 + np.abs(dv[ii] - v))
        a = np.floor(other + 0.5 - eps).astype(int)
        b = np.floor(other + 0.5 + eps).astype(int)
        altitude = origin[2] + ratio * dz[ii]
        same = a == b
        for col in (begin + sign * jj, begin + sign * (jj + 1)):
            if transpose:
                inspect(col, a, ii, altitude)
                inspect(col[~same], b[~same], ii[~same], altitude[~same])
            else:
                inspect(a, col, ii, altitude)
                inspect(b[~same], col[~same], ii[~same], altitude[~same])
    # At t=0 an observer exactly on a gridline may touch an additional cell.
    for i in (sx - 1, sx):
        for j in (sy - 1, sy):
            if (i, j) == (sx, sy) or not grid.contains(i, j):
                continue
            if (
                abs(i - ax) <= 0.5 + EPS
                and abs(j - ay) <= 0.5 + EPS
                and top[j, i] > origin[2] + EPS
            ):
                hidden |= (x != i) | (y != j)
    mask[y, x] = ~hidden
    return mask


class RayMemory:
    """Free air proved by rays to *observed* top-centre range returns.

    This is deliberately restricted to the simulator's static solid columns
    and exact poses. A ray to a visible top crosses any intervening column
    above its surface. Interpolating to a conservative upper endpoint gives
    a (possibly looser) upper bound on the crossed column. Sparse sampling
    can miss evidence but never justifies filling in a whole shadow.

    Do not use this inference with a generic RGB mask, a bare depth prior,
    a moving scene, or a sensor whose rays target arbitrary sub-cell points.
    No height, label or probability is filled into the semantic map.
    """

    def __init__(self, grid: Grid, keep: float = 225.0):
        if keep <= 0 or not np.isfinite(keep):
            raise ValueError("expected a positive finite ray memory radius")
        self.grid = grid
        self.keep = keep
        self.ids = np.empty(0, np.intp)
        self.bounds = np.empty(0, float)

    @property
    def nbytes(self):
        return self.ids.nbytes + self.bounds.nbytes

    def intersect(self, frame):
        """Carry forward proved free space when a shadow becomes visible.

        Only static, bounded direct measurements can intersect a ray bound.
        An inconsistent measurement keeps its original upper obstacle limit.
        A ray cannot change a semantic posterior or add an observation.
        """
        from dataclasses import replace

        post = frame.posterior
        if not len(self.ids) or post is None or post.lower is None:
            return frame
        ids = self.ids
        tighter = (
            frame.visible.flat[ids]
            & (post.lower.flat[ids] <= self.bounds)
            & (self.bounds < frame.top.flat[ids])
        )
        if not tighter.any():
            return frame
        ids = ids[tighter]
        top = frame.top.astype(float, copy=True)
        top.flat[ids] = self.bounds[tighter]
        mean = post.mean.astype(float, copy=True)
        mean.flat[ids] = np.minimum(mean.flat[ids], top.flat[ids])
        ground = frame.ground.astype(float, copy=True)
        ground.flat[ids] = np.minimum(ground.flat[ids], mean.flat[ids])
        return replace(frame, top=top, ground=ground, posterior=replace(post, mean=mean))

    def update(self, origin, visible, ceiling):
        g = self.grid
        if visible.shape != g.shape or visible.dtype != bool or ceiling.shape != g.shape:
            raise ValueError("expected a visibility mask and ceiling on the original grid")
        a, b, c = origin
        sx, sy = g.index(a, b)
        if not g.contains(sx, sy) or not np.isfinite(c) or not np.isfinite(ceiling[visible]).all():
            raise ValueError("invalid ray origin or observed bound")
        field = np.full(g.shape, np.inf)
        field.flat[self.ids] = self.bounds
        ax = (a - g.x0) / g.cell
        ay = (b - g.y0) / g.cell
        y, x = np.nonzero(visible)
        dx, dy = x - ax, y - ay
        # At most half a cell per sample on the dominant axis. An endpoint
        # and the observer's own column convey no intervening information.
        steps = (2 * np.maximum(abs(dx), abs(dy))).astype(int)
        ii, jj = np.nonzero(np.arange(steps.max(initial=0))[None, :] < steps[:, None])
        t = (jj + 1) / (steps[ii] + 1)
        ix = np.floor(ax + t * dx[ii] + 0.5).astype(int)
        iy = np.floor(ay + t * dy[ii] + 0.5).astype(int)
        keep = ~visible[iy, ix] & ((ix != sx) | (iy != sy))
        # The endpoint uncertainty is already included in ceiling. Allow
        # 1 mm for the visibility comparison and float32 range rounding.
        z = c + t * (ceiling[y[ii], x[ii]].astype(float) - c) + 0.001
        np.minimum.at(field, (iy[keep], ix[keep]), z[keep])
        field[visible] = np.inf
        field[
            (np.arange(g.width) - ax)[None, :] ** 2 + (np.arange(g.height) - ay)[:, None] ** 2
            > (self.keep / g.cell) ** 2
        ] = np.inf
        self.ids = np.flatnonzero(np.isfinite(field))
        self.bounds = field.ravel()[self.ids]
        return field
