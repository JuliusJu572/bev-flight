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
