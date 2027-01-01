"""Analytic bounds on quintic reference spans and their time derivatives."""

from __future__ import annotations

import numpy as np

from .geometry import Envelope
from .model import EPS, Limits


def controls(p, v, a, q, w, b, dt):
    """Six Bézier control points for the quintic with endpoint p/v/a."""
    return np.stack(
        (
            p,
            p + dt * v / 5,
            p + 2 * dt * v / 5 + dt**2 * a / 20,
            q - 2 * dt * w / 5 + dt**2 * b / 20,
            q - dt * w / 5,
            q,
        ),
        axis=-2,
    )


def _subdivide(curves):
    """Split each quintic into two equivalent Bézier pieces at t=1/2."""
    row = curves
    left = [row[..., 0, :]]
    right = [row[..., -1, :]]
    for _ in range(5):
        row = 0.5 * (row[..., 1:, :] + row[..., :-1, :])
        left.append(row[..., 0, :])
        right.append(row[..., -1, :])
    return np.concatenate((np.stack(left, -2), np.stack(right[::-1], -2)), axis=1)


def dynamic_mask(curves: np.ndarray, durations: np.ndarray, lim: Limits) -> np.ndarray:
    """Convex hull bounds for *continuous* derivatives, not time-sampled checks."""
    pieces = curves[:, None]
    for _ in range(3):
        pieces = _subdivide(pieces)
    dt = durations[:, None, None, None] / pieces.shape[1]
    v = 5 * np.diff(pieces, axis=2) / dt
    a = 4 * np.diff(v, axis=2) / dt
    j = 3 * np.diff(a, axis=2) / dt

    def norm_bound(x, high):
        return np.max(np.sum(x * x, axis=-1), axis=(1, 2)) <= (high + EPS) ** 2

    return (
        norm_bound(v[..., :2], lim.cruise)
        & (v[..., 2].max((1, 2)) <= lim.climb + EPS)
        & (v[..., 2].min((1, 2)) >= -lim.descend - EPS)
        & norm_bound(a, lim.accel)
        & norm_bound(j, lim.jerk)
    )


def hull_clear(env: Envelope, points: np.ndarray, splits: int = 3) -> bool:
    """Prove clearance of entire Bézier intervals using convex hulls.

    Split only ambiguous intervals. An unresolved interval fails closed.
    A bounding box is valid even when the chord cuts a corner or misses a peak.
    """
    if not len(points):
        return True
    lo, hi = points.min(axis=1), points.max(axis=1)
    g, r = env.grid, env.limits.radius
    origin = np.array([g.x0, g.y0])
    low = np.ceil((lo[:, :2] - r - origin) / g.cell - 0.5 - EPS).astype(int)
    high = np.floor((hi[:, :2] + r - origin) / g.cell + 0.5 + EPS).astype(int)
    ok = (lo[:, 2] >= env.limits.z_min - EPS) & (hi[:, 2] <= env.limits.z_max + EPS)
    ok &= (low >= 0).all(1) & (high[:, 0] < g.width) & (high[:, 1] < g.height)
    # Most 100 ms spans overlap at most two cells per axis.
    small = ((high - low) <= 1).all(1)
    idx = np.flatnonzero(ok & small)
    x, y = low[idx].T
    xx, yy = high[idx].T
    f = env.required
    ok[idx] &= np.maximum.reduce([f[y, x], f[y, xx], f[yy, x], f[yy, xx]]) <= lo[idx, 2] + EPS
    for i in np.flatnonzero(ok & ~small):
        x, y = low[i]
        xx, yy = high[i]
        ok[i] = np.max(f[y : yy + 1, x : xx + 1]) <= lo[i, 2] + EPS
    if ok.all():
        return True
    if not splits:
        return False
    halves = _subdivide(points[~ok, None]).reshape(-1, 6, 3)
    return hull_clear(env, halves, splits - 1)
