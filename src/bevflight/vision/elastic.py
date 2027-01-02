"""Fit a smoother centreline inside local separating planes.

A long-radius fit can cut a corner even if every original grid edge was
clear. Assign each knot a box from the free sides of nearby columns.
Solve the planar, bound-constrained bending problem on those knots. The
boxes only guide smoothing. Prove swept clearance again for the polyline,
the timed quintics, the incoming splice and the released braking prefix.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..bezier import dynamic_mask
from ..stitch import stitch
from ..trajectory import _scale, _timed_polyline
from .line_guard import STEP
from .passages import altitude, at_clock, envelope
from .renewal import Renewal


def corridor(xy, env, z, rmax, pad, guard):
    g = env.grid
    # If an edge and a column have a free separating axis, constrain
    # both knots to that side. A low but close column can influence
    # smoothing. Nothing on this grid changes the collision definition.
    half = env.limits.radius + g.cell / 2
    low, high = xy - rmax, xy + rmax
    axes = np.array([g.x0, g.y0])
    far = axes + np.array([g.width - 1, g.height - 1]) * g.cell
    low = np.maximum(low, np.minimum(xy, axes + env.limits.radius))
    high = np.minimum(high, np.maximum(xy, far - env.limits.radius))
    extent = int(np.ceil((rmax + half) / g.cell)) + 2
    cy, cx = np.mgrid[-extent : extent + 1, -extent : extent + 1].reshape(2, -1)
    cells = np.stack((cx, cy), axis=-1)
    centres = np.rint((xy[:-1] - axes) / g.cell).astype(int)
    spots = cells[None] + centres[:, None]
    ind = np.clip(spots, 0, [g.width - 1, g.height - 1])
    mask = (ind == spots).all(-1) & (env.required[ind[..., 1], ind[..., 0]] >= z - guard)
    ii, jj = np.nonzero(mask)
    nearby = spots[ii, jj] * g.cell + axes
    dp = xy[ii] - nearby
    dq = xy[ii + 1] - nearby
    si = np.sign(dp)
    slack = np.minimum(np.abs(dp), si * dq) - half
    direction = np.argmax(slack, axis=1)
    k = np.arange(len(ii))
    clear = slack[k, direction]
    usable = clear > 1.0e-5
    side = si[k, direction]
    bound = nearby[k, direction] + side * (half + np.minimum(pad, 0.95 * clear))
    for j in (0, 1):
        for sign in (-1, 1):
            hits = usable & (side == sign)
            tag = (ii[hits] + j, direction[hits])
            if sign < 0:
                np.minimum.at(high, tag, bound[hits])
            else:
                np.maximum.at(low, tag, bound[hits])
    return low, high


def solve(H, b, low, high):
    # Bound-constrained SPD problem. Fix violated components and release
    # an inconsistent active constraint at each dual check.
    if np.any(low > high):
        raise ValueError("empty corridor")
    x = np.linalg.solve(H, b)
    lock = low == high
    bad = (x < low) | (x > high) | lock
    if not bad.any():
        return x
    for _ in range(max(80, 2 * len(b))):
        x = np.clip(x, low, high)
        free = ~bad
        part = H[free]
        x[free] = np.linalg.solve(part[:, free], b[free] - part[:, bad] @ x[bad])
        clash = (x < low) | (x > high)
        if clash.any():
            bad |= clash
            continue
        grad = H @ x - b
        score = np.where(x == low, -grad, grad)
        mask = (score > 1.0e-7) & bad & (~lock)
        if not mask.any():
            return x
        # A single dual pivot avoids oscillating between disjoint sets.
        bad[int(np.argmax(np.where(mask, score, -np.inf)))] = False
    return None


def elastic(orig, velocity, limits, scale):
    xy = orig[:, :2]
    lower, upper = limits
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if np.any(ds <= 1e-6):
        return
    n = len(xy)
    eye = np.eye(n)
    d1 = np.diff(eye, axis=0) / ds[:, None]
    d2 = np.diff(d1, axis=0) * 2 / (ds[1:, None] + ds[:-1, None])
    H = eye + scale**4 * (d2.T @ d2) + (0.4 * scale) ** 2 * (d1.T @ d1)
    rhs = xy.copy()
    speed = np.linalg.norm(velocity[:2])
    if speed > 0.35:
        w = 19 * (scale / ds[0]) ** 2 * min(1.0, speed / 4)
        H[1, 1] += w
        rhs[1] += w * (xy[0] + velocity[:2] * ds[0] / speed)
    rhs[1:-1] -= H[1:-1, [0, -1]] @ xy[[0, -1]]
    path = orig.copy()
    for i in range(2):
        proposal = solve(H[1:-1, 1:-1], rhs[1:-1, i], lower[1:-1, i], upper[1:-1, i])
        if proposal is None:
            return None
        path[1:-1, i] = proposal
    return path


def fit(line, jet, goal, env, *, scale=24.0, guard=1.3, pad=1.0, drift=16.0):
    # Keep the dense linear solve bounded. Longer flights retain their
    # original roll-out and local search. There is no grid truncation.
    if not 5 <= len(line.points) <= 480 or line.length < 55:
        return None
    raw = altitude(line.points, env, jet[0], goal)
    if raw is None:
        return
    limits = env.limits
    bounds = corridor(raw[:, :2], env, limits.z_max, drift, pad, guard)
    path = elastic(raw, jet[1], bounds, scale)
    if path is None or np.min(np.linalg.norm(np.diff(path, axis=0), axis=1)) < 1.0e-4:
        return
    if limits.z_max > limits.z_min:
        path = altitude(path[:, :2], env, jet[0], goal)
    if path is None or not env.clear_path(path):
        return
    p = _timed_polyline(
        path, limits, jet[1], STEP, steady=True, dense=True, peak_window_scale=1.72
    )
    ref = at_clock(_scale(p, limits, STEP, "elastic"))
    if ref.duration * min(limits.target, 12) > max(115, 2.45 * line.length) or not ref.clear(env):
        return
    pair = stitch(jet, ref, env, steady=True)
    if not pair:
        return
    motion, seam = pair
    if (
        not motion.clear(env)
        or not dynamic_mask(motion._hulls, np.full(len(motion._hulls), STEP), limits).all()
    ):
        return
    return replace(motion, integrate_velocity=True), seam


class ElasticCourse(Renewal):
    """Try a constrained fit when free smoothing cuts a corner."""

    def _propose(self, state, time, m, left):
        pair = super()._propose(state, time, m, left)
        subcell = self.route_record.get("detour", {}).get("subcell_fit")
        if pair is not None and not subcell:
            return pair
        lim = self.motion_limits
        prior = envelope(m.grid, self.readings, lim, self.fence)
        current = np.where(m.known, m.top + lim.clearance, -np.inf)
        prior = replace(prior, required=np.maximum(prior.required, current))
        span = float(np.clip(3 * lim.target, 18.0, 36.0))
        width = 10.0 if self.corridor_guide is not None else 16.0
        result = fit(self.course, left, self.goal, prior, scale=span, drift=width)
        if result is None:
            return pair
        if pair and result[0].duration > pair[0].duration * 1.05:
            return pair
        self.route_record["elastic"] = dict(
            duration=result[0].duration,
            span_m=span,
            max_axis_shift_m=width,
            unconstrained_s=pair[0].duration if pair else None,
        )
        return result
