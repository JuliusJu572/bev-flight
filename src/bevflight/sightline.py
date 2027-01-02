"""Optional any-angle terminal edges for long, level, high-speed A* legs.

A 45-degree heading lattice can steer a fast aircraft past a distant goal
then turn it back, even above a completely clear district. Compare the
ordinary route with direct connections to visible frontier cells. We keep
the same hard sweep, soft costs, heading, comfort and unknown-tail terms.
"""

from __future__ import annotations

import numpy as np

from .comfort import transition_cost
from .model import EPS


def candidate(v, state, goal, level, seeds, tail_floor, indirect, bound, terminal):
    g, w = v.grid, v.weights
    if max(abs(state.position[2] - v.z[level]), abs(goal[2] - v.z[level])) > 1.0e-4:
        return None
    j, i = np.nonzero(
        np.isfinite(seeds) & (tail_floor <= v.z[level] + EPS) & ~indirect & v.free[level]
    )
    if not len(j):
        return None
    p = np.asarray(state.position)
    xy = np.column_stack((g.x0 + i * g.cell, g.y0 + j * g.cell))
    delta = xy - p[:2]
    length = np.linalg.norm(delta, axis=1)
    forward = np.array([np.cos(state.yaw), np.sin(state.yaw)])
    keep = (length >= 10 * g.cell) & (delta @ forward >= 0.7 * length)
    if not keep.any():
        return None
    i, j, xy, delta, length = (arr[keep] for arr in (i, j, xy, delta, length))
    unit = delta / length[:, None]
    angles = np.arccos(np.clip(unit @ forward, -1.0, 1.0))
    headings = np.rint(np.arctan2(delta[:, 1], delta[:, 0]) * 4 / np.pi).astype(int) % 8
    nodes = [
        (int(x), int(y), int(level), int(h), 0) for x, y, h in zip(i, j, headings, strict=True)
    ]
    tail = np.array([terminal(n) for n in nodes])
    velocity = np.column_stack((unit * v.speed, np.zeros(len(i))))
    effort = w.comfort * transition_cost(
        np.asarray(state.velocity), velocity, state.yaw, g.cell / v.speed, v.speed, w.scales
    )
    duration = length / v.speed
    lower = duration + tail + effort + w.turn * (angles * 4 / np.pi) ** 2
    order = np.flatnonzero(lower < bound)
    if not len(order):
        return None
    # Composite midpoint quadrature prices *soft* costs only. The full swept
    # footprint is checked independently, including sub-cell corner grazes.
    win = None
    for block in np.array_split(order, 1 + len(order) // 128):
        if not len(block):
            continue
        n = max(1, int(np.ceil(4 * length[block].max() / g.cell)))
        t = (np.arange(n) + 0.5) / n
        xx = (p[0] - g.x0 + delta[block, :1] * t[None]) / g.cell
        yy = (p[1] - g.y0 + delta[block, 1:] * t[None]) / g.cell
        iy, ix = np.floor(yy + 0.5).astype(int), np.floor(xx + 0.5).astype(int)
        extra = v.extra[level, iy, ix].mean(axis=1)
        total = lower[block] + duration[block] * extra
        if v.follow_weight and v.task.corridor is not None:
            # Restrict the shortcut to unambiguous stretches. On an uncertain
            # bend let the full graph decide, without changing admissibility.
            support = 1.0 - v.task.corridor[iy, ix] / v.follow_weight
            good = (np.mean(support >= 0.45, axis=1) >= 0.85) & (support.mean(axis=1) >= 0.62)
            total[~good] = np.inf
        for k in np.argsort(total, kind="stable"):
            if total[k] >= bound - EPS:
                break
            z = block[k]
            end = np.r_[xy[z], v.z[level]]
            if v.envelope.clear(p, end):
                bound = float(total[k])
                win = (end, nodes[z], bound, float(tail[z]), float(effort[z]))
                break
    return win


def level_profile(points, env, initial_velocity, dt=0.1):
    """Three phases with exact integrated distance and a verified stopping tail.

    Quantise durations, not the endpoint. On an open edge a triangular or
    trapezoidal acceleration pulse, a coast, and a braking pulse determine
    one attainable plateau speed. Preserve that plateau until a checked stop
    actually needs the remaining observed distance. A change of heading still
    requires the regular continuous handoff, plus a separate swept check.
    """
    from .bezier import dynamic_mask
    from .trajectory import Trajectory

    p, q = points[0], points[-1]
    lim = env.limits
    d = float(np.linalg.norm(q - p))
    if d < 50 or abs(p[2] - q[2]) > EPS or not env.clear(p, q):
        return None
    unit = (q - p) / d
    v0 = np.clip(np.dot(initial_velocity, unit), 0.0, lim.target)
    if v0 < 0.1:
        v0 = 0.0
    a = 0.97 * lim.accel
    j = 0.94 * lim.jerk
    end = int(np.ceil((lim.target / a + a / j + 1.5) / dt)) + 1
    ns = np.arange(2, end, dtype=int)
    ramp = np.minimum(ns // 2, int(np.ceil(a / (dt * j))))
    dv = dt * (ns - ramp) * np.minimum(a, ramp * dt * j)
    peak = np.minimum(np.minimum(v0 + dv[:, None], dv[None, :]), lim.target)
    t0 = ns[:, None] * dt
    t1 = ns[None, :] * dt
    # The area under a symmetric change in speed is its mean times duration.
    rest = d - 0.5 * v0 * t0
    coast = np.maximum(0.0, np.ceil((rest / peak - 0.5 * (t0 + t1)) / dt - 1.0e-10)) * dt
    plateau = rest / (coast + 0.5 * (t0 + t1))
    valid = (plateau >= v0 - dv[:, None]) & (plateau > 0) & (plateau <= lim.target + EPS)
    if not valid.any():
        return None
    # Time is secondary to sustaining an already attained cruise.
    cost = t0 + t1 + coast + 0.32 * (lim.target - plateau) ** 2 + 0.04 * t1
    z, k = np.unravel_index(np.argmin(np.where(valid, cost, np.inf)), cost.shape)
    speed = plateau[z, k]

    def pulse(idx, delta):
        u = np.arange(ns[idx] + 1)
        profile = np.minimum(1.0, np.minimum(u, ns[idx] - u) / ramp[idx])
        return profile * (delta / (dt * profile.sum()))

    acc = np.r_[pulse(z, speed - v0), np.zeros(round(coast[z, k] / dt)), pulse(k, -speed)[1:]]
    vel = np.r_[v0, v0 + np.cumsum(0.5 * dt * (acc[:-1] + acc[1:]))]
    advance = dt * vel[:-1] + dt**2 * (2 * acc[:-1] + acc[1:]) / 6
    s = np.r_[0.0, np.cumsum(advance)]
    if abs(s[-1] - d) > 1.0e-6 or abs(vel[-1]) > 1.0e-6:
        return None
    vel[-1] = 0.0
    pos = p + s[:, None] * unit
    pos[-1] = q
    ref = Trajectory(dt, pos, vel[:, None] * unit, acc[:, None] * unit, "cruise + S")
    if ref.clear(env) and dynamic_mask(ref._hulls, np.full(len(pos) - 1, dt), lim).all():
        return ref
    return None
