"""Vector jerk-limited motion for fast, level leg extensions.

An A* frontier can change by a few metres. Recomputing an entire clock
from the aircraft position can cause a brake/re-accelerate cycle. Carry over
a checked prefix and start the next pair of pulses with its full derivatives.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .bezier import dynamic_mask
from .model import EPS
from .stitch import Seam, jumps
from .trajectory import Trajectory


@lru_cache(maxsize=12)
def _times(h, accel, jerk, cruise):
    base = int(np.ceil(accel / jerk / h))
    tail = int(np.ceil(cruise / (accel * h))) + base + 12
    n, m, r = np.meshgrid(
        np.arange(4, tail + 25, 4),
        np.arange(8, tail, 4),
        np.array([base, base * 2]),
        indexing="ij",
    )
    keep = (r <= n // 2) | (r == base)
    n, m, r = (a[keep] for a in (n, m, r))
    return n, m, np.minimum(r, n // 2), np.minimum(m // 2, base)


def _fit(anchor, goal, lim, dt):
    p, v, a = anchor
    n, m, rx, ry = _times(dt, lim.accel, lim.jerk, lim.target)
    A, B, r, s = (z[:, None] * dt for z in (n, m, rx, ry))
    # Integrate the two trapezoids exactly. A and B are their durations.
    # The incoming acceleration contributes an extra first moment, so a
    # shifted straight-line profile alone would miss the terminal condition.
    residual = (goal - p) - 0.5 * A * v - a * r * (A * 0.25 - r / 6.0)
    length = np.linalg.norm(residual, axis=1, keepdims=True)
    top = np.minimum(lim.target, (B - s) * np.minimum(0.986 * lim.accel, s * 0.98 * lim.jerk))
    coast = np.maximum(0.0, np.ceil((length / top - 0.5 * (A + B)) / dt - 1.0e-8)) * dt
    u = residual / (coast + 0.5 * (A + B))
    b = (u - v - 0.5 * r * a) / (A - r)
    c = -u / (B - s)

    def norm(x):
        return np.linalg.norm(x, axis=1)

    base = np.linalg.norm(v)
    peak = norm(u)
    a1 = norm(b)
    j1 = np.maximum(norm(b - a), a1) / r[:, 0]
    j2 = norm(c) / s[:, 0]
    d = goal - p
    ok = (
        (j1 <= lim.jerk)
        & (j2 <= lim.jerk)
        & (a1 <= lim.accel)
        & (peak > 2.0)
        & (u @ d > 0.7 * peak * np.linalg.norm(d))
    )
    if not ok.any():
        return
    dur = (A + B + coast)[:, 0]
    entry = v / np.maximum(base, 1.0e-4)
    change = (1.0 - np.clip((u @ entry) / np.maximum(0.1, peak), -1.0, 1.0)) * min(base, 6.0)
    # A penalty for reversing tangential acceleration during a handoff.
    dip = np.maximum(0.0, -b @ entry)
    score = (
        dur
        + 0.12 * (lim.target - peak) ** 2
        + 0.35 * np.maximum(base - peak, 0.0) ** 2
        + 0.23 * dip**2
        + 1.5 * change
        + 0.028 * A[:, 0]
        + 0.055 * j1**2
        + 0.021 * j2**2
    )
    best = np.flatnonzero(ok)
    order = best[np.argsort(score[best], kind="stable")]
    for i in order[:10]:

        def pulse(total, ramp, x, y):
            t = np.arange(total + 1)[:, None]
            return (
                np.maximum(1 - t / ramp, 0.0) * x
                + np.minimum(np.minimum(t, total - t) / ramp, 1.0) * y
            )

        acc = np.vstack(
            (
                pulse(n[i], rx[i], a, b[i]),
                np.zeros((round(coast[i, 0] / dt), 3)),
                pulse(m[i], ry[i], np.zeros(3), c[i])[1:],
            )
        )
        vel = np.vstack((v, v + np.cumsum((acc[1:] + acc[:-1]) * 0.5 * dt, axis=0)))
        pos = np.vstack(
            (p, p + np.cumsum(vel[:-1] * dt + (2 * acc[:-1] + acc[1:]) * (dt**2 / 6), axis=0))
        )
        if np.linalg.norm(pos[-1] - goal) > 1.0e-5 or norm(vel).max() > lim.cruise + EPS:
            continue
        pos[-1] = goal
        vel[-1] = 0
        yield pos, vel, acc


def _sample(x, n=41):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    t = np.linspace(0.0, d[-1], n)
    return np.column_stack([np.interp(t, d, a) for a in x.T])


def carry(points, volume, initial, old=None, elapsed=0.0, dt=0.1):
    env = volume.envelope
    lim = env.limits
    start = np.asarray(points[0], float)
    end = np.asarray(points[-1], float)
    d = end - start
    length = np.linalg.norm(d)
    if length < 48.0 or np.max(np.abs(points[:, 2] - start[2])) > 1.0e-4:
        return None
    anchor = old.sample(elapsed) if old else initial
    if max(abs(anchor[0][2] - end[2]), abs(anchor[1][2]), abs(anchor[2][2])) > 1.0e-4:
        return None
    if np.dot(anchor[1], d) < 0.78 * np.linalg.norm(anchor[1]) * length:
        return None
    prefix = []
    if old is not None:
        remaining = old.duration - elapsed
        slower = np.linalg.norm(old.sample(elapsed + 0.8)[1]) < np.linalg.norm(anchor[1]) - 0.25
        steps = min(3 if slower else 7, int(remaining / dt) - 3)
        if steps < 2:
            return None
        prefix = [old.sample(elapsed + dt * i) for i in range(steps)]
        anchor = old.sample(elapsed + dt * steps)
    baseline = _sample(points)
    g = volume.grid
    level = np.argmin(abs(end[2] - volume.z))

    def price(x):
        u = np.rint((x[:, 0] - g.x0) / g.cell).astype(int).clip(0, g.width - 1)
        v = np.rint((x[:, 1] - g.y0) / g.cell).astype(int).clip(0, g.height - 1)
        return volume.extra[level, v, u].mean()

    cost = price(baseline)
    for arrays in _fit(anchor, end, lim, dt):
        if prefix:
            arrays = tuple(
                np.vstack((pre, tail))
                for pre, tail in zip(zip(*prefix, strict=True), arrays, strict=True)
            )
        dense = _sample(arrays[0])
        if np.max(np.linalg.norm(dense - baseline, axis=1)) > 17.5:
            return None
        if price(dense) > 1.15 * cost + 0.35:
            return None
        tr = Trajectory(dt, *arrays, "carry + S")
        if not tr.clear(env):
            return None
        if not dynamic_mask(tr._hulls, np.full(len(tr.position) - 1, dt), lim).all():
            continue
        if old is None:
            return tr, None
        previous = old.sample(elapsed)
        # The constrained generator has no independently clocked raw
        # trajectory, so direct adoption and the final join are identical.
        after = jumps(previous, tr.sample(0.0))
        return tr, Seam(after, after, 0.0, 0.0, "retained", dt * len(prefix))
    return None


def approach(volume, state, goal):
    """Price the turn still needed on the far side of a proposed frontier."""
    x, y = volume.grid.axes()
    dx = x[None, :] - state.position[0]
    dy = y[:, None] - state.position[1]
    tx = goal[0] - x[None, :]
    ty = goal[1] - y[:, None]
    before = np.hypot(dx, dy)
    after = np.hypot(tx, ty)
    cosine = np.clip((dx * tx + dy * ty) / np.maximum(1.0e-7, before * after), -1.0, 1.0)
    # Time scale of a bounded-speed reversal. Fade this quote for very
    # short tails and short initial chords.
    speed = volume.limits.target
    return (
        1.4
        * (1.0 - cosine)
        * np.minimum(before / 45.0, 1.0)
        * np.minimum(after / 20.0, 1.0)
        * speed
        / volume.limits.accel
    )


def keep_terminal(m, volume, previous, elapsed, candidate, goal):
    """Keep a checked deceleration if a new soft-risk proposal does no better.

    Used only on a new proximity quote for a terminal leg. A blocked path,
    controller divergence, or new instruction can never enter this branch.
    Both the peak and integrated soft exposure are compared on the same map.
    """
    from .continuity import _distance

    rest = previous.position[round(elapsed / previous.dt) :]
    if (
        not len(rest)
        or len(rest) * previous.dt >= 10.0
        or np.linalg.norm(rest[-1] - goal) >= 0.5
        or candidate.duration < (len(rest) - 1) * previous.dt
    ):
        return False
    band = volume.weights.influence
    if band <= 0:
        return False

    def exposure(path):
        d = _distance(m, volume, path)
        soft = np.maximum(0.0, 1.0 - d / band)
        return np.min(d), np.dot(soft, soft)

    current, old = exposure(rest)
    closest, new = exposure(candidate.position)
    return closest <= current + 0.02 and new * candidate.dt >= 0.98 * old * previous.dt
