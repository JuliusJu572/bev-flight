"""Bumpless trajectory replacement with a checked quintic Hermite bridge."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np

from .bezier import controls, dynamic_mask, hull_clear
from .geometry import Envelope
from .model import EPS
from .trajectory import Trajectory, evaluate, quintic

Jet = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Seam:
    before: tuple[float, float, float]
    after: tuple[float, float, float]
    duration: float
    skipped: float
    method: str


def jumps(left: Jet, right: Jet) -> tuple[float, float, float]:
    return tuple(float(np.linalg.norm(x - y)) for x, y in zip(left, right, strict=True))


def stitch(
    left: Jet, raw: Trajectory, env: Envelope, *, steady: bool = True
) -> tuple[Trajectory, Seam] | None:
    """Search over bridge duration and insertion point without moving the goal.

    Returning None tells the navigator to keep a still-valid reference or
    brake. The caller must not silently jump to the raw plan.
    """
    before = jumps(left, raw.sample(0.0))
    if max(before) < EPS:
        return raw, Seam(before, before, 0.0, 0.0, "matched")
    if not env.clear(left[0], left[0]):
        return None
    # Quantise both knots to the new reference clock. This also permits
    # decelerating on a long bridge into a short, sharp turn.
    dt = raw.dt
    counts = np.unique(np.ceil(np.arange(0.5, 9.01, 0.25) / dt).astype(int))
    candidates = []
    for n in counts:
        for ratio in (1.0, 0.95, 1.05, 0.85, 1.15, 0.7, 1.3, 0.55, 0.4, 0.2, 0.0):
            k = min(len(raw.position) - 1, int(round(n * ratio)))
            candidates.append((int(n), k))
    n, k = np.array(list(dict.fromkeys(candidates))).T
    duration = n * dt
    p, v, a = (np.broadcast_to(item, (len(k), 3)) for item in left)
    q, w, b = raw.position[k], raw.velocity[k], raw.acceleration[k]
    curves = controls(p, v, a, q, w, b, duration[:, None])
    ok = dynamic_mask(curves, duration, env.limits)
    order = np.flatnonzero(ok)
    if steady and len(order):
        # Among admissible joins prefer matching clocks, small derivative
        # effort and short bridges. Minimise peaks rather than accepting the
        # first short, high-jerk join. Bounds still come from dynamic_mask.
        c = curves[order]
        span = duration[order, None, None]
        ca = 20 * np.diff(c, n=2, axis=1) / span**2
        cj = 60 * np.diff(c, n=3, axis=1) / span**3
        jerk = np.mean(np.sum(cj**2, axis=2), axis=1) / env.limits.jerk**2
        accel = np.mean(np.sum(ca**2, axis=2), axis=1) / env.limits.accel**2
        score = (
            0.045 * duration[order] ** 2
            + abs((k[order] - n[order]) * dt)
            + 0.55 * accel
            + 0.90 * jerk
        )
        order = order[np.argsort(score, kind="stable")]
    for index in order:
        count = int(n[index])
        end = int(k[index])
        seconds = float(duration[index])
        coef = quintic(*left, q[index], w[index], b[index], seconds)
        samples = evaluate(coef, np.linspace(0.0, 1.0, count + 1)[:, None], seconds)
        hulls = controls(*(s[:-1] for s in samples), *(s[1:] for s in samples), dt)
        if not hull_clear(env, hulls):
            continue
        # Positions, velocities and accelerations are sampled from one analytic
        # polynomial; Hermite interpolation at playback recovers the same curve.
        arrays = [
            np.vstack((d[:-1], src[end:]))
            for d, src in zip(samples, (raw.position, raw.velocity, raw.acceleration), strict=True)
        ]
        result = Trajectory(dt, *arrays, "C2 / " + raw.method)
        return result, Seam(before, jumps(left, result.sample(0.0)), seconds, end * dt, "quintic")
    return None


def brake(left: Jet, env: Envelope, dt: float = 0.1) -> Trajectory | None:
    """C2 stop on the incoming tangent when a new route cannot be joined."""
    p, v, a = left
    zero = np.zeros(3)
    for seconds in np.arange(0.5, 9.1, 0.25):
        n = ceil(seconds / dt)
        t = n * dt
        q = p + 0.5 * t * v + t * t * a / 12.0
        c = controls(p, v, a, q, zero, zero, t)
        if not dynamic_mask(c[None], np.array([t]), env.limits)[0]:
            continue
        samples = evaluate(
            quintic(p, v, a, q, zero, zero, t), np.linspace(0, 1, n + 1)[:, None], t
        )
        hulls = controls(*(s[:-1] for s in samples), *(s[1:] for s in samples), dt)
        if hull_clear(env, hulls):
            return Trajectory(dt, *samples, "C2 stop")
    return None
