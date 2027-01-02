"""Remove avoidable speed dips from a checked reference, before execution.

A blocked turn can legitimately require a near-stop. This pass is deliberately
local: it compares the same endpoints and derivatives, keeps the promised old
prefix, prices the same probability and proximity grid, and tests continuous
quintic spans. It can freely decline a replacement. There is no logging filter.
"""

from __future__ import annotations

import numpy as np

from .bezier import controls, dynamic_mask, hull_clear
from .navigation import Navigator
from .trajectory import Trajectory, evaluate, quintic


def dips(speed, dt, start=0):
    """Local troughs with two shoulders. Ignore terminal deceleration."""
    v = np.asarray(speed)
    hollow = np.flatnonzero((v[1:-1] < v[:-2]) & (v[1:-1] <= v[2:])) + 1
    reach = round(6.5 / dt)
    peaks = []
    for i in hollow:
        if i <= start:
            continue
        left = v[max(start, i - reach) : i].max()
        right = v[i + 1 : i + 1 + reach].max()
        depth = min(left, right) - v[i]
        if depth > 0.32:
            peaks.append((i, float(depth)))
    return sorted(peaks, key=lambda x: x[0])


def _options(i, start, end, dt):
    """Cut on either side of a dip, including the next turn when feasible."""
    durations = np.array([0.65, 0.75, 0.84, 0.9, 0.94, 0.97, 1.0, 1.02, 1.05])
    choices = []
    for span in (1.8, 3.0, 4.5, 6.8, 9.5, 13.0):
        for offset in (0.0, -0.32, 0.32):
            a = max(start, i - round(span * (1 - offset) / dt))
            b = min(end, i + round(span * (1 + offset) / dt))
            if i - a < 2 or b - i < 2:
                continue
            choices.extend((a, b, int(n)) for n in np.maximum(4, np.round((b - a) * durations)))
    return list(dict.fromkeys(choices))


def _loss(v, a, h, target):
    """Seconds-equivalent objective for comparing two endpoint-matched spans.

    Speed variation is charged only in excess of an unavoidable monotone
    change. Acceleration, jerk and cruise errors are integrated over time,
    with no dependence on the success labels used by the route evaluator.
    """
    speed = np.linalg.norm(v[..., :2], axis=-1)
    delta = np.abs(np.diff(speed, axis=-1)).sum(-1)
    reverse = delta - abs(speed[..., -1] - speed[..., 0])
    error = ((speed - target) / max(2.0, 0.3 * target)) ** 2
    jerk = np.diff(a, axis=-2) / np.asarray(h)[..., None, None]
    acc = (a * a).sum(-1)
    duration = h * (v.shape[-2] - 1)
    return (
        duration
        * (
            1.0
            + 0.05 * error.mean(-1)
            + 0.032 * acc.mean(-1)
            + 0.055 * (jerk * jerk).sum(-1).mean(-1)
        )
        + 1.8 * reverse
    )


def _resample(path, fraction):
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return np.column_stack([np.interp(distance[-1] * fraction, distance, v) for v in path.T])


def _price(points, volume):
    g = volume.grid
    xy = np.floor((points[:, :2] - [g.x0, g.y0]) / g.cell + 0.5).astype(int)
    x = xy[:, 0].clip(0, g.width - 1)
    y = xy[:, 1].clip(0, g.height - 1)
    z = np.argmin(abs(points[:, 2, None] - volume.z[None, :]), axis=1)
    return float(np.mean(volume.extra[z, y, x]))


def equivalent(path, other, volume):
    """Limit drift and excess cost. Hard legality is checked separately."""
    span = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    fractions = np.linspace(0.0, 1.0, max(21, 1 + int(np.ceil(span / 1.5))))
    x = _resample(path, fractions)
    y = _resample(other, fractions)
    separation = np.linalg.norm(y - x, axis=1)
    if separation.max() > volume.grid.cell or np.max(abs(y[:, 2] - x[:, 2])) > 1.5:
        return False
    return _price(y, volume) <= 1.025 * _price(x, volume) + 0.05


def _patch(ref, volume, idx, start):
    """Try a finite set of clock / cut pairs without moving either endpoint."""
    dt = ref.dt
    lim = volume.limits
    src = (ref.position, ref.velocity, ref.acceleration)
    items = _options(idx, start, len(ref.position) - 1, dt)
    if not items:
        return
    a, b, n = np.asarray(items).T
    durations = n * dt
    control = controls(*(u[a] for u in src), *(u[b] for u in src), durations[:, None])
    ok = dynamic_mask(control, durations, lim)
    if not ok.any():
        return
    a, b, n, durations = (x[ok] for x in (a, b, n, durations))
    # The shortlist uses 33 phases. Dynamic feasibility above and the
    # geometry check below use control hulls, independent of that ranking.
    coef = quintic(*(u[a] for u in src), *(u[b] for u in src), durations[:, None])
    t = np.linspace(0.0, 1.0, 33)[None, :, None]
    _, v, acc = evaluate(coef[:, None], t, durations[:, None, None])
    new = _loss(v, acc, durations / 32.0, lim.target)
    old = {}
    for first, last in set(zip(a, b, strict=True)):
        old[first, last] = _loss(
            ref.velocity[first : last + 1], ref.acceleration[first : last + 1], dt, lim.target
        )
    improvement = np.array([old[k] for k in zip(a, b, strict=True)]) - new
    for j in np.argsort(-improvement, kind="stable")[:24]:
        if improvement[j] < 0.32:
            break
        first, last, count = int(a[j]), int(b[j]), int(n[j])
        samples = evaluate(coef[j], np.linspace(0, 1, count + 1)[:, None], durations[j])
        # Preserve the exact 2-jets, including roundoff at the old seam.
        for q, source in zip(samples, src, strict=True):
            q[0], q[-1] = source[first], source[last]
        if old[first, last] - _loss(samples[1], samples[2], dt, lim.target) < 0.32:
            continue
        if not equivalent(ref.position[first : last + 1], samples[0], volume):
            continue
        curves = controls(*(u[:-1] for u in samples), *(u[1:] for u in samples), dt)
        if not hull_clear(volume.envelope, curves):
            continue
        if not dynamic_mask(curves, np.full(count, dt), lim).all():
            continue
        arrays = [
            np.vstack((source[:first], patch, source[last + 1 :]))
            for source, patch in zip(src, samples, strict=True)
        ]
        method = ref.method if ref.method.startswith("retimed") else "retimed / " + ref.method
        changed = Trajectory(dt, *arrays, method, integrate_velocity=ref.integrate_velocity)
        return changed, first + count


def retime(ref, volume, keep=0.0):
    """Improve up to three disjoint spans. Never change a brake or a hold."""
    if ref.method == "C2 stop" or ref.duration < 4 or keep >= ref.duration:
        return ref
    start = max(0, int(np.ceil(keep / ref.dt - 1.0e-7)))
    best = ref
    for _ in range(3):
        candidates = dips(np.linalg.norm(best.velocity[:, :2], axis=1), best.dt, start)
        for i, _ in candidates[:5]:
            match = _patch(best, volume, i, start)
            if match is not None:
                best, start = match
                break
        else:
            break
    if best is not ref and not best.clear(volume.envelope):
        return ref
    return best


class Glide(Navigator):
    def _replacement(self, state, time, reason, route, points, volume):
        result = super()._replacement(state, time, reason, route, points, volume)
        if result is None or reason not in {"initial", "frontier", "horizon", "checkpoint"}:
            return result
        ref, seam = result
        keep = seam.retained if seam else 0.0
        return retime(ref, volume, keep), seam
