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
    retained: float = 0.0


def jumps(left: Jet, right: Jet) -> tuple[float, float, float]:
    return tuple(float(np.linalg.norm(x - y)) for x, y in zip(left, right, strict=True))


def speed_ripple(curves: np.ndarray, span: np.ndarray, nominal: float) -> np.ndarray:
    """Penalise avoidable speed dips inside already feasible bridges.

    Evaluate the actual quartic velocity at nine phases. A monotone
    transition has no excess total variation. Never replace the analytic
    derivative checks with these samples.
    """
    phase = np.linspace(0.0, 1.0, 9)
    basis = np.stack(
        [phase**j * (1 - phase) ** (4 - j) * c for j, c in enumerate((1, 4, 6, 4, 1))], axis=1
    )
    polygon = 5 * np.diff(curves[:, :, :2], axis=1) / span
    speed = np.linalg.norm(basis @ polygon, axis=2)
    reversal = np.abs(np.diff(speed, axis=1)).sum(1) - np.abs(speed[:, -1] - speed[:, 0])
    mismatch = np.mean(np.square(speed - nominal), axis=1)
    target = np.minimum(speed[:, 0:1], speed[:, [-1]])
    dip = np.maximum(0.0, target - speed)
    return (
        1.75 * reversal
        + 0.045 * mismatch
        + 11.0 * np.mean(dip**2, axis=1)
        + 1.1 * np.max(dip, axis=1)
    )


def stitch(
    left: Jet, raw: Trajectory, env: Envelope, *, steady: bool = True, turn: bool = False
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
    horizon = (
        (19.01 if env.limits.target > 9 else 14.01)
        if turn
        else (15.01 if env.limits.target > 9 else 9.01)
    )
    counts = np.unique(np.ceil(np.arange(0.5, horizon, 0.25) / dt).astype(int))
    candidates = []
    for n in counts:
        # At the speed cap a 5% change of clock can already force an
        # appreciable dip. Also test one and two knots either side.
        if turn or (env.limits.target > 9.0 and env.limits.body_model):
            for delta in range(-18, 19, 2) if turn else (-2, -1, 1, 2):
                if 0 <= n + delta < len(raw.position):
                    candidates.append((int(n), int(n + delta)))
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
        if turn or (env.limits.target > 9.0 and env.limits.body_model):
            score += speed_ripple(c, span, env.limits.target)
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
    for seconds in np.arange(0.5, 15.1 if env.limits.target > 9 else 9.1, 0.25):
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


def short_stop(left: Jet, env: Envelope, dt: float = 0.1) -> Trajectory | None:
    """Try a tighter C2 S-curve only from a zero-acceleration launch.

    A single quintic can need more distance than a trapezoid in acceleration.
    Use equal constant-jerk ramps, optionally separated by a constant braking
    segment. The area under the trapezoid must equal the incoming speed.
    No unobserved or vertically obstructed space may be used to stop.
    """
    origin, velocity, initial_accel = left
    speed = float(np.linalg.norm(velocity))
    if speed < EPS or np.linalg.norm(initial_accel) > EPS:
        return None
    limit = env.limits
    # Search sample-aligned ramp and plateau durations in increasing time.
    for steps in range(2, 1 + int(9 / dt)):
        for ramp in range(steps // 2, 0, -1):
            peak = speed / ((steps - ramp) * dt)
            if peak > limit.accel or peak / (ramp * dt) > limit.jerk:
                continue
            t = np.arange(steps + 1)
            scale = np.minimum(np.minimum(t, steps - t) / ramp, 1.0)
            accel = -scale[:, None] * (velocity / speed) * peak
            jerk = np.diff(accel, axis=0) / dt
            dv = dt * (accel[:-1] + accel[1:]) * 0.5
            vel = np.vstack([velocity, velocity + np.cumsum(dv, axis=0)])
            dx = vel[:-1] * dt + 0.5 * accel[:-1] * dt**2 + jerk * (dt**3 / 6)
            pos = np.vstack([origin, origin + np.cumsum(dx, axis=0)])
            vel[-1] = 0.0
            hulls = controls(pos[:-1], vel[:-1], accel[:-1], pos[1:], vel[1:], accel[1:], dt)
            # Every longer tangent stop covers at least the same segment.
            if not hull_clear(env, hulls):
                return None
            if dynamic_mask(hulls, np.full(steps, dt), limit).all():
                return Trajectory(dt, pos, vel, accel, "C2 stop", integrate_velocity=True)
    return None


def retain_prefix(
    old: Trajectory,
    elapsed: float,
    raw: Trajectory,
    env: Envelope,
    *,
    lead: float = 1.6,
    steady: bool = True,
) -> tuple[Trajectory, Seam] | None:
    """Continue on the validated old jet, then bridge into the new suffix.

    Resample only the prefix on the new clock. Knots retain the old position,
    velocity and acceleration even if the two clocks differ. Recheck every
    intervening polynomial for dynamic limits and swept geometry. A failed
    attempt leaves both inputs untouched.
    """
    dt = raw.dt
    if env.limits.target > 9.0 and env.limits.body_model:
        # Do not carry a now-obsolete terminal braking phase through a
        # newly verified longer horizon. Keep a short exact prefix instead.
        start_speed = np.linalg.norm(old.sample(elapsed)[1][:2])
        later_speed = np.linalg.norm(old.sample(elapsed + lead)[1][:2])
        if later_speed < start_speed - 0.15:
            lead = min(lead, 0.35)
    keep = int(min(lead, old.duration - elapsed - 0.3, raw.duration * 0.25) / dt + 1.0e-8)
    if keep < 2 or np.linalg.norm(old.sample(elapsed)[1]) < 0.5:
        return None
    samples = [old.sample(elapsed + j * dt) for j in range(keep + 1)]
    pos, vel, acc = (np.stack(column) for column in zip(*samples, strict=True))
    if np.linalg.norm(pos[-1] - pos[0]) < 0.5:
        return None
    hulls = controls(pos[:-1], vel[:-1], acc[:-1], pos[1:], vel[1:], acc[1:], dt)
    if not hull_clear(env, hulls) or not dynamic_mask(hulls, np.full(keep, dt), env.limits).all():
        return None
    # Both references originated at the current tick. Never replay the
    # start of the new one after committing to a forward segment.
    suffix = Trajectory(
        dt, raw.position[keep:], raw.velocity[keep:], raw.acceleration[keep:], raw.method
    )
    matched = stitch(samples[-1], suffix, env, steady=steady)
    if matched is None:
        return None
    tail, seam = matched
    arrays = [
        np.vstack((prefix[:-1], end))
        for prefix, end in zip(
            (pos, vel, acc), (tail.position, tail.velocity, tail.acceleration), strict=True
        )
    ]
    result = Trajectory(dt, *arrays, "retained / " + tail.method)
    before = jumps(samples[0], raw.sample(0))
    after = tuple(
        max(a, b) for a, b in zip(seam.after, jumps(samples[0], result.sample(0)), strict=True)
    )
    return result, Seam(
        before, after, seam.duration, seam.skipped + keep * dt, "retained", keep * dt
    )


def turning_stop(left: Jet, env: Envelope, dt: float = 0.1) -> Trajectory | None:
    """Stop with continuous acceleration, including in the middle of a turn.

    A short obstacle-free tangent can be too short for a single quintic. Use
    a linear ramp from the *incoming vector acceleration* to B, a plateau,
    then a ramp to zero. Integrating once determines B exactly:
    v0 + a0*t_up/2 + B*(T - (t_up+t_down)/2) = 0.
    Test only a bounded set of short profiles. Prove dynamics and the swept
    volume over every continuous interval before releasing a reference.
    """
    p, v, a = map(np.asarray, left)
    lim = env.limits
    speed = float(np.linalg.norm(v))
    if speed < EPS and np.linalg.norm(a) < EPS:
        return None
    ramp = ceil(lim.accel / (lim.jerk * dt))
    # Two extremes of incoming acceleration can differ by 2*a_max.
    up, down = np.mgrid[1 : 2 * ramp + 4, 1 : ramp + 4].reshape(2, -1)
    start = max(2, ceil(speed / (lim.accel * dt)))
    # Dense search near the shortest feasible stop; a later/longer stop
    # cannot be used to justify crossing an unobserved cell.
    attempts = 0
    for n in range(start, start + 3 * ramp + 5):
        duration = np.maximum(1.0, n - 0.5 * (up + down)) * dt
        b = -(v + 0.5 * up[:, None] * dt * a) / duration[:, None]
        magnitude = np.linalg.norm(b, axis=1)
        eligible = (
            (up + down <= n) & (magnitude <= lim.accel) & (magnitude <= lim.jerk * dt * down)
        )
        eligible &= np.linalg.norm(b - a, axis=1) <= lim.jerk * dt * up
        ids = np.flatnonzero(eligible)
        for j in ids[np.argsort(magnitude[ids])]:
            if attempts >= 45:
                return None
            attempts += 1
            t = np.arange(n + 1)[:, None]
            acc = (
                b[j]
                + np.maximum(0.0, 1.0 - t / up[j]) * (a - b[j])
                - np.maximum(0.0, 1.0 - (n - t) / down[j]) * b[j]
            )
            acc[0], acc[-1] = a, 0.0
            segment = _checked_ramps(p, v, acc, dt, env, terminal=True)
            if segment is not None:
                return Trajectory(dt, *segment, "C2 stop", integrate_velocity=True)
    return None


def _checked_ramps(p, v, acc, dt, env, *, terminal=False):
    """Integrate constant jerks exactly, then check the interpolating hulls."""
    vel = np.vstack([v, v + np.cumsum(0.5 * dt * (acc[:-1] + acc[1:]), axis=0)])
    if terminal:
        if np.linalg.norm(vel[-1]) > 1.0e-7:
            return None
        vel[-1] = 0.0
    dx = dt * vel[:-1] + dt**2 * (2 * acc[:-1] + acc[1:]) / 6
    pos = np.vstack([p, p + np.cumsum(dx, axis=0)])
    hulls = controls(pos[:-1], vel[:-1], acc[:-1], pos[1:], vel[1:], acc[1:], dt)
    if hull_clear(env, hulls) and dynamic_mask(hulls, np.full(len(hulls), dt), env.limits).all():
        return pos, vel, acc
    return None


def side_stop(left: Jet, env: Envelope, dt: float = 0.1) -> Trajectory | None:
    """Brake normal to a grid edge first when a diagonal launch is boxed in.

    Damping both velocity components in proportion can cross a nearby hard
    boundary. Try a short steering pulse along each axis before a vector
    braking profile. Nothing is flown unless *both* pieces pass in full.
    """
    p, v, a = left
    if np.linalg.norm(a) > EPS or abs(v[2]) > EPS:
        return None
    lim = env.limits
    up = max(1, int(lim.accel / (dt * lim.jerk)))
    peak = 0.999 * min(lim.accel, dt * lim.jerk * up)
    for axis in np.argsort(np.abs(v[:2])):
        if abs(v[axis]) < 0.1:
            continue
        for tangential in (0.0, 0.15, 0.25, -0.1):
            direction = -np.sign(v[:2]) * tangential
            direction[axis] = -np.sign(v[axis]) * np.sqrt(1.0 - tangential**2)
            for hold in (1, 2, 3, 0, 4):
                acc = (
                    np.minimum(1.0, np.arange(up + hold + 1)[:, None] / up)
                    * np.r_[direction, 0.0]
                    * peak
                )
                start = _checked_ramps(p, v, acc, dt, env)
                if start is None:
                    continue
                stop = turning_stop(tuple(s[-1] for s in start), env, dt)
                if stop is None:
                    continue
                arrays = [
                    np.concatenate((x[:-1], y))
                    for x, y in zip(
                        start, (stop.position, stop.velocity, stop.acceleration), strict=True
                    )
                ]
                return Trajectory(dt, *arrays, "C2 stop", integrate_velocity=True)
    return None
