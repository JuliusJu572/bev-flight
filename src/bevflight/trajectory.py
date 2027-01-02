"""Collision-checked circular fillets and sampled, jerk-limited time scaling."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import acos, ceil, cos, sin, sqrt, tan

import numpy as np

from .bezier import controls, hull_clear
from .geometry import Envelope
from .model import EPS, Limits


def simplify(points: np.ndarray, env: Envelope, tolerance: float = 1.5) -> np.ndarray:
    """Remove redundant nodes, retaining large detours and altitude decisions."""
    path = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = i + 1
        for k in range(len(points) - 1, i + 1, -1):
            delta = points[k] - points[i]
            gap = points[i + 1 : k] - points[i]
            if delta @ delta < EPS:
                continue
            fractions = np.clip(gap @ delta / (delta @ delta), 0, 1)
            error = np.linalg.norm(gap - fractions[:, None] * delta, axis=1)
            if error.max() <= tolerance and env.clear(points[i], points[k]):
                j = k
                break
        path.append(points[j])
        i = j
    return np.asarray(path)


def fillets(points: np.ndarray, env: Envelope, radius: float = 14.0) -> np.ndarray:
    """Fit tangent arcs in each 3D corner plane. Shrink or reject a bad cut."""
    if len(points) < 3:
        return points.copy()
    result = [points[0]]
    for a, b, c in zip(points, points[1:], points[2:], strict=False):
        u, v = b - a, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        angle = acos(float(np.clip(u @ v, -1.0, 1.0)))
        if not 1e-3 < angle < 3.1:
            result.append(b)
            continue
        normal = (v - u * cos(angle)) / sin(angle)
        trim = min(0.46 * min(lu, lv), radius * tan(angle / 2))
        for _ in range(5):
            r = trim / tan(angle / 2)
            theta = np.linspace(0.0, angle, 1 + max(3, ceil(r * angle / 0.5)))[:, None]
            arc = b - trim * u + r * (np.sin(theta) * u + (1.0 - np.cos(theta)) * normal)
            if env.clear_path(arc):
                result.extend(arc)
                break
            trim *= 0.5
        else:
            result.append(b)
    result.append(points[-1])
    return np.asarray(result)


@dataclass
class Trajectory:
    dt: float
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    method: str
    integrate_velocity: bool = False
    _hulls: np.ndarray = field(init=False, repr=False)
    _coefficients: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        args = (
            self.position[:-1],
            self.velocity[:-1],
            self.acceleration[:-1],
            self.position[1:],
            self.velocity[1:],
            self.acceleration[1:],
            self.dt,
        )

        self._coefficients = quintic(*args)
        self._hulls = controls(*args)

    def clear(self, env: Envelope, elapsed: float = 0.0) -> bool:
        """Check the remaining interpolated reference, including the active span."""
        if elapsed >= self.duration:
            return env.clear(self.position[-1], self.position[-1])
        return hull_clear(env, self._hulls[max(0, int(elapsed / self.dt)) :])

    @property
    def duration(self) -> float:
        return self.dt * (len(self.position) - 1)

    def sample(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if time >= self.duration:
            return self.position[-1], np.zeros(3), np.zeros(3)
        u = max(0.0, time) / self.dt
        i = min(int(u), len(self.position) - 2)
        return evaluate(self._coefficients[i], u - i, self.dt)


def quintic(p, v, a, q, w, b, dt):
    """Normalised-time polynomial matching both endpoint 2-jets."""
    d = q - p - dt * v - 0.5 * dt**2 * a
    dv = dt * (w - v) - dt**2 * a
    da = dt**2 * (b - a)
    return np.stack(
        (
            p,
            dt * v,
            0.5 * dt**2 * a,
            10 * d - 4 * dv + 0.5 * da,
            -15 * d + 7 * dv - da,
            6 * d - 3 * dv + 0.5 * da,
        ),
        axis=-2,
    )


def evaluate(coeff, u, dt):
    """Analytic position, velocity and acceleration of the same curve."""
    a, b, c, d, e, f = np.moveaxis(coeff, -2, 0)
    position = a + u * (b + u * (c + u * (d + u * (e + u * f))))
    velocity = (b + u * (2 * c + u * (3 * d + u * (4 * e + u * 5 * f)))) / dt
    acceleration = (2 * c + u * (6 * d + u * (12 * e + u * 20 * f))) / dt**2
    return position, velocity, acceleration


def _resample(path: np.ndarray) -> np.ndarray:
    """Split long lines. Each original vertex, including short arcs, survives."""
    out = [path[0]]
    for a, b in zip(path, path[1:], strict=False):
        d = np.linalg.norm(b - a)
        if d > EPS:
            out.extend(np.linspace(a, b, max(3, ceil(d / 0.75) + 1))[1:])
    return np.array(out)


def fair_curve(path: np.ndarray, initial_velocity, span: float = 22.0, drift: float = 12.0):
    """Penalised least squares over equal arclength knots with a soft incoming tangent.

    Only the horizontal coordinates are fairing variables. Keep both endpoints
    exactly, and decline shortcuts that would leave the route's tolerance.
    The caller must check the swept path and all timed spans after fitting.
    """
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if d[-1] < 20.0:
        return None
    n = 1 + int(ceil(d[-1] / 5.0))
    s = np.linspace(0, d[-1], n)
    q = np.stack([np.interp(s, d, col) for col in path.T], axis=1)
    ds = s[1]
    eye = np.eye(n)
    first = np.diff(eye, axis=0)
    second = np.diff(first, axis=0)
    H = eye + (span / ds) ** 4 * (second.T @ second) + (span / ds) ** 2 * (first.T @ first)
    rhs = q[:, :2].copy()
    v = np.asarray(initial_velocity)[:2]
    speed = np.linalg.norm(v)
    if speed > 0.35:
        # The reference begins on the incoming tangent when feasible.
        strength = 19 * (span / ds) ** 2 * min(1.0, speed / 4)
        H[1, 1] += strength
        rhs[1] += strength * (q[0, :2] + ds * v / speed)
    rhs[1:-1] -= H[1:-1, [0, -1]] @ q[[0, -1], :2]
    fit = np.linalg.solve(H[1:-1, 1:-1], rhs[1:-1])
    if np.linalg.norm(fit - q[1:-1, :2], axis=1).max() > drift:
        return None
    q[1:-1, :2] = fit
    return q


def preview_path(
    path: np.ndarray, env: Envelope, width: float = 8.0, *, drift: float = 4.0
) -> np.ndarray | None:
    """Spread turns and height changes along arclength without changing endpoints.

    The fixed-radius kernel uses odd reflection to preserve the first and last
    positions. Two directional sweeps start a climb early and finish a descent
    late when room permits. Every accepted reference is checked again in time.
    """
    lim = env.limits
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if d[-1] < 10:
        return None
    s = np.linspace(0, d[-1], 1 + int(ceil(d[-1] / 0.75)))
    base = np.stack([np.interp(s, d, column) for column in path.T], axis=1)
    x = base.copy()
    dz = np.diff(x[:, 2])
    if np.any(abs(dz) > EPS):
        travel = np.hypot(*np.diff(x[:, :2], axis=0).T)
        z = x[:, 2].copy()
        for i in range(len(travel) - 1, -1, -1):
            z[i] = max(z[i], z[i + 1] - 0.87 * travel[i] * lim.climb / lim.target)
        for i in range(len(travel)):
            z[i + 1] = max(z[i + 1], z[i] - 0.87 * travel[i] * lim.descend / lim.target)
        allowance = np.minimum(np.minimum(s, d[-1] - s) * 0.4, 9.0)
        x[:, 2] = np.minimum(z, x[:, 2] + allowance)
    sigma = min(width, 0.22 * s[-1])
    t = s[s <= sigma * 3]
    weights = np.exp(-0.5 * (np.r_[-t[:0:-1], t] / sigma) ** 2)
    padded = np.pad(x, ((len(t) - 1, len(t) - 1), (0, 0)), mode="reflect", reflect_type="odd")
    curved = np.stack(
        [np.convolve(column, weights / weights.sum(), "valid") for column in padded.T], axis=1
    )
    distance = np.linalg.norm(curved[:, :2] - base[:, :2], axis=1).max()
    # Limit deviations from the semantic route, even with no hard exclusion.
    if distance > drift:
        curved[:, :2] = base[:, :2] + (drift / distance) * (curved[:, :2] - base[:, :2])
    curved[0], curved[-1] = path[0], path[-1]
    if np.any(np.linalg.norm(np.diff(curved, axis=0), axis=1) < 1.0e-5):
        return None
    return curved if env.clear_path(curved) else None


def _flatten_peaks(speed: np.ndarray, ds: np.ndarray, span: float) -> np.ndarray:
    """Remove short speed bursts with a min/max opening measured in metres."""
    from collections import deque

    distance = np.r_[0.0, np.cumsum(ds)]

    def low(values):
        queue = deque()
        result = np.empty(len(values))
        right = 0
        for i, at in enumerate(distance):
            while right < len(values) and distance[right] <= at + span:
                while queue and values[queue[-1]] >= values[right]:
                    queue.pop()
                queue.append(right)
                right += 1
            while distance[queue[0]] < at - span:
                queue.popleft()
            result[i] = values[queue[0]]
        return result

    # The opening never raises a local speed cap. Keep enough speed to move
    # between two stopped endpoints even on very short first/last segments.
    return np.minimum(speed, np.maximum(-low(-low(speed)), np.minimum(speed, 1.25)))


def _timed_polyline(
    path: np.ndarray,
    lim: Limits,
    initial_velocity,
    dt: float,
    steady: bool = True,
    dense: bool = False,
    peak_window_scale: float = 1.0,
) -> np.ndarray:
    """Pass 1: directional and curvature limits. Pass 2: brake, then accelerate."""
    x = path if dense else _resample(path)
    segments = np.diff(x, axis=0)
    ds = np.linalg.norm(segments, axis=1)
    tangent = segments / ds[:, None]
    vertical = tangent[:, 2]
    cap = np.minimum(
        lim.cruise / np.maximum(np.linalg.norm(tangent[:, :2], axis=1), EPS),
        np.where(vertical >= 0, lim.climb, lim.descend) / np.maximum(abs(vertical), EPS),
    )
    speed = np.minimum(np.r_[cap[0], cap], np.r_[cap, cap[-1]])
    curvature = np.linalg.norm(np.diff(tangent, axis=0), axis=1) / ((ds[1:] + ds[:-1]) * 0.5)
    speed[1:-1] = np.minimum(speed[1:-1], np.sqrt(lim.turn_accel / np.maximum(curvature, EPS)))
    if steady:
        # Reserve horizontal authority for tracking instead of sprinting
        # to the actuator limit after every slow turn.
        speed = np.minimum(
            speed,
            lim.target
            / np.maximum(
                np.linalg.norm(tangent[:, :2], axis=1)[
                    np.minimum(np.arange(len(speed)), len(tangent) - 1)
                ],
                1.0e-3,
            ),
        )
    speed[0] = min(speed[0], max(0.0, tangent[0] @ initial_velocity))
    speed[-1] = 0.0
    forward = min(1.3, 0.55 * lim.accel) if steady else 0.78 * lim.accel
    backward = min(1.6, 0.63 * lim.accel) if steady else 0.78 * lim.accel
    if steady and lim.target > 9:
        forward = min(2.4, 0.80 * lim.accel)
        backward = min(2.65, 0.90 * lim.accel)
    for i in range(len(ds) - 1, -1, -1):
        speed[i] = min(speed[i], sqrt(speed[i + 1] ** 2 + 2 * backward * ds[i]))
    for i, length in enumerate(ds):
        speed[i + 1] = min(speed[i + 1], sqrt(speed[i] ** 2 + 2 * forward * length))
    if steady:
        speed = _flatten_peaks(
            speed, ds, peak_window_scale * min(speed.max() * 1.35, ds.sum() * 0.14)
        )
    duration = 2 * ds / (speed[:-1] + speed[1:])
    times = np.r_[0.0, np.cumsum(duration)]
    # Convolve the motion with a symmetric finite support kernel. This rounds
    # acceleration steps into S-shaped velocity transitions. Endpoint extension
    # uses the incoming tangent and a stationary final point.
    half = max(
        3,
        ceil(lim.accel / lim.jerk / dt),
        ceil((1.35 if lim.target > 9 else 1.22) / dt) if steady else 0,
    )
    left = 0 if speed[0] > EPS else half
    t = np.arange(-left - half, ceil(times[-1] / dt) + 2 * half + 1) * dt
    ix = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(ds) - 1)
    local = np.clip(t - times[ix], 0, duration[ix])
    accel = (speed[1:] - speed[:-1]) / duration
    offset = speed[ix] * local + 0.5 * accel[ix] * local**2
    samples = x[ix] + offset[:, None] * tangent[ix]
    samples[t < 0] = x[0] + t[t < 0, None] * speed[0] * tangent[0]
    kernel = np.hanning(2 * half + 3)[1:-1]
    kernel /= kernel.sum()
    smooth = np.column_stack([np.convolve(a, kernel, "valid") for a in samples.T])
    u = np.linspace(0.0, 1.0, len(smooth))[:, None]
    smooth += (x[0] - smooth[0]) * (1.0 - u) ** 3
    smooth[0], smooth[-1] = x[0], x[-1]
    return smooth


def _stopped(path: np.ndarray, lim: Limits, dt: float) -> Trajectory:
    """Conservative fallback: analytic quintic S-curve, at rest at each knot.

    The maxima of the first three derivatives of 10u^3-15u^4+6u^5 on
    [0,1] are 15/8, 10/sqrt(3), and 60, respectively, in absolute value.
    """
    p, v, a = [path[0]], [np.zeros(3)], [np.zeros(3)]
    for a0, b in zip(path, path[1:], strict=False):
        delta = b - a0
        length = np.linalg.norm(delta)
        speed_time = max(
            np.linalg.norm(delta[:2]) / lim.cruise, delta[2] / lim.climb, -delta[2] / lim.descend
        )
        duration = max(
            1.875 * speed_time,
            sqrt(10 * length / (sqrt(3) * lim.accel)),
            (60 * length / lim.jerk) ** (1 / 3),
        )
        n = max(4, ceil(duration / dt))
        t = n * dt
        u = np.linspace(0.0, 1.0, n + 1)[1:, None]
        p.extend(a0 + delta * (u**3 * (10 + u * (-15 + 6 * u))))
        v.extend(delta * (30 * u**2 * (1 - u) ** 2 / t))
        a.extend(delta * (60 * u * (1 - u) * (1 - 2 * u) / t**2))
    return Trajectory(dt, np.array(p), np.array(v), np.array(a), "stop + S")


def _scale(p: np.ndarray, lim: Limits, dt: float, method: str) -> Trajectory:
    """Uniform cubic B-spline. Bound derivative control polygons before playback."""
    # The initial extra control gives the requested position and a linear
    # extrapolation of the second difference. Repeat the endpoint for rest.
    ctrl = np.vstack([p[0], p, p[-1], p[-1]])
    ctrl[1] = (6 * p[0] + 2 * p[1] - p[2]) / 7
    ctrl[0] = 3 * ctrl[1] - 3 * ctrl[2] + ctrl[3]
    v = np.diff(ctrl, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    jerk = np.diff(a, axis=0) / dt
    change = np.linalg.norm(a, axis=1)
    tangent = v[:-1] / np.maximum(np.linalg.norm(v[:-1], axis=1)[:, None], EPS)
    lateral = np.linalg.norm(np.cross(tangent, a), axis=1)
    factor = max(
        1.0,
        np.linalg.norm(v[:, :2], axis=1).max() / lim.cruise,
        v[:, 2].max() / lim.climb,
        -v[:, 2].min() / lim.descend,
        sqrt(change.max() / lim.accel),
        sqrt(lateral.max() / lim.turn_accel),
        np.cbrt(np.linalg.norm(jerk, axis=1).max() / lim.jerk),
    )
    dt *= float(factor)
    position = (ctrl[:-2] + 4 * ctrl[1:-1] + ctrl[2:]) / 6
    velocity = (ctrl[2:] - ctrl[:-2]) / (2 * dt)
    acceleration = np.diff(ctrl, n=2, axis=0) / dt**2
    position[0], position[-1] = p[0], p[-1]
    return Trajectory(dt, position, velocity, acceleration, method)


def make_trajectory(
    points,
    env: Envelope,
    initial_velocity=(0.0, 0.0, 0.0),
    dt: float = 0.1,
    *,
    steady: bool = True,
    peak_window_scale: float = 1.0,
    flowing: bool = False,
) -> Trajectory:
    """Return reference samples; a fresh plan always starts at the measured pose."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    if not np.isfinite(peak_window_scale) or peak_window_scale <= 0:
        raise ValueError("speed window scale must be positive")
    raw = np.asarray(points, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 3 or not len(raw) or not np.all(np.isfinite(raw)):
        raise ValueError("expected a nonempty finite [N,3] path")
    if not env.clear_path(raw):
        raise ValueError("input path crosses a constraint")
    raw = raw[np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > EPS]]
    if len(raw) == 1:
        zero = np.zeros_like(raw)
        return Trajectory(dt, raw, zero, zero, "hold")
    reduced = simplify(raw, env, tolerance=(5.0 if flowing else 2.25) if steady else 1.5)
    arc = fillets(reduced, env, radius=23.0 if steady else 14.0)
    lim = env.limits
    if steady:
        widths = (20.0, 13.0, 9.0, 5.0, 2.0) if flowing else (9.0, 5.0, 2.0)
        proposals = []
        if flowing:
            for span, drift in ((48.0, 18.0), (32.0, 14.0), (18.0, 10.0), (12.0, 7.0)):
                candidate = fair_curve(raw, initial_velocity, span, drift)
                if candidate is not None:
                    proposals.append((candidate, 8.0))
        proposals.extend((reduced, width) for width in widths)
        for basis, width in proposals:
            relaxed = preview_path(basis, env, width, drift=9.0 if flowing else 4.0)
            if relaxed is not None:
                p = _timed_polyline(
                    relaxed,
                    lim,
                    np.asarray(initial_velocity),
                    dt,
                    steady=True,
                    dense=True,
                    peak_window_scale=peak_window_scale,
                )
                candidate = _scale(p, lim, dt, "preview + S")
                if candidate.clear(env):
                    return candidate
    p = _timed_polyline(
        arc,
        lim,
        np.asarray(initial_velocity),
        dt,
        steady=steady,
        peak_window_scale=peak_window_scale,
    )
    candidate = _scale(p, lim, dt, "fillet + S")
    if candidate.clear(env):
        return candidate
    # Each fallback segment is a monotone reparameterisation of the checked
    # straight line. It has zero velocity and acceleration at every endpoint.
    return _stopped(reduced, lim, dt)
