"""A sufficient certificate for declining an unachievable moving start.

The test uses only the published horizontal restrictions, the requested
initial state and the same discrete plant bounds as the simulation. Failure
to find a certificate does not guarantee the existence of a safe flight.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .model import FlightState, Grid, Limits


@dataclass(frozen=True)
class Conflict:
    time_s: float
    cell: tuple[int, int]
    centre: tuple[float, float]
    coasting_position: tuple[float, float]
    max_deflection_m: float
    inset_m: float


def reachable_band(initial: FlightState, lim: Limits, dt: float, count: int):
    """Position equals coasting plus a weighted sum of prior accelerations.

    The initial acceleration is zero. At plant step i its norm cannot exceed
    min(i * jerk * dt, accel). Integrating that upper bound with the same
    trapezoidal velocity rule encloses all horizontal positions, even if
    vertical control, speed caps and heading restrictions are ignored.
    """
    if not isfinite(dt) or dt <= 0 or not isinstance(count, int) or count < 1:
        raise ValueError("invalid clock")
    steps = np.arange(count + 1)
    t = steps * dt
    centres = np.array(initial.position[:2]) + t[:, None] * initial.velocity[:2]
    maximal = np.minimum(lim.accel, lim.jerk * t)
    speeds = np.cumsum(maximal) * dt
    radius = np.r_[0.0, np.cumsum((speeds[1:] + speeds[:-1]) * 0.5 * dt)]
    return centres, radius


def forced_entry(
    grid: Grid,
    fence: np.ndarray,
    initial: FlightState,
    lim: Limits,
    *,
    dt: float = 0.1,
    count: int = 30,
) -> Conflict | None:
    """Reject if any complete reachable disk is inside one expanded ban cell."""
    if fence.dtype != bool or fence.shape != grid.shape:
        raise ValueError("expected the declared fence mask")
    if not fence.any():
        return None
    centres, radii = reachable_band(initial, lim, dt, count)
    half = grid.cell * 0.5 + lim.radius
    x, y = grid.axes()
    for i, (p, r) in enumerate(zip(centres, radii, strict=True)):
        if r > half:
            break
        # Intersect the eroded rectangles with this single position.
        valid_x = np.flatnonzero(abs(x - p[0]) <= half - r)
        valid_y = np.flatnonzero(abs(y - p[1]) <= half - r)
        for j in valid_y:
            for k in valid_x:
                if fence[j, k]:
                    d = half - max(abs(x[k] - p[0]), abs(y[j] - p[1]))
                    if d > r + 1.0e-8 or (not i and d >= 0):
                        return Conflict(
                            float(i * dt),
                            (int(k), int(j)),
                            (float(x[k]), float(y[j])),
                            tuple(map(float, p)),
                            float(r),
                            float(d),
                        )
    return None
