"""Verify an existing camera log after six-decimal heading export.

The nadir image is world-stabilised. The heading only affects membership
in a rectangular crop. Enumerate its possible edge crossings in the saved
rounding interval, ray cast their union once, and validate the actual
recorded sensor frame. If it cannot be replayed exactly the caller must
run the original simulator. This logic is never called by a navigator.
"""

from __future__ import annotations

from hashlib import sha256
from math import cos, sin

import numpy as np

from bevflight.model import EPS
from bevflight.rays import visible_tops

ROUNDING = 0.500001e-6


def poses(u, v, limits, angle):
    """Test one heading inside every possible interval of constant cell IDs."""
    a = u * cos(angle) + v * sin(angle)
    b = v * cos(angle) - u * sin(angle)
    bound = ROUNDING * np.hypot(u, v) + 1.0e-10
    cuts = [-ROUNDING, ROUNDING]
    for x, y, edges in [(a, b, limits[:2]), (b, -a, limits[2:])]:
        for level in edges:
            close = np.abs(x - level) <= bound
            if not close.any():
                continue
            phi = np.arctan2(y[close], x[close])
            delta = np.arccos(np.clip(level / np.hypot(x[close], y[close]), -1.0, 1.0))
            for points in (phi - delta, phi + delta):
                crossing = np.arctan2(np.sin(points), np.cos(points))
                cuts.extend(crossing[np.abs(crossing) < ROUNDING])
    cuts = np.unique(cuts)
    yield angle
    if len(cuts) > 2:
        for d in (cuts[1:] + cuts[:-1]) * 0.5:
            yield angle + d


def hypotheses(scene, state, count):
    x, y = scene.grid.axes()
    px, py, _ = state.position
    u, v = x[None] - px, y[:, None] - py
    footprint = scene.footprint
    lo, hi = -footprint.rear - EPS, footprint.front - EPS
    left, right = -footprint.side - EPS, footprint.side - EPS
    a = u * cos(state.yaw) + v * sin(state.yaw)
    b = v * cos(state.yaw) - u * sin(state.yaw)
    width = scene.sensor_range * ROUNDING + 1.0e-9
    eligible = (
        (a >= lo - width)
        & (a <= hi + width)
        & (b >= left - width)
        & (b <= right + width)
        & (np.hypot(u, v) <= scene.sensor_range)
    )
    visible = visible_tops(scene.grid, scene.top, state.position, eligible)
    j, i = np.nonzero(visible)
    dx, dy = x[i] - px, y[j] - py
    done = set()
    for angle in poses(dx, dy, (lo, hi, left, right), state.yaw):
        f = dx * cos(angle) + dy * sin(angle)
        c = dy * cos(angle) - dx * sin(angle)
        take = (f >= lo) & (f < hi) & (c >= left) & (c < right)
        if take.sum() != count:
            continue
        selected = np.packbits(take).tobytes()
        if selected not in done:
            done.add(selected)
            yield j[take], i[take]


def verify_frame(scene, state, frame, seed, view):
    """Return only a verified list of cells and measured ranges."""
    fixed = sha256(view.tobytes())
    noise = np.random.default_rng(seed).uniform(-0.75, 0.75, frame["cells"])
    for y, x in hypotheses(scene, state, frame["cells"]):
        measured = (scene.top[y, x] + noise).astype(np.float32)
        ids = y * scene.grid.width + x
        check = fixed.copy()
        check.update(ids.astype("<i4").tobytes())
        check.update(measured.astype("<f4").tobytes())
        if check.hexdigest() == frame["sha256"]:
            return ids, measured
    return None
