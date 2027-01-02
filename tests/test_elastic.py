"""The fit is a proposal. Check feasibility, actuation and the optimizer separately."""

from itertools import product

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.bezier import dynamic_mask
from bevflight.geometry import Envelope
from bevflight.model import Grid
from bevflight.vision.chart import Ribbon
from bevflight.vision.elastic import corridor, fit, solve


def box_reference(h, b, low, high):
    # Enumerate every active set. Only a four-variable reference uses this.
    score = float("inf")
    for partition in product((-1, 0, 1), repeat=len(b)):
        state = np.array(partition)
        free = state == 0
        x = np.where(state < 0, low, high)
        x[free] = np.linalg.solve(h[free][:, free], b[free] - h[free][:, ~free] @ x[~free])
        if np.all(x >= low - 1.0e-8) and np.all(x <= high + 1.0e-8):
            score = min(score, float(0.5 * x @ h @ x - b @ x))
    return score


def test_minimum_against_exhaustive_active_sets():
    rng = np.random.default_rng(104)
    for k in range(24):
        draws = rng.normal(size=(4, 4))
        H = draws.T @ draws + np.eye(4) * 0.1
        b = rng.normal(size=4) * 3.0
        low = rng.uniform(-0.8, 0.0, size=4)
        high = rng.uniform(0.0, 1.0, size=4)
        if k % 2:
            high[0] = low[0]
        x = solve(H, b, low, high)
        assert x is not None and np.all(x >= low) and np.all(x <= high)
        assert 0.5 * x @ H @ x - b @ x == pytest.approx(box_reference(H, b, low, high), abs=1.0e-7)
    with pytest.raises(ValueError):
        solve(H, b, high, low)


def elbow():
    g = Grid(70, 60, 5, 2.5, 2.5)
    limits = vehicle_limits((50.0, 50.0), 8)
    x, y = g.axes()
    # An L that turns around a blocked corner. One free cell at the pinch.
    top = np.zeros(g.shape)
    top[26:, :35] = 80.0
    top[:23, 32:] = 80.0
    top[:35, 38:] = 80.0
    raw = np.array(
        [g.centre(i, 24) for i in range(4, 37)] + [g.centre(36, j) for j in range(25, 52)]
    )
    return Envelope(g, top, limits), raw


def test_random_feasible_knots_share_separating_planes():
    env, raw = elbow()
    low, high = corridor(raw, env, 50.0, 14.0, 1.0, 1.3)
    assert np.all(low <= raw) and np.all(raw <= high)
    assert np.min(high - low) < 15
    rng = np.random.default_rng(391)
    for _ in range(25):
        path = rng.uniform(low, high)
        assert env.clear_path(np.c_[path, np.full(len(path), 50.0)])


def test_corner_clock_respects_footprint_and_speed():
    env, raw = elbow()
    z = np.zeros(env.grid.shape)
    line = Ribbon(z, z, z, 295.0, raw)
    goal = (*raw[-1], 50.0)
    start = np.array((*raw[0], 50.0))
    jet = (start, np.array([2.0, 0.0, 0.0]), np.zeros(3))
    pair = fit(line, jet, goal, env)
    assert pair
    motion, seam = pair
    assert max(seam.after) < 1.0e-6
    np.testing.assert_allclose(motion.sample(0), jet, atol=1.0e-6)
    np.testing.assert_allclose(motion.position[-1], goal, atol=1.0e-7)
    assert motion.clear(env)
    assert dynamic_mask(motion._hulls, np.full(len(motion._hulls), motion.dt), env.limits).all()
    # If the only gap closes, a geometrically impossible course is not released.
    env.required[32, :] = np.inf
    assert fit(line, jet, goal, env) is None
