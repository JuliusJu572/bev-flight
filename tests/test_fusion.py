"""Verify chronology, registration and no range substitution at the add-on."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("PIL")
from bevflight.model import FlightState, Grid
from bevflight.vision.fusion import CHANNELS, SIDE, Fusion, appearance, features, indices
from bevflight.vision.urban import History, Sample


def record(ids, tint, p):
    n = len(ids)
    band = np.zeros((n, 21), np.float16)
    band[:, 0] = tint
    band[:, 18] = 1.0
    band[:, 20] = 0.75
    probabilities = np.zeros((n, 6), np.float32)
    probabilities[:, 0] = 1.0 - p
    probabilities[:, 1] = p
    z = np.ones(n) * 20.0
    return Sample(np.array(ids), probabilities, z, z - 2, z, np.ones(n), appearance=band)


def test_join_by_world_column_and_age_not_by_row_number():
    grid = Grid(100, 100)
    state = FlightState((240.0, 240.0, 40.0))
    h = History()
    h.add(0.0, record([4846, 4847, 4848], 0.8, 0.3))
    current = record([4847, 4848, 4849], 0.4, 0.9)
    result = h.add(1.0, current)
    values, (v, u) = features(grid, state, result, h)
    np.testing.assert_allclose(values[:, 19], [0.6, 0.6, 0.4], atol=0.001)
    np.testing.assert_allclose(values[:, 2], [0.6, 0.6, 0.9], atol=1.0e-6)
    assert values.shape == (3, CHANNELS) and np.unique(v * SIDE + u).size == 3
    assert h.nbytes >= 2 * current.appearance.nbytes
    solo = h.add(9.0, current)
    expired, _ = features(grid, state, solo, h)
    np.testing.assert_allclose(expired[:, 19], 0.4, atol=0.001)


def test_all_bearings_cover_sensor_footprint():
    grid = Grid(200, 200)
    x, y = grid.axes()
    for yaw in np.linspace(-np.pi, np.pi, 73):
        state = FlightState((467.3, 504.9, 45.0), yaw=yaw)
        dx = x[None, :] - state.position[0]
        dy = y[:, None] - state.position[1]
        fwd = np.cos(yaw) * dx + np.sin(yaw) * dy
        side = np.cos(yaw) * dy - np.sin(yaw) * dx
        ids = np.flatnonzero((fwd <= 200) & (fwd >= -100) & (np.abs(side) <= 100))
        v, u = indices(grid, state, ids)
        assert len(v) == len(ids)
        assert len(np.unique(SIDE * v + u)) == len(ids)


def test_no_colour_for_a_cell_outside_both_cameras():
    g = Grid(140, 140)
    state = FlightState((300.0, 300.0, 38.0))
    imgs = np.full((2, 64, 96, 3), 127, np.uint8)
    xy = np.array([60, 40])
    q = appearance(g, state, imgs, xy, np.array([60, 60]), np.array([4.0, 4.0]))
    assert q[0, 18] > 0.8 and not np.any(q[1])
    x = appearance(
        g, state, np.repeat(imgs[:1], 5, axis=0), xy, np.array([60, 60]), np.array([4.0, 4.0])
    )
    assert x[1, 18] > 0.8


def test_readout_can_change_probabilities_only():
    fusion = object.__new__(Fusion)
    fusion.base = SimpleNamespace(correct=lambda g, s, e, h: e)
    logits = np.zeros((1, 6, SIDE, SIDE), np.float32)
    logits[:, 2] = 4.0
    fusion.head = SimpleNamespace(run=lambda *_: [logits])
    h = History()
    estimate = h.add(1.0, record([4446, 4447], 0.4, 0.95))
    result = fusion.correct(Grid(100, 100), FlightState((240.0, 240.0, 40.0)), estimate, h)
    assert np.all(result.probs.argmax(1) == 2)
    for name in ("cells", "mean", "count", "ceiling", "lower", "ground", "sigma"):
        assert getattr(result, name) is getattr(estimate, name)
