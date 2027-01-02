"""Pose and camera evidence must remain independent of motion constraints."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PIL")
from bevflight.model import FlightState, Grid
from bevflight.vision.rig_pair import Prediction, full_rig
from bevflight.vision.temporal_grounding import CameraHistory, Sample, current, reduce_view
from bevflight.vision.urban import Estimate


def columns(k):
    p = np.zeros((len(k), 6), np.float32)
    p[:, 0] = 1
    h = np.zeros(len(k), np.float32)
    return Estimate(np.array(k), p, h, h + 0.6, h + 1, h, h + 3, h - 1)


def vote(t, x, column=3):
    return Sample(t, (x, 0.0), np.array([column]), np.eye(6, dtype=np.float32)[[3]], np.ones(1))


def test_neither_camera_pixels_nor_time_alone_count_as_multiple_votes():
    grid = Grid(4, 3)
    col = columns([1, 3])
    bank = CameraHistory()
    prior = np.zeros((*grid.shape, 6), np.float32)
    prior[..., 2] = 1.0
    for t, x, n in [(0, 0, 1), (1, 2.9, 1), (2, 3, 2), (3, 0, 2), (9, 3, 1)]:
        result, mass, count = bank.update(grid, col, vote(t, x), prior)
        assert count.flat[3] == n
        assert count.sum() == n
        assert mass.sum() <= n
        np.testing.assert_allclose(result.probs.sum(1), 1.0)
        np.testing.assert_equal(result.probs[0], col.probs[0])
        assert result.probs[1, 3] > 0
        assert (result.probs[1, 2] > 0) == (n >= 2)
        for attr in ("mean", "ground", "count", "cells", "lower", "ceiling", "sigma"):
            assert getattr(result, attr) is getattr(col, attr)
    with pytest.raises(ValueError):
        bank.update(grid, col, vote(9, 12), None)


def test_no_fill_when_a_measured_cell_disappears_and_no_future_approval():
    grid = Grid(4, 3)
    history = CameraHistory()
    initial, _, _ = history.update(grid, columns([1, 3]), vote(0, 0))
    saved = initial.probs.copy()
    for t in range(1, 7):
        now, _, _ = history.update(grid, columns([1]), vote(t, t * 4, 1))
        np.testing.assert_equal(now.cells, [1])
    assert len(history.window) == 5
    assert min(q.time for q in history.window) == 2
    assert history.nbytes < 1024
    np.testing.assert_array_equal(initial.probs, saved)


def test_disagreement_survives_within_a_single_view():
    value, weight = reduce_view(
        np.array([0, 0]), 2, np.array([1.0, 3.0]), np.eye(6, dtype=np.float32)[[0, 4]]
    )
    np.testing.assert_allclose(value[0] / weight[0], [0.25, 0, 0, 0, 0.75, 0])
    assert 0 < weight[0] < 1
    assert weight[1] == 0 and np.all(value[1] == 0)


def test_rolled_camera_hits_only_its_observed_column():
    grid = Grid(22, 24, 5.0, 2.5, 2.5)
    pose = FlightState((45, 47, 28), yaw=1.253, pitch=-0.05, roll=0.06)
    p = np.zeros((2, 7, 96, 96), np.float32)
    p[:, 3] = 0.61
    p[:, 0] = 0.39
    cam = full_rig(pose)[1]
    z = np.zeros((2, 96, 96), np.float32)
    z[1, 48, 12] = 28
    xyz = cam.unproject([62, 242], 28)
    u, v = grid.index(*xyz[:2])
    assert grid.contains(u, v)
    cell = v * grid.width + u
    est = columns([cell])
    pred = Prediction(p.copy(), z, est, (0, 1))
    current_ray = SimpleNamespace(image=pred, scan=np.zeros_like(z))
    anchors = np.zeros((2, 12, 12))
    a = current(grid, pose, current_ray, np.ones_like(z), 3, anchors)
    np.testing.assert_array_equal(a.cells, [cell])
    np.testing.assert_allclose(a.prob[0], [0.39, 0, 0, 0.61, 0, 0])
    np.testing.assert_array_equal(pred.probability, p)
    current_ray.image = replace(pred, columns=columns([cell + 1]))
    b = current(grid, pose, current_ray, np.ones_like(z), 3, anchors)
    assert len(b.cells) == 0
    current_ray.image = pred
    current_ray.scan[1, 48, 12] = 3
    blocked = current(grid, pose, current_ray, np.ones_like(z), 3, anchors)
    assert len(blocked.cells) == 0
