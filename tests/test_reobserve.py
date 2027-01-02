"""Reproject an earlier forecast only at actual, currently observable pixels."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PIL")
from bevflight.model import FlightState, Grid, Land
from bevflight.vision.pixel_head import Refined
from bevflight.vision.reobserve import condition, mix
from bevflight.vision.rig_pair import Prediction, full_rig
from bevflight.vision.urban import Estimate
from bevflight.zurich import INDEX


def test_zero_likelihood_or_missing_prior_does_not_invent_a_match():
    p = np.array([[1, 0, 0], [0.2, 0.3, 0.5], [0.6, 0.4, 0], [0.4, 0.59, 0.01]])
    q = np.array([[0, 0, 1], [0, 1, 0], [0, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(mix(p, q, np.array([1, 0, 1, 1])), p)
    decision = mix(p, q, np.ones(4))
    assert 0.3 < decision[1, 1] < 1
    np.testing.assert_allclose(decision.sum(1), 1)
    with pytest.raises(ValueError):
        mix(p, q[:3], np.ones(4))


def setup_case():
    grid = Grid(80, 80, 5.0)
    pose = FlightState((164, 173, 57), yaw=0.63, pitch=-0.08, roll=0.14)
    kind = INDEX[Land.WATER]
    pixel = (1, 46, 56)
    i, r, c = pixel
    rays = full_rig(pose)
    point = rays[i].unproject((c * 5 + 2, r * 5 + 2), 57)
    x, y = grid.index(*point[:2])
    n = y * grid.width + x
    z = np.zeros((2, 96, 96), np.float32)
    z[pixel] = 57
    p = np.zeros((2, 7, 96, 96), np.float32)
    p[:, -1] = 1
    p[i, -1, r, c] = 0.1
    p[i, kind, r, c] = 0.15
    p[i, 0, r, c] = 0.75
    q = np.zeros((*grid.shape, 6), np.float32)
    q[y, x, kind] = 1
    height = np.array([point[2]], np.float32)
    col = Estimate(
        np.array([n]),
        (p[i, :6, r, c] / 0.9)[None],
        height,
        np.array([0.7]),
        np.array([4]),
        height,
        height + 2,
        height - 2,
    )
    img = Prediction(p, z, col, (0, 1))
    return grid, pose, Refined(img, np.ones_like(z), z.copy()), q, pixel


def test_roll_and_pitch_condition_the_right_cell_only_and_do_not_modify_depth():
    grid, pose, result, q, pixel = setup_case()
    before = result.image.probability.copy()
    col = result.image.columns
    water = INDEX[Land.WATER]
    out, score = condition(grid, pose, result, q, Land.WATER)
    assert out.image.probability[:, water][pixel] > score[pixel]
    assert out.image.columns.probs[0, water] > col.probs[0, water]
    assert out.image.depth is result.image.depth
    assert out.scan is result.scan
    assert out.image.columns.mean is col.mean
    np.testing.assert_array_equal(before, result.image.probability)
    np.testing.assert_allclose(out.image.probability[:, -1], before[:, -1])
    np.testing.assert_allclose(out.image.probability.sum(1), 1)
    # A neighbouring forecast must never get attached to the same ray.
    shift = np.roll(q, 1, axis=1)
    other, _ = condition(grid, pose, result, shift, Land.WATER)
    np.testing.assert_allclose(other.image.probability, before, atol=1e-7)


def test_a_closer_range_return_suppresses_the_projected_prior():
    grid, pose, result, q, pixel = setup_case()
    scan = result.scan.copy()
    scan[pixel] = 4
    bad = replace(result, scan=scan)
    out, _ = condition(grid, pose, bad, q, Land.WATER)
    np.testing.assert_allclose(out.image.probability, bad.image.probability, atol=1e-6)
