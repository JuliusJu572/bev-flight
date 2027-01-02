"""Invariance and negative controls for the private landmark map."""

import numpy as np
import pytest

from bevflight.model import FlightState, Grid
from bevflight.vision.fusion import SIDE, indices
from bevflight.vision.semantic_bank import Bank, centers, sample


def test_crop_realignment_with_roll_yaw_translation_and_a_cropped_origin():
    ids = np.array([36 * 92 + 36, 34 * 92 + 40, 36 * 92 + 37, 37 * 92 + 35])
    g = Grid(92, 96, 5, 22.5, 122.5)
    pose = (
        FlightState((196, 303, 50), yaw=0.5, pitch=0.06),
        FlightState((215, 314, 48), yaw=-1.2, roll=0.2),
    )
    ij = [indices(g, s, ids) for s in pose]
    assert not np.array_equal(ij[0][1], ij[1][1])
    for state, (v, u) in zip(pose, ij, strict=True):
        np.testing.assert_array_equal(centers(g, state, v * SIDE + u), ids)
    with pytest.raises(ValueError):
        centers(g, pose[0], np.array([-1]))


def one(i, n=1):
    s = np.zeros((n, 10), np.float32)
    s[:, i] = 1
    return s


def test_motion_reindex_never_lends_colour_to_a_neighbour_or_behind_the_roof():
    mem = Bank()
    weight = np.ones(3, np.float32)
    a = one(1, 3)
    mem.push(0, [2, 5, 8], [11, 10, 9], a, weight)
    a.fill(0)
    q = mem.push(1, [8, 2, 9], [9, 16, 9], one(3, 3), weight)
    np.testing.assert_allclose(q[:, [11, 13]], [[0.5, 0.5], [0, 1], [0, 1]])
    np.testing.assert_allclose(q[:, [21, 23]], [[1, 1], [0, 1], [0, 1]])
    np.testing.assert_allclose(q[:, -1], [0.4, 0.2, 0.2])
    assert mem.nbytes > 0


def test_exposure_count_clock_and_age():
    m = Bank()

    def step(t):
        return m.push(t, [11], [10], one(t % 2), np.ones(1, np.float32))

    for i in range(8):
        q = step(i)
    assert len(m.history) == 5 and q[0, -1] == 1
    np.testing.assert_allclose(q[0, 10:12], [0.4, 0.6])
    for t in [7, 6]:
        with pytest.raises(ValueError):
            step(t)
    new = step(14)
    assert len(m.history) == 1
    np.testing.assert_allclose(new[0, 10:12], [1, 0])
    with pytest.raises(ValueError):
        m.push(15, [1, 1], [0, 0], one(3, 2), np.ones(2, np.float32))


def test_range_disagreement_and_sky_cannot_create_temporal_evidence():
    g = np.array([[0, 0, 0], [35, 0, 0]])
    state = FlightState((0, 0, 40))
    p = np.zeros((2, 7, 96, 96), np.float32)
    p[:, 3] = 1
    sub = np.zeros((2, 4, 96, 96), np.float32)
    sub[:, 2] = 1
    d = np.full((2, 96, 96), 40, np.float32)
    full = np.ones_like(d)
    valid, quality = sample(state, g, p, d, full, full, sub, full)
    assert quality[0] > 0.9 and quality.max() <= 1
    np.testing.assert_allclose(valid[0, [3, 7, 9]], 1)
    _, behind = sample(state, g, p, d * 0.1, full, full, sub, full)
    assert behind.max() < 0.001
    p[:, 3] = 0
    p[:, 6] = 1
    _, sky = sample(state, g, p, d, full, full, sub, full)
    assert not sky.any()


def test_unseen_frames_cannot_be_reconstructed_from_stored_posterior():
    m = Bank()
    m.push(1, [10], [30], one(2), np.ones(1, np.float32))
    x = m.push(2, [13], [30], one(5), np.zeros(1, np.float32))
    assert not x.any()
    with pytest.raises(ValueError):
        m.push(3, [13], [30], one(5), np.array([1.01]))
