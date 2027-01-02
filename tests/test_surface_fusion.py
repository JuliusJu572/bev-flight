"""Regression tests for coupling depth and typed posteriors."""

import numpy as np
import pytest

from bevflight.vision.surface_fusion import couple


def inputs():
    n = 5
    scores = np.tile(np.array([0.35, 0.50, 0.10, 0.05], np.float32)[:, None, None], (1, 1, n))
    wet = np.full((1, n), 0.61, np.float32)
    broad = np.tile(
        np.array([0.05, 0.1, 0.15, 0.50, 0.15, 0.04, 0.01], np.float32)[:, None, None], (1, 1, n)
    )
    cols = np.tile(np.array([0.03, 0.90, 0.02, 0.05, 5.0], np.float32)[None, None], (1, n, 1))
    depth = np.full((1, n), 55.0, np.float32)
    seen = np.ones((1, n), bool)
    return scores, wet, broad, cols, depth, seen


def test_column_can_disagree_with_water_type_but_only_on_same_observed_sheet():
    q, wet, broad, cols, d, seen = inputs()
    seen[0, 1] = False
    cols[0, 2, 3] = 40
    cols[0, 3, 4] = 1
    d[0, 4] = 0
    p, m, image, mask = couple(q, wet, broad, cols, d, seen)
    np.testing.assert_array_equal(mask, [[1, 0, 0, 0, 0]])
    for before, after in ((q, p), (wet, m), (broad, image)):
        np.testing.assert_array_equal(before[..., 1:], after[..., 1:])
    for distribution in (p, image):
        np.testing.assert_allclose(distribution.sum(0), 1, atol=1e-6)
        assert np.isfinite(distribution).all() and distribution.min() >= 0
    assert p[1, 0, 0] < p[2, 0, 0] and q[1, 0, 0] > q[2, 0, 0]
    assert image[3, 0, 0] > broad[3, 0, 0] and m[0, 0] > wet[0, 0]
    np.testing.assert_allclose(image[1] / image[2], broad[1] / broad[2], rtol=1e-6)


def test_a_name_cannot_create_an_optical_water_ray_or_unnormalized_probability():
    q, wet, broad, cols, d, seen = inputs()
    broad[0] += broad[3]
    broad[3] = 0
    _, _, p, _ = couple(q, wet, broad, cols, d, seen)
    assert p[3].max() == 0
    cols[0, 0, 1] = 1.01
    with pytest.raises(ValueError, match="probability"):
        couple(q, wet, broad, cols, d, seen)
