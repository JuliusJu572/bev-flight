"""Stress full-circle registration at non-cardinal bearings and image seams."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("PIL")

from bevflight.mapping import Observation, Posterior
from bevflight.model import FlightState, Grid, Land
from bevflight.vision.inspection import InspectionHistory
from bevflight.vision.wide import CHANNELS, HEIGHT, SIDE, WIDTH, WideInspector, cameras, features


def inputs():
    grid = Grid(180, 140)
    state = FlightState((427.5, 330.0, 69.0), yaw=-0.67, pitch=0.16, roll=-0.08)
    views = np.random.default_rng(29).integers(0, 256, (3, HEIGHT, WIDTH, 3), np.uint8)
    j, i = np.mgrid[45:86, 63:116]
    z = 10.0 + 5 * (j > 59) + 2 * np.cos(i)
    return grid, state, views, i.ravel(), j.ravel(), z.ravel()


def test_rig_uses_three_distinct_bearings_and_is_stabilised():
    _, state, *_ = inputs()
    right, mid, left = cameras(state)
    for cam in (right, mid, left):
        assert cam.rotation[2, 2] == pytest.approx(-np.sin(np.deg2rad(40)))
        np.testing.assert_allclose(cam.rotation @ cam.rotation.T, np.eye(3), atol=1e-12)
    directions = np.array([q.rotation[2, :2] for q in (right, mid, left)])
    np.testing.assert_allclose(directions.sum(0), 0, atol=1e-12)
    for a, b in zip(cameras(state), cameras(replace(state, pitch=0, roll=0)), strict=True):
        np.testing.assert_array_equal(a.rotation, b.rotation)


def test_alignment_survives_moved_tile_origin_and_outside_rows():
    g, s, views, x, y, z = inputs()
    a, ids, idx = features(g, s, views, x, y, z)
    assert a.shape == (CHANNELS, SIDE, SIDE) and np.isfinite(a).all()
    assert len(ids) == len(x)
    assert (a[13, idx[0], idx[1]] >= 0.5).mean() > 0.92
    assert int(a[21].sum()) == len(ids)
    q = replace(g, x0=550, y0=-225)
    r = replace(s, position=(s.position[0] + 550, s.position[1] - 225, s.position[2] + 65))
    b, j, _ = features(q, r, views, x, y, z + 65)
    np.testing.assert_array_equal(ids, j)
    np.testing.assert_allclose(a, b, atol=0.00002)
    with pytest.raises(ValueError):
        features(g, s, views, x[:5], y[:5], z[:3])
    with pytest.raises(ValueError):
        features(g, s, views, x, y, np.full_like(z, np.nan))
    with pytest.raises(ValueError):
        features(g, s, views, [1, 1], [1, 1], [2, 3])
    empty, i, _ = features(g, s, views, np.array([1]), np.array([1]), np.array([4.0]))
    assert not len(i) and not empty.any()


def test_native_masked_statistics_agree_with_python_across_seams():
    pytest.importorskip("_bevflight_texture")
    args = inputs()
    slow, i, _ = features(*args, native=False)
    fast, j, _ = features(*args, native=True)
    np.testing.assert_array_equal(i, j)
    np.testing.assert_allclose(slow, fast, atol=2e-5)


def test_verification_cannot_change_occupied_or_known_space():
    g, s, views, x, y, z = inputs()

    class AllWater:
        def run(self, output, feed):
            assert feed["features"].shape == (1, CHANNELS, SIDE, SIDE)
            raw = np.zeros((1, 6, SIDE, SIDE), np.float32)
            raw[:, 3] = 15
            return (raw,)

    inspector = WideInspector.__new__(WideInspector)
    inspector.model = AllWater()
    inspector.native = False
    visible = np.zeros(g.shape, bool)
    visible[y, x] = True
    ceiling = np.zeros(g.shape)
    ceiling[y, x] = z
    p = np.zeros((*g.shape, len(Land)), np.float32)
    p[y, x, int(Land.BUILDING)] = 1.0
    stats = Posterior(ceiling, np.zeros_like(ceiling), visible.astype(int))
    frame = Observation(visible, ceiling - 1, ceiling, p, posterior=stats)
    voter = InspectionHistory(inspector)
    new = voter.mix(g, s, 0, cameras(s), views, frame)
    assert new.top is frame.top and new.ground is frame.ground
    assert new.posterior is stats and new.visible is frame.visible
    assert not new.semantic[~visible].any()
    assert new.semantic[..., Land.WATER].max() > 0.75
    assert not frame.semantic[..., Land.WATER].any()
    np.testing.assert_allclose(new.semantic[visible].sum(-1), 1.0, atol=1.0e-6)


def test_rotated_200_by_100_by_100_scan_fits_even_at_corners():
    g, s, views, *_ = inputs()
    a, b = g.axes()
    dx = a[None, :] - s.position[0]
    dy = b[:, None] - s.position[1]
    for yaw in np.deg2rad([0, 33.7, 55, 90, 146.3, 180, 213.7, 270, 326.3]):
        along = np.cos(yaw) * dx + np.sin(yaw) * dy
        across = np.cos(yaw) * dy - np.sin(yaw) * dx
        y, x = np.nonzero((along >= -100) & (along <= 200) & (abs(across) <= 100))
        _, ids, idx = features(g, replace(s, yaw=yaw), views, x, y, np.full(len(x), 12.0))
        assert np.array_equal(ids, np.arange(len(x)))
        assert len(np.unique(idx[0] * SIDE + idx[1])) == len(x)
