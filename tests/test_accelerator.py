"""The optional C extension must preserve the NumPy reference geometry."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from bevflight import planner
from bevflight.costs import CostVolume
from bevflight.mapping import Observation, WorldMap
from bevflight.model import FlightState, Grid, Limits
from bevflight.vision.camera import intersect, rig

native = pytest.importorskip("_bevflight_rays")


@pytest.mark.parametrize("yaw", [0.0, np.pi / 4, 0.971, -np.pi / 2])
def test_native_camera_agrees_at_ties_and_occlusions(yaw):
    rng = np.random.default_rng(88)
    grid = Grid(38, 29, 5.0, -2.5, 2.5)
    top = rng.uniform(-2, 32, grid.shape)
    top[rng.random(top.shape) < 0.2] = -np.inf
    for state in (
        FlightState((55.0, 70.0, 30.0), yaw=yaw),
        FlightState((67.5, 72.5, 41.0), yaw=yaw, pitch=0.08, roll=0.16),
    ):
        for camera in rig(state, 97, 65):
            rays = camera.rays().reshape(-1, 3)
            args = (grid, camera.origin, rays, top, 140.0)
            for a, b in zip(intersect(*args), intersect(*args, native=False), strict=True):
                np.testing.assert_array_equal(a, b)


def test_virtual_bounds_match_reference(monkeypatch):
    rng = np.random.default_rng(9091)
    for k in range(18):
        g = Grid(28, 19, 5.0, 2.5, -2.5)
        m = WorldMap(g)
        z = rng.uniform(0, 30, size=g.shape)
        m.update(Observation(rng.random(g.shape) < 0.7, z, z, np.zeros(g.shape, int)), 0.0)
        obs = rng.random(g.shape) < 0.12
        lim = replace(Limits(), radius=[0.0, 1.0, 2.5][k % 3])
        v = CostVolume(m, lim, extra_exclusion=obs)
        goal = (rng.integers(1, 27) * 5.0 + [0.0, 2.5][k % 2], rng.integers(1, 17) * 5.0, 35.0)
        mask = rng.random(g.shape) < 0.32
        seed = np.where(mask, rng.uniform(0, 100, g.shape), np.inf)

        def run(v=v, mask=mask, seed=seed, goal=goal):
            return (
                planner._tail_heights(v, mask, goal),
                planner.reverse_dijkstra(v, seed, 5),
                planner.optimistic_tail(v, *v.grid.index(*goal[:2])),
            )

        actual = run()
        with monkeypatch.context() as patch:
            patch.setattr(planner, "_fast", None)
            expected = run()
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_invalid_buffers_fail_before_cast():
    with pytest.raises(ValueError):
        native.distances(b"123", b"", b"")
    with pytest.raises(ValueError):
        native.cast(b"", b"", 200, 100, 0, 0, 0, 0, 5, 0, 0, 0, 150, 1.0e-8)


@pytest.mark.parametrize("seed", [5, 32, 127])
def test_altitude_field_matches_fallback_including_vertical_and_diagonal_edges(seed, monkeypatch):
    grid = Grid(11, 17, 5)
    rng = np.random.default_rng(seed)
    elevation = rng.uniform(2, 48, grid.shape)
    m = WorldMap(grid)
    m.update(
        Observation(
            rng.random(grid.shape) > 0.15,
            np.zeros(grid.shape),
            elevation,
            np.zeros(grid.shape, int),
        ),
        0.0,
    )
    v = CostVolume(m, Limits(z_min=5, z_max=40))
    ends = np.full(v.extra.shape, np.inf)
    accepted = (rng.random(v.extra.shape) < 0.013) & v.free
    ends[accepted] = rng.random(accepted.sum())
    assert hasattr(native, "layer_distances")
    computed = planner.altitude_bound(v, ends)
    monkeypatch.setattr(planner, "_fast", None)
    np.testing.assert_allclose(computed, planner.altitude_bound(v, ends), rtol=1e-12)
    assert np.isfinite(computed).sum() > accepted.sum()
    assert np.all(np.isinf(computed[~v.free]))


def test_native_rejects_invalid_altitude_dimensions():
    with pytest.raises(ValueError):
        native.layer_distances(b"", b"", b"", b"", b"", -5, 100)
    with pytest.raises(ValueError):
        native.layer_distances(b"", b"", b"", b"", b"", 2**30, 2**30)
