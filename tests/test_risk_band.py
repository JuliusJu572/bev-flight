"""Agreement between A*, the continuous track scorer and the band replay."""

from dataclasses import replace

import numpy as np
import pytest

from bevflight.costs import CostVolume, Weights, distance_field, point_distances
from bevflight.geometry import min_gap
from bevflight.mapping import Observation, WorldMap
from bevflight.mission import Mission
from bevflight.model import Grid, Land, Limits
from bevflight.simulation import pack_band


def world(grid, z):
    m = WorldMap(grid)
    m.update(
        Observation(
            np.ones(grid.shape, bool),
            np.zeros(grid.shape),
            z,
            np.full(grid.shape, Land.OTHER),
        ),
        0.0,
    )
    return m


@pytest.mark.parametrize("radius", [0.0, 1.0, 2.8])
def test_diagnostics_agree_at_cell_centres_and_between_them(radius):
    grid = Grid(9, 6, 5, 82.5, 145.5)
    rng = np.random.default_rng(120)
    heights = rng.uniform(0, 23, grid.shape)
    m = world(grid, heights)
    x, y = grid.axes()
    levels = np.array([12.0, 20.0, 25.0, 33.0])
    reference = distance_field(m, levels, 5, radius)
    p = np.array([(px, py, pz) for pz in levels for py in y for px in x])
    d = point_distances(grid, heights, p, radius=radius, span=5)
    np.testing.assert_allclose(d.reshape(reference.shape), reference, atol=1e-6)
    p += rng.uniform(-1.9, 1.9, p.shape)
    # Independent all-pairs calculation to the closed, extended square solids.
    dx = np.maximum(np.abs(p[:, 0, None, None] - x[None, None, :]) - 2.5 - radius, 0.0)
    dy = np.maximum(np.abs(p[:, 1, None, None] - y[None, :, None]) - 2.5 - radius, 0.0)
    dz = np.maximum(p[:, 2, None, None] - heights, 0)
    expected = np.sqrt(dx**2 + dy**2 + dz**2).min(axis=(1, 2))
    np.testing.assert_allclose(
        point_distances(grid, heights, p, radius=radius, span=5), expected.clip(max=5)
    )


def test_price_and_replay_at_4_9_m_with_a_known_ban():
    g = Grid(7, 3)
    z = np.zeros(g.shape)
    z[1, 3] = 15.1
    m = world(g, z)
    limits = Limits(z_min=20, z_max=20)
    v = CostVolume(m, limits)
    assert v.free[0, 1, 3]
    assert v.extra[0, 1, 3] == pytest.approx(0.00034)
    assert v.extra[0, 1, 2] == 0
    replay = np.frombuffer(pack_band(m, 20, 1, 5), np.uint8).reshape(g.shape)
    assert 1 <= replay[1, 3] <= 254
    assert replay[1, 2] == 0
    disabled = CostVolume(m, limits, replace(Weights(), proximity=0))
    assert disabled.extra.max() == 0
    np.testing.assert_array_equal(v.free, disabled.free)
    fenced = CostVolume(m, limits, mission=Mission(roof_cells=(10,)))
    assert not fenced.free[0, 1, 3]
    hit = world(g, z)
    hit.top[1, 3] = 20.0
    assert np.frombuffer(pack_band(hit, 20, 1, 5), np.uint8)[10] == 255


def test_crossing_a_high_column_between_samples_is_a_collision():
    g = Grid(9, 3)
    z = np.zeros(g.shape)
    z[1, 4] = 21
    start, stop = (10, 5, 20), (30, 5, 20)
    assert np.all(point_distances(g, z, [start, stop], radius=1, span=5) == 5)
    assert min_gap(g, z, start, stop, 1) < 0
    assert not CostVolume(world(g, z), Limits()).envelope.clear(start, stop)
