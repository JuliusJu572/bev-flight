import numpy as np
import pytest

from bevflight import Grid, Land
from bevflight.mapping import Observation, WorldMap
from bevflight.memory import MapMemory


def frame(g, mask, top, cls=Land.GRASS):
    return Observation(
        mask, np.zeros(g.shape), np.broadcast_to(top, g.shape), np.full(g.shape, int(cls))
    )


def test_visible_only_and_height_conventions():
    g = Grid(6, 4, x0=-15, y0=20)
    assert g.index(*g.centre(4, 2)) == (4, 2)
    m = WorldMap(g)
    mask = np.eye(4, 6, dtype=bool)
    top = np.where(mask, 7.0, np.nan)
    delta = m.update(frame(g, mask, top), 0.0)
    assert delta.new.sum() == 4
    assert not delta.changed.any()
    assert np.isnan(m.top[~mask]).all()
    assert m.agl((-15, 20, 40)) == 40
    assert m.agl((-10, 20, 40)) is None
    m.update(frame(g, ~mask, 2.0), 1.0)
    assert np.array_equal(m.visible, ~mask)
    assert m.known.all()
    assert np.all(m.last_seen[mask] == 0.0)


def test_soft_fusion_and_atomic_validation():
    g = Grid(2, 2)
    m = WorldMap(g)
    all_cells = np.ones(g.shape, bool)
    m.update(frame(g, all_cells, 10, Land.TREE), 0)
    p = np.zeros((*g.shape, len(Land)))
    p[:, :, Land.ROAD] = 1.0
    f = Observation(all_cells, np.ones(g.shape), np.full(g.shape, 16.0), p, np.full(g.shape, 0.5))
    delta = m.update(f, 1.0)
    assert np.allclose(m.top, 12.0)
    assert np.allclose(m.probs[:, :, Land.TREE], 2 / 3)
    assert not delta.new.any() and delta.changed.all()
    for bad in (frame(g, all_cells, -2.0), Observation(all_cells, f.ground, f.top, p * 0.5)):
        with pytest.raises(ValueError):
            m.update(bad, 2.0)
        assert np.allclose(m.top, 12.0) and m.time == 1.0
    with pytest.raises(ValueError):
        m.update(f, 0.5)


@pytest.mark.parametrize("factor", [4, 6])
def test_compression_preserves_unknowns_and_remeasurement(factor):
    g = Grid(39, 29)
    rng = np.random.default_rng(17)
    valid = rng.random(g.shape) > 0.2
    valid[0, 0] = True
    storage = MapMemory(g, keep=12.0, factor=factor)
    frame0 = frame(g, valid, rng.uniform(1, 25, size=g.shape))
    dense, _ = storage.ingest(frame0, 0.0, (185.0, 130.0, 30.0))
    coarse = storage.snapshot()
    assert storage.nbytes < valid.sum() * storage.fine.dtype.itemsize * 0.5
    np.testing.assert_array_equal(coarse.known, valid)
    assert np.all(coarse.top[valid] >= dense.top[valid] - 1e-7)
    assert np.allclose(coarse.probs[valid].sum(1), 1.0)
    assert coarse.approx[0, 0]
    revisit = np.zeros_like(valid)
    revisit[0, 0] = True
    restored, delta = storage.ingest(frame(g, revisit, 2.0, Land.ROAD), 1.0, (0.0, 0.0, 30.0))
    assert not delta.new.any()
    assert restored.top[0, 0] == 2.0
    assert restored.labels[0, 0] == Land.ROAD
    assert not restored.approx[0, 0]
    assert np.isnan(restored.top[~valid]).all()


def test_empty_scan_and_partial_edge_block():
    g = Grid(9, 9)
    storage = MapMemory(g, keep=0.0, factor=8)
    empty = np.zeros(g.shape, bool)
    storage.ingest(frame(g, empty, np.nan), 0.0, (0.0, 0.0, 20.0))
    assert storage.nbytes == 0
    valid = empty.copy()
    valid[7, 7] = valid[8, 8] = True
    storage.ingest(frame(g, valid, 4.0), 1.0, (100.0, 100.0, 10.0))
    np.testing.assert_array_equal(storage.snapshot().known, valid)
