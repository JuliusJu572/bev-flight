"""Check the independent patrol guide without rendering or reading regional labels."""

import hashlib

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.model import FlightState, Grid
from bevflight.vision.terrain_route import guide_line, quantize, read_surface, terrain_cost


def test_tile_crossing_uses_source_datum_and_preserves_unobserved(tmp_path):
    pytest.importorskip("cv2")
    meta = {}
    datums = {}
    for n, k in enumerate(("2677-1250", "2678-1250", "2677-1251", "2678-1251")):
        src = tmp_path / k
        src.mkdir()
        path = src / "returns.npz"
        top = np.full((200, 200), 32.2 + n)
        hits = np.full((200, 200), 300, np.int32)
        if n == 3:
            top[0, 0], hits[0, 0] = np.nan, 0
        np.savez(path, top=top, hits=hits)
        meta[k] = {"range_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        datums[k] = 411.2 + n * 2.5
    r = read_surface(tmp_path, meta, "2677-1250+2", (995, 995, 1005, 1005), datums)
    assert r.surface_dm.tolist() == [[322, 357], [392, 0]]
    assert r.count.tolist() == [[255, 255], [255, 0]]
    assert r.nbytes == 12
    path.write_bytes(b"wrong tile")
    with pytest.raises(ValueError, match="changed"):
        read_surface(tmp_path, meta, "2677-1250+2", (995, 995, 1005, 1005), datums)


def test_missing_returns_have_a_cost_and_cannot_carry_an_obstacle():
    pytest.importorskip("cv2")
    z = np.asarray([[22.0, 39.0, 42.0, np.nan, 22.0]])
    hits = np.asarray([[12, 12, 8, 0, 1]])
    r = quantize(z, hits)
    mask = np.zeros_like(z, bool)
    q = terrain_cost(r, (20, 40), mask)
    assert q[0, 0] < q[0, 3] < q[0, 2]
    assert q[0, 1] < q[0, 2] and np.isfinite(q).all()
    mask[0, 3] = True
    assert terrain_cost(r, (20, 40), mask)[0, 3] > q[0, 2]
    with pytest.raises(ValueError, match="unknown return"):
        quantize(np.nan_to_num(z), hits)
    with pytest.raises(ValueError, match="overflow"):
        quantize(z, hits, 5000)


def test_high_route_can_cross_a_wall_that_diverts_the_low_course():
    pytest.importorskip("cv2")
    grid = Grid(60, 31, 5, 2.5, 2.5)
    z = np.zeros(grid.shape)
    z[8:25, 27:32] = 39
    readings = quantize(z, np.full(grid.shape, 16, np.int16))
    mask = np.zeros(grid.shape, bool)
    paths = []
    for h in (30, 55):
        start = FlightState((12.5, 77.5, h))
        line = guide_line(
            grid, start, (287.5, 77.5, h), vehicle_limits((h, h), 12), mask, readings
        )
        paths.append(np.array([z[y, x] for x, y in (grid.index(*xy) for xy in line.points)]))
    assert not paths[0].any()
    assert paths[1].max() == 39
    assert not mask.any()
