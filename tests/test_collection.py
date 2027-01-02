"""Sampling never mixes training and evaluation or crosses a timestamp twice."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PIL")

from bevflight.collection import EXTRA, LENGTHS, Pose, fingerprint, sortie, training_tiles, windows
from bevflight.model import FlightState, Grid
from bevflight.zurich import BLIND, HELD, TRAIN
from bevflight.zurich_splits import EXTENT, RESERVE


def test_collection_isolates_new_training_data():
    assert len(training_tiles(EXTRA)) == 19
    for banned in (*HELD, *BLIND, *RESERVE, *EXTENT, *TRAIN, "../unknown"):
        with pytest.raises(ValueError, match="training"):
            training_tiles((banned,))
    with pytest.raises(ValueError):
        training_tiles((EXTRA[2], EXTRA[2]))
    with pytest.raises(ValueError):
        sortie(None, HELD[0], 1, None)


def test_collection_spans_heights_and_speeds_with_a_fixed_seed():
    scene = SimpleNamespace(
        grid=Grid(200, 200, 5, 2.5, 2.5), ground=np.zeros((200, 200)), top=np.ones((200, 200))
    )
    routes = [
        sortie(scene, tile, i, np.random.default_rng(i))
        for i, tile in enumerate(training_tiles(EXTRA))
    ]
    assert len({r.start[2] for r in routes}) == 5
    assert len({r.speed for r in routes}) == 3
    assert routes[0] == sortie(scene, TRAIN[0], 0, np.random.default_rng(0))
    for route in routes:
        for p in (route.start, route.end):
            assert all(120 <= k < 880 for k in p[:2])
            assert route.band[0] <= p[2] <= route.band[1]


def test_nonoverlapping_windows_and_angle_wrap():
    times = [
        Pose(t, FlightState((t, 0, 40), yaw=3.14 if t < 10 else -3.14 if t < 24 else -1.6), "")
        for t in range(40)
    ]
    cuts = windows(times)
    assert tuple(map(len, cuts)) == LENGTHS
    assert len({r.time for cut in cuts for r in cut}) == 15
    assert cuts[0][0].time == 0 and cuts[2][-1].time == 39
    assert {23, 24} <= {r.time for r in cuts[1]}
    with pytest.raises(ValueError, match="disjoint"):
        windows(times[:14])
    with pytest.raises(ValueError, match="timestamps"):
        windows([*times, times[-1]])


def test_rendered_pair_receipt_detects_either_input_changing():
    rgb = np.arange(120, dtype=np.uint8).reshape(2, 4, 5, 3)
    h = np.array([4.2, 45.2], dtype=np.float32)
    initial = fingerprint(rgb, h)
    assert initial == fingerprint(rgb.copy(), h.copy())
    assert initial != fingerprint(rgb[::-1], h)
    assert initial != fingerprint(rgb, h[::-1])
