import base64
from dataclasses import replace

import numpy as np
import pytest

from bevflight.mission import Rule
from bevflight.model import Grid, Land
from bevflight.vision.revisit import Accumulator, Strip, from_records

GRID = Grid(4, 3, 5, 12.5, 7.5)
RULE = Rule(Land.ROAD, "follow", 3.2, 14.0, buffer=10)


def record(t, visible, rows, filler=0):
    data = b"".join(bytes(r) + bytes([filler] * 5) for r in rows)
    return dict(time=t, visible=visible, evidence=base64.b64encode(data).decode("ascii"))


def test_records_invariant_to_height_cost_and_reference_overlays():
    # Repeated visits to the same cell disagree. Unknown and measured
    # negative evidence must remain distinguishable.
    road = [0, 0, 0, 0, 255, 0]
    tree = [0, 0, 255, 0, 0, 0]

    def logs(x):
        return [
            dict(record(1, [0, 1, 6, 6], [tree, road, tree], x), truth=x),
            record(2, [1, 1, 6, 6], [tree, tree], x),
            record(3, [6, 6], [tree], x),
        ]

    strip = from_records("city", GRID, logs(5))
    assert strip.digest == from_records("city", GRID, logs(177)).digest
    assert strip.nbytes == GRID.width * GRID.height * 7
    assert strip.counts[0, 1] == 2
    assert strip.posterior[0, 1, 4] == 128
    assert not strip.counts[2].any()
    assert not strip.posterior[2].any()
    p = strip.guide("city", GRID, RULE).posterior
    assert p[0, 1] > p[2, 0] > p[1, 2] == 0
    assert p[2, 0] == pytest.approx(1 / 6)
    assert strip.digest != replace(strip, tile="other").digest
    for tile, g in [("city", replace(GRID, x0=17.5)), ("other", GRID)]:
        with pytest.raises(ValueError):
            strip.guide(tile, g, RULE)
    with pytest.raises(ValueError):
        strip.guide("city", GRID, replace(RULE, effect="exclude"))


def test_trace_corruption_cannot_misregister_evidence():
    q = [255, 0, 0, 0, 0, 0]
    for intervals in [
        [0, 2],
        [-1, -1],
        [1, 0],
        [12, 12],
        [2, 2, 2, 2],
        [1.0, 1.0],
        [4],
        [5, 5, 0, 0],
    ]:
        with pytest.raises(ValueError):
            from_records("city", GRID, [record(1, intervals, [q])])
    sample = record(1, [0, 0], [q])
    with pytest.raises(ValueError):
        from_records("city", GRID, [sample, sample])
    with pytest.raises(ValueError):
        from_records("city", GRID, [record(1, [0, 0], [[0] * 6])])
    with pytest.raises(ValueError):
        from_records("city", GRID, [record(1, [0, 0], [[255] * 6])])
    with pytest.raises(ValueError):
        Strip("city", GRID, np.zeros(GRID.shape, np.uint8), np.ones((*GRID.shape, 6), np.uint8))


def test_average_does_not_sharpen_overlapping_windows_or_wrap_counts():
    acc = Accumulator("city", GRID)
    row = np.array([[0.1, 0, 0, 0.6, 0.3, 0]])
    for k in range(300):
        acc.add(k, [0], row)
    strip = acc.finish()
    assert strip.counts[0, 0] == 255
    np.testing.assert_allclose(strip.posterior[0, 0] / 255, row[0], atol=1 / 255)
    with pytest.raises(ValueError):
        acc.add(301, [1, 1], row.repeat(2, axis=0))
    with pytest.raises(ValueError):
        acc.add(302, [1], row * np.nan)
    with pytest.raises(ValueError):
        acc.add(1, [1], row)
