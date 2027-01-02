"""Component support must never manufacture a height or a new observation."""

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("PIL")

from bevflight.model import Grid, Land
from bevflight.vision.topology import TopologyGuide, connected_trust, prior_map, roof_adjustment
from bevflight.zurich import IDS, INDEX


def test_channel_must_be_supported_beyond_a_single_crossing():
    f = np.zeros((22, 22), np.float32)
    f[2:20, 4] = f[2:20, 12] = 0.65
    p = np.zeros_like(f)
    p[12, 4] = 1
    p[2:20, 12] = 0.7
    v = connected_trust(f, p, channel=True)
    assert np.max(v[:, 4]) == 0
    assert np.min(v[2:20, 12]) == 1
    assert not np.any(v[f == 0])
    p[9, 12] = 0
    assert connected_trust(f, p, channel=True)[9, 12] == 1
    with pytest.raises(ValueError):
        connected_trust(f[:4], p, channel=True)
    p[1, 1] = np.nan
    with pytest.raises(ValueError):
        connected_trust(f, p, channel=False)


def test_component_is_evaluated_on_whole_tile_before_crop():
    class RGB:
        digest = "a"

        def probability(self, key, crop, kind):
            return np.zeros(((crop[3] - crop[1]) // 5, (crop[2] - crop[0]) // 5), np.float32)

    class Cover:
        digest = "b"

        def read(self, key, crop):
            assert crop == (0, 0, 1000, 1000)
            q = np.zeros((200, 200, 7), np.float32)
            q[40:70, 50, 1] = 1
            return q

    class Model:
        digest = "c"

        def __call__(self, cover):
            p = np.zeros((200, 200, 3), np.float32)
            p[40:60, 50, 2] = 1
            p[..., 0] = 1 - p[..., 2]
            return p

    guide = TopologyGuide(RGB(), Cover(), Model())
    whole = guide.probability("demo", (0, 0, 1000, 1000), Land.WATER)
    small = guide.probability("demo", (225, 300, 280, 360), Land.WATER)
    np.testing.assert_array_equal(whole[60:72, 45:56], small)
    assert small[0, 5] > 0.4 and small[0, 0] == 0
    with pytest.raises(ValueError):
        guide.probability("demo", (3, 0, 1000, 1000), Land.WATER)
    assert not guide.probability("demo", (0, 0, 1000, 1000), Land.TREE).any()


def test_roof_odds_need_measured_relief_adjacent_tops_and_a_nonzero_visual_score():
    grid = Grid(12, 12)
    j, i = np.indices(grid.shape)
    z = np.zeros(grid.shape)
    z[3:7, 3:7] = 10
    z[9, 9] = 20
    z = z.ravel()
    orig = z.copy()
    j, i = j.ravel(), i.ravel()
    key = np.arange(z.size)
    p = np.full((len(j), len(IDS)), 1 / len(IDS), np.float32)
    col = INDEX[int(Land.BUILDING)]
    zero = 4 * 12 + 4
    p[zero, :] = 1 / (len(IDS) - 1)
    p[zero, col] = 0
    view = np.ones(len(j))
    view[5 * 12 + 5] = 0
    after = roof_adjustment(grid, i, j, z, key, p, view)
    assert after[zero, col] == 0
    np.testing.assert_allclose(after.sum(1), 1, atol=1e-6)
    assert after[4 * 12 + 5, col] > p[4 * 12 + 5, col]
    for n in (0, 5 * 12 + 5, 9 * 12 + 9):
        np.testing.assert_allclose(after[n], p[n])
    np.testing.assert_array_equal(z, orig)
    assert prior_map(Land.TREE, p, None) is p
