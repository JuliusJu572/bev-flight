"""No semantic extrapolation can change the local safety map."""

import numpy as np
import pytest

from bevflight.mapping import WorldMap
from bevflight.mission import Rule
from bevflight.model import FlightState, Grid, Land
from bevflight.vision.continuation import ContinuationGuide, guidance, projection


def row():
    p = np.zeros((51, 61), np.float32)
    p[25, 9:24] = 0.85
    return p, p > 0


def test_directional_support_needs_a_measured_stretch_and_expires():
    pytest.importorskip("cv2")
    p, k = row()
    single = np.zeros_like(p)
    single[25, 23] = 1
    assert not projection(single, k, 5).any()
    u = projection(p, k, 5)
    assert not u[k].any()
    assert u[25, 24] > u[25, 30] > u[25, 35] > 0
    assert not u[:, 36:].any()
    assert u[15, 23] == 0
    assert not u[:, -8:].any()
    # A weaker observation cannot give the continuation a larger bonus.
    assert (projection(0.6 * p, k, 5) <= u).all()
    with pytest.raises(ValueError):
        projection(p, k, 10)


def test_invisible_classes_never_seed_a_vote_or_change_an_observation():
    pytest.importorskip("cv2")
    p, k = row()
    rule = Rule(Land.ROAD, "follow", weight=3.2)
    k[:, :23] = True
    k[25, 31] = True
    a = guidance(k, p, rule, 5)
    b = guidance(k, np.where(k, p, np.nan), rule, 5)
    assert np.array_equal(a, b)
    base = guidance(k, p, rule, 5, extrapolate=False)
    assert a[25, 30] > base[25, 30] and a[25, 30] < a[25, 12]
    assert np.array_equal(a[k], base[k])
    assert np.array_equal(a, guidance(k, p, Rule(Land.WATER, "follow", weight=3.2), 5))


def test_guide_cannot_mark_frontiers_safe_or_keep_old_goal_branch():
    pytest.importorskip("cv2")
    p, known = row()
    g = Grid(61, 51, 5, 2.5, 2.5)
    rule = Rule(Land.WATER, "follow", weight=3)
    m = WorldMap(g)
    m.weight[known] = 1
    m.probs[..., int(rule.kind)] = p
    m.top[known] = 29
    before = {key: a.copy() for key, a in vars(m).items() if isinstance(a, np.ndarray)}
    flight = FlightState((*g.centre(12, 25), 35), (7, 0, 0), 0)
    guide = ContinuationGuide(g, rule)
    target = (*g.centre(54, 32), 35)
    new = (*g.centre(39, 17), 40)
    for _ in range(2):
        for grid in guide.prices(m, flight, target, 8):
            assert grid.shape == g.shape and np.isfinite(grid).all() and grid.min() >= 0
    price = guide.prices(m, flight, new, 8)
    fresh = ContinuationGuide(g, rule).prices(m, flight, new, 8)
    np.testing.assert_array_equal(price, fresh)
    for key, a in before.items():
        np.testing.assert_array_equal(a, getattr(m, key))
    assert not m.known[25, 28] and np.isinf(m.free_above[25, 28])
    assert guide.posterior is None and guide.calls == 3
