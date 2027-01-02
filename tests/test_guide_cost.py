"""Check the optional guide against a separate direction-state Dijkstra."""

from heapq import heappop, heappush
from math import hypot, inf, pi

import numpy as np
import pytest

pytest.importorskip("PIL")
from bevflight.costs import DIRECTIONS
from bevflight.model import Grid
from bevflight.vision.chart import CorridorGuide, LinkCost, _path, link_costs


def charge(a, b, old, new, unit, turn):
    u, v = a
    x, y = b
    change = min(abs(new - old), 8 - abs(new - old))
    return 0.5 * hypot(x - u, y - v) * (unit[v, u] + unit[y, x]) + turn * change**2


def brute(unit, start, end, initial, turn):
    queue = [(0.0, start, initial)]
    seen = set()
    while queue:
        cost, p, h = heappop(queue)
        if (p, h) in seen:
            continue
        if p == end:
            return cost
        seen.add((p, h))
        for i, (dx, dy) in enumerate(DIRECTIONS):
            q = p[0] + dx, p[1] + dy
            if 0 <= q[0] < unit.shape[1] and 0 <= q[1] < unit.shape[0]:
                heappush(queue, (cost + charge(p, q, h, i, unit, turn), q, i))
    raise AssertionError("a finite field must be connected")


@pytest.mark.parametrize("turn", [0.0, 0.05, 1.0, 2.1])
def test_cost_against_complete_shortest_path(turn):
    rng = np.random.default_rng(920)
    for initial in range(8):
        unit = rng.uniform(1, 5, size=(9, 7))
        start, end = (0, 2), (6, 8)
        path = _path(unit, start, end, yaw=initial * pi / 4, turn=turn)
        assert tuple(path[0]) == start and tuple(path[-1]) == end
        cost = 0.0
        heading = initial
        for p, q in zip(path[:-1], path[1:], strict=True):
            d = DIRECTIONS.index(tuple(q - p))
            cost += charge(p, q, heading, d, unit, turn)
            heading = d
        assert cost == pytest.approx(brute(unit, start, end, initial, turn), abs=1.0e-9)


def test_no_accidental_heading_reset_on_equal_travel_cost():
    unit = np.ones((3, 8))
    east = _path(unit, (0, 0), (7, 2), yaw=0.0, turn=0.5)
    diagonal = _path(unit, (0, 0), (7, 2), yaw=pi / 4, turn=0.5)
    assert tuple(east[1]) == (1, 0)
    assert tuple(diagonal[1]) == (1, 1)
    assert np.array_equal(_path(unit, (2, 0), (2, 0), turn=1), [[2, 0]])


def test_no_policy_leaks_between_runs():
    g = Grid(7, 5)
    with link_costs(5, 1):
        a = CorridorGuide(g, None)
        with pytest.raises(ValueError, match="invalid guidance"), link_costs(10, 2):
            CorridorGuide(g, None, np.ones((6, 6)))
        b = CorridorGuide(g, None)
    assert a.cost == b.cost == LinkCost(5.0, 1.0)
    assert CorridorGuide(g, None).cost == LinkCost()
    for bad in (-1, inf, np.nan):
        with pytest.raises(ValueError):
            LinkCost(bad, 0)
        with pytest.raises(ValueError):
            LinkCost(3, bad)


def test_local_verifier_does_not_promote_predictions_to_observations():
    pytest.importorskip("cv2")
    from types import SimpleNamespace

    from bevflight.mission import Rule
    from bevflight.model import Land

    g = Grid(27, 13, cell=5.0)
    known = np.zeros(g.shape, bool)
    known[:, :12] = True
    probabilities = np.zeros((*g.shape, 18), np.float32)
    probabilities[6, 2:11, int(Land.WATER)] = 0.74
    saved = known.copy(), probabilities.copy()
    request = Rule(Land.WATER, "follow", 1.0)
    state = SimpleNamespace(position=(*g.centre(2, 6), 60), yaw=0.0)
    obs = SimpleNamespace(known=known, probs=probabilities)
    goal = (*g.centre(25, 6), 60)
    with link_costs(oblique=True):
        with pytest.raises(ValueError, match="aerial prior"):
            CorridorGuide(g, request, posterior=np.zeros(g.shape))
        guide = CorridorGuide(g, request)
    price, terminal = guide.prices(obs, state, goal, 8.0)
    assert np.isfinite(price).all() and np.isfinite(terminal).all()
    assert price[6, 8] < price[0, 8]
    assert np.array_equal(known, saved[0]) and np.array_equal(probabilities, saved[1])
    # Even very confident but invisible labels must have no effect.
    probabilities[:, 14:, int(Land.WATER)] = 1.0
    again, _ = guide.prices(obs, state, goal, 8.0)
    np.testing.assert_array_equal(price, again)
