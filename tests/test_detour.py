"""A collapsed guide can avoid known contacts without claiming free space."""

from __future__ import annotations

from heapq import heappop, heappush
from math import hypot, inf

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.costs import DIRECTIONS
from bevflight.geometry import Envelope
from bevflight.model import FlightState, Grid
from bevflight.vision.course import amount
from bevflight.vision.detour import conflicts, constrained, repair
from bevflight.vision.terrain_route import Readings


def brute(g, legal, cost, start, end, head, turn):
    # Independent reference. Use the simulator's closed slabs on every
    # edge instead of manipulating a Boolean diagonal mask.
    z = 20
    envelope = Envelope(g, np.where(legal, 0, inf), vehicle_limits((20, 20), 8))
    queue = [(0.0, start, head)]
    seen = set()
    while queue:
        d, cell, h = heappop(queue)
        if (cell, h) in seen:
            continue
        seen.add((cell, h))
        if cell == end:
            return d
        for j, (dx, dy) in enumerate(DIRECTIONS):
            i, k = cell
            x, y = i + dx, k + dy
            if not g.contains(x, y) or not envelope.clear(
                (*g.centre(i, k), z), (*g.centre(x, y), z)
            ):
                continue
            rot = (h - j + 4) % 8 - 4
            delta = hypot(dx, dy) * 0.5 * (cost[y, x] + cost[k, i]) + turn * rot * rot
            heappush(queue, (float(d + delta), (x, y), j))
    return None


def test_exact_direction_price_against_full_slab_search():
    rng = np.random.default_rng(31)
    g = Grid(8, 7, 5, 2.5, 2.5)
    first, last = (1, 2), (6, 5)
    solved = failed = 0
    for head in range(8):
        turn = 1.2 + head / 4
        for _ in range(3):
            cost = rng.uniform(1, 10, g.shape)
            free = rng.random(g.shape) > 0.26
            free[2, 1] = free[5, 6] = True
            q = constrained(cost, free, first, last, head * np.pi / 4, turn)
            expected = brute(g, free, cost, first, last, head, turn)
            if expected is None:
                assert q is None
                failed += 1
            else:
                assert q is not None
                assert q.price == pytest.approx(expected)
                assert q.price == pytest.approx(amount(cost, q.chain, head, turn))
                poly = [g.centre(*xy) for xy in q.chain]
                assert not conflicts(g, poly, ~free, 1.0)
                solved += 1
    assert solved and failed


def test_corner_contact_and_a_one_cell_wide_detour():
    legal = np.eye(7, dtype=bool)
    p = np.ones(legal.shape)
    assert constrained(p, legal, (0, 0), (6, 6), 0, 1) is None
    legal[0] = True
    legal[:, 6] = True
    q = constrained(p, legal, (0, 0), (6, 6), 0, 1)
    assert q is not None
    assert all(y == 0 or x == 6 for x, y in q.chain)


@pytest.mark.parametrize("visible", [True, False])
def test_only_the_course_changes_no_handout_of_observations(visible):
    pytest.importorskip("cv2")
    g = Grid(30, 24, 5, 2.5, 2.5)
    limits = vehicle_limits((20, 20), 8)
    first = (2, 13)
    last = (27, 13)
    start = FlightState((*g.centre(*first), 20))
    end = (*g.centre(*last), 20)
    line = np.array([g.centre(*first), g.centre(*last)])
    heights = np.zeros(g.shape, np.int16)
    hits = np.ones(g.shape, np.uint8)
    heights[1:, 16] = 240
    if not visible:
        hits[0, 16] = 0
    old = Readings(heights, hits)
    fence = np.zeros(g.shape, bool)
    current = np.zeros_like(fence)
    upper = np.zeros(g.shape)
    route, _, measured, n = repair(
        g, start, end, limits, fence, old, None, current, upper, line, gap=14
    )
    assert n == 1 and measured == visible
    assert any(np.array_equal(xy, g.centre(16, 0)) for xy in route.points)
    assert not current.any() and not upper.any() and hits[0, 16] == int(visible)
    fence[0, 16] = True
    assert repair(g, start, end, limits, fence, old, None, current, upper, line, gap=14) is None
    # A transit below the ceiling can be expensive but must remain possible.
    fence.fill(False)
    heights[13, 16] = 199
    assert repair(g, start, end, limits, fence, old, None, current, upper, line, gap=14) is None


def test_timed_corner_fit_rechecks_full_interpolated_spans():
    pytest.importorskip("cv2")
    from bevflight.bezier import dynamic_mask
    from bevflight.intent import index_line
    from bevflight.vision.detour import narrow
    from bevflight.vision.passages import clock

    grid = Grid(37, 37, 5, 2.5, 2.5)
    chain = np.array([(x, 4) for x in range(4, 25)] + [(24, y) for y in range(5, 29)])
    field = np.full(grid.shape, inf)
    field[chain[:, 1], chain[:, 0]] = 0
    env = Envelope(grid, field, vehicle_limits((20, 20), 8))
    line = index_line(grid, chain, np.zeros(grid.shape))
    jet = (np.array([*line.points[0], 20.0]), np.zeros(3), np.zeros(3))
    goal = (*line.points[-1], 20.0)
    assert clock(line, jet, goal, env, corridor=False) is None
    fit = narrow(line, jet, goal, env)
    assert fit is not None
    ref, _ = fit
    assert ref.clear(env)
    assert dynamic_mask(ref._hulls, np.full(len(ref._hulls), ref.dt), env.limits).all()
    np.testing.assert_allclose(ref.position[-1], goal, atol=1e-7)
    np.testing.assert_allclose(ref.velocity[-1], 0, atol=1e-7)
    np.testing.assert_allclose(ref.acceleration[-1], 0, atol=1e-7)
    # No smoothing radius can authorize a missing span.
    field[4, 14] = np.inf
    assert narrow(line, jet, goal, env) is None
