"""Heading price affects preferences, never the sensor or flight envelope."""

from dataclasses import replace

import numpy as np
import pytest

from bevflight.airframe import vehicle_limits
from bevflight.intent import HeadingGuide, priced_policy, route_cost, turn_time
from bevflight.mission import Mission, Rule
from bevflight.model import FlightState, Grid, Land
from bevflight.navigation import Policy

GRID = Grid(50, 31, 5, 2.5, 2.5)
START = FlightState((12.5, 77.5, 30))
END = (237.5, 77.5, 30)
FOLLOW = Rule(Land.ROAD, "follow", 3.2)


def test_angular_price_rises_without_changing_hazard_or_speed_limits():
    base = Policy().rolling()
    prices = []
    for v in (8, 12, 20):
        lim = vehicle_limits((10, 50), v)
        policy = priced_policy(base, lim)
        assert policy.weights == replace(base.weights, turn=policy.weights.turn)
        assert policy.event_horizon == base.event_horizon
        assert turn_time(lim) >= np.pi / 4 / lim.yaw_rate
        prices.append(policy.weights.turn)
    assert prices[2] > prices[1] > prices[0] > base.weights.turn


def test_exclusion_turn_preference_is_set_before_local_search():
    pytest.importorskip("cv2")
    # The north branch bends around a declared box. The direct component
    # has the strongest probability but a known mid-course restriction.
    proba = np.zeros(GRID.shape, np.float32)
    proba[15] = 1
    proba[23, 12:36] = 0.96
    proba[15:23, 12] = proba[15:23, 35] = 0.96
    limits = vehicle_limits((30, 30), 12)
    restricted = Mission((FOLLOW,), ((95, 55, 145, 97),))
    free = Mission((FOLLOW,))
    old = proba.copy()
    lines = []
    for mission in (free, restricted):
        guide = HeadingGuide(GRID, FOLLOW, proba, mission, limits)
        track, edge = guide.prices(None, START, END, 12)
        assert np.isfinite(track).all() and np.isfinite(edge).all()
        assert np.all(track >= 0) and np.all(edge >= 0)
        line = guide.ribbon
        lines.append(line.points)
        guide.prices(None, replace(START, position=(32.5, 77.5, 30)), END, 12)
        assert guide.ribbon is line
        assert guide.nbytes == proba.nbytes + guide.fence.nbytes + line.nbytes
    assert np.array_equal(old, proba)
    mask = restricted.geofences(GRID)

    def intersections(points):
        return sum(mask[y, x] for x, y in (GRID.index(*p) for p in points))

    assert intersections(lines[0]) > 0 and intersections(lines[1]) == 0
    assert lines[1][:, 1].max() > 100


def test_disconnected_preference_cannot_change_legal_exclusions():
    pytest.importorskip("cv2")
    mask = np.zeros(GRID.shape, bool)
    mask[:, 25] = True
    unit, _ = route_cost(np.ones(GRID.shape), mask, 7.0)
    assert np.isfinite(unit).all()
    assert np.all(unit[:, 25] > unit[:, 24]) and np.all(unit[:, 24] > unit[:, 20])
    assert mask.sum() == GRID.height
    with pytest.raises(ValueError):
        route_cost(np.full(GRID.shape, np.nan), mask, 5.0)
