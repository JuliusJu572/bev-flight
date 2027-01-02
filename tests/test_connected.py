"""Cost-only response to a wall between the aircraft and its goal."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bevflight.model import Grid
from bevflight.vision.connected import Connected
from bevflight.vision.terrain_route import Readings


def scene():
    g = Grid(15, 13, 5, 2.5, 2.5)
    a, b = (6, 6), (8, 6)
    wall = np.zeros(g.shape, bool)
    wall[2:, 7] = True
    height = (300 * wall).astype(np.int16)
    volume = SimpleNamespace(
        grid=g,
        surface=np.zeros_like(wall),
        excluded=np.zeros_like(wall),
        envelope=SimpleNamespace(required=np.zeros(g.shape)),
        z=np.array([25.0]),
        speed=12.0,
        extra=np.zeros(g.shape),
        weights=SimpleNamespace(unknown=0.5),
        prepare=lambda: None,
    )
    nav = Connected.__new__(Connected)
    nav.motion_limits = SimpleNamespace(z_min=25.0, z_max=25.0)
    nav.goal = (*g.centre(*b), 25.0)
    nav.course = SimpleNamespace(
        distance=np.zeros(g.shape), progress=np.zeros(g.shape), length=80.0
    )
    nav.recent = np.zeros(g.shape)
    nav.last_attempt = 0
    nav.readings = Readings(height, np.ones(g.shape, np.uint8))
    nav.route_record = dict(detour=dict(length=80.0))
    nav.orders = [nav.route_record]
    return nav, SimpleNamespace(position=(*g.centre(*a), 25.0)), volume


@pytest.mark.parametrize("source", ["prior", "live", "fence"])
def test_reverse_distance_no_corner_cut_and_no_released_space(source):
    nav, state, v = scene()
    if source == "fence":
        v.excluded[:] = nav.readings.surface_dm > 0
        nav.readings.surface_dm[:] = 0
    elif source == "live":
        v.surface[:] = nav.readings.surface_dm > 0
        v.envelope.required[:] = 30 * v.surface
        nav.readings.surface_dm[:] = 0
    before = (v.excluded.copy(), v.surface.copy(), v.envelope.required.copy())
    nav._price(22.0, state, v)
    assert nav.route_record["detour"]["estimates"] == [[22.0, 60.0]]
    assert nav.recent[5, 6] < nav.recent[7, 6]
    for old, new in zip(before, (v.excluded, v.surface, v.envelope.required), strict=True):
        np.testing.assert_array_equal(old, new)


def test_retiming_records_one_geometric_decision():
    nav, state, v = scene()
    note = dict(retime=dict(rate=0.6))
    nav.orders.append(note)
    nav.route_record = note
    nav._price(33, state, v)
    assert nav.orders[0]["detour"]["estimates"] == [[33.0, 60.0]]
    assert nav.route_record is note and "detour" not in note


@pytest.mark.parametrize("cause", ["climb", "normal", "disconnected"])
def test_normal_price_if_the_reverse_problem_cannot_help(cause):
    nav, state, v = scene()
    if cause == "climb":
        nav.motion_limits.z_max = 45
    elif cause == "normal":
        nav.route_record = {"length": 80}
    else:
        v.excluded[:, 7] = True
    nav._price(10, state, v)
    assert np.isfinite(nav.recent).all() and (nav.recent == 0.26 * 80.0).all()
    if cause == "disconnected":
        assert nav.route_record["detour"]["estimates"] == [[10.0, None]]
    else:
        assert "estimates" not in nav.route_record.get("detour", {})
