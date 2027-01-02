"""Independent geometry and kinematic checks on the export, not on A* nodes."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bevflight.model import Grid


@pytest.fixture
def audit(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import extended_audit

    return extended_audit


def test_contact_can_happen_between_safe_endpoints(audit):
    g = Grid(9, 9)
    top = np.zeros(g.shape)
    top[4, 4] = 20.0
    mask = top > 0
    # At x=23 the descending centre's 0.5 m horizontal footprint just
    # leaves the occupied column. Heights on the endpoints are harmless.
    xyz = np.array([[10.0, 20.0, 25.0], [30.0, 20.0, 15.0]])
    gaps, bans, count = audit.swept(g, top, mask, xyz, 0.5)
    np.testing.assert_allclose(gaps, [25.0, -1.5])
    assert bans.tolist() == [False, True]
    assert count >= 6
    reverse, _, _ = audit.swept(g, top, mask, xyz[::-1], 0.5)
    assert reverse[1] == pytest.approx(gaps[1])
    with pytest.raises(ValueError, match="left"):
        audit.swept(g, top, mask, np.array([[0.0, -2.1, 8.0]]), 0.5)


def test_exact_grazing_at_boundary_and_parallel_motion(audit):
    g = Grid(9, 9)
    top = np.zeros(g.shape)
    top[4, 4] = 10.0
    for y, hit in ((23.0, True), (23.0001, False)):
        xyz = np.array([[5.0, y, 10.0], [35.0, y, 10.0]])
        gap, ban, _ = audit.swept(g, top, top > 0, xyz, 0.5)
        assert bool(ban[1]) is hit
        assert gap[1] == (0.0 if hit else 10.0)


def test_unsnapped_arclength_bounds_hold_for_subcell_motion(audit):
    g = Grid(20, 20, 5.0, 2.5, 2.5)
    feature = np.zeros(g.shape, bool)
    feature[8, 8] = True
    p = np.array([[20.0, 42.0, 10.0], [70.0, 42.0, 35.0]])
    # The target spans [40,45] in x. At 2 m lateral tolerance, exactly
    # 9 out of 50 horizontal metres qualify even during a steady climb.
    lo, hi = audit.continuous(g, feature, p, 2.0, rounds=18)
    assert lo <= 9 / 50 <= hi and hi - lo <= 5.1e-5
    assert audit.continuous(g, feature, np.repeat(p[:1], 2, axis=0)) == (0.0, 0.0)
    # Vertical-only segments get the same lateral distance at every point.
    climb = np.array([[44.0, 47.0, 10.0], [44.0, 47.0, 17.0]])
    assert audit.continuous(g, feature, climb, 2.0) == (1.0, 1.0)
    assert audit.continuous(g, ~np.ones_like(feature), climb, 2.0) == (0.0, 0.0)


def test_dwell_needs_time_in_order_and_consecutive_slow_samples(audit):
    route = SimpleNamespace(via=((5.0, 5.0, 10.0),), end=(30.0, 5.0, 10.0))
    s = np.zeros((36, 7))
    s[:, 0] = np.arange(len(s)) * 0.1
    s[:, 1:4] = route.end
    s[12:23, 1:4] = route.via[0]
    assert audit.dwell(route, s) == [2.2, 3.3]
    s[17, 5] = 0.66
    assert audit.dwell(route, s) == []


def test_export_cannot_report_comfort_after_rewriting_speed(audit):
    s = np.zeros((120, 21))
    s[:, 0] = np.arange(len(s)) * 0.1
    s[:, 4] = 8.0
    s[:, 1] = 8 * s[:, 0]
    assert audit.envelope(s, 8, 9)["cruise_share"] == 1.0
    s[8, 4] = 8.1
    with pytest.raises(ValueError, match="disagree"):
        audit.envelope(s, 8, 9)
    s[:, 4] = 9.2
    s[:, 1] = 9.2 * s[:, 0]
    with pytest.raises(ValueError, match="limit exceeded"):
        audit.envelope(s, 8, 9)
