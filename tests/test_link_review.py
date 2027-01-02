"""Task-independent second course for weak road and river evidence."""

import numpy as np
import pytest

from bevflight.model import Grid
from bevflight.vision.link_review import burden, deficit, prefer


@pytest.mark.parametrize("buffer", [0.0, 10.0])
def test_almost_invisible_signal_reduces_the_local_cost(buffer):
    pytest.importorskip("cv2")
    p = np.zeros((9, 20), np.float32)
    values = []
    for confidence in [0.0, 0.001, 0.2, 0.5, 1.0]:
        p[4, 3] = confidence
        d = deficit(p, buffer, 5.0)
        values.append(float(d[4, 3]))
        assert d[4, 3] == d[4, 3 + int(buffer / 5)]
        assert d[4, 4 + int(buffer / 5)] == 1
        assert d[4, -1] == 1
    assert all(a > b > 0 for a, b in zip(values, values[1:], strict=False))


def test_cost_integrates_3d_length_and_does_not_shrink_on_a_slow_clock():
    g = Grid(12, 12, 5.0, 2.5, 2.5)
    q = np.arange(144).reshape(12, 12) / 144
    path = np.array([[2.5, 2.5, 20.0], [7.5, 2.5, 32.0], [7.5, 7.5, 32.0]])
    before = burden(g, path, q)
    assert before == pytest.approx((13 * q[0, 1] + 5 * q[1, 1], 18.0))
    assert burden(g, np.repeat(path, 3, axis=0), q) == pytest.approx(before)
    with pytest.raises(ValueError):
        burden(g, path - 100.0, q)


def test_no_benefit_for_a_long_supported_loop_or_a_slower_equivalent_route():
    # Both alternatives below have better averages than the original.
    # The first has the same absolute deficit, the other adds travel.
    assert not prefer((16, 100, 30), (16, 104, 30))
    assert not prefer((16, 100, 30), (14, 106, 30))
    assert not prefer((16, 100, 30), (14, 101, 32))
    assert prefer((16, 100, 30), (14, 101, 30))
    assert not prefer((1, 100, 30), (0.8, 100, 30))


@pytest.mark.parametrize("bad", [np.nan, -0.001, 1.001])
def test_invalid_posterior_does_not_create_support(bad):
    pytest.importorskip("cv2")
    with pytest.raises(ValueError):
        deficit(np.array([[bad]], np.float32), 10.0, 5.0)
