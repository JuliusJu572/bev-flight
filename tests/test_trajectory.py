import numpy as np
import pytest

from bevflight import FlightState, Grid, Limits
from bevflight.geometry import Envelope
from bevflight.tracking import Command, Plant, Tracker
from bevflight.trajectory import fillets, make_trajectory, simplify


def space():
    g = Grid(31, 31)
    return Envelope(g, np.zeros(g.shape), Limits())


def test_degenerate_and_linear_endpoints():
    e = space()
    p = np.array([10.0, 20.0, 15.0])
    r = make_trajectory([p, p], e)
    assert r.method == "hold"
    assert r.duration == 0.0
    np.testing.assert_allclose(r.sample(2.0)[0], p)
    np.testing.assert_array_equal(r.sample(2.0)[1], 0.0)
    line = np.stack([p, p + [10.0, 0.0, 0.0], p + [30.0, 0.0, 0.0]])
    assert len(simplify(line, e)) == 2
    ref = make_trajectory(line, e, (1.0, 0.0, 0.0))
    np.testing.assert_allclose(ref.position[0], p)
    np.testing.assert_allclose(ref.sample(ref.duration)[0], line[-1])
    assert np.all(np.diff(ref.position[:, 0]) >= -1e-9)


def test_tangent_arc_and_rejected_shortcuts():
    e = space()
    route = np.array([[10.0, 90.0, 20.0], [90.0, 90.0, 20.0], [90.0, 10.0, 20.0]])
    arc = fillets(route, e, radius=15.0)
    np.testing.assert_allclose(arc[1], [75.0, 90.0, 20.0])
    np.testing.assert_allclose(arc[-2], [90.0, 75.0, 20.0])
    np.testing.assert_allclose(np.linalg.norm(arc[1:-1, :2] - [75.0, 75.0], axis=1), 15.0)
    e.required[17, 17] = np.inf
    assert not e.clear_path(arc)
    assert e.clear_path(fillets(route, e, radius=15.0))
    assert e.clear_path(make_trajectory(route, e).position)
    with pytest.raises(ValueError):
        make_trajectory([[10.0, 10.0, 20.0], [90.0, 90.0, 20.0]], e)


@pytest.mark.parametrize("velocity", [(0.0, 0.0, 0.0), (3.0, 1.0, -0.5)])
@pytest.mark.parametrize(
    "path",
    [
        [[0, 0, 12], [40, 0, 12], [80, 50, 36], [90, 70, 10], [100, 100, 5]],
        [[5, 5, 5], [5, 5, 55], [5, 5, 10]],
        [[0, 0, 15], [0.1, 0.05, 15]],
        [[10, 10, 20], [70, 10, 20], [70, 70, 20]],
    ],
)
def test_sampled_derivatives_respect_limits(path, velocity):
    e = space()
    r = make_trajectory(path, e, velocity)
    v = np.diff(r.position, axis=0) / r.dt
    a = np.diff(v, axis=0) / r.dt
    j = np.diff(a, axis=0) / r.dt
    lim = e.limits
    assert np.max(np.linalg.norm(v[:, :2], axis=1)) <= lim.cruise + 1e-6
    assert v[:, 2].max() <= lim.climb + 1e-6
    assert -v[:, 2].min() <= lim.descend + 1e-6
    assert np.max(np.linalg.norm(a, axis=1)) <= lim.accel + 1e-6
    assert np.max(np.linalg.norm(j, axis=1)) <= lim.jerk + 1e-6
    np.testing.assert_allclose(r.position[[0, -1]], [path[0], path[-1]], atol=1e-7)


def test_tracking_feedforward_and_slew_rate():
    e = space()
    state = FlightState((5.0, 5.0, 20.0), yaw=np.pi - 0.04)
    ref = make_trajectory([state.position, [65.0, 5.0, 20.0]], e)
    track = Tracker(e.limits)
    plant = Plant(state, e.limits)
    dt = 0.1
    previous = np.zeros(3)
    for t in np.arange(0, ref.duration + 3.0, dt):
        cmd = track.command(plant.state, ref, t)
        assert abs(cmd.yaw_rate) <= e.limits.yaw_rate
        plant.step(cmd, dt)
        assert np.linalg.norm(plant.acceleration - previous) <= dt * e.limits.jerk + 1e-6
        previous = plant.acceleration.copy()
    assert np.linalg.norm(plant.state.position - ref.position[-1]) < 0.2
    assert np.linalg.norm(plant.state.velocity) < 0.15
    with pytest.raises(ValueError):
        plant.step(Command(np.zeros(3), 0.0), 0.0)


def test_speed_opening_scale_preserves_boundaries_and_default_samples():
    e = space()
    points = [(10.0, 10.0, 25.0), (64.0, 10.0, 25.0), (95.0, 60.0, 25.0), (127.0, 60.0, 25.0)]
    ref = make_trajectory(points, e)
    np.testing.assert_array_equal(
        ref.position, make_trajectory(points, e, peak_window_scale=1.0).position
    )
    for k in [0.5, 1.0, 1.6]:
        other = make_trajectory(points, e, peak_window_scale=k)
        assert other.clear(e)
        np.testing.assert_allclose(other.position[[0, -1]], np.array(points)[[0, -1]])
        assert np.linalg.norm(other.velocity[-1]) < 1e-8
        assert np.max(np.linalg.norm(other.acceleration, axis=1)) <= e.limits.accel + 1.0e-6
    for k in [0.0, np.inf, np.nan, -2.0]:
        with pytest.raises(ValueError):
            make_trajectory(points, e, peak_window_scale=k)
