from dataclasses import replace

import numpy as np
import pytest

from bevflight import FlightState, Land
from bevflight.vision.camera import Camera, render, rig
from bevflight.vision.projection import CameraSensor, inverse_sample
from bevflight.world import load_scene, observe


def test_calibrated_pair_roundtrip_with_attitude():
    state = FlightState((45.0, 80.0, 25.0), yaw=1.3, pitch=-0.2, roll=0.4)
    uv = np.array([[22.0, 18.0], [90.0, 60.0], [47.0, 32.0]])
    depth = np.array([12.0, 19.0, 30.0])
    for c in rig(state):
        np.testing.assert_allclose(c.rotation @ c.rotation.T, np.eye(3), atol=1e-7)
        xyz = c.unproject(uv, depth)
        pixels, z = c.project(xyz)
        np.testing.assert_allclose(pixels, uv, atol=1e-6)
        np.testing.assert_allclose(z, depth)


def test_ray_hits_wall_before_ground_and_does_not_see_through():
    s = load_scene("sealed")
    state = FlightState((90.0, 85.0, 25.0))
    east = Camera(
        3, 3, 5.0, np.asarray(state.position), np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    )
    image = render(s, east)
    assert image.depth[1, 1] == pytest.approx(32.5)
    assert image.semantic[1, 1] == Land.WALL
    obs = observe(s, state)
    assert obs.visible[17, 25]
    assert not obs.visible[17, 29]
    frame = CameraSensor(s)(state, 0.0)
    assert not np.isfinite(frame.free_above[17, 25])
    assert not frame.visible[17, 29]
    assert frame.top[17, 25] >= s.limits.z_max


def test_depth_zero_is_unknown_unless_no_return_is_explicit():
    s = load_scene("clear")
    camera = rig(s.initial)[1]
    z = np.zeros((camera.height, camera.width))
    e = inverse_sample(camera, z, z.astype(int), s.grid, np.arange(0.0, 40.0, 2.5), 55.0)
    assert len(e.cell) == 0 and np.isinf(e.free).all()


def test_roof_edge_is_not_a_wall_and_free_air_does_not_fabricate_ground():
    s = load_scene("crossing")
    state = FlightState((140.0, 85.0, 35.0))
    obs = CameraSensor(s)(state, 0.0)
    assert obs.top[17, 28] < 30.0
    assert np.isfinite(obs.free_above[17, 29])
    assert not obs.visible[17, 29]
    assert np.isnan(obs.ground[17, 29])
    assert np.isinf(obs.free_above[0, 0])


@pytest.mark.parametrize("name", ["district", "ridge", "crossing"])
def test_free_ray_bounds_are_conservative_on_static_height_fields(name):
    s = load_scene(name)
    sensor = CameraSensor(s)
    for i in range(5):
        state = replace(
            s.initial, position=(20.0 + i * 9.0, 85.0, 32.0), yaw=i * 0.13, pitch=i * -0.04
        )
        f = sensor(state, float(i))
        good = np.isfinite(f.free_above)
        assert np.all(f.free_above[good] >= s.top[good] - 1e-5)
        assert np.all(f.top[f.visible] >= f.ground[f.visible])
        assert len(sensor.history) == min(i + 1, 3)


def test_external_predictor_receives_only_images():
    s = load_scene("detour")
    seen = []

    def sensor(rgb):
        seen.append(rgb.shape)
        return np.zeros(rgb.shape[:-1]), np.zeros(rgb.shape[:-1], int)

    f = CameraSensor(s, predict=sensor)(s.initial, 0.0)
    assert seen == [(2, 64, 96, 3)]
    assert not f.visible.any() and np.isinf(f.free_above).all()
