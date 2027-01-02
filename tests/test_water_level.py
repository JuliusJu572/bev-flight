"""A recognition layer is not a permit to fly under a tree."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PIL")

from bevflight.locate_cli import parse, parser
from bevflight.model import FlightState, Grid, Land
from bevflight.vision.ground_pair import Box
from bevflight.vision.rig_pair import body_lift, full_rig, to_world
from bevflight.vision.water_level import Levels, Sheet, propose, range_points, surface_height


def test_lower_mode_has_to_recur():
    z = np.array([-80, 8.88, 9.04, 9.12, 9.24] + [22.8] * 10, dtype=float)
    times = np.arange(len(z)) % 3
    h, num, mad, dates = surface_height(z, times)
    assert 9 < h < 9.2 and num == 4 and mad < 0.18 and dates == 3
    assert surface_height(z, np.zeros_like(times)) is None
    assert surface_height(np.array([-1, 0, 1]), times[:3]) is None


def test_components_expire_and_do_not_bleed_through_dry_land():
    pytest.importorskip("cv2")
    g = Grid(20, 17, 5, 2.5, 2.5)
    wet = np.zeros(g.shape, bool)
    wet[2:5, :3] = True
    wet[2:5, 4:] = True
    first = np.array([[11, 11, 4], [11, 16, 4.1], [7, 15, 3.95], [25, 15, 89], [25, 11, 89]])
    second = first[[0, 3]]
    p = Levels(g)
    assert not p.update(0, first, wet).samples.any()
    s = p.update(1, second, wet)
    assert s.samples[2, 1] == 4 and s.dates[2, 1] == 2 and s.z[2, 1] == 4
    assert s.samples[2, 4] == 3 and s.z[2, 4] == 89
    assert s.samples[2, 3] == s.samples[2, -1] == 0
    with pytest.raises(ValueError):
        p.update(1, second, wet)
    assert not p.update(7, second, wet).samples.any()
    with pytest.raises(ValueError):
        p.update(8, second, ~wet[:, :-1])


def test_sparse_sensor_coordinates_under_attitude():
    state = FlightState((20.0, 8.0, 43.0), roll=0.1, pitch=0.06, yaw=0.7)
    a = np.zeros((2, 12, 12))
    a[0, 2, 6], a[1, 10, 5] = 32, 54
    q = range_points(state, a)
    assert q.shape == (2, 3)
    for cam, pt, uv, v in zip(full_rig(state), q, [(262, 102), (222, 422)], [32, 54], strict=True):
        px, z = cam.project(pt)
        np.testing.assert_allclose(px, uv, atol=1e-5)
        assert z == pytest.approx(v)
    assert range_points(state, a * 0).shape == (0, 3)
    with pytest.raises(ValueError):
        range_points(state, -a)


def test_lift_with_camera_offset_and_body_rotation():
    from dataclasses import replace

    pose = FlightState((328, 531, 75), roll=-0.11, pitch=-0.06, yaw=1.38)
    offsets = np.array([[0.19, -0.06, 0.05], [-0.12, 0.09, 0.16]])
    for camera, delta in zip(full_rig(pose), offsets, strict=True):
        camera = replace(camera, origin=to_world(pose, delta))
        uv = np.array([[113.0, 201.0], [187.0, 93.0]])
        z = np.array([21.0, 48.0])
        local = body_lift(pose, camera, uv, z)
        np.testing.assert_allclose(to_world(pose, local), camera.unproject(uv, z), atol=1e-8)
        centred = replace(camera, origin=np.asarray(pose.position))
        np.testing.assert_allclose(
            local - body_lift(pose, centred, uv, z), np.stack([delta, delta]), atol=1e-8
        )


def trial(index=(48, 48), *, evidence=True, prior=True, layer=3.2, offset=0.4, only_box=False):
    g = Grid(61, 61, 5, 2.5, 2.5)
    pose = FlightState((150, 150, 65), pitch=-0.08, yaw=0.6, roll=0.1)
    down = full_rig(pose)[1]
    uv = np.array([index[::-1]]) * 5 + 2
    direction = down.unproject(uv, np.array([1.0]))[0] - down.origin
    z = (layer - down.origin[2]) / direction[2]
    depths = np.zeros((2, 96, 96))
    sem = np.zeros((2, 7, 96, 96))
    types = np.zeros((2, 4, 96, 96))
    v, u = index
    depths[1, v, u] = z + offset
    sem[1, 3 if evidence else 1, v, u] = 1
    types[1, 1 if evidence else 0, v, u] = 1
    f = SimpleNamespace(
        original=SimpleNamespace(
            image=SimpleNamespace(depth=depths, probability=sem), uncertainty=np.ones_like(depths)
        ),
        wet=sem[:, 3],
        subtypes=types,
        distance_confidence=np.ones_like(depths),
    )
    region = np.full(g.shape, not only_box, dtype=bool)
    q = np.ones(g.shape, np.float32)
    layerfit = Sheet(q * layer, q * 8, q * 0.01, q * 4)
    cand = propose(
        g,
        pose,
        1,
        f,
        layerfit,
        region,
        q if prior else None,
        "river",
        [Box("river", Land.WATER, 0.91, (5 * u, 5 * v, 5 * u + 5, 5 * v + 5))],
        "hybrid",
    )
    assert depths[1, v, u] == pytest.approx(z + offset)
    return pose, uv, cand


def test_unmeasured_pixel_in_camera_space_reprojects_at_the_level():
    pose, uv, r = trial(prior=False)
    assert len(r.pixel) == 1 and r.box[0] > 0.85
    np.testing.assert_allclose(r.world[:, 2], 3.2, atol=1e-5)
    np.testing.assert_allclose(to_world(pose, r.body), r.world)
    p, z = full_rig(pose)[1].project(r.world[0])
    np.testing.assert_allclose(p, uv[0], atol=1e-5)
    assert z == pytest.approx(r.surface_z[0])
    assert r.raw_z[0] - z == pytest.approx(0.4, abs=1e-5)


@pytest.mark.parametrize(
    "kw", [{"index": (44, 44)}, {"evidence": False}, {"only_box": True}, {"offset": -17}]
)
def test_no_vote_from_range_anchor_or_a_box_and_chart_alone(kw):
    assert not len(trial(**kw)[-1].pixel)


def test_explicit_named_task_can_run_without_a_map_or_boxes():
    args = parse(parser(), ["--reader", "level", "--registration", "temporal", "--named"])
    assert args.prior is None and args.mode == "dense" and args.frames
    with pytest.raises(SystemExit):
        parse(parser(), ["--reader", "level"])
