"""Physical camera registration, visibility, anti-leakage and vote counting."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bevflight.model import FlightState, Grid, Land
from bevflight.vision.camera import rig
from bevflight.vision.consensus3d import select

pytest.importorskip("PIL")
from bevflight.vision.ground_pair import Box, paint, project
from bevflight.vision.paired_cues import Matches
from bevflight.vision.rig_pair import (
    CausalRig,
    Packet,
    Prediction,
    basis,
    body_lift,
    full_rig,
    to_body,
    to_world,
)
from bevflight.vision.urban import Estimate, Networks

KIT = Path(__file__).resolve().parents[1] / "examples/zurich"


def test_camera_to_body_and_back_with_full_attitude_and_lever_arm():
    rng = np.random.default_rng(108)
    for _ in range(15):
        state = FlightState(
            (302.0, 524.0, 71.0),
            yaw=rng.uniform(-np.pi, np.pi),
            pitch=rng.uniform(-0.5, 0.5),
            roll=rng.uniform(-0.5, 0.5),
        )
        rotation = basis(state)
        assert np.allclose(rotation @ rotation.T, np.eye(3))
        assert np.linalg.det(rotation) == pytest.approx(1)
        for i, camera in enumerate(full_rig(state)):
            # The middle ray has fixed body direction even on a banked turn.
            angle = np.deg2rad([12.0, 90.0][i])
            expected = 8 * np.array([np.cos(angle), 0, np.sin(angle)])
            assert np.allclose(body_lift(state, camera, camera.centre, 8.0), expected)
            offset = np.array([0.32, 0.20, -0.1])
            shifted = replace(camera, origin=to_world(state, offset))
            pixels = rng.integers(0, 480, (130, 2))
            depth = rng.uniform(3, 160, len(pixels))
            point = body_lift(state, shifted, pixels, depth)
            assert np.allclose(point - body_lift(state, camera, pixels, depth), offset)
            world = to_world(state, point)
            assert np.allclose(world, shifted.unproject(pixels, depth))
            uv, z = shifted.project(world)
            assert np.max(abs(uv - pixels)) < 1.0e-9 and np.allclose(z, depth)
        for bad in (-1, 0, np.nan, np.inf):
            with pytest.raises(ValueError):
                body_lift(state, camera, camera.centre, bad)


def test_shared_field_has_same_physical_pixel_centres_and_zero_stereo_baseline():
    state = FlightState((18.0, 78.0, 55.0), yaw=0.42, pitch=-0.14, roll=0.13)
    cameras = full_rig(state)
    front, down = cameras
    assert np.array_equal(front.origin, down.origin)
    for hi, lo, normal in zip(cameras, rig(state, 96, 96), rig(state), strict=True):
        assert np.allclose(hi.rays()[2::5, 2::5], lo.rays())
        assert np.allclose(lo.rays()[16:80], normal.rays())
    visible = to_world(state, [32.0, 0.2, 40.0])
    for c in cameras:
        uv, d = c.project(visible)
        assert (uv >= 0).all() and (uv < 480).all() and d > 0
        assert np.allclose(body_lift(state, c, uv, d), [32.0, 0.2, 40.0])
        # Distinct distances on one ray produce the same pixel; depth is required.
        uv2, _ = c.project(state.position + 2 * (visible - state.position))
        assert np.allclose(uv, uv2)


def test_same_time_and_vertically_disjoint_points_never_supply_three_votes():
    points = np.array([[0.0, 0, 2], [0.2, 0.1, 2], [0.0, 0.0, 32.0], [0.0, 0.2, 2.0]])
    strength = np.full(4, 0.9)
    boxes = np.ones(4, bool)
    cam = np.array([0, 1, 0, 1])
    epochs = np.array([0, 0, 1, 2])
    assert select(points, strength, boxes, epochs, cam, 2, "pair") is None
    points[2, -1] = 2.6
    assert np.array_equal(select(points, strength, boxes, epochs, cam, 2, "pair"), np.arange(4))
    boxes[:] = False
    assert select(points, strength, boxes, epochs, cam, 2, "pair") is None
    assert len(select(points, strength, boxes, epochs, cam, 2, "hybrid")) == 4
    boxes[2] = True
    assert len(select(points, strength, boxes, epochs, cam, 2, "pair")) == 4
    assert select(points, strength, boxes, epochs, cam, 2, "repeat") is None


def test_hover_and_reversal_are_not_independent_votes():
    bank = Matches("pair")

    def record(t, x):
        return SimpleNamespace(
            time=t,
            state=FlightState((x, 20.0, 53.0)),
            eligible=np.array([[True]]),
            matched=np.array([[0.2]]),
            rank=np.array([[0.7]]),
        )

    for time, x, n in [(0, 0, 1), (1, 1.5, 1), (2, 4, 2), (3, 0, 2), (4, 4, 2), (10, 0, 1)]:
        bank.advance(record(time, x))
        assert len(bank.window) == n
    with pytest.raises(ValueError):
        bank.advance(record(9, 1))


def test_oblique_box_rejects_background_behind_a_measured_wall():
    grid = Grid(61, 61, 5.0, -150.0, -150.0)
    pose = FlightState((0.0, 0.0, 45.0))
    cam = full_rig(pose)[0]
    u, v = 47, 55
    pixel = (u * 5 + 2, v * 5 + 2)
    wall_x = 5
    ground = cam.unproject(pixel, 90.0)
    x, y = grid.index(*ground[:2])
    cells = np.array([y * 61 + x, 30 * 61 + 30 + wall_x])
    indices = np.argsort(cells)
    p = np.zeros((2, 7, 96, 96))
    p[:, -1] = 1
    p[0, -1, v, u] = 0
    p[0, 1, v, u] = 1
    d = np.zeros((2, 96, 96))
    d[0, v, u] = 90.0
    col = Estimate(
        cells[indices],
        np.zeros((2, 6)),
        np.array([ground[2], 59.0])[indices],
        np.ones(2),
        np.ones(2),
        np.ones(2),
        np.ones(2, dtype=int),
        np.zeros(2),
    )
    prediction = Prediction(p, d, col, (0,))
    boxes = [Box("house", Land.BUILDING, 0.92, (220.0, 240.0, 260.0, 290.0))]
    probs, ids = paint(boxes + boxes, Land.BUILDING)
    assert probs[v, u] <= 0.92 and ids[v, u] == 0
    assert not len(project(grid, pose, prediction, [boxes, []], Land.BUILDING)[0].world)
    open_col = replace(col, mean=np.array([ground[2], 0.0])[indices])
    result = project(
        grid, pose, replace(prediction, columns=open_col), [boxes, []], Land.BUILDING
    )[0]
    assert len(result.world) == 1 and np.allclose(result.world[0], ground)
    assert result.box[0] > 0.7
    assert np.allclose(result.body[0], to_body(pose, ground))
    assert not len(
        project(
            grid,
            pose,
            replace(prediction, columns=replace(col, mean=np.array([-1.0e6, -1.0e6]))),
            [boxes, []],
            Land.BUILDING,
        )[0].world
    )


def test_disabled_camera_cannot_change_the_yolo_ablation_cue_map():
    pytest.importorskip("onnxruntime")
    net = Networks(KIT / "compact")
    rng = np.random.default_rng(71)
    g = Grid(45, 45, 5.0)
    state = FlightState((110, 110, 50), yaw=0.23)
    y, x = np.mgrid[0:45, 0:45].reshape(2, -1)
    packet = Packet(
        rng.integers(0, 256, (2, 480, 480, 3), np.uint8),
        rng.uniform(20, 80, (2, 12, 12)).astype(np.float32),
        x,
        y,
        np.zeros(len(x), np.float32),
    )
    for off in range(2):
        rgb = packet.rgb.copy()
        depth = packet.anchors.copy()
        rgb[off] = 255 - rgb[off]
        depth[off] = depth[off] * 1.75
        altered = replace(packet, rgb=rgb, anchors=depth)
        masks = (1 - off,)
        one = CausalRig(net, g, masks).update(state, 0.0, packet)
        two = CausalRig(net, g, masks).update(state, 0.0, altered)
        assert np.array_equal(one.columns.probs, two.columns.probs)
        assert np.array_equal(one.columns.mean, two.columns.mean)
        assert np.array_equal(one.probability, two.probability)
        assert np.array_equal(one.depth, two.depth)
        assert not one.depth[off].any()
    assert set(vars(packet)) == {"rgb", "anchors", "x", "y", "returns"}
