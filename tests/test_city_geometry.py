"""End-to-end checks for surveyed geometry, cameras and clipped envelopes."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")

from bevflight.model import Land
from bevflight.vision.camera import render
from bevflight.vision.city_display import make_camera, metadata, near_tile
from bevflight.vision.city_renderer import load_mesh_tile, release_city, visible_patches
from bevflight.zurich import ARENA, BLIND, HELD, MORE, TRAIN, load_tile
from bevflight.zurich_splits import EXPANSION, EXTENT, RESERVE

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "examples/zurich"


def test_split_assets_and_envelope():
    assert len(set((*TRAIN, *MORE, *EXPANSION, *BLIND, *HELD, *RESERVE, *EXTENT))) == 42
    for t in HELD:
        data = metadata(ROOT, t)
        assert sum(r[1] for r in data["patches"]) == 3 * data["triangles"]
        assert data["building_triangles"] > data["wall_triangles"] > 500
        assert (ROOT / t / "trees.bin").stat().st_size == 12 * data["trees"]
        assert (
            hashlib.sha256((ROOT / t / "geometry.gz").read_bytes()).hexdigest() == data["sha256"]
        )
        assert (load_mesh_tile(ROOT, t, render=False).top >= load_tile(ROOT, t).top).all()
    assert near_tile(
        {"tile": "2680-1248", "datum_m": 395}, {"tile": "2679-1249", "datum_m": 415}
    ).tolist() == [-1000, 1000, 20]


def test_clip_covers_corners_intersections_and_vertical_faces(monkeypatch):
    pytest.importorskip("rasterio")
    pytest.importorskip("cv2")
    pytest.importorskip("mapbox_earcut")
    monkeypatch.syspath_prepend(str(BASE / "tools"))
    from bake_city import clip_top, covered_heights

    # A roof enclosing the cell, an almost vertical facade, a horizontal
    # triangle, and a segment exactly on the boundary.
    samples = np.array(
        [
            [[-10, -10, 0], [30, -10, 40], [-10, 30, 0]],
            [[1, 1, 0], [1, 1, 8], [1, 11, 28]],
            [[1, 3, 10], [4, 3, 10], [2, 2, 10]],
            [[5, 1, 2], [5, 2, 8], [5, 1, 11]],
        ],
        float,
    )
    h = clip_top(samples, np.full((len(samples), 2), 2.5))
    np.testing.assert_allclose(h, [15, 16, 10, 11], atol=1e-5)
    original = np.zeros((200, 200))
    original[0, 0] = 19
    result = covered_heights(samples, original)
    assert result[0, 0] == 19 and result[0, 1] >= 11
    assert (result >= original).all()
    assert result[2, 0] >= 28


def test_clip_against_independent_polygon_intersection(monkeypatch):
    pytest.importorskip("rasterio")
    pytest.importorskip("cv2")
    pytest.importorskip("mapbox_earcut")
    geom = pytest.importorskip("shapely.geometry")
    monkeypatch.syspath_prepend(str(BASE / "tools"))
    from bake_city import clip_top

    rng = np.random.default_rng(9173)
    tris = rng.uniform(-10.0, 10.0, size=(450, 3, 3))
    centre = np.zeros((len(tris), 2))
    h = clip_top(tris, centre)
    square = geom.box(-2.5, -2.5, 2.5, 2.5)
    for t, maximum in zip(tris, h, strict=True):
        # Use an independent 2D clipper and recover z from the plane.
        shape = geom.Polygon(t[:, :2]).intersection(square)
        if shape.is_empty:
            assert maximum == -np.inf
            continue
        coeff = np.linalg.solve(np.column_stack([t[:, :2], np.ones(3)]), t[:, 2])
        ref = max(x * coeff[0] + y * coeff[1] + coeff[2] for x, y in shape.exterior.coords)
        assert maximum >= ref - 1e-8
        assert maximum < ref + 1e-4


def test_camera_visibility_and_yaw_convention():
    cam = make_camera([20, 30, 40], 0, 0, 0, 96, 64, 100)
    np.testing.assert_allclose(cam.rotation[2], [1, 0, 0], atol=1e-8)
    down = make_camera([20, 30, 40], 90, -90, 14, 96, 64, 100)
    np.testing.assert_allclose(down.rotation[2], [0, 0, -1], atol=1e-8)
    box = np.array(
        [
            [0, 3, 21, 29, 39, 24, 31, 41],
            [3, 3, -8, 29, 39, -1, 31, 41],
            [6, 3, 500, 30, 38, 502, 33, 42],
        ]
    )
    assert visible_patches(box, cam, 100).tolist() == [[0, 3]]


def test_pose_renders_parallax_and_sensor_does_not_read_labels():
    pytest.importorskip("moderngl")
    scene = load_mesh_tile(ROOT, ARENA)
    try:
        cam = make_camera([752.5, 532.5, 115.0], 180, -24, 0, 192, 128, 77)
        first = render(scene, cam)
        assert first.rgb.shape == (128, 192, 3)
        assert np.isfinite(first.depth).all() and (first.depth > 0).mean() > 0.32
        assert first.depth.max() <= scene.sensor_range + 0.01
        assert np.count_nonzero(first.semantic == Land.BUILDING) > 100
        alternative = replace(scene, semantic=np.full_like(scene.semantic, Land.FIELD))
        other = render(alternative, cam)
        np.testing.assert_array_equal(first.rgb, other.rgb)
        np.testing.assert_array_equal(first.depth, other.depth)
        assert (first.semantic != other.semantic).any()
        second = render(scene, replace(cam, origin=cam.origin + [0, 14, 0]))
        assert abs(first.rgb - second.rgb).mean() > 0.015
        pts = cam.origin + cam.rays() * first.depth[..., None]
        ix = (pts[:, :, 0] / 5).astype(int).clip(0, 199)
        iy = (pts[:, :, 1] / 5).astype(int).clip(0, 199)
        valid = first.depth > 0
        assert (scene.top[iy[valid], ix[valid]] + 0.04 >= pts[:, :, 2][valid]).all()
    finally:
        release_city()
