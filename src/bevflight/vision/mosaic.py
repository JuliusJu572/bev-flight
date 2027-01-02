"""A four-square-kilometre, metric scene built from adjacent Swiss survey tiles.

Each tile retains its original mesh, orthophoto and vertical datum. All four
share a depth buffer. No concatenated panorama or invented edge geometry.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np

from ..model import FlightState, Grid, Land, Limits
from ..world import Footprint, Scene
from ..zurich import TARGET
from .city_renderer import _renderer, decode_image, visible_patches


def parts(key):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{4}\+2", key):
        raise ValueError("a mosaic is identified by its southwest tile plus '+2'")
    a, b = map(int, key[:-2].split("-"))
    if max(a, b) > 9998:
        raise ValueError("mosaic extent outside tile format")
    return tuple((f"{a + i}-{b + j}", i, j) for j in (0, 1) for i in (0, 1))


def slices(key, crop):
    west, south, east, north = crop
    if not (
        0 <= west < east <= 2000 and 0 <= south < north <= 2000 and all(v % 5 == 0 for v in crop)
    ):
        raise ValueError("crop must follow the 5 m grid within the 2 km scene")
    for tile, i, j in parts(key):
        a, b = 1000 * i, 1000 * j
        x0, y0 = max(a, west), max(b, south)
        x1, y1 = min(a + 1000, east), min(b + 1000, north)
        if x1 <= x0 or y1 <= y0:
            continue
        src = np.s_[(y0 - b) // 5 : (y1 - b) // 5, (x0 - a) // 5 : (x1 - a) // 5]
        dst = np.s_[(y0 - south) // 5 : (y1 - south) // 5, (x0 - west) // 5 : (x1 - west) // 5]
        yield tile, src, dst


def read_roofs(root, key, crop):
    west, south, east, north = crop
    if not key.endswith("+2"):
        with np.load(root / key / "reference.npz", allow_pickle=False) as ref:
            return ref["roofs"][south // 5 : north // 5, west // 5 : east // 5]
    result = np.zeros(((north - south) // 5, (east - west) // 5), bool)
    for tile, src, dst in slices(key, crop):
        with np.load(root / tile / "reference.npz", allow_pickle=False) as ref:
            result[dst] = ref["roofs"][src]
    return result


def datum(root, tile):
    return float(json.loads((root / tile / "tile.json").read_text())["datum_m"])


def _bind(renderer, files):
    """Keep at most four compressed-source tiles on one OpenGL context."""
    if renderer.tile == files:
        return
    saved = []
    try:
        layers = []
        for folder, photo in files:
            renderer.load(folder, photo)
            # Keep GPU objects, never four extra decoded CPU meshes.
            resources = renderer._resources
            layers.append((renderer.patches, renderer.vao, *resources[-2:]))
            saved.extend(resources)
            renderer._resources = []
            renderer.tile = None
        renderer.layers = layers
        renderer.tile = files
    finally:
        renderer._resources.extend(saved)


class MosaicCamera:
    def __init__(self, root, key, far):
        ref = datum(root, key[:-2])
        self.layers = []
        self.far = far
        for tile, x, y in parts(key):
            folder = (root / tile).resolve()
            photo = (
                root / "ortho.jpg"
                if tile == TARGET and (root / "ortho.jpg").is_file()
                else folder / "ortho.jpg"
            )
            offset = np.array([1000 * x, 1000 * y, datum(root, tile) - ref])
            self.layers.append((folder, photo.resolve(), offset))

    def __call__(self, scene, cam):
        renderer = _renderer()
        _bind(renderer, tuple((a, b) for a, b, _ in self.layers))
        renderer.begin(cam)
        g = scene.grid
        w, s = g.x0 - 2.5, g.y0 - 2.5
        far = self.far or scene.sensor_range
        for (_, _, origin), (patches, vao, photo, shadow) in zip(
            self.layers, renderer.layers, strict=True
        ):
            x, y, _ = origin
            bounds = (
                max(0.0, w - x),
                max(0.0, s - y),
                min(1000.0, w + 5 * g.width - x),
                min(1000.0, s + 5 * g.height - y),
            )
            if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                continue
            camera = replace(cam, origin=cam.origin - origin)
            photo.use(0)
            shadow.use(1)
            renderer.camera(renderer.program, camera, bounds, far)
            for first, count in visible_patches(patches, camera, far):
                vao.render(vertices=int(count), first=int(first))
        rgba, z = renderer.readback()
        return decode_image(scene, cam, rgba, z)


def load_mosaic(root, key, *, crop=None, render=True, far=None):
    crop = crop or (0, 0, 2000, 2000)
    west, south, east, north = crop
    grid = Grid((east - west) // 5, (north - south) // 5, 5, west + 2.5, south + 2.5)
    ground = np.full(grid.shape, np.nan)
    top = np.full(grid.shape, np.nan)
    classes = np.zeros(grid.shape, np.uint8)
    ref = datum(root, key[:-2])
    for tile, src, dst in slices(key, crop):
        shift = datum(root, tile) - ref
        surface = root if tile == TARGET and (root / "surface.npz").is_file() else root / tile
        with (
            np.load(surface / "surface.npz", allow_pickle=False) as elevation,
            np.load(root / tile / "collision.npz", allow_pickle=False) as envelope,
            np.load(root / tile / "reference.npz", allow_pickle=False) as refmap,
        ):
            ground[dst] = elevation["ground_dm"][src].astype(float) / 10 + shift
            top[dst] = envelope["upper_dm"][src].astype(float) / 10 + shift
            if np.any(top[dst] + 1.0e-6 < elevation["top_dm"][src].astype(float) / 10 + shift):
                raise ValueError("invalid collision envelope")
            classes[dst] = np.where(
                envelope["roofs"][src], int(Land.BUILDING), refmap["land"][src]
            )
    centre = (*grid.centre(grid.width // 2, grid.height // 2), 90.0)
    return Scene(
        key,
        grid,
        ground,
        top,
        classes,
        FlightState(centre),
        centre,
        Limits(z_max=180),
        245.0,
        360.0,
        footprint=Footprint(),
        renderer=MosaicCamera(root, key, far) if render else None,
    )
