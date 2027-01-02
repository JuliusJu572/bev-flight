"""Metric views of Swiss open geodata ©swisstopo, in tile-local metres."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .airframe import URBAN_CRUISE, vehicle_limits
from .model import FlightState, Grid, Land, Limits
from .world import Footprint, Scene

TRAIN = ("2677-1250", "2678-1250", "2679-1248", "2685-1252", "2686-1251")
TARGET = "2681-1245"
RIVER = "2679-1250"
ARENA = "2680-1248"
CENTRE = "2683-1247"
CHECK = "2682-1247"
HELD = (TARGET, RIVER, ARENA, CENTRE, CHECK)
MORE = ("2682-1248", "2680-1250", "2681-1248", "2683-1246", "2681-1247", "2683-1252")
BLIND = ("2679-1249", "2682-1246", "2683-1248", "2678-1248", "2686-1252")
IDS = np.array([Land.OTHER, Land.BUILDING, Land.TREE, Land.WATER, Land.ROAD, Land.FIELD], np.uint8)
INDEX = np.zeros(len(Land), np.uint8)
INDEX[IDS] = np.arange(len(IDS), dtype=np.uint8)


def load_tile(root: Path, tile: str, *, crop=None, viewer=False):
    """Only the simulator uses surface and map labels. The sensor sees rendered data."""
    folder = root / tile
    data = root if tile == TARGET and (root / "ortho.jpg").exists() else folder
    x0, y0, x1, y1 = crop or (0, 0, 1000, 1000)
    if not (
        0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000 and all(i % 5 == 0 for i in (x0, y0, x1, y1))
    ):
        raise ValueError("crop must follow the 5 m grid inside the 1 km tile")
    pick = np.s_[y0 // 5 : y1 // 5, x0 // 5 : x1 // 5]
    photo = None
    with Image.open(data / "ortho.jpg") as image:
        box = (x0 * 2, (1000 - y1) * 2, x1 * 2, (1000 - y0) * 2)
        part = image.crop(box)
        texture = np.array(part.convert("RGB"))
        if viewer:
            if crop is None:
                photo = (data / "ortho.jpg").read_bytes()
            else:
                buf = BytesIO()
                part.save(buf, format="JPEG", quality=92, subsampling=0)
                photo = buf.getvalue()
    with np.load(data / "surface.npz", allow_pickle=False) as f:
        ground = f["ground_dm"][pick].astype(float) / 10
        surface = np.maximum(ground, f["top_dm"][pick].astype(float) / 10)
        mesh = f["display"][y0:y1, x0:x1].copy() if viewer else None
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        classes = f["land"][pick].copy()
    grid = Grid(ground.shape[1], ground.shape[0], 5, x0 + 2.5, y0 + 2.5)
    start = (*grid.centre(grid.width // 2, grid.height // 2), 90.0)
    return Scene(
        tile,
        grid,
        ground,
        surface,
        classes,
        FlightState(start),
        start,
        Limits(z_max=180),
        245,
        210,
        footprint=Footprint(),
        ortho=texture,
        photo=photo,
        display_surface=mesh,
    )


def pose(scene, rng, *, frames=4, focus=None, heights=None):
    """Short paired views at fixed surveyed locations with small camera motion."""
    g = scene.grid
    candidates = np.argwhere(scene.semantic == focus) if focus is not None else []
    for attempt in range(60):
        if len(candidates) and attempt < 30:
            j, i = candidates[rng.integers(len(candidates))]
            x, y = np.clip(np.asarray(g.centre(i, j)) + rng.uniform(-75, 75, 2), 60, 940)
        else:
            x, y = rng.uniform(100, 900, 2)
        i, j = g.index(x, y)
        yaw = rng.uniform(-np.pi, np.pi)
        speed = rng.uniform(2.0, 7.5)
        dz = rng.uniform(-1.5, 1.5)
        bend = rng.uniform(-0.15, 0.15)
        z = (
            scene.ground[j, i]
            + rng.choice([16, 25, 35, 45, 60, 80] if heights is None else heights)
            + rng.uniform(-4, 4)
        )
        path = []
        for k in range(frames):
            p = (
                float(x + k * speed * np.cos(yaw)),
                float(y + k * speed * np.sin(yaw)),
                float(z + dz * k),
            )
            a, b = g.index(*p[:2])
            if scene.top[b - 1 : b + 2, a - 1 : a + 2].max() + 6 >= p[2]:
                break
            state = FlightState(
                p,
                (speed * np.cos(yaw), speed * np.sin(yaw), dz),
                yaw + k * bend,
                float(np.arctan2(dz, speed)),
                rng.uniform(-0.04, 0.04),
            )
            path.append(state)
        if len(path) == frames:
            return path
    raise ValueError("no clear crop for the requested clip")


def cameras(state, surround=False):
    """An optional calibrated oblique ring. Never extend the 200/100/100 m scan."""
    from .vision.camera import rig

    pair = rig(state)
    if not surround:
        return pair
    return (*pair, *(rig(replace(state, yaw=state.yaw + n * np.pi / 2))[0] for n in (1, 2, 3)))


def capture(scene, state, seed, *, surround=False):
    """Generate supervision separately from the inputs passed to either learner."""
    from .vision.camera import render
    from .world import visibility

    images = [render(scene, c) for c in cameras(state, surround)]
    rgb = np.stack([im.rgb for im in images])
    depth = np.stack([im.depth for im in images]).astype(np.float32)
    label = INDEX[np.stack([im.semantic for im in images])]
    label[depth <= 0] = len(IDS)
    hit = visibility(scene, state)
    y, x = np.nonzero(hit)
    noise = np.random.default_rng(seed).uniform(-0.75, 0.75, len(x))
    returns = scene.top[y, x] + noise
    return (np.rint(rgb * 255).astype(np.uint8), depth, label, x, y, returns.astype(np.float32))


def mount(
    scene,
    start,
    goal,
    *,
    name,
    mission,
    z_band,
    yaw=0.0,
    speed=2.0,
    cruise=URBAN_CRUISE,
    clearance=0.0,
    timeout=180.0,
    legacy=False,
    datum_m=None,
):
    state = FlightState(start, (speed * np.cos(yaw), speed * np.sin(yaw), 0), yaw)
    if legacy:
        limits = Limits(z_min=z_band[0], z_max=z_band[1], nominal=cruise, clearance=clearance)
    else:
        limits = vehicle_limits(
            z_band, cruise, takeoff_elevation=None if datum_m is None else datum_m + start[2]
        )
    return replace(
        scene, name=name, initial=state, goal=goal, mission=mission, limits=limits, timeout=timeout
    )
