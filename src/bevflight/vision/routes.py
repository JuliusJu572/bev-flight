"""Procedural routes for variable-range, variable-history visual training."""

from __future__ import annotations

from math import pi

import numpy as np

from ..model import FlightState, Grid, Land, Limits
from ..world import Footprint, Scene
from .camera import projection, render, rig

FAMILIES = (
    "residential",
    "estuary",
    "orchard",
    "heights",
    "terminal",
    "prairie",
    "hills",
    "junction",
)
ROUTES = {"routes": (41771, 16384), "routes_dev": (11991, 192), "routes_test": (71173, 512)}
FIELDS = (
    "family",
    "agl_m",
    "front_m",
    "rear_m",
    "side_m",
    "route_m",
    "clip_m",
    "step_m",
    "hfov",
    "slant_m",
)
HISTORY = 6


def layout(rng: np.random.Generator, family: str, grid: Grid):
    """Create a fresh static landscape. Heights are world z, in metres."""
    x, y = np.meshgrid(*grid.axes())
    x0, y0 = grid.x0, grid.y0
    length, width = grid.cell * grid.width, grid.cell * grid.height
    phase = rng.uniform(-pi, pi)
    rolling = family in ("hills", "prairie", "orchard")
    relief = rng.uniform(6, 21) if rolling else rng.uniform(0, 4)
    ground = relief * (1 + np.sin(x / 90 + phase) * np.cos(y / 85 + phase)) * 0.5
    base = {
        "residential": Land.PAVEMENT,
        "terminal": Land.PARKING,
        "estuary": Land.SAND,
        "hills": Land.ROCK,
        "prairie": Land.FIELD,
    }.get(family, Land.GRASS)
    label = np.full(grid.shape, base, dtype=np.uint8)
    height = np.zeros(grid.shape)

    def paint(mask, kind, h=0.0):
        label[mask] = kind
        height[mask] = h

    def band(offset=0.0):
        return offset + 48 * np.sin(x / rng.uniform(54, 112) + phase)

    def scatter(count, kinds, r_min=4, r_max=18, round_shape=False):
        # Work on bounded patches instead of allocating one world per object.
        for _ in range(count):
            k = kinds[int(rng.integers(len(kinds)))]
            col, row = rng.integers((0, 0), (grid.width, grid.height))
            rx, ry = rng.uniform(r_min, r_max, size=2) / grid.cell
            i, j = int(np.ceil(rx)), int(np.ceil(ry))
            ix = slice(max(0, row - j), row + j + 1), slice(max(0, col - i), col + i + 1)
            dx = (x[ix] - x0 - col * grid.cell) / (rx * grid.cell)
            dy = (y[ix] - y0 - row * grid.cell) / (ry * grid.cell)
            area = (
                (dx**2 + dy**2 <= 1) if round_shape else (np.maximum(np.abs(dx), np.abs(dy)) <= 1)
            )
            up = 0
            if k in (Land.BUILDING, Land.TOWER, Land.WALL):
                up = rng.uniform(7, 95 if family == "heights" else 46)
            elif k in (Land.TREE, Land.SHRUB, Land.BRIDGE, Land.ROCK):
                up = rng.uniform(1, 22)
            label[ix][area] = k
            height[ix][area] = up

    n = max(12, round(length * width / 1500))
    scatter(n // 2, list(Land), 5, 20)
    if family in ("residential", "heights", "junction"):
        scatter(n, [Land.BUILDING, Land.TOWER, Land.WALL, Land.BUILDING, Land.PARKING], 6, 21)
        step = rng.uniform(46, 95)
        paint((np.abs((x + 17) % step - 10) < 6) | (np.abs((y - 19) % step - 10) < 6), Land.ROAD)
        scatter(n // 4, [Land.TREE, Land.SHRUB], 4, 10, True)
    elif family in ("orchard", "prairie", "hills"):
        scatter(
            n if family == "orchard" else n // 2,
            [Land.TREE, Land.SHRUB, Land.TREE, Land.ROCK],
            4,
            14,
            True,
        )
        paint(abs(y - band()) < rng.uniform(4, 9), Land.ROAD)
        scatter(n // 8, [Land.BUILDING, Land.TOWER, Land.TREE], 6, 16)
    elif family == "terminal":
        scatter(n // 2, [Land.BUILDING, Land.PLATFORM, Land.TOWER, Land.WALL], 6, 24)
        paint(np.abs(y - 35) < 4, Land.RAIL)
        paint(y < band(-25), Land.WATER)
        paint(np.abs(y + 35) < 8, Land.ROAD)
    else:
        scatter(n // 2, [Land.TREE, Land.SHRUB, Land.SOIL, Land.ROCK], 5, 19, True)
        water = band()
        paint(np.abs(y - water) < rng.uniform(12, 38), Land.WATER)
        paint((np.abs(x % 130 - 55) < 6) & (np.abs(y - water) < 48), Land.BRIDGE, 9)
    return ground, ground + height, label


def describe(split: str, index: int):
    """Balance route size, altitude, range and scene using independent draws."""
    seed, total = ROUTES[split]
    if not 0 <= index < total:
        raise IndexError(index)
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    family = index % len(FAMILIES)
    length = float(rng.choice([60, 140, 280, 520, 820]))
    width = float(rng.choice([220, 310, 440]))
    agl = rng.uniform(*[(6, 13), (13, 26), (26, 48), (48, 75)][int(rng.integers(4))])
    scale = float(rng.choice([0.25, 0.50, 0.75, 1.0, 1.0]))
    foot = Footprint(200 * scale, 100 * scale, 100 * scale)
    # A 200 m forward BEV limit and the oblique camera range are different.
    clip_range = float(np.ceil(np.hypot(np.hypot(foot.front, foot.side), max(40, agl + 16))))
    hfov = float(rng.choice([82, 96, 100, 100, 112]))
    step = rng.uniform(1, min(length / 5, 16))
    return rng, family, length, width, agl, foot, clip_range, hfov, step


def sample_route(split: str, index: int):
    """Sample a contiguous window of six poses along a longer virtual route."""
    rng, k, length, width, agl, foot, radius, hfov, step = describe(split, index)
    margin = 140
    grid = Grid(1 + int((length + 2 * margin) / 5), 1 + int(width / 5), 5.0, -margin, -width / 2)
    ground, top, label = layout(rng, FAMILIES[k], grid)
    reverse = rng.random() < 0.5
    span = step * (HISTORY - 1)
    end = rng.uniform(span, length)
    t = np.arange(1 - HISTORY, 1)
    dx = end + step * t
    x = length - dx if reverse else dx
    y0 = rng.uniform(-35, 35)
    slope = rng.uniform(-0.42, 0.42)
    y = y0 + slope * step * t + 8 * np.sin(0.17 * t)
    yaw = rng.uniform(-0.38, 0.38) + t * rng.uniform(-0.13, 0.13)
    if reverse:
        yaw += pi
    i, j = grid.index(x[-1], y[-1])
    target = ground[j, i] + agl
    up = rng.uniform(-1.5, 1.5)
    roll, pitch = rng.uniform(-0.14, 0.14), rng.uniform(-0.40, 0.25)
    states = []
    for xx, yy, angle, lag in zip(x, y, yaw, t, strict=True):
        i, j = grid.index(xx, yy)
        z = max(target + up * lag, ground[j, i] + 4.0)
        states.append(
            FlightState(
                (xx, yy, z), yaw=angle, pitch=pitch + rng.uniform(-0.035, 0.035), roll=roll
            )
        )
        # Never put the simulated camera inside a solid.
        if top[j, i] + 2 > z:
            top[j, i] = ground[j, i]
            label[j, i] = Land.ROAD
    scene = Scene(
        FAMILIES[k],
        grid,
        ground,
        top,
        label,
        states[0],
        states[-1].position,
        Limits(z_min=1, z_max=140),
        radius,
        footprint=foot,
    )
    track = np.array([s.position for s in states])
    dist = float(np.linalg.norm(np.diff(track, axis=0), axis=1).sum())
    info = np.array(
        [k, agl, foot.front, foot.rear, foot.side, length, dist, step, hfov, radius],
        dtype=np.float32,
    )
    return scene, states, info


def route_clip(split: str, index: int):
    scene, states, info = sample_route(split, index)
    images, matrices = [], []
    for state in states:
        cameras = rig(state, hfov=float(info[-2]))
        views = [render(scene, c) for c in cameras]
        images.append([im.rgb.transpose(2, 0, 1) for im in views])
        matrices.append([projection(c) for c in cameras])
    return (
        np.asarray(images, dtype=np.float16),
        np.asarray(matrices, dtype=np.float32),
        np.asarray([im.semantic for im in views], dtype=np.uint8),
        np.asarray([im.depth for im in views], dtype=np.float32),
        info,
    )
