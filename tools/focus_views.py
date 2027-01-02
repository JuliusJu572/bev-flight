"""Generate extra oblique views of small, narrow or confusing surfaces.

Use the existing 19 training and validation areas. No future test requests
or survey classes enter. Select geometries before rendering. The candidate
may be hidden or absent in a frame. Keep every frame, including these misses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from inspection_data import TILES, VALIDATION

from bevflight.model import FlightState, Land
from bevflight.vision.camera import render
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.inspection import SIDE, features, inspection_camera
from bevflight.vision.urban_features import RANGE_ERROR
from bevflight.world import visibility
from bevflight.zurich import INDEX

SEED = 2584985


def regions(land):
    wet = (land == Land.WATER).astype(np.uint8)
    count, membership = cv2.connectedComponents(wet, connectivity=8)
    size = np.bincount(membership.ravel(), minlength=count)[membership]
    d = cv2.distanceTransform(wet, cv2.DIST_L2, 5)
    small = (wet > 0) & (size <= 80)
    edge = (wet > 0) & (d <= 1.5)
    confusing = np.isin(land, [Land.BUILDING, Land.ROAD, Land.TREE, Land.FIELD])
    # Include dry neighbourhoods, even for tiles with mapped water.
    return tuple(np.argwhere(z) for z in (small, edge, confusing, wet > 0))


def draw(scene, sets, rng, n):
    bucket = (0, 1, 2, 0, 1, 2, 3, 2)[n % 8]
    if not len(sets[bucket]):
        bucket = 3 if len(sets[3]) else 2
    pool = sets[bucket]
    if not len(pool):
        raise ValueError("empty capture pool")
    for _ in range(150):
        j, i = pool[rng.integers(len(pool))]
        x, y = scene.grid.centre(i, j)
        yaw = rng.uniform(-np.pi, np.pi)
        radius = rng.uniform(28, 154)
        px = x - radius * np.cos(yaw)
        py = y - radius * np.sin(yaw)
        if not 12 < px < 988 or not 12 < py < 988:
            continue
        a, b = scene.grid.index(px, py)
        h = (
            scene.ground[b, a]
            + float(rng.choice([24, 35, 45, 55, 65, 75, 90, 110, 125, 145]))
            + rng.uniform(-4, 4)
        )
        if h > 180 or h <= scene.top[b - 1 : b + 2, a - 1 : a + 2].max() + 6:
            continue
        return FlightState(
            (px, py, h), yaw=yaw + rng.uniform(-0.38, 0.38), pitch=rng.uniform(-0.05, 0.05)
        ), bucket
    raise ValueError("cannot sample oblique view")


def example(scene, sets, rng, n):
    s, bucket = draw(scene, sets, rng, n)
    cam = inspection_camera(s)
    rgb = render(scene, cam).rgb
    gain = 1.0
    if n % 5:
        gain = rng.uniform(0.62, 1.40)
        tint = rng.uniform(0.93, 1.07, 3)[None, None]
        noise = rng.normal(0.0, rng.uniform(2, 11) / 255.0, rgb.shape)
        rgb = np.clip(rgb * gain * tint + noise, 0, 1).astype(np.float32)
    y, x = np.nonzero(visibility(scene, s))
    top = scene.top[y, x] + rng.uniform(-RANGE_ERROR, RANGE_ERROR, len(x))
    patch, key, (j, i) = features(scene.grid, s, cam, rgb, x, y, top)
    gt = np.full((SIDE, SIDE), 255, np.uint8)
    keep = patch[13, j, i] >= 0.5
    gt[j[keep], i[keep]] = INDEX[scene.semantic[y[key[keep]], x[key[keep]]]]
    a, b = scene.grid.index(*s.position[:2])
    return patch.astype(np.float16), gt, (s.position[2] - scene.ground[b, a], gain, bucket)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-root", type=Path, default=Path("runs/urban"))
    p.add_argument("--out", type=Path, default=Path("runs/focus"))
    p.add_argument("--views", type=int, default=168)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    details = {}
    for i, k in enumerate(TILES):
        f = a.out / (k + ".npz")
        if not a.resume or not f.exists():
            rng = np.random.default_rng(SEED + i)
            sc = load_mesh_tile(a.map_root, k)
            groups = regions(sc.semantic)
            results = [example(sc, groups, rng, n) for n in range(a.views)]
            x, y, meta = map(np.stack, zip(*results, strict=True))
            del results, sc
            tmp = f.with_suffix(".working.npz")
            np.savez(tmp, x=x, y=y, meta=meta, seed=SEED + i)
            tmp.replace(f)
            del x, y, meta
        with np.load(f, allow_pickle=False) as content:
            y = content["y"]
            meta = content["meta"]
            if len(y) != a.views or content["seed"] != SEED + i or len(meta) != a.views:
                raise ValueError("mismatched data")
            details[k] = dict(
                split="dev" if k in VALIDATION else "fit",
                views=len(y),
                count=np.bincount(y[y != 255], minlength=6).tolist(),
                focus=np.bincount(meta[:, 2].astype(int), minlength=4).tolist(),
                agl_range_m=[round(float(g(meta[:, 0])), 3) for g in (np.min, np.max)],
            )
        print(k, details[k]["split"], details[k]["count"], flush=True)
    (a.out / "manifest.json").write_text(
        json.dumps(dict(seed=SEED, tiles=details), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
