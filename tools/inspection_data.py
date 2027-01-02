"""Generate verifier examples from oblique Zürich photos and bounded range hits.

Each training tile is streamed to disk independently. A route, goal, absolute
tile number and simulation labels never enter the feature constructor.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from bevflight.model import Land
from bevflight.vision.camera import render
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.inspection import SIDE, features, inspection_camera
from bevflight.vision.urban_features import RANGE_ERROR
from bevflight.world import visibility
from bevflight.zurich import INDEX, MORE, TRAIN, pose
from bevflight.zurich_splits import EXPANSION

TILES = (*TRAIN, *MORE, *EXPANSION)
VALIDATION = ("2682-1248", "2684-1248")
SEED = 562817
FOCUS = (None, Land.ROAD, Land.TREE, Land.WATER, None, Land.BUILDING, Land.FIELD, Land.ROAD)


def example(scene, rng, index):
    focus = FOCUS[index % len(FOCUS)]
    s = pose(scene, rng, focus=focus, heights=(20, 30, 40, 50, 65, 80, 95, 115, 145), frames=1)[0]
    if focus is not None:
        y, x = np.nonzero(scene.semantic == focus)
        px, py, _ = s.position
        dx = scene.grid.x0 + x * 5 - px
        dy = scene.grid.y0 + y * 5 - py
        dist = np.hypot(dx, dy)
        candidates = np.flatnonzero((dist > 28.0) & (dist < 130.0))
        if len(candidates):
            k = rng.choice(candidates)
            s = replace(s, yaw=np.arctan2(dy[k], dx[k]) + rng.uniform(-0.55, 0.55))
    cam = inspection_camera(s)
    rgb = render(scene, cam).rgb
    if index % 3:
        gain = rng.uniform(0.68, 1.35)
        noise = rng.normal(0.0, rng.uniform(2, 10) / 255.0, rgb.shape)
        rgb = np.clip(rgb * gain + noise, 0.0, 1.0).astype(np.float32)
    else:
        gain = 1.0
    y, x = np.nonzero(visibility(scene, s))
    z = scene.top[y, x] + rng.uniform(-RANGE_ERROR, RANGE_ERROR, len(x))
    values, ids, (j, i) = features(scene.grid, s, cam, rgb, x, y, z)
    # Weak semantic labels are looked up only after features are final.
    gt = np.full((SIDE, SIDE), 255, np.uint8)
    keep = values[13, j, i] >= 0.5
    gt[j[keep], i[keep]] = INDEX[scene.semantic[y[ids[keep]], x[ids[keep]]]]
    a, b = scene.grid.index(*s.position[:2])
    return values.astype(np.float16), gt, (s.position[2] - scene.ground[b, a], gain)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--views", type=int, default=176)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for i, tile in enumerate(TILES):
        dest = a.out / (tile + ".npz")
        if not a.resume or not dest.is_file():
            scene = load_mesh_tile(a.map_root, tile)
            rng = np.random.default_rng(SEED + i)
            parts = [example(scene, rng, k) for k in range(a.views)]
            x, y, meta = map(np.stack, zip(*parts, strict=True))
            np.savez(dest, x=x, y=y, meta=meta)
            del x, y, parts
        with np.load(dest) as z:
            if len(z["meta"]) != a.views:
                raise ValueError("stale data")
            gt = z["y"]
            r = dict(
                views=len(gt),
                count=np.bincount(gt[gt != 255], minlength=6).tolist(),
                agl_range_m=[round(float(f(z["meta"][:, 0])), 3) for f in (np.min, np.max)],
                split="dev" if tile in VALIDATION else "fit",
            )
            rows[tile] = r
        print(tile, r["split"], r["count"], flush=True)
    (a.out / "manifest.json").write_text(json.dumps(dict(seed=SEED, tiles=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
