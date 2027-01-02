"""Acquire simulated wide verification views on the original 19 fit tiles only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from inspection_data import FOCUS, TILES, VALIDATION

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.urban_features import RANGE_ERROR
from bevflight.vision.wide import CHANNELS, FOV, HEIGHT, SIDE, TILT, WIDTH, features, photographs
from bevflight.world import visibility
from bevflight.zurich import INDEX, pose

SEED = 850219
HEIGHTS = (15, 20, 25, 30, 35, 40, 50, 65, 80, 95, 115, 145)


def observation(scene, rng, k, *, native=False):
    s = pose(scene, rng, focus=FOCUS[k % len(FOCUS)], heights=HEIGHTS, frames=1)[0]
    # Exactly 1/3 clean. Independent photometric transforms per sensor.
    views = photographs(scene, s, rng if k % 3 else None, train=True)
    y, x = np.nonzero(visibility(scene, s))
    z = scene.top[y, x] + rng.uniform(-RANGE_ERROR, RANGE_ERROR, len(x))
    data, kept, (j, i) = features(scene.grid, s, views, x, y, z, native=native)
    # Look up weak labels only *after* producing the feature tensor.
    labels = np.full((SIDE, SIDE), 255, np.uint8)
    valid = data[13, j, i] >= 0.5
    selected = kept[valid]
    labels[j[valid], i[valid]] = INDEX[scene.semantic[y[selected], x[selected]]]
    ix, iy = scene.grid.index(*s.position[:2])
    return (
        data,
        labels,
        [s.position[2] - scene.ground[iy, ix], int(k % 3 != 0), len(x), len(selected)],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--views", type=int, default=192)
    p.add_argument("--native", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 3 <= a.views <= 768 or a.views % 3:
        p.error("views must be divisible by three and between 3 and 768")
    a.out.mkdir(exist_ok=True, parents=True)
    rows = {}
    for i, tile in enumerate(TILES):
        path = a.out / (tile + ".npz")
        if not path.exists() or not a.resume:
            scene = load_mesh_tile(a.map_root, tile)
            rng = np.random.default_rng(SEED + i)
            x = np.empty((a.views, CHANNELS, SIDE, SIDE), np.float16)
            y = np.empty((a.views, SIDE, SIDE), np.uint8)
            meta = np.empty((a.views, 4))
            for j in range(a.views):
                x[j], y[j], meta[j] = observation(scene, rng, j, native=a.native)
                if (j + 1) % 48 == 0:
                    print(tile, j + 1, flush=True)
            np.savez(path, x=x, y=y, meta=meta, seed=SEED + i, native=a.native, side=SIDE)
            del scene, x, y, meta
        with np.load(path, allow_pickle=False) as d:
            if (
                "side" not in d
                or d["side"] != SIDE
                or len(d["meta"]) != a.views
                or d["seed"] != SEED + i
                or bool(d["native"]) != a.native
            ):
                raise ValueError("stale wide observations")
            labels = d["y"]
            info = d["meta"]
            rows[tile] = dict(
                views=len(labels),
                count=np.bincount(labels[labels != 255], minlength=6).tolist(),
                perturbed=int(info[:, 1].sum()),
                observed=int(info[:, 2].sum()),
                supported=int(info[:, 3].sum()),
                agl_range_m=[round(float(f(info[:, 0])), 3) for f in (np.min, np.max)],
                split="dev" if tile in VALIDATION else "fit",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            print(tile, rows[tile]["split"], rows[tile]["count"], flush=True)
    meta = dict(
        seed=SEED,
        native=a.native,
        side=SIDE,
        channels=CHANNELS,
        rig=[3, WIDTH, HEIGHT, FOV, TILT],
        tiles=rows,
    )
    (a.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
