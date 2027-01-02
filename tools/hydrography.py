"""Separate rivers, lakes and pools in the original federal evaluation layer.

The simulator's six-way Land.WATER class merges these three. This adds a
post-flight diagnostic only. Do not supply these grids to a policy, a
grounding model, a chart or the moving camera. The inputs are ©swisstopo.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from bevflight.model import Land
from bevflight.report import dumps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports"
OUT = BASE / "hydro"
PANELS = ("urban", "field", "outer", "valley", "east")
NAMES = ("none", "river", "lake", "pool", "other")
SIZE = 200
WINDOW = (0, 0, 1000, 1000)


def read(path):
    return json.loads(path.read_text("utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def locations():
    items = {}
    for area in PANELS:
        manifest = read(BASE / f"{area}-tiles.json")
        for keys in manifest["split"].values():
            for key in keys:
                if key in items:
                    raise ValueError("nonunique study area")
                items[key] = area, manifest["sha256"][f"{key}/reference.npz"]
    return items


@lru_cache(maxsize=32)
def bodies(raw, tx, ty):
    import mapbox_vector_tile
    from prepare_city import HALF_WORLD, TILES, TO_LV, get
    from shapely import affinity, transform
    from shapely.geometry import shape

    data = get(raw, f"14_{tx}_{ty}.pbf", f"{TILES}/{tx}/{ty}.pbf")
    layer = mapbox_vector_tile.decode(data.read_bytes()).get("water")
    if layer is None:
        return ()
    span = 2 * HALF_WORLD / 16384
    a, b = -HALF_WORLD + tx * span, HALF_WORLD - (ty + 1) * span
    size = span / layer["extent"]
    objects = []
    for feature in layer["features"]:
        name = feature["properties"].get("class")
        poly = shape(feature["geometry"])
        geom = transform(
            affinity.affine_transform(poly, [size, 0, 0, size, a, b]),
            TO_LV.transform,
            interleaved=False,
        )
        if not geom.is_valid:
            geom = geom.buffer(0)
        objects.append((name if name in NAMES[1:4] else "other", geom))
    return objects


def tag(raw, key, ref):
    from prepare_city import HALF_WORLD, TO_WEB, mask
    from prepare_zurich import pool
    from shapely import affinity
    from shapely.geometry import box

    x0, y0 = (int(p) * 1000 for p in key.split("-"))
    clip = box(x0, y0, x0 + 1000, y0 + 1000)
    corners = [TO_WEB.transform(x, y) for x in (x0, x0 + 1000) for y in (y0, y0 + 1000)]
    tiles = {
        (math.floor(8192 * (1 + x / HALF_WORLD)), math.floor(8192 * (1 - y / HALF_WORLD)))
        for x, y in corners
    }
    geometry = {kind: [] for kind in NAMES[1:]}
    for tx, ty in sorted(tiles):
        for kind, shape in bodies(raw, tx, ty):
            if shape.intersects(clip):
                geometry[kind].append(affinity.translate(shape, xoff=-x0, yoff=-y0))
    parts = [pool(mask(geometry[kind]), np.sum) for kind in NAMES[1:]]
    count = np.stack(parts)
    wet = ref == Land.WATER
    if (count.sum(axis=0)[wet] <= 25).any():
        raise ValueError("water label cannot be traced to its original vector source " + key)
    grid = np.where(wet, 1 + count.argmax(axis=0), 0).astype(np.uint8)
    return grid, int(np.count_nonzero(wet & ((count > 0).sum(0) > 1)))


def summary(key, grid):
    if grid.shape != (SIZE, SIZE) or grid.dtype != np.uint8 or grid.max() >= len(NAMES):
        raise ValueError("invalid evaluation channel " + key)
    return dict(
        sha256=sha256(grid.tobytes()).hexdigest(),
        counts=dict(
            zip(NAMES, np.bincount(grid.ravel(), minlength=len(NAMES)).tolist(), strict=True)
        ),
    )


def reconstruct(a):
    from prepare_city import SOURCES

    a.raw.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    grids, details, mixed, roofs = {}, {}, {}, {}
    inventories = {area: read(BASE / f"{area}-tiles.json")["sha256"] for area in PANELS}
    for key, (area, expected) in sorted(locations().items()):
        f = getattr(a, area) / key / "reference.npz"
        if digest(f) != expected:
            raise ValueError("different underlying study " + key)
        with np.load(f, allow_pickle=False) as p:
            grid, mixed[key] = tag(a.raw, key, p["land"])
        geometry = f.with_name("collision.npz")
        if digest(geometry) != inventories[area][f"{key}/collision.npz"]:
            raise ValueError("different roof envelope " + key)
        with np.load(geometry, allow_pickle=False) as mesh:
            mask = mesh["roofs"]
            roofs[key] = int(np.count_nonzero(mask & (grid > 0)))
            grid[mask] = 0
        grids[key] = grid
        details[key] = summary(key, grid)
        print(key, *details[key]["counts"].values(), flush=True)
    np.savez_compressed(OUT / "subtypes.npz", **grids)
    info = dict(
        credit="©swisstopo · ch.swisstopo.base.vt · level 14 · water class",
        scope="After-flight checks only. LV95 south-up 5 m. Weak reference, not a measurement of live water.",
        rule="Restrict to the archived WATER cells outside the mesh roof mask. Take largest 0.5 m subcell area, tie by order of names.",
        names=list(NAMES),
        tiles=details,
        mixed=mixed,
        removed_by_mesh=roofs,
        source={k: v for k, v in sorted(SOURCES.items()) if k.endswith(".pbf")},
    )
    (OUT / "inventory.json").write_text(dumps(info) + "\n")


def grids():
    info = read(OUT / "inventory.json")
    keys = locations()
    if info["names"] != list(NAMES) or set(info["tiles"]) != set(keys):
        raise ValueError("wrong evaluation split")
    with np.load(OUT / "subtypes.npz", allow_pickle=False) as pack:
        if set(pack.files) != set(keys):
            raise ValueError("incomplete labels")
        verified = {}
        for k in keys:
            m = pack[k]
            if summary(k, m) != info["tiles"][k]:
                raise ValueError("changed river reference " + k)
            verified[k] = m
        return verified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in PANELS:
        p.add_argument("--" + name, type=Path, default=ROOT / "runs" / name)
    p.add_argument("--raw", type=Path, default=ROOT / "runs/swiss/raw")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check:
        reconstruct(a)
    m = grids()
    print(
        len(m),
        "tiles",
        dict(
            zip(
                NAMES,
                np.bincount(np.stack(list(m.values())).ravel(), minlength=len(NAMES)).tolist(),
                strict=True,
            )
        ),
    )


if __name__ == "__main__":
    main()
