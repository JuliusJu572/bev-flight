"""Bake one compact offline 3D tile at a time from measured Zürich data.

Buildings come from surveyed CityGML faces. Trees are a rendering approximation
derived from local maxima of DSM minus terrain outside the measured roof mask.
The visual geometry is independent of the posterior seen by the navigator.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from prepare_buildings import TILES, digest

from bevflight.zurich import TARGET

VERTEX = np.dtype([("p", "<u2", (3,)), ("n", "i1", (3,)), ("kind", "u1"), ("aux", "<u2")])
assert VERTEX.itemsize == 12
cv2.setNumThreads(1)


def packed(tri, kind, aux, normal=None):
    if normal is None:
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal = normal / np.maximum(0.00001, np.linalg.norm(normal, axis=1, keepdims=True))
        normal[normal[:, 2] < -0.01] *= -1
        normal = normal[:, None]
    data = np.empty(tri.shape[:2], dtype=VERTEX)
    encoded = np.rint((tri + np.array([512, 512, 128], np.float32)) * 32)
    if encoded.max() > 65535 or encoded.min() < 0:
        raise ValueError("out of bounds geometry")
    data["p"] = encoded
    data["n"] = np.rint(127 * normal.clip(-1, 1))
    data["kind"] = np.asarray(kind).reshape(-1, 1)
    data["aux"] = np.asarray(aux).reshape(-1, 1)
    return data


def terrain(z):
    # Grid vertices from bare terrain only. Ground does not bend up façades.
    h = cv2.resize(z, (250, 250), interpolation=cv2.INTER_AREA)
    h = np.pad(h, 1, mode="edge")
    h = (h[:-1, :-1] + h[1:, :-1] + h[1:, 1:] + h[:-1, 1:]) * 0.25
    y, x = np.mgrid[0:1001:4, 0:1001:4]
    v = np.stack((x, y, h), axis=2).astype(np.float32).reshape(-1, 3)
    i = np.arange(len(v)).reshape(x.shape)[:-1, :-1].reshape(-1, 1)
    tri = i + np.array([0, 1, 252, 0, 252, 251])
    return packed(v[tri.reshape(-1, 3)], 0, 0)


def clip_top(triangles, centres):
    """Maximum z over the portion of each triangle inside one 5 m square.

    The maximum of a linear function on a clipped triangle is at a vertex.
    Such a vertex is on a triangle edge (possibly a vertical segment) or is a
    square corner inside the triangle. Both sets are enumerated in float64.
    A tiny outward tolerance includes exact contacts on both sides of a seam.
    """
    xyz = triangles.astype(np.float64)
    xy = xyz[:, :, :2] - centres[:, None]
    z = xyz[:, :, 2]
    extent = 2.5 + 1e-7
    p, q = xy, np.roll(xy, -1, axis=1)
    ds = q - p
    dz = np.roll(z, -1, axis=1) - z
    enter = np.zeros_like(z)
    leave = np.ones_like(z)
    for a in range(2):
        speed = ds[:, :, a]
        start = p[:, :, a]
        parallel = speed == 0
        div = np.where(parallel, 1.0, speed)
        left = (-extent - start) / div
        right = (extent - start) / div
        enter = np.maximum(enter, np.where(parallel, 0.0, np.minimum(left, right)))
        leave = np.minimum(
            leave,
            np.where(parallel, np.where(abs(start) > extent, -1.0, 1.0), np.maximum(left, right)),
        )
    arg = np.where(dz >= 0, leave, enter)
    maximum = np.where(enter <= leave + 1e-12, z + arg * dz, -np.inf).max(axis=1)
    # An entire square can lie inside a large roof without touching an edge.
    a, b, c = xy.transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=det != 0)
    for x, y in [(-extent, -extent), (extent, -extent), (extent, extent), (-extent, extent)]:
        dx, dy = x - a[:, 0], y - a[:, 1]
        first = (dx * v[:, 1] - dy * v[:, 0]) * inv
        second = (u[:, 0] * dy - u[:, 1] * dx) * inv
        inside = (
            (det != 0) & (first >= -1e-10) & (second >= -1e-10) & (first + second <= 1.0 + 1e-10)
        )
        h = z[:, 0] + first * (z[:, 1] - z[:, 0]) + second * (z[:, 2] - z[:, 0])
        maximum = np.where(inside, np.maximum(maximum, h), maximum)
    return maximum


def covered_heights(tri, top, *, coarse=False):
    """Conservative roof and canopy maxima over intersected five-metre squares.

    Use separating axes of each triangle and a closed 5 m square. The result
    only raises the original surveyed collision surface, never lowers it.
    Include vertical walls, whose plan-view projections can be line segments.
    """
    upper = top.astype(np.float64)
    for start in range(0, len(tri), 8000):
        a = tri[start : start + 8000]
        low = np.floor((a[:, :, :2].min(1) - 0.001) / 5).astype(np.int32).clip(0, 199)
        high = np.floor((a[:, :, :2].max(1) + 0.001) / 5).astype(np.int32).clip(0, 199)
        size = high - low + 1
        counts = size[:, 0] * size[:, 1]
        ids = np.repeat(np.arange(len(low)), counts)
        k = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
        x = low[ids, 0] + k % size[ids, 0]
        y = low[ids, 1] + k // size[ids, 0]
        c = np.stack([x, y], axis=1) * 5 + 2.5
        p = a[ids, :, :2]
        e = p - np.roll(p, 1, axis=1)
        normals = np.stack([e[:, :, 1], -e[:, :, 0]], axis=-1)
        bounds = np.abs(normals).sum(2) * 2.501
        dots = normals @ (p - c[:, None]).transpose(0, 2, 1)
        in_box = ((dots.min(2) <= bounds) & (dots.max(2) >= -bounds)).all(1)
        # The x and y axes are implicit in the candidate rectangle, except
        # for triangles entirely outside this one-kilometre cutout.
        in_box &= ((p.min(1) <= c + 2.501) & (p.max(1) >= c - 2.501)).all(1)
        ix, iy = x[in_box], y[in_box]
        selected = a[ids[in_box]]
        h = selected[:, :, 2].max(1).astype(np.float64)
        if not coarse:
            # Only clip when the highest vertex is outside and the result
            # can actually raise the current surveyed envelope.
            pos = c[in_box]
            peak = selected[np.arange(len(h)), selected[:, :, 2].argmax(1), :2]
            needs = (h > upper[iy, ix]) & (np.abs(peak - pos).max(1) > 2.5)
            if needs.any():
                h[needs] = clip_top(selected[needs], pos[needs])
        np.maximum.at(upper, (iy, ix), h)
    return np.ceil(upper * 10 - 1e-9) / 10


def roof_raster(vertices, material):
    img = np.zeros((1000, 1000), np.uint8)
    for tri in np.rint((vertices[material == 0, :, :2] - 0.5) * 16).astype(np.int32):
        cv2.fillConvexPoly(img, tri, 1, shift=4)
    return img


def extract_trees(ground, surface, mask, texture, seed, dest=None):
    """Represent surveyed canopy peaks with irregular lobes and a short trunk."""
    rng = np.random.default_rng(seed)
    ground = cv2.resize(ground, (1000, 1000), interpolation=cv2.INTER_AREA)
    canopy = cv2.resize(surface, (1000, 1000), interpolation=cv2.INTER_AREA) - ground
    colours = cv2.resize(texture[::-1], (1000, 1000), interpolation=cv2.INTER_AREA)
    rgb = colours.astype(float)
    plant = (rgb[:, :, 1] > 0.89 * rgb[:, :, 0]) & (rgb[:, :, 1] > 0.87 * rgb[:, :, 2])
    occupied = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    elev = np.where(plant & ~occupied & (canopy > 2.6) & (canopy < 43), canopy, 0)
    height = cv2.GaussianBlur(elev.astype(np.float32), (5, 5), 0.85)
    height += rng.normal(0, 0.02, height.shape).astype(np.float32)
    peak = cv2.dilate(height, np.ones((7, 7), np.uint8))
    y, x = np.where((height == peak) & (height > 2.8) & (elev > 3.3))
    if len(x) > 7600:
        selected = np.argpartition(height[y, x], -7600)[-7600:]
        x, y = x[selected], y[selected]
    if len(x) == 0:
        if dest:
            dest.write_bytes(b"")
        return np.empty((0, 3), VERTEX), 0
    z = ground[y, x]
    h = elev[y, x]
    radius = np.clip(h * 0.23, 1.65, 5.4) * rng.uniform(0.77, 1.04, len(x))
    # Partially retain the colour and local lightness of each real crown.
    leaf = cv2.GaussianBlur(colours, (5, 5), 1.4)[y, x].astype(np.float32)
    tone = (0.36 + 0.64 * leaf.mean(1, keepdims=True) / 74).clip(0.58, 1.45)
    leaf = leaf * 0.35 + tone * np.array([36, 55, 21])
    leaf *= rng.uniform(0.88, 1.15, (len(x), 1))
    leaf = leaf.clip(0, 235).astype(np.uint16)
    tint = (leaf[:, 0] // 8) * 2048 + (leaf[:, 1] // 4) * 32 + (leaf[:, 2] // 8)
    if dest:
        # Additional twelve-byte canopy seeds power the close-up viewer. These
        # are estimates from the DSM and are not individual tree survey IDs.
        points = np.stack(
            [(x + 0.5) * 32, (y + 0.5) * 32, (z + 128) * 32, h * 64, radius * 512, tint], axis=1
        )
        dest.write_bytes(np.rint(points).astype("<u2").tobytes())
    # Irregular six-sided rings taper above and below the lidar crest.
    n = len(x)
    phi = rng.uniform(0, 2 * np.pi, (n, 1))
    stack = []
    for shift, r, level in [(0, 0.68, 0.39), (0.53, 1, 0.64), (0, 0.61, 0.87)]:
        a = phi + (np.arange(6) + shift) * np.pi / 3
        width = r * radius[:, None] * rng.uniform(0.78, 1.2, (n, 6))
        stack.append(
            np.stack(
                (
                    x[:, None] + 0.5 + np.cos(a) * width,
                    y[:, None] + 0.5 + np.sin(a) * width,
                    z[:, None] + h[:, None] * (level + rng.uniform(-0.064, 0.064, (n, 6))),
                ),
                2,
            )
        )
    feet = np.column_stack((x + 0.5, y + 0.5, z + 0.22 * h))
    peaks = np.column_stack((x + 0.5, y + 0.5, z + h))
    verts = np.concatenate([*stack, feet[:, None], peaks[:, None]], axis=1).astype(np.float32)
    faces = []
    for i in range(6):
        j = (i + 1) % 6
        faces.extend([(18, j, i), (19, i + 12, j + 12)])
        for inc in (0, 6):
            faces.extend([(inc + i, inc + j, inc + i + 6), (inc + j, inc + j + 6, inc + i + 6)])
    crown = verts[:, np.array(faces)].reshape(-1, 3, 3)
    q = packed(crown, 80, np.repeat(tint, len(faces)))
    # Two crossed ribbons remain readable at the subpixel scale of trunks.
    base = np.column_stack((x + 0.5, y + 0.5, z - 1.0))
    neck = base.copy()
    neck[:, 2] = z + h * 0.58
    trunk = []
    for dx, dy in ((0.17, 0), (0, 0.17)):
        delta = np.array([dx, dy, 0])
        trunk.append(
            np.stack(
                [
                    base - delta,
                    base + delta,
                    neck + delta * 0.52,
                    neck + delta * 0.52,
                    neck - delta * 0.52,
                    base - delta,
                ],
                axis=1,
            ).reshape(-1, 3, 3)
        )
    return np.concatenate([q, packed(np.concatenate(trunk).astype(np.float32), 70, 0)]), n


def bake(args, tile):
    root = args.root
    directory = root / tile
    old = root if tile == TARGET and (root / "ortho.jpg").exists() else directory
    datum = json.loads((directory / "tile.json").read_text())["datum_m"]
    with np.load(old / "surface.npz", allow_pickle=False) as f:
        top = f["top_dm"].astype(np.float64) / 10
    with np.load(args.buildings / tile / "buildings.npz", allow_pickle=False) as f:
        faces = f["vertices"].astype(np.float32) / 32 - np.array([512, 512, datum], np.float32)
        material = f["material"]
        aux = np.rint(f["base"].astype(float) - datum * 32 + 4096).clip(0, 65535).astype(np.uint16)
    mask = roof_raster(faces, material)
    land = {}
    for label, layer, year in (
        ("ground", "swissalti3d", 2026),
        ("surface", "swisssurface3d-raster", 2024),
    ):
        with rasterio.open(args.raw / f"{layer}_{year}_{tile}_0.5_2056_5728.tif") as source:
            land[label] = source.read(1)[::-1].astype(np.float32) - datum
    dest = args.out / tile
    dest.mkdir(parents=True, exist_ok=True)
    with Image.open(old / "ortho.jpg") as photo:
        trees, count = extract_trees(
            land["ground"],
            land["surface"],
            mask,
            np.asarray(photo),
            int(tile.replace("-", "")),
            dest / "trees.bin",
        )
    if getattr(args, "trees_only", False):
        return
    groups = [terrain(land["ground"]), packed(faces, material + 1, aux), trees]
    bound = covered_heights(faces, top, coarse=args.coarse)
    # The display canopy is a geometric approximation. Constrain it to the
    # measured surface in its own cell and carry its true extent into scoring.
    tree_tri = trees["p"].astype(np.float32) / 32 - np.array([512, 512, 128], np.float32)
    bound = covered_heights(tree_tri, bound, coarse=args.coarse)
    bound = covered_heights(
        groups[0]["p"].astype(np.float32) / 32 - np.array([512, 512, 128], np.float32),
        bound,
        coarse=args.coarse,
    )
    # Order 125 m patches for coarse frustum rejection. Triangles stay whole.
    grid = np.concatenate(groups)
    del groups
    centres = grid["p"][:, :, :2].astype(np.float32).mean(1) / 32 - 512
    ids = (centres / 125).astype(int).clip(0, 7)
    keys = ids[:, 1] * 8 + ids[:, 0]
    order = np.argsort(keys, kind="stable")
    areas = []
    offset = 0
    target = dest / "geometry.gz"
    with (
        target.open("wb") as fp,
        gzip.GzipFile(filename="", mode="wb", fileobj=fp, compresslevel=5, mtime=0) as stream,
    ):
        for n in np.bincount(keys, minlength=64):
            if not n:
                continue
            a = grid[order[offset : offset + n]]
            p = a["p"].reshape(-1, 3).astype(np.float32) / 32 - [512, 512, 128]
            areas.append([int(offset) * 3, int(n) * 3, *p.min(0), *p.max(0)])
            stream.write(a.tobytes())
            offset += n
    # Conservative visual shadow height along a fixed sun direction.
    dsm = cv2.resize(land["surface"], (1000, 1000), interpolation=cv2.INTER_AREA)
    shadow = dsm.copy()
    for j in range(1, 1000):
        shadow[j, 1:] = np.maximum(shadow[j, 1:], shadow[j - 1, :-1] - 1.57)
    shadow_image = np.rint(shadow * 1.5 + 24).clip(0, 255).astype(np.uint8)
    Image.fromarray(shadow_image).save(dest / "shadow.png")
    roof = mask.reshape(200, 5, 200, 5).sum((1, 3)) >= 2
    np.savez_compressed(
        dest / "collision.npz", upper_dm=np.rint(bound * 10).astype(np.int16), roofs=roof
    )
    meta = dict(
        tile=tile,
        datum_m=datum,
        credit="©swisstopo",
        format=1,
        triangles=len(grid),
        building_triangles=len(material),
        wall_triangles=int((material > 0).sum()),
        trees=count,
        patches=areas,
        geometry_bytes=target.stat().st_size,
        sha256=digest(target),
    )
    (dest / "geometry.json").write_text(
        json.dumps(meta, separators=(",", ":"), ensure_ascii=False) + "\n"
    )
    print(
        tile,
        len(grid),
        len(material),
        count,
        round(target.stat().st_size / 1e6, 2),
        "MB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("runs/swiss/raw"))
    p.add_argument("--root", type=Path, default=Path("runs/urban"))
    p.add_argument("--out", type=Path, default=Path("runs/urban"))
    p.add_argument("--buildings", type=Path, default=Path("runs/geometry"))
    p.add_argument("--trees-only", action="store_true")
    p.add_argument(
        "--coarse", action="store_true", help="reproduce the legacy whole-triangle upper bound"
    )
    p.add_argument("--tiles", nargs="+", choices=TILES, default=TILES)
    args = p.parse_args()
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024 * 1024):
        for tile in args.tiles:
            bake(args, tile)


if __name__ == "__main__":
    main()
