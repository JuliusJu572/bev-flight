"""Prepare a small Zürich experiment from swisstopo open geodata. See DATA.md."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import shutil
import time
import urllib.request
from pathlib import Path

import mapbox_vector_tile
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely import affinity
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

TRAIN = ("2677-1250", "2678-1250", "2679-1248", "2685-1252", "2686-1251")
TARGET = "2681-1245"
CITY = (*TRAIN, TARGET)
PIXELS = 2000
HALF_WORLD = 20037508.342789244
TO_WEB = Transformer.from_crs(2056, 3857, always_xy=True)
TO_LV = Transformer.from_crs(3857, 2056, always_xy=True)
CLASSES = ("other", "buildings", "trees", "water", "road", "pitch")
TILES = "https://vectortiles.geo.admin.ch/tiles/ch.swisstopo.base.vt/v1.0.0/14"
RASTER = "https://data.geo.admin.ch/ch.swisstopo."
SOURCES = {}


def get(raw, name, url):
    path = raw / name
    if not path.exists():
        for i in range(4):
            try:
                part = path.with_suffix(".part")
                with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as fp:
                    shutil.copyfileobj(response, fp)
                    if (size := response.headers.get("Content-Length")) and int(size) != fp.tell():
                        raise OSError("incomplete response")
                part.replace(path)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(2**i)
    # Some mirrors ignore Accept-Encoding. Hash the uncompressed protobuf
    # so a cached vector tile is identical across HTTP clients.
    if name.endswith(".pbf"):
        raw_tile = path.read_bytes()
        if raw_tile.startswith(b"\x1f\x8b"):
            decoded = gzip.decompress(raw_tile)
            part = path.with_suffix(".decoded")
            part.write_bytes(decoded)
            part.replace(path)
    if name not in SOURCES:
        sha = hashlib.sha256()
        with path.open("rb") as fp:
            for chunk in iter(lambda: fp.read(1 << 20), b""):
                sha.update(chunk)
        SOURCES[name] = {"url": url, "sha256": sha.hexdigest()}
    return path


def fetch_raster(raw, tile, layer, year, spec):
    item = f"{layer}_{year}_{tile}"
    name = f"{item}_{spec}.tif"
    file = get(raw, name, f"{RASTER}{layer}/{item}/{name}")
    with rasterio.open(file) as src:
        x, y = [int(k) * 1000 for k in tile.split("-")]
        if tuple(src.bounds) != (x, y, x + 1000, y + 1000) or src.crs.to_epsg() != 2056:
            raise ValueError(f"unexpected transform in {file}")
        array = src.read(
            out_shape=(src.count, PIXELS, PIXELS), resampling=rasterio.enums.Resampling.average
        )
        if src.nodata is not None and (array == src.nodata).any():
            raise ValueError("tile has missing pixels")
    return array


def vector_layers(raw, tile):
    """PBF coordinates are y-up after decoding. The raster is north-up."""
    x0, y0 = (int(k) * 1000 for k in tile.split("-"))
    clip = box(x0, y0, x0 + 1000, y0 + 1000)
    corners = [TO_WEB.transform(x, y) for x in (x0, x0 + 1000) for y in (y0, y0 + 1000)]
    tiles = {
        (math.floor(8192 * (1 + x / HALF_WORLD)), math.floor(8192 * (1 - y / HALF_WORLD)))
        for x, y in corners
    }
    vectors = {k: [] for k in (*CLASSES, "school", "sport")}
    for tx, ty in sorted(tiles):
        file = get(raw, f"14_{tx}_{ty}.pbf", f"{TILES}/{tx}/{ty}.pbf")
        layers = mapbox_vector_tile.decode(file.read_bytes())
        for layer in (
            "landcover",
            "landuse",
            "landcover_pt",
            "transportation",
            "water",
            "building",
        ):
            if layer not in layers:
                continue
            extent = layers[layer]["extent"]
            span = 2 * HALF_WORLD / 16384
            a, b = -HALF_WORLD + tx * span, HALF_WORLD - (ty + 1) * span
            size = span / extent
            xy = [((x - a) / size, (y - b) / size) for x, y in corners]
            bbox = box(
                min(i for i, _ in xy) - 24,
                min(j for _, j in xy) - 24,
                max(i for i, _ in xy) + 24,
                max(j for _, j in xy) + 24,
            )
            for feature in layers[layer]["features"]:
                kind = feature["properties"].get("class")
                radius = 0
                if layer == "landcover" and kind == "wood":
                    key = "trees"
                elif layer == "landuse" and kind == "pitch":
                    key = "sport"
                elif layer == "landuse" and kind in ("school", "college", "university"):
                    key = "school"
                elif layer == "landcover_pt" and kind == "tree":
                    key, radius = "trees", 2.8
                elif layer == "transportation" and kind in (
                    "minor",
                    "primary",
                    "secondary",
                    "motorway",
                    "trunk",
                    "tertiary",
                ):
                    key, radius = (
                        "road",
                        {"minor": 2.3, "motorway": 5.2, "primary": 4.0}.get(kind, 3.4),
                    )
                elif layer == "water":
                    key = "water"
                elif layer == "building":
                    key = "buildings"
                else:
                    continue
                geometry = shape(feature["geometry"])
                if not bbox.intersects(geometry):
                    continue
                projected = transform(
                    TO_LV.transform, affinity.affine_transform(geometry, [size, 0, 0, size, a, b])
                )
                if radius:
                    projected = projected.buffer(radius, quad_segs=4)
                if not projected.is_valid:
                    projected = projected.buffer(0)
                if projected.intersects(clip):
                    vectors[key].append(affinity.translate(projected, xoff=-x0, yoff=-y0))
    candidates = []
    sports = unary_union(vectors["sport"])
    for poly in getattr(sports, "geoms", [sports]):
        if poly.area < 1800:
            continue
        rect = poly.minimum_rotated_rectangle
        coords = np.asarray(rect.exterior.coords)
        sides = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        a, b = float(sides.max()), float(sides.min())
        if not (
            67 <= a <= 130
            and 40 <= b <= 89
            and 1.23 <= a / b <= 2.2
            and poly.area / rect.area > 0.74
        ):
            continue
        center = poly.centroid
        if not (0 <= center.x < 1000 and 0 <= center.y < 1000):
            continue
        candidates.append(
            dict(
                center=[round(center.x, 1), round(center.y, 1)],
                size=[round(a, 1), round(b, 1)],
                quad=coords[:4].round(1).tolist(),
            )
        )
        vectors["pitch"].append(poly)
    return vectors, candidates


def mask(polys):
    if not polys:
        return np.zeros((PIXELS, PIXELS), np.uint8)
    return rasterize(
        [(p, 1) for p in polys],
        (PIXELS, PIXELS),
        transform=from_origin(0, 1000, 0.5, 0.5),
        dtype="uint8",
    )


def prepare(raw, out, tile):
    folder = out / tile
    folder.mkdir(parents=True, exist_ok=True)
    rgb = fetch_raster(raw, tile, "swissimage-dop10", 2025, "0.1_2056")
    Image.fromarray(rgb.transpose(1, 2, 0)).save(folder / "ortho.jpg", quality=93, subsampling=0)
    vectors, pitches = vector_layers(raw, tile)
    print(tile, [(p["center"], p["size"]) for p in pitches], flush=True)
    target = np.zeros((PIXELS, PIXELS), np.uint8)
    for name in ("trees", "road", "water", "buildings", "pitch"):
        target[mask(vectors[name]) > 0] = CLASSES.index(name)
    Image.fromarray(target).save(folder / "classes.png")
    Image.fromarray(mask(vectors["school"]) * 255).save(folder / "school.png")
    (folder / "sports.json").write_text(json.dumps(pitches, indent=2) + "\n")
    if tile == TARGET:
        surface = fetch_raster(raw, tile, "swisssurface3d-raster", 2024, "0.5_2056_5728")[0]
        ground = fetch_raster(raw, tile, "swissalti3d", 2026, "0.5_2056_5728")[0]

        def pool(a, op):
            return op(a[::-1].reshape(200, 10, 200, 10), axis=(1, 3))

        top = np.maximum(ground, surface)
        # Local z datum is 410 m. Store integer decimetres, heights rounded up.
        g = np.rint((pool(ground, np.mean) - 410) * 10).astype(np.int16)
        z = np.ceil((pool(top, np.max) - 410) * 10).astype(np.int16)
        # A 1 m vertex mesh for the viewer. Navigation sees only 5 m columns.
        mesh = top[::-1].reshape(1000, 2, 1000, 2).mean(axis=(1, 3))
        mesh = np.rint(2 * (mesh - 410)).clip(0, 255).astype(np.uint8)
        np.savez_compressed(folder / "surface.npz", ground_dm=g, top_dm=z, display=mesh)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=Path("runs/swiss/raw"))
    cli.add_argument("--out", type=Path, default=Path("runs/swiss/tiles"))
    cli.add_argument("--tiles", nargs="+", choices=CITY, default=CITY)
    args = cli.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_CACHEMAX=48 * 1024**2):
        for tile in args.tiles:
            prepare(args.raw, args.out, tile)
    (args.out / "sources.json").write_text(json.dumps(SOURCES, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
