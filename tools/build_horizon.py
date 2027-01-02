"""A lightweight, georeferenced background for the viewer only.

Use surveyed elevation and aerial photographs beyond the collision tile.
The visual backdrop does not extend a mission's geometric or semantic coverage.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from prepare_city import RASTER, get
from rasterio.enums import Resampling

WEST, SOUTH = 2676, 1242
SIZE = 12
LANDSCAPE = [f"{x}-{y}" for x in range(WEST, WEST + SIZE) for y in range(SOUTH, SOUTH + SIZE)]


def sources(raw, tile):
    result = []
    for layer, year, fast, full in (
        ("swissimage-dop10", 2025, "2_2056", "0.1_2056"),
        ("swissalti3d", 2026, "2_2056_5728", "0.5_2056_5728"),
    ):
        item = f"{layer}_{year}_{tile}"
        file = f"{item}_{full}.tif"
        if not (raw / file).exists():
            file = f"{item}_{fast}.tif"
        url = f"{RASTER}{layer}/{item}/{file}"
        path = get(raw, file, url)
        result.append((path, url))
    return result


def build(raw, out):
    out.mkdir(exist_ok=True, parents=True)
    photo = Image.new("RGB", (SIZE * 256, SIZE * 256))
    terrain = np.zeros((SIZE * 50, SIZE * 50), np.float32)
    data = {}
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024**2):
        for tile in LANDSCAPE:
            x, y = map(int, tile.split("-"))
            i, j = x - WEST, y - SOUTH
            for k, (path, url) in enumerate(sources(raw, tile)):
                h = hashlib.sha256()
                with path.open("rb") as f:
                    while block := f.read(2**20):
                        h.update(block)
                data[path.name] = dict(sha256=h.hexdigest(), url=url)
                with rasterio.open(path) as src:
                    if (
                        src.crs.to_epsg() != 2056
                        or src.bounds.left != x * 1000
                        or src.bounds.bottom != y * 1000
                    ):
                        raise ValueError(f"wrong georeference for {path}")
                    if k:
                        z = src.read(1, out_shape=(50, 50), resampling=Resampling.average)
                        if not (np.isfinite(z) & (z > 250) & (z < 1350)).all():
                            raise ValueError(f"invalid terrain {tile}")
                        terrain[j * 50 : (j + 1) * 50, i * 50 : (i + 1) * 50] = z[::-1]
                    else:
                        a = src.read(
                            [1, 2, 3], out_shape=(3, 256, 256), resampling=Resampling.average
                        )
                        photo.paste(
                            Image.fromarray(a.transpose(1, 2, 0)), (i * 256, (SIZE - j - 1) * 256)
                        )
    photo.save(out / "horizon.jpg", quality=87, optimize=True)
    z = np.pad(terrain, 1, mode="edge")
    corners = np.rint((z[1:, 1:] + z[:-1, 1:] + z[1:, :-1] + z[:-1, :-1]) * 2.5).astype("<u2")
    (out / "elevation.gz").write_bytes(gzip.compress(corners.tobytes(), mtime=0))
    (out / "horizon.json").write_text(
        json.dumps(
            dict(
                west=WEST,
                south=SOUTH,
                size=SIZE,
                step=20,
                credit="©swisstopo",
                usage="display only",
                sources=data,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("runs/swiss/raw"))
    p.add_argument("--out", type=Path, default=Path("docs/atlas"))
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    a = p.parse_args()
    a.raw.mkdir(parents=True, exist_ok=True)

    def fetch(tile):
        try:
            sources(a.raw, tile)
            return True
        except OSError as e:
            print(tile, str(e)[:120], flush=True)
            return False

    with ThreadPoolExecutor(a.workers) as pool:
        done = list(pool.map(fetch, LANDSCAPE))
    if not all(done):
        raise RuntimeError(f"{done.count(False)} incomplete tiles")
    build(a.raw, a.out)


if __name__ == "__main__":
    main()
