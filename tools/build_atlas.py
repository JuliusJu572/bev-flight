"""Prepare optional 200 m orthophoto patches for the web viewer.

Images are sourced from the original 10 cm TIFFs. Each patch is independent,
so the camera needs up to four JPEGs to show the 400 m high-resolution area.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import rasterio
from PIL import Image
from rasterio.windows import Window

from bevflight.vision.city_display import raw_ortho
from bevflight.zurich import BLIND, HELD, TARGET
from bevflight.zurich_splits import RESERVE

SURROUND = tuple(f"{x}-{y}" for x in range(2679, 2682) for y in range(1247, 1250))
EXTRA = (
    "2678-1250",
    "2680-1250",
    "2681-1246",
    "2682-1245",
    "2682-1246",
    "2683-1246",
    "2682-1248",
    "2683-1248",
    "2684-1248",
)
CROSS = tuple(f"{x}-{y}" for x in (2684, 2685) for y in (1246, 1247))


def install(root, out, tile):
    folder = out / tile
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("geometry.json", "geometry.gz", "shadow.png", "trees.bin", "ortho.jpg"):
        source = (
            root
            if tile == TARGET and name == "ortho.jpg" and (root / name).exists()
            else root / tile
        )
        shutil.copyfile(source / name, folder / name)


def patches(raw, out, tile, quality):
    folder = out / tile
    folder.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024 * 1024), rasterio.open(raw_ortho(raw, tile)) as src:
        if src.shape != (10000, 10000):
            raise ValueError("expected a 10 cm aerial image")
        for x in range(5):
            for y in range(5):
                name = f"photo-{x}-{y}.jpg"
                values = src.read([1, 2, 3], window=Window(x * 2000, (4 - y) * 2000, 2000, 2000))
                Image.fromarray(values.transpose(1, 2, 0)).save(
                    folder / name, quality=quality, optimize=True
                )
    print(tile, sum(p.stat().st_size for p in folder.glob("photo-*.jpg")), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/urban"))
    p.add_argument("--raw", type=Path, default=Path("runs/swiss/raw"))
    p.add_argument("--out", type=Path, default=Path("docs/atlas"))
    p.add_argument("--quality", type=int, default=86)
    p.add_argument("--area", choices=("held", "all", "meshes"), default="all")
    a = p.parse_args()
    tiles = (
        tuple(dict.fromkeys((*HELD, *SURROUND, *CROSS, *EXTRA, *BLIND, *RESERVE)))
        if a.area != "held"
        else HELD
    )
    for tile in tiles:
        install(a.root, a.out, tile)
        if a.area != "meshes" and tile in HELD:
            patches(a.raw, a.out, tile, a.quality)
    catalog = dict(
        credit="©swisstopo",
        tiles=list(tiles),
        detail=HELD,
        spacing_m=0.1,
        source="https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices",
    )
    (a.out / "index.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
