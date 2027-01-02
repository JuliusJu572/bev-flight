"""Download and bake the eight optional out-of-area Zürich trials.

All rasters and CityGML inputs use the same releases as the earlier 42 tiles.
Reuse the original archives, keeping shards in a separate, restartable cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rasterio
from bake_city import bake
from east_panel import SHEETS as EAST_SHEETS
from east_panel import area
from geography import SHEETS as VALLEY_SHEETS
from prepare_buildings import combine, get, split
from prepare_zurich import ALL, build

SHEETS = (
    "1091-14",
    "1091-32",
    "1091-23",
    "1091-41",
    "1091-34",
    "1091-43",
    "1091-12",
    "1091-21",
    "1091-22",
    "1091-24",
    "1091-42",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("runs/swiss/raw"))
    p.add_argument("--geometry", type=Path, default=Path("runs/lod2"))
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--buildings", type=Path, default=Path("runs/field-geometry"))
    p.add_argument("--stage", choices=("raster", "buildings", "mesh", "all"), default="all")
    p.add_argument("--inventory", type=Path, default=Path("reports/zurich-buildings.json"))
    p.add_argument("--outer", action="store_true", help="build the independent follow-up panel")
    p.add_argument("--east", action="store_true", help="Zürich east transfer panel")
    p.add_argument("--valley", action="store_true", help="Limmat valley transfer panel")
    a = p.parse_args()
    panel = area(not (a.outer or a.valley or a.east), a.outer, a.valley, a.east)
    sheets = VALLEY_SHEETS if a.valley else SHEETS
    if a.east:
        sheets = EAST_SHEETS
        if a.root == Path("runs/field"):
            a.root = Path("runs/east")
        if a.buildings == Path("runs/field-geometry"):
            a.buildings = Path("runs/east-geometry")
    if a.valley:
        if a.root == Path("runs/field"):
            a.root = Path("runs/valley")
        if a.buildings == Path("runs/field-geometry"):
            a.buildings = Path("runs/valley-geometry")
        if a.inventory == Path("reports/zurich-buildings.json"):
            a.inventory = Path("reports/valley-buildings.json")
    if a.outer:
        if a.root == Path("runs/field"):
            a.root = Path("runs/outer")
        if a.buildings == Path("runs/field-geometry"):
            a.buildings = Path("runs/outer-geometry")
    if set(panel).intersection(ALL) or len(set(panel)) != 8:
        raise ValueError("independent survey required")
    if a.stage in ("all", "raster"):
        a.raw.mkdir(exist_ok=True, parents=True)
        with rasterio.Env(GDAL_CACHEMAX=48 * 1024**2):
            for tile in panel:
                print("survey", tile, flush=True)
                build(a.raw, a.root, tile)
    if a.stage in ("all", "buildings"):
        a.geometry.mkdir(exist_ok=True, parents=True)
        catalog = json.loads(a.inventory.read_text())["assets"]
        parts = []
        for name in sheets:
            folder = a.buildings / "shards" / name
            src = get(a.geometry, name, catalog[name])
            marker = folder / "done.json"
            if not marker.exists() or set(json.loads(marker.read_text())) != set(panel):
                if folder.exists():
                    for key in panel:
                        (folder / (key + ".dat")).unlink(missing_ok=True)
                split(src, folder, panel)
            parts.append(folder)
        data = {tile: combine(parts, a.buildings, tile) for tile in panel}
        (a.buildings / "geometry.json").write_text(
            json.dumps(dict(sheets=sheets, tiles=data), indent=2) + "\n"
        )
    if a.stage in ("all", "mesh"):
        a.coarse = False
        a.out = a.root
        with rasterio.Env(GDAL_CACHEMAX=32 * 1024**2):
            for tile in panel:
                bake(a, tile)


if __name__ == "__main__":
    main()
