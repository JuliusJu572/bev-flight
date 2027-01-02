"""Complete the 3×3 neighborhoods around replay tiles for the viewer only.

Run build_atlas and build_skyline first. Reuse the temporary CityGML shards
from build_skyline. No additional tile enters training or task evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rasterio
from bake_city import bake
from build_atlas import install
from build_skyline import neighbors
from prepare_buildings import combine
from prepare_zurich import ALL, build

from bevflight.zurich import HELD

BORDER = tuple(s for s in neighbors(HELD) if s not in ALL)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("runs/swiss/raw"))
    p.add_argument("--root", type=Path, default=Path("runs/urban"))
    p.add_argument("--cache", type=Path, default=Path("runs/regional"))
    p.add_argument("--temp", type=Path, default=Path("runs/display"))
    p.add_argument("--out", type=Path, default=Path("docs/atlas"))
    p.add_argument("--report", type=Path, default=Path("reports/display-tiles.json"))
    a = p.parse_args()
    catalog = a.out / "index.json"
    atlas = json.loads(catalog.read_text())
    tiles = list(atlas["tiles"])
    shards = sorted(f for f in a.cache.iterdir() if (f / "done.json").is_file())
    if not shards or not all(
        set(BORDER) <= set(json.loads((s / "done.json").read_text())) for s in shards
    ):
        raise ValueError("run build_skyline.py using the same cache first")
    geometry = a.temp / "geometry"
    args = argparse.Namespace(raw=a.raw, root=a.temp, out=a.temp, buildings=geometry, coarse=False)
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024 * 1024):
        for tile in neighbors(HELD):
            if tile in BORDER:
                combine(shards, geometry, tile)
                build(a.raw, a.temp, tile)
                bake(args, tile)
                install(a.temp, a.out, tile)
            elif tile not in tiles:
                install(a.root, a.out, tile)
            if tile not in tiles:
                tiles.append(tile)
    atlas["tiles"] = tiles
    catalog.write_text(json.dumps(atlas, indent=2, ensure_ascii=False) + "\n")
    report = dict(
        credit="©swisstopo",
        display_only=BORDER,
        sources=json.loads((a.temp / "sources-urban.json").read_text()),
        total_web_tiles=len(tiles),
        detail=atlas["detail"],
    )
    a.report.parent.mkdir(exist_ok=True, parents=True)
    a.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("Viewer coverage", len(tiles), "km²")


if __name__ == "__main__":
    main()
