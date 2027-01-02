"""Three new contiguous regions, without feedback from earlier flights.

There are 24 extra square kilometres beyond the earlier 74. A data-only
preflight found the swissSURFACE3D raster unavailable at 2684-1243. The
southern 4 x 2 km rectangle was shifted west by one tile before acquisition.
Each region is included in full, including hills, water and sparse coverage.
No route or evaluation results determine inclusion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from hydrography import ROOT, digest, locations, read
from package_zurich import NOTICE

REPORT = ROOT / "reports/transfer24"
MANIFEST = ROOT / "reports/transfer24-tiles.json"
SHEETS = ROOT / "reports/transfer24-buildings.json"
MAPS = ROOT / "examples/zurich/transfer24-cover"
REGIONS = {
    name: tuple(f"{x}-{y}" for x in range(i, i + 4) for y in range(j, j + 2))
    for name, i, j in [
        ("western", 2673, 1248),
        ("southern", 2680, 1242),
        ("southeastern", 2686, 1246),
    ]
}
AREA = {k: region for region, tiles in REGIONS.items() for k in tiles}
KEYS = tuple(AREA)
EXTENTS = {
    "western": ("1091-13", "1091-14", "1091-31", "1091-32"),
    "southern": ("1091-34", "1091-43"),
    "southeastern": ("1091-42", "1091-24"),
}
FILES = (
    "ortho.jpg",
    "surface.npz",
    "reference.npz",
    "tile.json",
    "sports.json",
    "geometry.json",
    "geometry.gz",
    "trees.bin",
    "collision.npz",
    "shadow.png",
)


def validate():
    old = locations()
    if (
        len(KEYS) != 24
        or len(old) != 74
        or set(old) & set(KEYS)
        or any(len(g) != 8 for g in REGIONS.values())
    ):
        raise ValueError("incorrect extension")
    return {k: list(v) for k, v in REGIONS.items()}


def raster(a):
    import rasterio
    from prepare_zurich import build

    a.raw.mkdir(exist_ok=True, parents=True)
    with rasterio.Env(GDAL_CACHEMAX=48 * 1024**2):
        for key in KEYS:
            print("data", key, flush=True)
            build(a.raw, a.root, key)


def geometry(a):
    from prepare_buildings import combine, get, split

    inventory = read(SHEETS)["assets"]
    a.geometry.mkdir(exist_ok=True, parents=True)
    for region, keys in REGIONS.items():
        parts = []
        for sheet in EXTENTS[region]:
            folder = a.buildings / "shards" / sheet
            src = get(a.geometry, sheet, inventory[sheet])
            card = folder / "done.json"
            if not card.exists() or set(read(card)) != set(keys):
                for k in keys:
                    (folder / (k + ".dat")).unlink(missing_ok=True)
                split(src, folder, keys)
            parts.append(folder)
        data = {k: combine(parts, a.buildings, k) for k in keys}
        (a.buildings / (region + ".json")).write_text(json.dumps(data, indent=2) + "\n")


def mesh(a):
    import rasterio
    from bake_city import bake

    a.coarse = False
    a.out = a.root
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024**2):
        for k in KEYS:
            bake(a, k)


def package(root, path):
    groups = validate()
    files = {k + "/" + name: root / k / name for k in KEYS for name in FILES}
    files["sources-urban.json"] = root / "sources-urban.json"
    files["sources-buildings.json"] = SHEETS
    info = dict(
        credit="©swisstopo",
        split=groups,
        sha256={name: digest(path) for name, path in sorted(files.items())},
    )
    text = json.dumps(info, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(path, "w") as z:

        def add(key, value):
            row = ZipInfo("transfer24/" + key, (2027, 1, 1, 0, 0, 0))
            row.external_attr = 0o100644 << 16
            z.writestr(row, value, compress_type=ZIP_DEFLATED, compresslevel=4)

        add("CREDITS.txt", NOTICE)
        add("manifest.json", text)
        for name, src in sorted(files.items()):
            add(name, src.read_bytes())
    MANIFEST.write_text(text)
    print(len(files), path.stat().st_size, digest(path))


def verify(root):
    doc = read(MANIFEST)
    expected = {k + "/" + name for k in KEYS for name in FILES} | {
        "sources-urban.json",
        "sources-buildings.json",
    }
    if (
        doc["split"] != validate()
        or set(doc["sha256"]) != expected
        or read(root / "manifest.json") != doc
    ):
        raise ValueError("mismatched data")
    for name, check in doc["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != check:
            raise ValueError("invalid input " + name)
    if doc["sha256"]["sources-buildings.json"] != digest(SHEETS):
        raise ValueError("wrong geometry source")
    print(len(expected), "verified files across three 4 x 2 km regions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("raster", "buildings", "mesh", "package", "check", "all"),
        required=True,
    )
    parser.add_argument("--raw", type=Path, default=ROOT / "runs/swiss/raw")
    parser.add_argument("--geometry", type=Path, default=ROOT / "runs/lod2")
    parser.add_argument("--root", type=Path, default=ROOT / "runs/transfer24")
    parser.add_argument("--buildings", type=Path, default=ROOT / "runs/transfer24-geometry")
    parser.add_argument("--zip", type=Path, default=ROOT / "runs/bev-flight-zurich-transfer24.zip")
    a = parser.parse_args()
    validate()
    if a.stage in ("raster", "all"):
        raster(a)
    if a.stage in ("buildings", "all"):
        geometry(a)
    if a.stage in ("mesh", "all"):
        mesh(a)
    if a.stage in ("package", "all"):
        package(a.root, a.zip)
    if a.stage == "check":
        verify(a.root)
