"""Eight additional training tiles with independently labelled engineered basins.

The geographic split is disjoint from the previous 74 and the 24 transfer
tiles. Selection uses counts from the public vector layer only, no mission
predictions or success flags. These assets are never an evaluation panel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from hydrography import ROOT, digest, locations, read
from package_zurich import NOTICE
from transfer_area import FILES
from transfer_area import KEYS as TRANSFER

SHEETS = ROOT / "reports/basins8-buildings.json"
MANIFEST = ROOT / "reports/basins8-tiles.json"
KEYS = (
    "2681-1253",
    "2690-1248",
    "2684-1254",
    "2689-1253",
    "2685-1254",
    "2672-1251",
    "2689-1249",
    "2683-1253",
)


def validate():
    if len(set(KEYS)) != 8 or set(KEYS) & (set(locations()) | set(TRANSFER)):
        raise ValueError("training and evaluation may not overlap")
    return {"training": list(KEYS)}


def raster(a):
    import rasterio
    from prepare_zurich import build

    a.raw.mkdir(exist_ok=True, parents=True)
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024**2):
        for k in KEYS:
            build(a.raw, a.root, k)
            info = a.root / k / "tile.json"
            tile = read(info)
            tile["role"] = "training"
            info.write_text(json.dumps(tile, ensure_ascii=False, indent=2) + "\n")


def buildings(a):
    from prepare_buildings import combine, get, split

    a.geometry.mkdir(exist_ok=True, parents=True)
    parts = []
    for key, meta in read(SHEETS)["assets"].items():
        part = a.buildings / "shards" / key
        src = get(a.geometry, key, meta)
        stamp = part / "done.json"
        token = part / "source.txt"
        if (
            not stamp.exists()
            or read(stamp) != sorted(KEYS)
            or not token.exists()
            or token.read_text() != meta["sha256"]
        ):
            for k in KEYS:
                (part / (k + ".dat")).unlink(missing_ok=True)
            stamp.unlink(missing_ok=True)
            split(src, part, KEYS)
            token.write_text(meta["sha256"])
        parts.append(part)
    result = {k: combine(parts, a.buildings, k) for k in KEYS}
    (a.buildings / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")


def mesh(a):
    import numpy as np
    import rasterio
    from bake_city import bake
    from hydrography import bodies, summary, tag

    a.coarse = False
    a.out = a.root
    labels = {}
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024**2):
        for k in KEYS:
            bake(a, k)
            with np.load(a.root / k / "reference.npz", allow_pickle=False) as ref:
                grid, _ = tag(a.raw, k, ref["land"])
            bodies.cache_clear()
            with np.load(a.root / k / "collision.npz", allow_pickle=False) as geo:
                grid[geo["roofs"]] = 0
            labels[k] = grid
            print(k, summary(k, grid)["counts"], flush=True)
    np.savez_compressed(a.root / "training-labels.npz", **labels)


def expected():
    return {k + "/" + f for k in KEYS for f in FILES} | {
        "sources-urban.json",
        "sources-buildings.json",
        "training-labels.npz",
    }


def package(root, path):
    (root / "sources-buildings.json").write_bytes(SHEETS.read_bytes())
    info = dict(
        credit="©swisstopo",
        split=validate(),
        sha256={name: digest(root / name) for name in sorted(expected())},
    )
    text = json.dumps(info, ensure_ascii=False, indent=2) + "\n"
    (root / "manifest.json").write_text(text)
    (root / "CREDITS.txt").write_text(NOTICE)
    path.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(path, "w") as z:
        for item in sorted(expected() | {"CREDITS.txt", "manifest.json"}):
            row = ZipInfo("basins8/" + item, (2027, 1, 1, 0, 0, 0))
            row.external_attr = 0o100644 << 16
            z.writestr(
                row, (root / item).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=4
            )
    MANIFEST.write_text(text)
    print(len(info["sha256"]), path.stat().st_size, digest(path))


def verify(root):
    info = read(MANIFEST)
    if (
        info["split"] != validate()
        or set(info["sha256"]) != expected()
        or read(root / "manifest.json") != info
        or info["sha256"]["sources-buildings.json"] != digest(SHEETS)
    ):
        raise ValueError("wrong training set")
    for name, check in info["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != check:
            raise ValueError("mismatched input " + name)
    if any(read(root / k / "tile.json")["role"] != "training" for k in KEYS):
        raise ValueError("not training material")
    print(len(expected()), "verified files across eight training chips")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=["raster", "buildings", "mesh", "package", "check", "all"],
        required=True,
    )
    p.add_argument("--raw", type=Path, default=ROOT / "runs/swiss/raw")
    p.add_argument("--root", type=Path, default=ROOT / "runs/basins8")
    p.add_argument("--geometry", type=Path, default=ROOT / "runs/lod2")
    p.add_argument("--buildings", type=Path, default=ROOT / "runs/basins8-geometry")
    p.add_argument("--zip", type=Path, default=ROOT / "runs/bev-flight-zurich-basins8.zip")
    a = p.parse_args()
    validate()
    if a.stage in ("raster", "all"):
        raster(a)
    if a.stage in ("buildings", "all"):
        buildings(a)
    if a.stage in ("mesh", "all"):
        mesh(a)
    if a.stage in ("package", "all"):
        package(a.root, a.zip)
    if a.stage in ("check", "package", "all"):
        verify(a.root)
