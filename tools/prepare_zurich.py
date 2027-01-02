"""Build 1 km Zürich tiles for the RGB, height and semantic experiments.

Inputs and geospatial derivatives ©swisstopo. The labels are approximate
supervision. At inference only the simulator and evaluator load these files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from prepare_city import SOURCES, fetch_raster, mask, vector_layers

from bevflight.model import Land
from bevflight.zurich import BLIND, HELD, MORE, TARGET, TRAIN
from bevflight.zurich_splits import EXPANSION, EXTENT, RESERVE

ALL = (*TRAIN, *HELD, *MORE, *BLIND, *EXPANSION, *RESERVE, *EXTENT)


def pool(a, func):
    return func(a[::-1].reshape(200, 10, 200, 10), axis=(1, 3))


def reference(raw, tile, ground, surface, folder):
    vectors, sports = vector_layers(raw, tile)
    fractions = {
        name: pool(mask(vectors[name]), np.mean)
        for name in ["trees", "water", "buildings", "road", "pitch", "sport"]
    }
    roof = fractions["buildings"] >= 0.06
    labels = np.full((200, 200), int(Land.OTHER), dtype=np.uint8)
    labels[fractions["road"] >= 0.2] = Land.ROAD
    labels[fractions["trees"] > 0.15] = Land.TREE
    labels[fractions["water"] > 0.25] = Land.WATER
    labels[fractions["pitch"] > 0.3] = Land.FIELD
    # Tree points and woodland polygons miss some canopy. This weak rule
    # can also label a bridge, crane or unregistered roof as a tree.
    labels[(surface - ground > 4) & (fractions["water"] < 0.25)] = Land.TREE
    labels[roof] = Land.BUILDING
    np.savez_compressed(folder / "reference.npz", land=labels, roofs=roof)
    (folder / "sports.json").write_text(json.dumps(sports, indent=2) + "\n")
    print(
        tile,
        dict(
            zip(
                ["ground range", "roof cells", "water cells", "tree cells"],
                [
                    [float(ground.min()), float(ground.max())],
                    int(roof.sum()),
                    int((labels == Land.WATER).sum()),
                    int((labels == Land.TREE).sum()),
                ],
                strict=True,
            )
        ),
        flush=True,
    )


def build(raw, out, tile):
    start = set(SOURCES)
    folder = out / tile
    folder.mkdir(parents=True, exist_ok=True)
    if tile == TARGET and (out / "ortho.jpg").exists():
        # Reuse the reference imagery distributed with the search example.
        with np.load(out / "surface.npz", allow_pickle=False) as f:
            ground = f["ground_dm"] / 10
            surface = f["top_dm"] / 10
        datum = 410.0
    else:
        rgb = fetch_raster(raw, tile, "swissimage-dop10", 2025, "0.1_2056")
        Image.fromarray(rgb.transpose(1, 2, 0)).save(
            folder / "ortho.jpg", quality=93, subsampling=0
        )
        del rgb
        top = fetch_raster(raw, tile, "swisssurface3d-raster", 2024, "0.5_2056_5728")[0]
        dtm = fetch_raster(raw, tile, "swissalti3d", 2026, "0.5_2056_5728")[0]
        top = np.maximum(top, dtm)
        datum = 410.0 if tile == TARGET else float(np.floor(dtm.min() / 5) * 5)
        ground = np.round(pool(dtm, np.mean) - datum, 1)
        surface = np.ceil((pool(top, np.max) - datum) * 10) / 10
        display = top[::-1].reshape(1000, 2, 1000, 2).mean(axis=(1, 3))
        mesh = np.rint(2 * (display - datum)).clip(0, 255).astype(np.uint8)
        np.savez_compressed(
            folder / "surface.npz",
            ground_dm=np.rint(ground * 10).astype(np.int16),
            top_dm=np.rint(surface * 10).astype(np.int16),
            display=mesh,
        )
    reference(raw, tile, ground, surface, folder)
    metadata = dict(
        tile=tile,
        datum_m=datum,
        role="training"
        if tile in (*TRAIN, *MORE, *EXPANSION)
        else ("blind" if tile in BLIND else ("reserve" if tile in RESERVE else "evaluation")),
        credit="©swisstopo",
        crs="EPSG:2056",
        imagery="2025 SWISSIMAGE",
        surface="2024 swissSURFACE3D",
        ground="2026 swissALTI3D",
    )
    (folder / "tile.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    # Store hashes, never local cache paths.
    manifest = out / "sources-urban.json"
    entries = json.loads(manifest.read_text()) if manifest.exists() else {}
    entries.update({k: SOURCES[k] for k in set(SOURCES) - start})
    manifest.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=Path("runs/swiss/raw"))
    cli.add_argument("--out", type=Path, default=Path("runs/urban"))
    cli.add_argument("--tiles", nargs="+", choices=ALL, default=ALL)
    a = cli.parse_args()
    a.raw.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_CACHEMAX=48 * 1024**2):
        for tile in a.tiles:
            build(a.raw, a.out, tile)


if __name__ == "__main__":
    main()
