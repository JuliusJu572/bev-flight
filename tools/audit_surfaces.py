"""Report extreme cells in the Zürich archive without editing evaluation inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.world import visibility
from bevflight.zurich import pose
from bevflight.zurich_splits import RESERVE


def check(root, raw=None):
    inventory = json.loads((root / "manifest.json").read_text())
    tiles = [tile for group in inventory["split"].values() for tile in group]
    suspects = []
    for name in tiles:
        with np.load(root / name / "surface.npz", allow_pickle=False) as f:
            ground = f["ground_dm"].astype(np.int32)
            dsm = f["top_dm"].astype(np.int32)
        with np.load(root / name / "collision.npz", allow_pickle=False) as f:
            upper = f["upper_dm"].astype(np.int32)
        for row, col in np.argwhere(upper - ground > 2000):
            suspects.append(
                dict(
                    tile=name,
                    cell=[int(col), int(row)],
                    ground=float(ground[row, col]) / 10,
                    surface=float(dsm[row, col]) / 10,
                    upper=float(upper[row, col]) / 10,
                )
            )
    rng = np.random.default_rng(6842)
    for tile in RESERVE:
        scene = load_mesh_tile(root, tile, render=False)
        states = [v for _ in range(16) for v in pose(scene, rng, frames=5)]
        matches = [a for a in suspects if a["tile"] == tile]
        if not matches:
            continue
        hits = np.zeros(scene.grid.shape, dtype=int)
        for v in states:
            hits += visibility(scene, v)
        for a in matches:
            x, y = a["cell"]
            a.update(measurement_hits=int(hits[y, x]), tested_poses=len(states))
    result = dict(
        credit="©swisstopo",
        tiles=len(tiles),
        sampled_cells=len(tiles) * 40000,
        report_above_ground_m=200,
        flagged=suspects,
    )
    if raw:
        import rasterio

        sources = json.loads(
            (
                Path(__file__).resolve().parents[1] / "examples/zurich/sources-urban.json"
            ).read_text()
        )
        for name in sorted({a["tile"] for a in suspects}):
            raster = raw / f"swisssurface3d-raster_2024_{name}_0.5_2056_5728.tif"
            sha = hashlib.sha256(raster.read_bytes()).hexdigest()
            if sources[raster.name]["sha256"] != sha:
                raise ValueError("raster checksum mismatch")
            datum = json.loads((root / name / "tile.json").read_text())["datum_m"]
            with rasterio.open(raster) as f:
                z = f.read(1)[::-1].astype(float)
            for a in suspects:
                if a["tile"] != name:
                    continue
                x, y = a["cell"]
                block = z[y * 10 : y * 10 + 10, x * 10 : x * 10 + 10]
                a["source"] = dict(
                    file=raster.name,
                    sha256=sha,
                    datum_m=datum,
                    max_elevation_m=round(float(block.max()), 2),
                    points_above_600m=int((block > 600).sum()),
                )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/urban"))
    p.add_argument("--raw", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    doc = check(args.root, args.raw)
    encoded = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf8")
    print(encoded, end="")
