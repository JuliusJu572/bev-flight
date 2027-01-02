"""Render an arbitrary pinhole pose on a measured Swiss 3D tile.

Angles in degrees. Yaw 0 faces east, 90 faces north. Pitch -90 is nadir.
The origin is the southwest tile corner. Height uses tile.json's datum.
View and telemetry exports are for visualization, independent of navigation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import PngImagePlugin

from bevflight.vision.city_display import (
    CityDisplay,
    antialias,
    make_camera,
    metadata,
    raw_ortho,
    window_origin,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--tile", default="2680-1248")
    p.add_argument("--raw", type=Path, help="folder with native 10 cm TIFF and 50 cm DTM")
    p.add_argument("--xyz", type=float, nargs=3, default=(752.5, 532.5, 115.0))
    p.add_argument("--yaw", type=float, default=180.0)
    p.add_argument("--pitch", type=float, default=-24.0)
    p.add_argument("--roll", type=float, default=0.0)
    p.add_argument("--hfov", type=float, default=77.0)
    p.add_argument("--size", type=int, nargs=2, default=(1440, 810))
    p.add_argument("--aa", type=int, choices=(1, 2, 3), default=2)
    p.add_argument(
        "--neighbors", action="store_true", help="load available adjacent tiles for display only"
    )
    p.add_argument(
        "--depth",
        action="store_true",
        help="write full sample resolution axial distance, material IDs and camera matrix",
    )
    p.add_argument("--out", type=Path, default=Path("runs/pose.png"))
    a = p.parse_args()
    width, height = a.size
    if (
        width < 2
        or height < 2
        or width * height * a.aa**2 > 12_000_000
        or max(a.size) * a.aa > 8192
    ):
        p.error("choose at most 12 megapixels including supersampling and 8192 px on either axis")
    if not np.isfinite([*a.xyz, a.yaw, a.pitch, a.roll, a.hfov]).all() or not (
        1 < a.hfov < 165 and -90 <= a.pitch <= 90
    ):
        p.error("use a finite pose with pitch in [-90,90] and a valid field of view")
    if not all(0 <= n < 1000 for n in a.xyz[:2]):
        p.error("use tile-local XY coordinates within [0,1000)")
    entries = []
    x, y = map(int, a.tile.split("-"))
    if a.neighbors:
        for i in range(x - 1, x + 2):
            for j in range(y - 1, y + 2):
                name = f"{i}-{j}"
                if name != a.tile and (a.root / name / "geometry.json").is_file():
                    entries.append(name)
    tile = metadata(a.root, a.tile)
    camera = make_camera(a.xyz, a.yaw, a.pitch, a.roll, width * a.aa, height * a.aa, a.hfov)
    data = CityDisplay(a.root, a.raw)
    try:
        rgba, z, visible = data.capture(a.tile, camera, entries)
        details = dict(
            credit="©swisstopo",
            tile=a.tile,
            visible_tiles=visible,
            datum_m=tile["datum_m"],
            origin_local_m=a.xyz,
            rotation_right_down_forward=camera.rotation.tolist(),
            focal_px=camera.focal / a.aa,
            pixel_center=camera.centre.tolist()
            if a.aa == 1
            else [(width - 1) / 2, (height - 1) / 2],
            width=width,
            height=height,
            supersample=a.aa,
            renderer=data.context_name,
            native_photo_window_m=list(map(int, window_origin(camera)))
            if a.raw and raw_ortho(a.raw, a.tile).exists()
            else None,
            appearance="Surveyed buildings and terrain, projected orthophoto, procedural walls and estimated foliage.",
        )
    finally:
        data.release()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Source", "©swisstopo")
    antialias(rgba, width, height).save(a.out, format="PNG", pnginfo=meta)
    a.out.with_suffix(".json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
    if a.depth:
        np.savez_compressed(
            a.out.with_suffix(".npz"),
            axial_m=z,
            kind=rgba[:, :, 3],
            origin=camera.origin,
            rotation=camera.rotation,
            focal=camera.focal,
            centre=camera.centre,
        )
    print(a.out, data.context_name, "·", len(visible), "tiles · ©swisstopo")


if __name__ == "__main__":
    main()
