"""Check every four-tile scene against its component surveys and camera rays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from district_tasks import MOSAICS

from bevflight.model import FlightState
from bevflight.vision.camera import render, rig
from bevflight.vision.city_renderer import load_mesh_tile, release_city
from bevflight.vision.mosaic import datum, parts, read_roofs
from bevflight.zurich import capture


def evaluate(root, key):
    scene = load_mesh_tile(root, key)
    rows = {}
    survey = read_roofs(root, key, (0, 0, 2000, 2000))
    for tile, x, y in parts(key):
        relative = datum(root, tile) - datum(root, key[:-2])
        component = load_mesh_tile(root, tile)
        view = np.s_[200 * y : 200 * y + 200, 200 * x : 200 * x + 200]
        for layer in ("top", "ground", "semantic"):
            shift = 0 if layer == "semantic" else relative
            np.testing.assert_allclose(
                getattr(scene, layer)[view], getattr(component, layer) + shift, atol=1.0e-5, rtol=0
            )
        np.testing.assert_array_equal(survey[view], read_roofs(root, tile, (0, 0, 1000, 1000)))
        # Well inside the source tile. The entire down-facing frustum fits
        # in the original view. Preserve world elevation, not local z.
        h = round(float(component.top[97:108, 100:111].max()) + 60.0)
        q = render(component, rig(FlightState((532.5, 512.5, h)))[1])
        r = render(scene, rig(FlightState((532.5 + 1000 * x, 512.5 + 1000 * y, h + relative)))[1])
        a = np.abs(q.rgb - r.rgb)
        b = np.abs(q.depth - r.depth)
        rows[tile] = dict(
            shift_m=relative,
            rgb_max=float(a.max()),
            depth_max_m=float(b.max()),
            semantic_disagreements=int(np.count_nonzero(q.semantic != r.semantic)),
        )
    # A single simultaneous observation must contain hits on both sides of
    # both grid seams. A four-tile frame cannot be synthesised by replaying
    # the current quadrant's image.
    height = float(scene.top[187:213, 187:213].max() + 60.0)
    state = FlightState((997.5, 997.5, height), yaw=np.pi / 4, pitch=-0.20)
    _, _, _, i, j, _ = capture(scene, state, 4781, surround=True)
    hits = np.bincount((i // 200) + (j // 200) * 2, minlength=4)
    img = render(scene, rig(state, 512, 336)[1])
    valid = img.cell[img.cell >= 0]
    y, x = np.divmod(valid, scene.grid.width)
    pixels = np.bincount((x // 200) + 2 * (y // 200), minlength=4)
    return dict(tiles=rows, range_hits=hits.tolist(), nadir_pixels=pixels.tolist(), height=height)


def audit(results):
    if set(results) != {key + "+2" for key in MOSAICS}:
        raise ValueError("incomplete mosaic suite")
    shifts = []
    for key, r in results.items():
        if set(r["tiles"]) != {tile for tile, _, _ in parts(key)}:
            raise ValueError("tile mismatch")
        if min(r["range_hits"] + r["nadir_pixels"]) <= 0:
            raise ValueError("missing quadrant " + key)
        for tile, row in r["tiles"].items():
            shifts.append(abs(row["shift_m"]))
            if (
                row["rgb_max"] > 1.0e-5
                or row["depth_max_m"] > 0.0001
                or row["semantic_disagreements"]
            ):
                raise ValueError("camera differs from source at " + tile)
    return dict(mosaics=len(results), views=len(shifts), largest_datum_shift_m=max(shifts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-root", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/mosaics.json"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        data = json.loads(a.out.read_text())
        if audit(data["results"]) != data["summary"]:
            raise ValueError("incorrect summary")
        return
    if not a.map_root:
        p.error("provide rendered survey directory")
    results = {}
    for tile in MOSAICS:
        key = tile + "+2"
        r = evaluate(a.map_root, key)
        results[key] = r
        print(
            key,
            r["range_hits"],
            r["nadir_pixels"],
            max(t["rgb_max"] for t in r["tiles"].values()),
            flush=True,
        )
    release_city()
    summary = audit(results)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(
        json.dumps(dict(summary=summary, results=results), indent=2, allow_nan=False) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    main()
