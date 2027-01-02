"""Generate sparse, chronological 5-frame windows on the 19 fit regions.

Supervision is looked up last. Pairs of simulated cameras supply the initial
semantic/depth pass. Extra RGB views, when enabled, change only appearance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from inspection_data import FOCUS, TILES, VALIDATION

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.fusion import CHANNELS, SIDE, appearance, features
from bevflight.vision.urban import History, Networks
from bevflight.vision.urban_features import anchors
from bevflight.zurich import INDEX, capture, pose

SEED = 426019
# Keep an extra sports-rich tile off the fitting split for this decoder.
CALIBRATION = (*VALIDATION, "2685-1252")


def trajectory(scene, rng, focus):
    # Vary speed, sweep length and height without constraining the scene to
    # the axial path of the training distribution.
    for _ in range(12):
        states = pose(
            scene, rng, frames=5, focus=focus, heights=(18, 22, 28, 35, 45, 55, 65, 85, 110, 145)
        )
        factor = rng.uniform(0.75, 3.0)
        if np.linalg.norm(states[0].velocity[:2]) * factor > 20:
            continue
        origin = np.array(states[0].position)
        flight = []
        for s in states:
            d = np.array(s.position) - origin
            p = origin + d * (factor, factor, 1.0)
            ix, iy = scene.grid.index(*p[:2])
            if not (3 <= ix < scene.grid.width - 3 and 3 <= iy < scene.grid.height - 3):
                break
            if scene.top[iy - 1 : iy + 2, ix - 1 : ix + 2].max() + 4 >= p[2]:
                break
            v = tuple(np.array(s.velocity) * (factor, factor, 1.0))
            flight.append(replace(s, position=tuple(p), velocity=v))
        if len(flight) == 5:
            return flight
    return states


def collect(scene, model, rng, index):
    focus = FOCUS[index % len(FOCUS)]
    path = trajectory(scene, rng, focus)
    h = History()
    ring = bool(index % 4 in (1, 2))
    data = []
    for t, s in enumerate(path):
        seed = int(rng.integers(0, 2**31))
        rgb, depth, _, x, y, returns = capture(scene, s, seed, surround=ring)
        if index % 3:
            gain = rng.uniform(0.68, 1.35, (len(rgb), 1, 1, 1))
            grain = rng.normal(0.0, rng.uniform(2.0, 10.0), rgb.shape)
            rgb = np.clip(rgb * gain + grain, 0.0, 255.0).astype(np.uint8)
        sample, _, _ = model.infer(scene.grid, s, rgb[:2], anchors(depth[:2]), x, y, returns)
        texture = appearance(scene.grid, s, rgb, x, y, returns)
        fused = h.add(t, replace(sample, appearance=texture))
        f, (v, u) = features(scene.grid, s, fused, h)
        truth = INDEX[scene.semantic[y, x]]
        if np.any(truth >= 6):
            raise ValueError("unsupported training label")
        i, j = scene.grid.index(*s.position[:2])
        stats = [
            s.position[2] - scene.ground[j, i],
            np.linalg.norm(s.velocity[:2]),
            len(rgb),
            index % 3 != 0,
        ]
        data.append(
            (f.astype(np.float16), (v * SIDE + u).astype(np.uint16), truth.astype(np.uint8), stats)
        )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--init", default=Path("examples/zurich/compact"), type=Path)
    p.add_argument("--clips", type=int, default=72)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.clips < 1:
        p.error("choose at least one clip")
    a.out.mkdir(exist_ok=True, parents=True)
    model = Networks(a.init)
    hashes = {
        key: hashlib.sha256((a.init / (key + ".onnx")).read_bytes()).hexdigest()
        for key in ("view", "columns")
    }
    entries = {}
    for j, tile in enumerate(TILES):
        now = perf_counter()
        path = a.out / (tile + ".npz")
        spec = dict(
            seed=SEED + j,
            clips=a.clips,
            init=hashes,
            side=SIDE,
            channels=CHANNELS,
            tile=tile,
            split="dev" if tile in CALIBRATION else "fit",
        )
        description = path.with_suffix(".json")
        if a.resume and path.exists() and description.exists():
            previous = json.loads(description.read_text())
            if previous["spec"] != spec:
                raise ValueError("stale training data")
            entries[tile] = previous
            continue
        scene = load_mesh_tile(a.root, tile)
        rng = np.random.default_rng(SEED + j)
        rows = []
        for k in range(a.clips):
            rows.extend(collect(scene, model, rng, k))
        f, pix, gt, meta = zip(*rows, strict=True)
        offsets = np.r_[0, np.cumsum(list(map(len, gt)))]
        np.savez_compressed(
            path,
            f=np.concatenate(f),
            pix=np.concatenate(pix),
            gt=np.concatenate(gt),
            offsets=offsets,
            meta=np.array(meta, dtype=np.float32),
        )
        stats = np.array(meta)
        counters = np.bincount(np.concatenate(gt), minlength=6).tolist()
        entry = dict(
            spec=spec,
            updates=int(offsets[-1]),
            labels=counters,
            poses=len(rows),
            speed_mps=[stats[:, 1].min(), stats[:, 1].max()],
            agl_m=[stats[:, 0].min(), stats[:, 0].max()],
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        description.write_text(json.dumps(entry, indent=2) + "\n")
        entries[tile] = entry
        print(tile, j + 1, entry["updates"], counters, round(perf_counter() - now, 1), flush=True)
    (a.out / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    main()
