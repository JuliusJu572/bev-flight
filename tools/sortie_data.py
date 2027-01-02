"""Turn the released flight archive into a small, causal training set.

Training labels are looked up after the flight. Rebuild them from the urban
pack with --map-root, or use the included per-return labels. Neither camera
class masks nor dense depth labels enter the fusion network. Only the same
sparse depth anchors used by the deployed image model are retained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from fusion_data import CALIBRATION, TILES

from bevflight.collection import LENGTHS, fingerprint
from bevflight.model import FlightState, Grid
from bevflight.vision.fusion import CHANNELS, SIDE, appearance, features
from bevflight.vision.urban import History, Networks
from bevflight.vision.urban_features import anchors
from bevflight.zurich import INDEX

ROOT = Path(__file__).resolve().parents[1]
SENSOR = ROOT / "examples/zurich/compact"
DEST = ROOT / "examples/zurich/fusion-sorties"
GRID = Grid(200, 200, 5, 2.5, 2.5)
SEED = 621087
N = len(TILES) * sum(LENGTHS)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def visit(index):
    if not (
        index["source"] == "closed-loop"
        and index["mesh"]
        and index["surround"]
        and len(index["frames"]) == N
    ):
        raise ValueError("requires all original automatic flights")
    expected = [
        (tile, j, k) for tile in TILES for j, length in enumerate(LENGTHS) for k in range(length)
    ]
    last = {}
    for i, (item, ident) in enumerate(zip(index["frames"], expected, strict=True)):
        key = item["tile"]
        if (
            (key, item["clip"], item["frame"]) != ident
            or item["file"] != f"{i:06d}.npz"
            or item["flight"] != TILES.index(key)
            or index["flights"][item["flight"]]["route"]["tile"] != key
            or item["time_s"] <= last.get(key, -1.0)
        ):
            raise ValueError("changed chronology or geography")
        last[key] = item["time_s"]
        yield item


def read(zipfile, item):
    with np.load(BytesIO(zipfile.read("auto-clips/" + item["file"])), allow_pickle=False) as d:
        xyz = d["pose"]
        state = FlightState(tuple(xyz[:3]), tuple(d["velocity"]), *xyz[3:])
        x, y = d["x"].astype(np.int64), d["y"].astype(np.int64)
        z = d["height"]
        # The accumulator needs only two of the five cameras.
        rgb = d["rgb"][:2]
        measured = anchors(d["depth"][:2])
    ids = y * GRID.width + x
    if (
        len(ids) != item["returns"]
        or (np.diff(ids) <= 0).any()
        or (x < 0).any()
        or (y < 0).any()
        or (x >= GRID.width).any()
        or (y >= GRID.height).any()
        or fingerprint(rgb, z) != item["input_sha256"]
    ):
        raise ValueError("recorded observation changed")
    return state, rgb, measured, x, y, z


def targets(archive, index, maps, path):
    from bevflight.vision.city_renderer import load_mesh_tile

    previous = None
    rows = []
    for item in visit(index):
        key = item["tile"]
        if key != previous:
            if json.loads((maps / key / "tile.json").read_text())["role"] != "training":
                raise ValueError("refusing a non-training tile")
            tile = load_mesh_tile(maps, key)
            if tile.grid != GRID:
                raise ValueError("requires entire one-km tiles")
            previous = key
        *_, x, y, _z = read(archive, item)
        labels = INDEX[tile.semantic[y, x]].astype(np.uint8)
        if np.any(labels >= 6):
            raise ValueError("bad weak target")
        rows.append(labels)
    offsets = np.r_[0, np.cumsum(list(map(len, rows)))]
    values = np.concatenate(rows)
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if not (
                np.array_equal(offsets, data["offsets"]) and np.array_equal(values, data["labels"])
            ):
                raise ValueError("reference labels differ from supplied examples")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(path, offsets=offsets, labels=values)
    print("verified", len(rows), "frames", len(values), "return labels", flush=True)


def transform(pair, seed):
    rng = np.random.default_rng(seed)
    gain = rng.uniform(0.63, 1.36, (2, 1, 1, 1)) * rng.uniform(0.9, 1.1, (2, 1, 1, 3))
    jitter = rng.normal(0, rng.uniform(2, 12), pair.shape)
    return np.clip(pair * gain + jitter, 0, 255).astype(np.uint8)


def extract(net, observed, histories, item, index, native=False):
    state, rgb, sparse, x, y, z = observed
    out = []
    pix = None
    for variant, h in enumerate(histories):
        pair = rgb if variant == 0 else transform(rgb, SEED + N * variant + index)
        vote, _, _ = net.infer(GRID, state, pair, sparse, x, y, z)
        texture = appearance(GRID, state, pair, x, y, z, native=native)
        estimate = h.add(item["time_s"], replace(vote, appearance=texture))
        if (estimate.count > min(item["frame"] + 1, 5)).any():
            raise ValueError("history crossed a clip boundary")
        f, (v, u) = features(GRID, state, estimate, h)
        cells = v * SIDE + u
        if not np.isfinite(f).all() or (cells < 0).any() or (cells >= SIDE * SIDE).any():
            raise ValueError("bad model patch")
        if out and not np.array_equal(pix, cells):
            raise ValueError("geometry changed with exposure")
        pix = cells
        out.append(f.astype(np.float16))
    return np.stack(out), pix.astype(np.uint16)


def collect(archive, index, args, sha):
    net = Networks(SENSOR)
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(args.labels, allow_pickle=False) as d:
        offsets = d["offsets"]
        labels = d["labels"]
    if (
        len(offsets) != N + 1
        or offsets[0] != 0
        or offsets[-1] != len(labels)
        or (labels >= 6).any()
    ):
        raise ValueError("bad target array")
    inventory = {}
    for i, item in enumerate(visit(index)):
        if item["frame"] == 0:
            histories = [History(5) for _ in range(3)]
            if item["clip"] == 0:
                samples, keys, values = [], [], []
        key = item["tile"]
        x, pix = extract(net, read(archive, item), histories, item, i, args.native)
        y = labels[offsets[i] : offsets[i + 1]]
        if len(y) != len(pix):
            raise ValueError("target and sensor indices misaligned")
        samples.append(x)
        keys.append(pix)
        values.append(y)
        if len(samples) == sum(LENGTHS):
            f = folder / (key + ".npz")
            y = np.concatenate(values)
            np.savez(
                f,
                features=np.concatenate(samples, axis=1),
                pix=np.concatenate(keys),
                labels=y,
                offsets=np.r_[0, np.cumsum(list(map(len, values)))],
            )
            inventory[key] = dict(
                poses=len(samples),
                labels=np.bincount(y, minlength=6).tolist(),
                split="calibration" if key in CALIBRATION else "fit",
                sha256=digest(f),
            )
            print(key, inventory[key]["labels"], flush=True)
    out = dict(
        tiles=inventory,
        seed=SEED,
        poses=N,
        lengths=LENGTHS,
        native=args.native,
        labels_sha256=digest(args.labels),
        archive_sha256=sha,
        side=SIDE,
        channels=CHANNELS,
        base_sha256={k: digest(SENSOR / k) for k in ("view.onnx", "columns.onnx")},
        outcomes=dict(Counter(f["outcome"] for f in index["flights"])),
    )
    (folder / "collection.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("runs/auto.zip"))
    p.add_argument("--map-root", type=Path, help="recreate or check targets with the 42-tile pack")
    p.add_argument("--labels", type=Path, default=DEST / "labels.npz")
    p.add_argument("--check", action="store_true", help="only regenerate targets for comparison")
    p.add_argument("--native", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/sorties"))
    a = p.parse_args()
    expected = json.loads((ROOT / "reports/collection-files.json").read_text())
    if a.archive.stat().st_size != expected["size"] or digest(a.archive) != expected["sha256"]:
        raise ValueError("use the published 19-flight archive for this paired experiment")
    if a.check and not (a.map_root and a.labels.is_file()):
        p.error("checking existing labels requires --map-root and the label file")
    with ZipFile(a.archive) as archive:
        index = json.loads(archive.read("auto-clips/train.json"))
        if a.map_root:
            targets(archive, index, a.map_root, a.labels)
        if not a.check:
            collect(archive, index, a, expected["sha256"])


if __name__ == "__main__":
    main()
