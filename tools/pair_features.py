"""Cache compact view predictions and range associations for the camera head.

Memory maps store 16-bit features per clip. Validation tiles are kept in
separate shards. An uninterrupted clip starts with empty BEV history.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from air_pairs import OUT, tag, unpack, unseal
from fused_maps import KIT, digest, read
from pair_dataset import CLIPS, TILES, verify

from bevflight.model import Grid
from bevflight.report import dumps
from bevflight.vision.pixel_head import WIDTH, N, features
from bevflight.vision.rig_pair import CausalRig
from bevflight.vision.urban import Networks

FILE = OUT / "training-source.json"


def folder(root):
    return root / "paired/head"


def item(root, key):
    return folder(root) / (key + ".npy")


def build(a, net, key):
    path = item(a.storage, key)
    base = a.storage / "paired/training"
    card = read(base / key / "poses.json")
    verify(card, base, True)
    if card["key"] != key:
        raise ValueError("changed input")
    grid = Grid(**card["grid"])
    shape = (CLIPS * 5 * 2, WIDTH + 2, N, N)
    tmp = path.with_suffix(".tmp")
    arr = np.lib.format.open_memmap(tmp, mode="w+", shape=shape, dtype=np.float16)
    pixels = np.zeros((2, 7), np.int64)
    for n, r in enumerate(card["rows"]):
        if r["t"] == 0:
            sensor = CausalRig(net, grid)
        state = unpack(r["pose"])
        packet = unseal(base / key / "images" / r["name"])
        if tag(packet) != r["rgb"]:
            raise ValueError("input was not recorded at this pose")
        pred = sensor.update(state, r["t"], packet)
        x = features(grid, state, packet, pred)
        sample = arr[2 * n : 2 * n + 2]
        sample[:, :WIDTH] = x
        # Supervision is attached only once the feature tensor is complete.
        with np.load(base / key / "targets" / r["name"]) as truth:
            labels = truth["kind"]
            sample[:, WIDTH] = truth["z"]
            sample[:, WIDTH + 1] = labels
            for cam in (0, 1):
                pixels[cam] += np.bincount(labels[cam].ravel(), minlength=7)
    if not np.isfinite(arr.reshape(-1, N, N)[:3]).all():
        raise ValueError("invalid features")
    del sample
    arr.flush()
    del arr
    tmp.replace(path)
    return dict(
        fit=card["fit"],
        poses=digest(base / key / "poses.json"),
        features=digest(path),
        pixels=pixels.tolist(),
        agl=[float(f([r["agl"] for r in card["rows"]])) for f in (min, max)],
        speed=[
            float(f([np.linalg.norm(r["pose"]["velocity"][:2]) for r in card["rows"]]))
            for f in (min, max)
        ],
        noisy_pairs=sum(r["perturbed"] for r in card["rows"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--available", action="store_true")
    a = p.parse_args()
    out = folder(a.storage)
    out.mkdir(exist_ok=True, parents=True)
    net = Networks(KIT / "compact")
    meta = dict(
        rig="synchronous, 480 x 480 RGB, 100 degrees, front 12 degrees down and nadir, 12 x 12 optical anchors per camera",
        clips_per_tile=CLIPS,
        frames=5,
        view=digest(KIT / "compact/view.onnx"),
        columns=digest(KIT / "compact/columns.onnx"),
        tiles={},
    )
    for i, k in enumerate(TILES, 1):
        input_file = a.storage / "paired/training" / k / "poses.json"
        if not input_file.exists() and a.available:
            continue
        file = out / (k + ".json")
        if not a.check and not (a.resume and file.exists()):
            z = build(a, net, k)
            file.write_text(dumps(z) + "\n")
        else:
            z = read(file)
        if z["features"] != digest(item(a.storage, k)) or z["poses"] != digest(input_file):
            raise ValueError("source changed")
        meta["tiles"][k] = z
        print(i, k, z["fit"], z["features"][:12], flush=True)
    if len(meta["tiles"]) == len(TILES):
        if a.check:
            if meta != read(FILE):
                raise ValueError("inconsistent manifest")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            FILE.write_text(dumps(meta) + "\n")


if __name__ == "__main__":
    main()
