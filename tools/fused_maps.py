"""Measure alignment between an independent camera patrol and a canton survey.

Only the 19 fitting / calibration keys can produce training labels. Generation
of inputs for a new region has no flight commands or reference maps. Do not
pass Swiss federal target labels as if they were canton fractions.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from city_survey import DEST, all_records
from hydrography import OUT, locations
from sweep_flights import BASE, ROOT, TILES, digest, read
from sweep_inputs import CALIBRATION, CHANNELS, VIEW, appearance, describe, load_capture

from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.cover import KINDS, Cover
from bevflight.zurich import INDEX

KIT = ROOT / "examples/zurich"
OUTPUT = KIT / "alignment"
FIT = tuple(k for k in TILES if k not in CALIBRATION)
WIDTH = CHANNELS + len(KINDS)
SOURCES = ("training-cover", "survey-map", "east-cover", "valley-cover")
MODES = ("patrol", "canton", "joint")
MASK = (0, 0, 1000, 1000)
CLASSES = ("other", "building", "tree", "water", "road", "field")
TYPES = ("river", "lake", "pool")


@lru_cache(maxsize=1)
def canton():
    keys = {}
    for source in SOURCES:
        layer = Cover(KIT / source)
        for key in layer.keys:
            if key in keys:
                raise ValueError("duplicate cover")
            keys[key] = layer
    if set(keys) != set(locations()) or set(TILES) != set(Cover(KIT / "training-cover").keys):
        raise ValueError("inconsistent canton survey")
    return keys


def make_input(storage, record, key, views):
    folder, info = record
    source = storage / folder
    cover = canton()[key]
    if info["rgb_sha256"] != digest(source / key / "mosaic.jpg") or info["range_sha256"] != digest(
        source / key / "returns.npz"
    ):
        raise ValueError("input does not match patrol")
    rgb, hits, top = load_capture(source, key)
    seen = hits > 0
    fractions = cover.read(key, MASK).transpose(2, 0, 1)
    if seen.sum() != info["observed"] or not np.isfinite(fractions).all():
        raise ValueError("coverage changed")
    x = np.empty((len(views), WIDTH, 200, 200), np.float16)
    for i, variant in enumerate(views):
        x[i, :CHANNELS] = describe(appearance(rgb, key, variant), top, seen)
        x[i, CHANNELS:] = fractions
    if not np.isfinite(x).all():
        raise ValueError("nonfinite forecast features")
    return (
        x,
        seen,
        dict(
            source=folder,
            rgb=info["rgb_sha256"],
            returns=info["range_sha256"],
            fraction=cover.keys[key]["sha256"],
            views=list(views),
            observed=int(seen.sum()),
        ),
    )


def labels(maps, key):
    """Only training targets. The evaluator opens held-out data after inference."""
    if key not in TILES:
        raise ValueError("tile is outside the fitting or calibration sets")
    from bevflight.vision.city_renderer import load_mesh_tile

    mesh = load_mesh_tile(maps, key, render=False)
    with np.load(OUT / "subtypes.npz", allow_pickle=False) as f:
        sub = f[key]
    y = INDEX[mesh.semantic]
    if sub.shape != y.shape or np.any((sub > 0) & (mesh.semantic != Land.WATER)) or sub.max() > 3:
        raise ValueError("typed and generic water supervision differ")
    return y, sub


def design():
    return dict(
        fit=list(FIT),
        dev=list(CALIBRATION),
        views=list(VIEW),
        patrol_channels=CHANNELS,
        features=WIDTH,
        classes=CLASSES,
        water_types=TYPES,
        cover=KINDS,
        acquisition="Six survey strips at a 20 m/s set point. A prior with no commands or supplied target locations.",
        evaluation="Only locations outside both splits. The 55 tiles have already been used in other studies and are not a fresh geographic holdout.",
    )


def export(a):
    descriptions = {}
    if a.inputs == "train":
        where = "sweeps/guarded/20"
        source = {key: (where, r) for key, r in read(BASE / "guarded/20/train.json").items()}
        if set(source) != set(TILES):
            raise ValueError("training inventory changed")
    else:
        source = {k: r for k, r in all_records().items() if k not in TILES}
    folder = a.cache / a.inputs
    manifest = DEST / (a.inputs + "-features.json")
    if a.check:
        doc = read(manifest)
    else:
        folder.mkdir(exist_ok=True, parents=True)
    for i, (key, rec) in enumerate(sorted(source.items()), 1):
        target = folder / (key + ".npz")
        if a.check:
            meta = doc["inputs"][key]
            if a.verify and meta["file"] != digest(target):
                raise ValueError("corrupt feature archive")
        else:
            x, seen, meta = make_input(a.storage, rec, key, VIEW)
            arrays = dict(x=x, seen=seen)
            if a.inputs == "train":
                y, sub = labels(a.maps, key)
                arrays.update(
                    y=np.where(seen, y, 255).astype(np.uint8),
                    sub=np.where(seen, sub, 0).astype(np.uint8),
                )
                meta.update(
                    counts=np.bincount(y[seen], minlength=6).tolist(),
                    water=np.bincount(sub[seen], minlength=4)[1:].tolist(),
                )
            np.savez(target, **arrays)
            meta["file"] = digest(target)
        if (
            rec[1]["rgb_sha256"] != meta["rgb"]
            or rec[1]["range_sha256"] != meta["returns"]
            or meta["fraction"] != canton()[key].keys[key]["sha256"]
            or list(VIEW) != meta["views"]
            or meta["observed"] != rec[1]["observed"]
            or ("counts" in meta) != (a.inputs == "train")
        ):
            raise ValueError("mismatched source")
        print(i, key, meta["observed"], flush=True)
        descriptions[key] = meta
    result = dict(design=design(), inputs=descriptions)
    if a.check:
        if json.loads(dumps(result)) != doc:
            raise ValueError("manifest changed")
    else:
        DEST.mkdir(exist_ok=True, parents=True)
        manifest.write_text(dumps(result) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, default=ROOT / "runs")
    parser.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/alignment")
    parser.add_argument("--inputs", choices=("train", "evaluation"), default="train")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    export(parser.parse_args())
