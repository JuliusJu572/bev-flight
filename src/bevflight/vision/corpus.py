"""Deterministic multi-view clips, lazily cached as NumPy arrays outside git."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from math import cos, sin
from pathlib import Path

import numpy as np

from ..model import Land
from .camera import projection, render, rig
from .routes import FIELDS, HISTORY, ROUTES, route_clip
from .train import random_scene

# Tune on dev only. The test split uses an independent seed family.
SPLITS = {
    "train": (9001, 4096),
    "wide": (32771, 16384),
    **ROUTES,
    "dev": (3719, 96),
    "test": (20270102, 256),
    "near": (17003, 2048),
    "near_dev": (5021, 96),
    "near_test": (19217, 128),
}
ARRAYS = {
    "images": ("float16", (3, 2, 3, 64, 96)),
    "matrices": ("float32", (3, 2, 4, 4)),
    "classes": ("uint8", (2, 64, 96)),
    "depth": ("float32", (2, 64, 96)),
}


def arrays_for(split):
    if split not in ROUTES:
        return ARRAYS
    return {
        **ARRAYS,
        "images": ("float16", (HISTORY, 2, 3, 64, 96)),
        "matrices": ("float32", (HISTORY, 2, 4, 4)),
        "conditions": ("float32", (len(FIELDS),)),
    }


def _balance(scene, rng):
    """Expose the less common surface classes and vary the obstacle extent."""
    g = scene.grid
    x, y = np.meshgrid(*g.axes())
    for cls in rng.permutation(len(Land)):
        cx, cy = rng.uniform(20, 160, 2)
        rx, ry = rng.uniform(4, 16, 2)
        area = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
        area &= np.hypot(x - 90, y - 90) > 9.0
        z = 0.0
        if cls in (Land.BUILDING, Land.WALL, Land.TOWER):
            z = rng.uniform(5.0, 85.0)
        elif cls in (Land.TREE, Land.ROCK, Land.BRIDGE, Land.SHRUB):
            z = rng.uniform(1.0, 18.0)
        scene.semantic[area] = cls
        scene.top[area] = scene.ground[area] + z


def generate(split: str, index: int):
    """A clip depends only on its split and index, not worker count or order."""
    if split in ROUTES:
        return route_clip(split, index)
    seed, total = SPLITS[split]
    if not 0 <= index < total:
        raise IndexError(index)
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    scene = random_scene(rng)
    if split in ("train", "near", "wide") and index % 2 == 1:
        _balance(scene, rng)
    s = scene.initial
    if split.startswith("near") or (split == "wide" and index % 3 == 0):
        # Fly within a narrow band above rolling terrain. Central free space
        # remains guaranteed by the procedural generator, never by the model.
        i, j = scene.grid.index(*s.position[:2])
        z = max(scene.limits.z_min, scene.ground[j, i] + rng.uniform(6.0, 17.0))
        s = replace(s, position=(90.0, 90.0, z), pitch=rng.uniform(-0.35, 0.26))
        scene = replace(scene, initial=s, sensor_range=rng.uniform(45, 78))
    if split == "wide" and index % 5 == 0:
        scene = replace(scene, sensor_range=rng.uniform(48, 93))
        s = replace(s, pitch=rng.uniform(-0.45, 0.36), roll=rng.uniform(-0.18, 0.18))
    speed = rng.uniform(0.3, 7.5)
    turn = rng.uniform(-0.26, 0.26)
    climb = rng.uniform(-1.5, 2.0)
    images, matrices = [], []
    for lag in (2, 1, 0):
        p = (
            90.0 - lag * speed * cos(s.yaw),
            90.0 - lag * speed * sin(s.yaw),
            s.position[2] - lag * climb,
        )
        x, y = scene.grid.index(*p[:2])
        if scene.top[y, x] + 3 > p[2]:
            p = s.position
        state = replace(
            s, position=p, yaw=s.yaw - turn * lag, pitch=s.pitch + lag * rng.uniform(-0.06, 0.06)
        )
        views = rig(state)
        rendered = [render(scene, c) for c in views]
        images.append([im.rgb.transpose(2, 0, 1) for im in rendered])
        matrices.append([projection(cam) for cam in views])
    return (
        np.asarray(images, dtype=np.float16),
        np.asarray(matrices, dtype=np.float32),
        np.asarray([im.semantic for im in rendered], dtype=np.uint8),
        np.asarray([im.depth for im in rendered], dtype=np.float32),
    )


def _job(task):
    return generate(*task)


def prepare(root: Path, split: str, workers: int = 1, *, limit: int | None = None):
    """Write just the requested prefix. Refuse to mix quick and full caches."""
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("positive clip count and worker count required")
    count = SPLITS[split][1]
    if limit is not None:
        count = min(count, limit)
    folder = root / split
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "READY"
    if done.exists():
        if len(open_split(root, split)[0]) != count:
            raise ValueError(f"{split} cache has a different size. Choose a new --root.")
        return
    arrays = [
        np.lib.format.open_memmap(
            folder / f"{key}.npy", mode="w+", dtype=dtype, shape=(count, *shape)
        )
        for key, (dtype, shape) in arrays_for(split).items()
    ]
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with executor as pool:
        jobs = ((split, i) for i in range(count))
        results = map(_job, jobs) if pool is None else pool.map(_job, jobs, chunksize=8)
        for i, values in enumerate(results):
            for a, sample in zip(arrays, values, strict=True):
                a[i] = sample
            if (i + 1) % 256 == 0 or i + 1 == count:
                print(f"{split} {i + 1}/{count}", flush=True)
    for array in arrays:
        array.flush()
    done.write_text("v1\n", encoding="utf8")


def open_split(root: Path, split: str):
    folder = root / split
    if not (folder / "READY").is_file():
        raise FileNotFoundError(f"prepare {split} with python -m bevflight.vision.corpus")
    return tuple(
        np.load(folder / f"{key}.npy", mmap_mode="r", allow_pickle=False) for key in ARRAYS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/corpus"))
    parser.add_argument("--split", choices=tuple(SPLITS), nargs="+", default=["dev", "train"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for split in args.split:
        prepare(args.root, split, args.workers)


if __name__ == "__main__":
    main()
