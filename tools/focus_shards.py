"""Additional registered five-frame image clips, sampling locations rather than pixels.

A fixed interval trajectory generator visits many small components instead
of drawing every view over the largest lake. The weak land-cover layer may
locate a training clip. It never enters the camera tensor. These strips
are for supervised perception, not demonstrations of executable routes.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from air_pairs import KIT, OUT, digest, read, root_for, settings, tag
from fused_maps import FIT
from hydrography import grids
from pair_dataset import TILES
from square_teacher import NUM
from surface_targets import labels, summarize

from bevflight.model import FlightState, Land
from bevflight.paired import acquire
from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.pixel_head import WIDTH, features
from bevflight.vision.rig_pair import CausalRig
from bevflight.vision.urban import Networks
from bevflight.zurich import INDEX

SEED = 917215
TYPES = ("river", "lake", "pool")
DEST = OUT / "water/focused.json"


def points(semantics, types, rng):
    """Alternate components and sample uniformly within one at a time."""
    import cv2

    categories = {
        **{name: (types == i) for i, name in enumerate(TYPES, 1)},
        "road": semantics == Land.ROAD,
        "tree": semantics == Land.TREE,
        "building": semantics == Land.BUILDING,
        "other": semantics == Land.OTHER,
    }
    groups = {}
    for k, mask in categories.items():
        if not mask.any():
            continue
        n, cc = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        groups[k] = [np.argwhere(cc == j) for j in range(1, n)]
    wet = [name for name in TYPES if name in groups]
    hard = [name for name in ("road", "tree", "building", "other") if name in groups]
    names = [(wet or hard)[i % len(wet or hard)] for i in range(18)]
    names += [("road" if "road" in hard else hard[0])] * 6 + [
        hard[i % len(hard)] for i in range(8)
    ]
    if len(names) != NUM // 10:
        raise ValueError("clip count")
    rng.shuffle(names)
    for name in names:
        candidates = groups[name]
        # Half the draws favour longer components without letting area dominate.
        prob = None
        if rng.random() < 0.5:
            weight = np.sqrt([len(c) for c in candidates])
            prob = weight / weight.sum()
        entry = candidates[rng.choice(len(candidates), p=prob)]
        yield name, entry[rng.integers(len(entry))]


def strip(scene, position, rng, i):
    centre = np.array(scene.grid.centre(*position[::-1]))
    target = scene.top[tuple(position)]
    # Fixed speed, independent attitude jitter, varying range and distance to subject.
    v = (8.0, 12.0, 20.0, 5.0)[i % 4]
    for _ in range(250):
        angle = rng.uniform(-np.pi, np.pi)
        side = rng.uniform(-0.48, 0.48)
        direction = np.array([np.cos(angle), np.sin(angle)])
        forward = np.array([np.cos(angle + side), np.sin(angle + side)])
        distance = rng.uniform(*((12.0, 80.0) if i % 2 else (56.0, 165.0)))
        path = centre - distance * direction + v * np.arange(-2, 3)[:, None] * forward
        if (path < 15).any() or (path > 985).any():
            continue
        along = path[0] + np.linspace(0, 4, 81)[:, None] * v * forward
        x, y = np.floor(along / 5).astype(int).T
        strong = max(scene.top[y + dy, x + dx].max() for dy in range(-1, 2) for dx in range(-1, 2))
        z = max(strong + 8, target + rng.uniform(22.0, 140.0))
        if z > target + 175:
            continue
        yaw = angle + side
        pitch = np.radians(rng.uniform(-11, 5))
        roll = np.radians(rng.uniform(-7, 7))
        return [
            FlightState(
                (*row, z), (*np.multiply(forward, v), 0.0), float(yaw), float(pitch), float(roll)
            )
            for row in path
        ]
    raise ValueError("no feasible short strip")


def file(root, key, kind):
    return root / "paired/focus" / key / (kind + ".npy")


def generate(a, key, ref, net):
    root = a.storage
    seed = SEED + TILES.index(key)
    rng = np.random.default_rng(seed)
    maps = root_for(a, dict(tile=key))
    scene = load_mesh_tile(maps, key)
    folder = file(root, key, "names").parent
    folder.mkdir(exist_ok=True, parents=True)
    shapes = {
        "rgb": (np.uint8, (NUM, 480, 480, 3)),
        "features": (np.float16, (NUM, WIDTH + 2, 96, 96)),
        "names": (np.uint8, (NUM, 96, 96)),
    }
    views = {
        k: np.lib.format.open_memmap(
            file(root, key, k).with_suffix(".tmp"), "w+", dtype=typ, shape=shape
        )
        for k, (typ, shape) in shapes.items()
    }
    frames = []
    sampler = points(scene.semantic, ref, rng)
    tags = []
    for clip, (name, point) in enumerate(sampler):
        sensor = CausalRig(net, scene.grid)
        states = strip(scene, point, rng, clip)
        tags.append(name)
        for t, pose in enumerate(states):
            j = clip * 5 + t
            span = slice(2 * j, 2 * j + 2)
            observed = []

            def reference(z, kind, items=observed):
                items.append((z, kind))

            packet = acquire(scene, pose, seed + j * 173, clip % 3 != 0, audit=reference)
            estimate = sensor.update(pose, t, packet)
            x = features(scene.grid, pose, packet, estimate)
            # Only after the feature tensor is complete, attach first-surface labels.
            z, sem = observed[0]
            k = INDEX[sem]
            k[z <= 0] = 6
            views["rgb"][span] = packet.rgb
            views["features"][span, :WIDTH] = x
            views["features"][span, WIDTH] = z
            views["features"][span, WIDTH + 1] = k
            views["names"][span] = labels(scene.grid, ref, pose, z, k)
            frames.append(
                dict(
                    time=t,
                    pose=asdict(pose),
                    rgb=tag(packet),
                    focus=name,
                    clip=clip,
                    target=point.tolist(),
                    perturbed=clip % 3 != 0,
                )
            )
        if clip % 4 == 3:
            for block in views.values():
                block.flush()
    summary = summarize(views["names"])
    del block, views
    checks = {}
    for kind in shapes:
        dest = file(root, key, kind)
        dest.with_suffix(".tmp").replace(dest)
        checks[kind] = digest(dest)
    record = folder / "poses.json"
    record.write_text(dumps(frames) + "\n")
    return dict(
        tile=key,
        fit=key in FIT,
        seed=seed,
        frames=len(frames),
        poses=digest(record),
        requested=Counter(tags),
        hashes=checks,
        **summary,
    )


def validate(root, key, row):
    base = file(root, key, "names").parent
    if (
        row["fit"] != (key in FIT)
        or row["tile"] != key
        or row["frames"] != NUM // 2
        or row["seed"] != SEED + TILES.index(key)
        or row["poses"] != digest(base / "poses.json")
        or any(v != digest(file(root, key, k)) for k, v in row["hashes"].items())
    ):
        raise ValueError("bad shard " + key)
    rgb = np.load(file(root, key, "rgb"), mmap_mode="r")
    for j, p in enumerate(read(base / "poses.json")):
        if (p["clip"], p["time"]) != divmod(j, 5) or hashlib.sha256(
            rgb[2 * j : 2 * j + 2].tobytes()
        ).hexdigest() != p["rgb"]:
            raise ValueError("changed packets " + key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    names = grids()
    net = None if a.check else Networks(KIT / "compact")
    meta = dict(
        model={k: digest(KIT / "compact" / (k + ".onnx")) for k in ("view", "columns")},
        seed=SEED,
        source=digest(Path(__file__).resolve()),
        tiles={},
    )
    for n, key in enumerate(TILES, 1):
        start = perf_counter()
        path = file(a.storage, key, "names").parent / "meta.json"
        if not a.check and not (a.resume and path.exists()):
            entry = generate(a, key, names[key], net)
            path.write_text(dumps(entry) + "\n")
        row = read(path)
        validate(a.storage, key, row)
        meta["tiles"][key] = row
        print(n, key, row["pixels"], round(perf_counter() - start, 2), flush=True)
    if a.check:
        if meta != read(DEST):
            raise ValueError("capture changed")
    else:
        DEST.write_text(dumps(meta) + "\n")


if __name__ == "__main__":
    main()
