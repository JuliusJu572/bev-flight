"""Collect labelled clips from autonomous simulator flights without hand annotation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import ceil
from pathlib import Path

import numpy as np

from ..mission import Mission, Rule
from ..model import FlightState, Grid, Land, Limits, wrap
from ..simulation import Run, simulate
from ..world import Footprint, Scene
from .camera import projection, render, rig
from .corpus import ARRAYS
from .routes import FAMILIES, HISTORY, layout

# Each split owns entire maps. The seed namespaces are disjoint from all
# procedural image splits and from the fixed demo scenarios.
SOURCES = {"rollouts": 57797, "rollouts_dev": 67789, "rollouts_test": 88223}


def mission_scene(split: str, index: int) -> Scene:
    if index < 0:
        raise ValueError("negative flight number")
    rng = np.random.default_rng(np.random.SeedSequence([SOURCES[split], index]))
    family = FAMILIES[index % len(FAMILIES)]
    length = int(rng.choice([80, 140, 210, 300, 400]))
    first, last = 55, 55 + length
    width = 240
    g = Grid(1 + (length + 110) // 5, 1 + width // 5, 5.0, 0.0, -width / 2)
    ground, top, labels = layout(rng, family, g)
    xx, yy = np.meshgrid(*g.axes())
    ay, by = rng.integers(-6, 7, 2) * 5
    z0 = float(rng.choice([10, 15, 25, 35, 50, 60]))
    low = z0 <= 15
    limits = Limits(z_min=z0, z_max=z0, clearance=2.0, cruise=5.0) if low else Limits(z_max=85.0)
    # Flatten the two landing clearings. The route between them is unknown.
    for x, y in ((first, ay), (last, by)):
        pad = (xx - x) ** 2 + (yy - y) ** 2 <= 17**2
        top[pad] = ground[pad] = np.minimum(ground[pad], z0 - 7)
        labels[pad] = Land.PLATFORM
    state = FlightState(
        (float(first), float(ay), z0),
        (float(rng.uniform(0, 3.5)), 0.0, 0.0),
        float(rng.uniform(-0.6, 0.6)),
        float(rng.uniform(-0.18, 0.13)),
    )
    z1 = z0 if low else float(max(25, min(70, z0 + rng.choice([-5, 0, 5]))))
    goal = (float(last), float(by), z1)
    scale = float(rng.choice([0.35, 0.5, 0.75, 1.0]))
    foot = Footprint(200 * scale, 100 * scale, 100 * scale)
    rules = []
    if family == "estuary":
        rules.append(Rule(Land.WATER, "follow", weight=2.0, scale=16))
    if family == "orchard":
        rules.append(Rule(Land.TREE, "avoid", weight=1.4, scale=9))
    if family == "residential" and rng.random() < 0.5:
        rules.append(Rule(Land.BUILDING, "exclude", weight=1.0, scale=10))
    return Scene(
        f"{split}-{index:05}-{family}",
        g,
        ground,
        top,
        labels,
        state,
        goal,
        limits,
        float(ceil(np.hypot(np.hypot(foot.front, foot.side), 85.0))),
        max(75.0, 0.43 * length),
        Mission(tuple(rules)),
        foot,
    )


def select(run: Run, quota: int):
    """Mix challenging moments with route coverage; never sample after a crash."""
    if quota < 1:
        raise ValueError("quota must be positive")
    dt = run.ticks[1].time if len(run.ticks) > 1 else 1.0
    revisions = {round(r.time / dt) for r in run.revisions[1:]}
    eligible = [int(round(m.time / dt)) for m in run.maps if m.time >= dt * (HISTORY - 1)]
    if not eligible:
        return []
    scores = []
    for j in eligible:
        tick = run.ticks[j]
        tags = []
        if j in revisions:
            tags.append("replan")
        prev = run.ticks[max(0, j - round(1 / dt))]
        if abs(wrap(tick.state.yaw - prev.state.yaw)) > 0.24:
            tags.append("turn")
        if abs(tick.state.velocity[2]) > 1:
            tags.append("vertical")
        if tick.clearance < 10:
            tags.append("close")
        failure = run.status != "arrived" and j == eligible[-1]
        if failure:
            tags.append("before_stop")
        scores.append((5 * failure + len(tags) + min(1, abs(tick.yaw_rate)), j, tags))
    chosen = {}
    for _, j, tags in sorted(scores, reverse=True):
        if len(chosen) >= max(1, quota // 2):
            break
        if tags and all(abs(k - j) * dt >= 1.9 for k in chosen):
            chosen[j] = tags
    # Farthest point in time, with deterministic tie-breaking.
    while len(chosen) < min(quota, len(eligible)):
        candidates = [j for j in eligible if j not in chosen]
        i = max(candidates, key=lambda j: min((abs(j - k) for k in chosen), default=j))
        chosen[i] = ["coverage"]
    return sorted(chosen.items())


def capture(run: Run, quota: int):
    """Render after control. Poses come only from the flown track."""
    items = select(run, quota)
    dt = run.ticks[1].time if len(run.ticks) > 1 else 1.0
    cache = {}
    samples = []
    metadata = []
    for j, tags in items:
        ticks = np.rint(np.linspace(max(0, j - (HISTORY - 1) * round(1 / dt)), j, HISTORY)).astype(
            int
        )
        for i in ticks:
            if i not in cache:
                pair = rig(run.ticks[i].state)
                cache[i] = ([render(run.scene, c) for c in pair], [projection(c) for c in pair])
        images = np.array(
            [[v.rgb.transpose(2, 0, 1) for v in cache[i][0]] for i in ticks], dtype=np.float16
        )
        matrices = np.asarray([cache[i][1] for i in ticks], dtype=np.float32)
        target = cache[j][0]
        y = np.asarray([v.semantic for v in target], dtype=np.uint8)
        d = np.asarray([v.depth for v in target], dtype=np.float32)
        samples.append((images, matrices, y, d))
        metadata.append(
            dict(
                scene=run.scene.name,
                status=run.status,
                time=round(j * dt, 3),
                tags=tags,
                poses=[asdict(run.ticks[i].state) for i in ticks],
                timestamps=[round(i * dt, 3) for i in ticks],
                range=asdict(run.scene.footprint),
            )
        )
    return samples, metadata


def _flight(job):
    folder, split, index, quota, mode, model = job
    path = folder / "shards" / f"{index:05}.npz"
    if path.is_file():
        return path
    scene = mission_scene(split, index)
    run = simulate(scene, mode, model=model, keep_maps=False)
    samples, metadata = capture(run, quota)
    arrays = {
        name: np.stack(vals)
        for name, vals in zip(ARRAYS, zip(*samples, strict=True), strict=False)
    }
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(
        temp, metrics=json.dumps(run.metrics()), metadata=json.dumps(metadata), **arrays
    )
    temp.replace(path)
    return path


def collect(
    root: Path, split="rollouts", flights=96, quota=16, workers=2, mode="visible", model=None
):
    """Resume complete per-flight shards and publish READY only after all arrays flush."""
    if min(flights, workers, quota) < 1:
        raise ValueError("flights, quota and workers must be positive")
    if split not in SOURCES:
        raise ValueError("choose a separate collection split")
    if mode == "onnx" and model is None:
        from .portable import ASSETS

        model = ASSETS / "temporal.onnx"
    identity = hashlib.sha256(Path(model).read_bytes()).hexdigest() if model else None
    config = dict(split=split, mode=mode, flights=flights, quota=quota, model=identity, version=1)
    folder = root / split
    (folder / "shards").mkdir(parents=True, exist_ok=True)
    manifest = folder / "config.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != config:
        raise ValueError("collection settings differ. Choose a fresh --root to keep prior data")
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    if (folder / "READY").is_file():
        return
    rows, paths = [], []
    count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = ((folder, split, i, quota, mode, model) for i in range(flights))
        for i, path in enumerate(pool.map(_flight, jobs)):
            with np.load(path, allow_pickle=False) as shard:
                n = len(json.loads(shard["metadata"].item()))
                rows.append({"clips": n, **json.loads(shard["metrics"].item())})
            count += n
            paths.append(path)
            if (i + 1) % 8 == 0 or i + 1 == flights:
                print(f"{i + 1}/{flights} maps, {count} clips", flush=True)
    with (folder / "flights.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if not count:
        raise RuntimeError("no eligible camera windows")
    targets = {}
    for name, (dtype, shape) in ARRAYS.items():
        if name in ("matrices", "images"):
            shape = (HISTORY, *shape[1:])
        targets[name] = np.lib.format.open_memmap(
            folder / f"{name}.npy", mode="w+", dtype=dtype, shape=(count, *shape)
        )
    offset = 0
    with (folder / "clips.jsonl").open("w", encoding="utf8") as lines:
        for path in paths:
            with np.load(path, allow_pickle=False) as shard:
                meta = json.loads(shard["metadata"].item())
                if not meta:
                    continue
                for name, array in targets.items():
                    array[offset : offset + len(meta)] = shard[name]
                for obj in meta:
                    lines.write(json.dumps(obj) + "\n")
                offset += len(meta)
    for a in targets.values():
        a.flush()
    (folder / "READY").write_text("v1\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/corpus"))
    parser.add_argument("--split", choices=SOURCES, default="rollouts")
    parser.add_argument("--flights", type=int, default=96)
    parser.add_argument("--quota", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mode", choices=["visible", "camera", "onnx"], default="visible")
    parser.add_argument("--model", type=Path)
    collect(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
