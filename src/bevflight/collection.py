"""Collect labelled mesh-camera clips at poses visited by the controller.

This path is separate from evaluation. Only the sampler chooses endpoints
using training geometry. The simulated aircraft observes the usual sensors.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from math import atan2, cos, dist, sin
from pathlib import Path

import numpy as np

from .model import FlightState
from .vision.city_renderer import load_mesh_tile
from .zurich import MORE, TRAIN, capture
from .zurich_flights import Route, fly
from .zurich_splits import EXPANSION

EXTRA = (*MORE, *EXPANSION)
LENGTHS = (3, 5, 7)


def training_tiles(extra):
    names = (*TRAIN, *extra)
    if len(names) != len(set(names)) or not set(extra).issubset(EXTRA):
        raise ValueError("use distinct training tiles only")
    return names


def sortie(scene, tile, index, rng):
    """Two endpoints in a clear part of a training tile. No intermediate hints."""
    if tile not in (*TRAIN, *EXTRA):
        raise ValueError("only a training tile can supply labels")
    distance = (270, 385, 490)[index % 3]
    height = (22, 43, 75, 110, 145)[index % 5]
    cruise = (5.5, 7.0, 8.0)[(index + 1) % 3]
    for _ in range(512):
        theta = rng.uniform(-np.pi, np.pi)
        start = rng.integers(24, 176, size=2)
        goal = start + np.rint(np.array([cos(theta), sin(theta)]) * distance / 5).astype(int)
        if not np.all((goal >= 24) & (goal < 176)):
            continue
        points = []
        for x, y in (start, goal):
            z = min(175, 5 * round((scene.ground[y, x] + height) / 5))
            if z - scene.top[y - 1 : y + 2, x - 1 : x + 2].max() < 6:
                break
            points.append((*scene.grid.centre(int(x), int(y)), int(z)))
        if len(points) == 2:
            lo, hi = sorted(p[2] for p in points)
            return Route(
                tile,
                (0, 0, 1000, 1000),
                *points,
                (max(5, lo - 10), min(180, hi + 25)),
                speed=cruise,
                timeout=165.0,
            )
    raise ValueError(f"no usable endpoints in {tile}")


@dataclass(frozen=True)
class Pose:
    time: float
    state: FlightState
    checksum: str


def fingerprint(pair, heights):
    """Leave a small receipt for observed inputs, not an in-memory camera log."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(pair, dtype=np.uint8))
    h.update(np.ascontiguousarray(heights, dtype="<f4"))
    return h.hexdigest()


def windows(samples):
    """Disjoint launch, turning and approach windows. Include clips from failures."""
    if len(samples) < sum(LENGTHS):
        raise ValueError("flight ended before three disjoint windows could be sampled")
    if any(a.time >= b.time for a, b in zip(samples, samples[1:], strict=False)):
        raise ValueError("sensor timestamps must be unique and increasing")
    first, middle, end = LENGTHS

    def turn(i):
        ys = [p.state.yaw for p in samples[i : i + middle]]
        return sum(abs(atan2(sin(x - y), cos(x - y))) for x, y in zip(ys[1:], ys, strict=False))

    positions = range(first, len(samples) - end - middle + 1)
    choice = max(positions, key=lambda i: (turn(i), -abs(i + middle / 2 - len(samples) / 2)))
    return samples[:first], samples[choice : choice + middle], samples[-end:]


def collect(root: Path, models, out: Path, *, seed=1971, extra=(), passes=1):
    tiles = training_tiles(extra)
    if not 1 <= passes <= 50 or seed < 0:
        raise ValueError("expected 1–50 flights per tile and a non-negative seed")
    if out.exists() and any(out.iterdir()):
        raise ValueError("use an empty output directory to isolate the new training split")
    out.mkdir(parents=True, exist_ok=True)
    manifest, flights = [], []
    counts = np.zeros(7, dtype=np.int64)
    for tile in tiles:
        canvas = load_mesh_tile(root, tile, render=False)
        ix = (*TRAIN, *EXTRA).index(tile)
        for rep in range(passes):
            route_seed = seed + 1000003 * (ix + rep * len((*TRAIN, *EXTRA)))
            rng = np.random.default_rng(route_seed)
            route = sortie(canvas, tile, ix + rep, rng)
            launch = (
                float(rng.uniform(-32, 32)),
                (0, 2, 4)[(ix + rep) % 3],
                float(rng.uniform(-6, 6)),
            )
            recorded = []

            def observe(scene, state, t, sensor, trail=recorded):
                pair = np.rint(sensor.last_frame[0] * 255)
                trail.append(Pose(t, state, fingerprint(pair, sensor.single.returns)))

            run = fly(
                root,
                models,
                "collect",
                route=route,
                launch=launch,
                seed=route_seed,
                observer=observe,
                viewer=False,
            )
            summary = dict(
                seed=route_seed,
                route=asdict(route),
                launch=launch,
                outcome=run.status,
                elapsed_s=round(run.ticks[-1].time, 3),
                observations=len(recorded),
                plans=len(run.revisions),
                distance_m=round(
                    sum(
                        dist(a.state.position, b.state.position)
                        for a, b in zip(run.ticks, run.ticks[1:], strict=False)
                    ),
                    2,
                ),
            )
            flights.append(summary)
            # Render only selected poses. Exact image depth and pixel labels
            # are targets. No sensor callback ever receives the new targets.
            for j, clip in enumerate(windows(recorded)):
                for frame, entry in enumerate(clip):
                    p = entry.state
                    image_seed = route_seed + round(entry.time * 1000)
                    rgb, d, labels, x, y, h = capture(run.scene, p, image_seed, surround=True)
                    if fingerprint(rgb[:2], h) != entry.checksum:
                        raise ValueError("rendered camera pair or ranges differ from flight")
                    counts += np.bincount(labels.ravel(), minlength=len(counts))
                    path = out / f"{len(manifest):06d}.npz"
                    np.savez_compressed(
                        path,
                        rgb=rgb,
                        depth=d,
                        label=labels,
                        x=x.astype(np.int16),
                        y=y.astype(np.int16),
                        height=h,
                        pose=np.array([*p.position, p.yaw, p.pitch, p.roll]),
                        velocity=np.array(p.velocity),
                    )
                    u, v = canvas.grid.index(*p.position[:2])
                    manifest.append(
                        dict(
                            file=path.name,
                            tile=tile,
                            clip=rep * len(LENGTHS) + j,
                            frame=frame,
                            flight=len(flights) - 1,
                            time_s=round(entry.time, 6),
                            returns=len(x),
                            agl_m=round(float(p.position[2] - canvas.ground[v, u]), 2),
                            input_sha256=entry.checksum,
                        )
                    )
            print(
                tile,
                rep + 1,
                run.status,
                len(recorded),
                "observations,",
                len(manifest),
                "saved",
                flush=True,
            )
            del run
    index = dict(
        seed=seed,
        mesh=True,
        surround=True,
        source="closed-loop",
        clips_per_tile=passes * len(LENGTHS),
        flights=flights,
        frames=manifest,
    )
    report = dict(
        seed=seed,
        tiles=tiles,
        passes=passes,
        windows=LENGTHS,
        saved_frames=len(manifest),
        camera_images=len(manifest) * 5,
        agl_m=[min(r["agl_m"] for r in manifest), max(r["agl_m"] for r in manifest)],
        label_pixels=counts.tolist(),
        fingerprint_matches=len(manifest),
        outcomes=dict(Counter(f["outcome"] for f in flights)),
        flights=flights,
    )
    return index, report
