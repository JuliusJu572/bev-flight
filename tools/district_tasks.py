"""Pre-flight design of the extended, unique-endpoint Zürich task set.

No controller, learned model, simulated trajectory or outcome is consulted.
A reference surface is used *only here* to construct physically meaningful
missions. Each route is frozen before running a flight.
"""

from __future__ import annotations

import argparse
import json
from math import ceil, dist
from pathlib import Path

import cv2
import numpy as np

from bevflight.mission import Mission
from bevflight.model import Land
from bevflight.route_io import encode_route
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.mosaic import parts, read_roofs
from bevflight.zurich import BLIND, HELD
from bevflight.zurich_flights import CANOPY, ROAD, SETBACK, WATER, Route
from bevflight.zurich_splits import EXTENT, RESERVE

SEED = 280517
LAND = tuple(tile for tile in (*HELD, *BLIND, *EXTENT, *RESERVE) if tile != "2683-1244")
FLAT = (
    "2680-1248",
    "2682-1247",
    "2679-1249",
    "2682-1246",
    "2679-1247",
    "2680-1247",
    "2684-1246",
    "2686-1252",
    "2685-1251",
    "2681-1246",
    "2679-1250",
    "2680-1251",
)
RIVERS = (
    "2679-1250",
    "2682-1247",
    "2683-1247",
    "2683-1248",
    "2682-1249",
    "2681-1246",
    "2685-1251",
)
MOSAICS = (
    "2678-1248",
    "2679-1247",
    "2679-1248",
    "2679-1249",
    "2680-1247",
    "2680-1248",
    "2681-1245",
    "2681-1246",
    "2681-1247",
    "2681-1248",
    "2682-1246",
    "2682-1247",
)
GROUPS = {
    "low": "fixed",
    "canopy": "fixed",
    "double": "closures",
    "roofs": "roofs",
    "relief": "relief",
    "checkpoints": "patrol",
    "road": "road",
    "river": "corridor",
    "across": "transit",
    "across_blocked": "closures",
}
LENGTHS = {
    "low": (385, 525),
    "canopy": (420, 600),
    "double": (490, 715),
    "roofs": (325, 535),
    "relief": (455, 675),
    "checkpoints": (490, 620),
    "road": (390, 620),
    "river": (350, 640),
    "across": (1240, 1680),
    "across_blocked": (1220, 1610),
}


def centres(tile, points):
    x, y = map(int, tile.removesuffix("+2").split("-"))
    return [(1000 * x + p[0], 1000 * y + p[1]) for p in points]


def tiles(kind, idx):
    if kind in ("low", "canopy", "roofs", "road"):
        shift = {"low": 0, "canopy": 5, "roofs": 3, "road": 8}[kind]
        return FLAT[(idx + shift) % 12]
    if kind == "river":
        return RIVERS[idx % len(RIVERS)]
    if kind.startswith("across"):
        return MOSAICS[(idx + (4 if kind == "across_blocked" else 0)) % 12] + "+2"
    if kind == "double" and idx == 11:
        return "2683-1244"
    return LAND[({"double": 0, "relief": 11, "checkpoints": 7}[kind] + idx) % len(LAND)]


def chord(a, b):
    return (
        np.rint(np.linspace(a, b, 2 * max(abs(i - j) for i, j in zip(a, b, strict=True)) + 1))
        .astype(int)
        .T
    )


def positions_mask(field, reach):
    y, x = np.mgrid[-6:7, -6:7]
    mask = np.hypot(np.maximum(0, abs(x) - 0.5), np.maximum(0, abs(y) - 0.5)) * 5 <= reach
    return cv2.dilate(field.astype("uint8"), mask.astype("uint8")).astype(bool)


def bounds(g, points, pad):
    x, y = np.array(points).T[:2]
    return (
        max(0, int(min(x) // 5) * 5 - pad),
        max(0, int(min(y) // 5) * 5 - pad),
        min(g.width * 5, int(max(x) // 5) * 5 + pad + 5),
        min(g.height * 5, int(max(y) // 5) * 5 + pad + 5),
    )


def choose(root, kind, idx, used, *, seed_base=SEED, district=None, max_share=None, lengths=None):
    seed = seed_base + 1000 * list(GROUPS).index(kind) + idx
    rng = np.random.default_rng(seed)
    tile = district if district is not None else tiles(kind, idx)
    scene = load_mesh_tile(root, tile, render=False)
    g = scene.grid
    w = g.width
    lo, hi = lengths if lengths is not None else LENGTHS[kind]
    pace = (8.0, 12.0, 20.0)[(idx + list(GROUPS).index(kind)) % 3]
    if kind in ("low", "roofs", "checkpoints"):
        pace = (8.0, 12.0)[idx % 2]
    if kind == "canopy":
        pace = (12.0, 20.0)[idx % 2]
    mixed = kind.startswith("across")
    restricted = kind == "roofs"
    surface = kind in ("low", "canopy")
    landing = cv2.dilate(scene.top, np.ones((3, 3), np.uint8))
    roof = (
        (read_roofs(root, tile, (0, 0, 5 * w, 5 * w)) | (scene.semantic == Land.BUILDING))
        if restricted
        else None
    )
    rules = (SETBACK,)
    if kind == "canopy":
        rules = (CANOPY, SETBACK)
    if kind == "roofs":
        rules = (SETBACK,)
    if kind == "checkpoints":
        rules = (CANOPY,)
    if kind == "road":
        rules = (ROAD, SETBACK)
    if kind == "river":
        rules = (WATER, SETBACK)
    if kind == "across":
        rules = (CANOPY, SETBACK)
    if kind == "across_blocked":
        rules = (CANOPY,)
    follow = kind in ("river", "road")
    side = 18 if not mixed else 24
    sign = -1 if idx % 2 else 1
    if follow:
        target = scene.semantic == (Land.WATER if kind == "river" else Land.ROAD)
        near = positions_mask(target, 20.0)
        landable = positions_mask(target, 7.5)
        mask = np.zeros_like(near)
        mask[12:-12, 12:-12] = True
        ids = np.argwhere(mask & landable)[:, ::-1]
        _, components = cv2.connectedComponents(near.astype("uint8"), connectivity=8)
    for attempt in range(8000):
        if follow:
            a, b = ids[rng.integers(len(ids), size=2)].tolist()
            if components[a[1], a[0]] != components[b[1], b[0]]:
                continue
            if not lo <= dist(a, b) * 5 <= hi:
                continue
        else:
            a = rng.integers(side, w - side, size=2).tolist()
            angle = rng.uniform(0.0, 2 * np.pi)
            b = (
                np.rint(
                    np.asarray(a)
                    + rng.uniform(lo / 5, hi / 5) * np.array([np.cos(angle), np.sin(angle)])
                )
                .astype(int)
                .tolist()
            )
            if min(b) < side or max(b) >= w - side:
                continue
        if mixed:
            crossed = sum((p < 200) != (q < 200) for p, q in zip(a, b, strict=True))
            if crossed != (2 if idx % 3 == 0 else 1):
                continue
        homes = [g.centre(*p) for p in (a, b)]
        world = centres(tile, homes)
        if any(dist(location, other) < 25 for location in world for other in used):
            continue
        xx, yy = chord(a, b)
        z0 = max(float(landing[y, x]) for x, y in (a, b))
        base = max(float(scene.ground[y, x]) for x, y in (a, b))
        points = [a, b]
        length = dist(*homes)
        if follow:
            fraction = float(near[yy, xx].mean())
            if max_share is not None and round(fraction, 5) >= max_share:
                continue
            if not 0.50 <= fraction <= (0.93 if attempt < 2000 else 1.0):
                continue
        if kind == "checkpoints":
            vector = np.subtract(b, a)
            norm = np.array([-vector[1], vector[0]]) / np.linalg.norm(vector)
            turns = [
                np.rint(a + f * vector + sign * rng.uniform(14, 29) * s * norm)
                .astype(int)
                .tolist()
                for f, s in ((0.33, 1), (0.69, -1))
            ]
            if any(min(p) < 11 or max(p) >= w - 11 for p in turns):
                continue
            points = [a, *turns, b]
            z0 = max(float(landing[y, x]) for x, y in points)
        boxes = []
        if kind in ("double", "across_blocked", "relief"):
            for f in (
                (0.53,) if kind == "relief" else ((0.25, 0.52, 0.72) if mixed else (0.32, 0.68))
            ):
                x, y = np.rint((np.array(homes[0]) * (1 - f) + np.array(homes[-1]) * f) / 5) * 5
                dx, dy = rng.integers(6, 13, size=2) * 5
                boxes.append(tuple(map(float, (x - dx, y - dy, x + dx, y + dy))))
        if surface:
            level = 5 * ceil(max(base + (14 if kind == "low" else 17), z0 + 3.0) / 5)
            if level - base > (28 if kind == "low" else 31):
                continue
            if np.count_nonzero(scene.top[yy, xx] >= level - 1) < 6:
                continue
            if kind == "canopy" and np.count_nonzero(scene.semantic[yy, xx] == Land.TREE) < 6:
                continue
            band = (level, level)
        else:
            if kind == "relief":
                level = 5 * ceil(max(z0 + 4, base + 19) / 5)
                band = (level - 5, level + 55)
            else:
                margin = 25 if restricted else (38 if mixed or kind == "checkpoints" else 27)
                level = 5 * ceil(max(base + margin, z0 + 4) / 5)
                if follow:
                    level = 5 * ceil(
                        max(z0 + 4, float(np.percentile(scene.ground[yy, xx], 65)) + 26) / 5
                    )
                if mixed:
                    level = max(level, 5 * ceil(float(np.percentile(scene.top[yy, xx], 94)) / 5))
                band = (max(5, level - 5), min(180, level + (15 if follow or mixed else 20)))
        if not 5 <= level <= 180 or band[1] > 180:
            continue
        if restricted:
            if any(roof[p[1], p[0]] for p in points):
                continue
            if np.count_nonzero(roof[yy, xx]) < 6:
                continue
        block = Mission(no_fly_boxes=tuple(boxes)).geofences(g)
        if restricted:
            block |= roof
        accessible = (~block) & (scene.top + 2 < band[1])
        crop = bounds(g, [g.centre(*p) for p in points], 200 if mixed else 170)
        x0, y0, x1, y1 = [q // 5 for q in crop]
        _, cc = cv2.connectedComponents(accessible[y0:y1, x0:x1].astype("uint8"), connectivity=4)
        ids_here = [cc[y - y0, x - x0] for x, y in points]
        if not min(ids_here) or len(set(ids_here)) != 1:
            continue
        heights = [level] * (len(points))
        if kind == "relief":
            heights[-1 if idx % 2 == 0 else 0] += 55
        positions = [
            (*g.centre(x, y), float(z)) for (x, y), z in zip(points, heights, strict=True)
        ]
        route = Route(
            tile,
            crop,
            positions[0],
            positions[-1],
            band,
            rules,
            restricted,
            tuple(boxes),
            pace,
            via=tuple(positions[1:-1]),
            timeout=395.0 if mixed else 240.0,
        )
        launch = ((0.0, 2.0, 0.0), (12.0, 3.5, -4.0), (-15.0, 0.0, 2.0))[idx % 3]
        used.extend(world)
        return dict(
            group=kind,
            criterion=GROUPS[kind],
            draw=attempt + 1,
            chord_m=round(length, 4),
            chord_obstacles=int((scene.top[yy, xx] + 1 >= level).sum()),
            chord_fences=int(block[yy, xx].sum()),
            chord_corridor=round(fraction, 5) if follow else None,
            seed=seed + 257,
            perturb=idx % 2 == 1,
            task=encode_route(route, launch),
        )
    raise ValueError(f"no feasible {kind} launch on {tile} for draw {idx}")


def verify(tasks):
    if set(tasks) != {f"{g}-{i + 1:02d}" for g in GROUPS for i in range(12)}:
        raise ValueError("incomplete district design")
    coords = []
    coverage = set()
    for name, item in tasks.items():
        task = item["task"]
        coords.extend(centres(task["tile"], (task["start"], task["goal"])))
        if task["tile"].endswith("+2"):
            coverage.update(t for t, _, _ in parts(task["tile"]))
        else:
            coverage.add(task["tile"])
        if item["criterion"] != GROUPS[item["group"]] or name.split("-")[0] != item["group"]:
            raise ValueError("inconsistent group")
    gap = min(dist(x, y) for i, x in enumerate(coords) for y in coords[i + 1 :])
    if gap < 25:
        raise ValueError("near duplicate endpoint")
    return dict(tiles=sorted(coverage), endpoint_count=len(coords), min_spacing_m=round(gap, 4))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/district-tasks.json"))
    a = p.parse_args()
    used = []
    tasks = {}
    for group in GROUPS:
        for idx in range(12):
            tasks[f"{group}-{idx + 1:02d}"] = choose(a.map_root, group, idx, used)
        print(group, "ready", flush=True)
    report = dict(seed=SEED, **verify(tasks), tasks=tasks)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(len(report["tiles"]), report["min_spacing_m"])


if __name__ == "__main__":
    main()
