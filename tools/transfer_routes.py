"""Geometric draws from three new regions. No learned inputs or pilot calls.

Every group has eight launches per speed. A closing rectangle must interrupt
the chord or the actual middle checkpoint leg. Corridor endpoints cannot earn
a pass with a straight line. Connectivity tests act only during scenario
design. A connected free-cell graph does not prove dynamic feasibility.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from math import dist
from pathlib import Path

import cv2
import numpy as np
from district_tasks import GROUPS, centres, choose, chord, positions_mask
from extended_tasks import FAMILIES, FOLLOW, restriction
from hydrography import read
from transfer_area import AREA, KEYS, REGIONS, REPORT, ROOT
from transfer_prompts import COMMANDS, PAIRS, used_points
from transfer_reference import grids

from bevflight.mission import Mission
from bevflight.model import Land
from bevflight.report import dumps
from bevflight.route_io import parse_route
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.mosaic import parts

TASKS = REPORT / "tasks.json"
SEED = 6043123
COUNT = 24
COMPOSITE = {"low_gate": "canopy", "terraces": "checkpoints", "ridge_gate": "across_blocked"}
ALL = (*FAMILIES, *COMPOSITE)
SPEEDS = (8.0, 12.0, 20.0)
INITIAL = ((0, 2.0, 0), (12, 3.5, -4), (-15, 0.0, 2))


def underlying(family):
    return COMPOSITE.get(family, family.removesuffix("_box"))


def bounded(scene, task):
    """Require a connected component at the ceiling, including all stops."""
    points = [task["start"], *task["via"], task["goal"]]
    mask = Mission(no_fly_boxes=tuple(map(tuple, task["no_fly_boxes"]))).geofences(scene.grid)
    top = (scene.top + 2 < task["band"][1]) & ~mask
    x0, y0, x1, y1 = (v // 5 for v in task["crop"])
    _, cc = cv2.connectedComponents(top[y0:y1, x0:x1].astype("uint8"), connectivity=4)
    comp = [cc[int(y // 5) - y0, int(x // 5) - x0] for x, y, _ in points]
    return min(comp) > 0 and len(set(comp)) == 1


def compose(root, family, spec, i):
    task = spec["task"]
    level = task["start"][2]
    if family == "ridge_gate":
        # Use the same three intersecting rectangles as a cross-region leg,
        # and require a 55 m change of level. Seams keep the SW datum.
        task["band"][1] = level + 55
        task["goal" if i % 2 == 0 else "start"][2] += 55
        task["timeout_s"] = 440
        return True
    scene = load_mesh_tile(root, task["tile"], render=False)
    if family == "terraces":
        task["band"][1] = level + 45
        task["via"][i % 2][2] += 45
        task["goal"][2] += 20
        task["timeout_s"] = 320
        leg = task["via"]
    elif family == "low_gate":
        leg = (task["start"], task["goal"])
    else:
        raise ValueError("unknown combination")
    a, b = [scene.grid.index(x, y) for x, y, _ in leg]
    x, y = chord(a, b)
    rng = np.random.default_rng(spec["seed"] + 297)
    for j in rng.permutation(np.arange(len(x) // 3, 2 * len(x) // 3)):
        h, v = int(x[j]), int(y[j])
        box = [5 * (h - 5), 5 * (v - 4), 5 * (h + 6), 5 * (v + 5)]
        task["no_fly_boxes"] = [box]
        if bounded(scene, task):
            mask = Mission(no_fly_boxes=(tuple(box),)).geofences(scene.grid)
            spec["blocked_segment_cells"] = int(mask[y, x].sum())
            xx, yy = chord(*(scene.grid.index(*task[k][:2]) for k in ("start", "goal")))
            spec["chord_fences"] = int(mask[yy, xx].sum())
            return True
    return False


def geometry(root):
    water = grids()
    info = {}
    for tile in KEYS:
        scene = load_mesh_tile(root, tile, render=False)
        n = Counter(scene.semantic.ravel().tolist())
        road = positions_mask(scene.semantic == Land.ROAD, 20)
        _, _, stats, _ = cv2.connectedComponentsWithStats(road.astype(np.uint8))
        info[tile] = dict(
            road=int(stats[1:, 2:4].max(initial=0)) * 5,
            building=n[int(Land.BUILDING)],
            trees=n[int(Land.TREE)],
            river=int((water[tile] == 1).sum()),
            lake=int((water[tile] == 2).sum()),
        )
    return info


def options(geo, kind):
    if kind == "river":
        return [k for k in KEYS if max(geo[k]["river"], geo[k]["lake"]) >= 1000]
    if kind == "road":
        return [k for k in KEYS if geo[k]["road"] >= 280]
    if kind.startswith("across"):
        return [k + "+2" for k in KEYS if all(v in KEYS for v, _, _ in parts(k + "+2"))]
    if kind == "roofs":
        return [k for k in KEYS if geo[k]["building"] >= 800]
    return list(KEYS)


def layout(root):
    rng = np.random.default_rng(SEED)
    geo = geometry(root)
    reserved = used_points(read(PAIRS), read(COMMANDS))
    result = {}
    # Constrained corridors first. Pick lightly used areas before reusing an
    # area. For each prospective endpoint reserve 25 m against earlier draws.
    order = ["river_box", "river", "road_box", "road", *[k for k in ALL if k not in FOLLOW]]
    for family in order:
        family_id = ALL.index(family)
        kind = underlying(family)
        candidates = options(geo, kind)
        by_area, freq = Counter(), Counter()
        for i in range(COUNT):
            drawn = [str(k) for k in rng.permutation(candidates)]
            ranked = sorted(drawn, key=lambda k: (by_area[AREA[k.removesuffix("+2")]], freq[k]))
            for n in range(5 * len(ranked)):
                tile = ranked[n % len(ranked)]
                base = tile.removesuffix("+2")
                x, y = centres(tile, ((0, 0),))[0]
                old = [
                    p
                    for p in reserved
                    if x - 25 <= p[0] <= x + 2025 and y - 25 <= p[1] <= y + 2025
                ]
                lengths = None
                if kind in ("river", "road") and n >= len(ranked):
                    lengths = (245, 490)
                try:
                    spec = choose(
                        root,
                        kind,
                        i,
                        old,
                        seed_base=SEED + family_id * 10000000 + n * 10000,
                        district=tile,
                        max_share=0.8,
                        lengths=lengths,
                    )
                except ValueError as e:
                    if "no feasible" not in str(e):
                        raise
                    continue
                if family.endswith("_box") and not restriction(root, spec):
                    continue
                if family in COMPOSITE and not compose(root, family, spec, i):
                    continue
                task = spec["task"]
                task["cruise_mps"] = SPEEDS[(i + family_id) % 3]
                yaw, v, pitch = INITIAL[(i // 3 + i + family_id) % 3]
                task["launch"] = dict(yaw_offset_deg=yaw, speed_mps=v, pitch_deg=pitch)
                parse_route(task)
                spec.update(group=family, draw_group=n + 1)
                key = f"{family}-{i + 1:02d}"
                result[key] = spec
                freq[tile] += 1
                by_area[AREA[base]] += 1
                reserved.extend(old[-2:])
                print(key, tile, n + 1, spec["chord_m"], spec["chord_corridor"], flush=True)
                break
            else:
                raise ValueError(f"geometry exhausted {family}-{i + 1}")
    return {f"{k}-{j + 1:02d}": result[f"{k}-{j + 1:02d}"] for k in ALL for j in range(COUNT)}


def describe(tasks):
    if list(tasks) != [f"{g}-{j + 1:02d}" for g in ALL for j in range(COUNT)]:
        raise ValueError("incorrect mission inventory")
    regions, pace, perturb, lengths, tiles = {}, {}, Counter(), Counter(), Counter()
    used = []
    for k, spec in tasks.items():
        f = spec["group"]
        route, _ = parse_route(spec["task"])
        tile = route.tile.removesuffix("+2")
        region = AREA[tile]
        if (
            not k.startswith(f + "-")
            or spec["criterion"] != GROUPS[underlying(f)]
            or abs(spec["chord_m"] - dist(route.start[:2], route.end[:2])) > 1.0e-4
            or (f in FOLLOW and not 0.5 <= spec["chord_corridor"] < 0.8)
            or (f.endswith("_box") and (not spec["chord_fences"] or len(route.boxes) != 1))
            or (
                underlying(f).startswith("across")
                and (
                    not route.tile.endswith("+2")
                    or spec["chord_m"] < 1200
                    or any(AREA[p] != region for p, _, _ in parts(route.tile))
                )
            )
            or (f in ("low_gate", "terraces") and not spec["blocked_segment_cells"])
            or (f == "terraces" and max(p[2] for p in route.via) - route.start[2] != 45)
            or (f == "ridge_gate" and abs(route.end[2] - route.start[2]) != 55)
            or (
                f in ("low_gate", "low", "canopy")
                and (route.band[0] != route.band[1] or spec["chord_obstacles"] < 6)
            )
        ):
            raise ValueError("broken geometry " + k)
        regions.setdefault(f, Counter())[region] += 1
        pace.setdefault(f, Counter())[str(int(route.speed))] += 1
        lengths[f] += spec["chord_m"]
        perturb[f] += int(spec["perturb"])
        tiles[route.tile] += 1
        used.extend(centres(tile, (route.start, route.end)))
    original = used_points(read(PAIRS), read(COMMANDS))
    nearest = min(dist(a, b) for a, b in combinations(used, 2))
    previous = min(dist(a, b) for a in used for b in original)
    if min(nearest, previous) < 25 or len(used) != 2 * len(tasks):
        raise ValueError("invalid spacing")
    for f in ALL:
        if set(pace[f].values()) != {8} or len(pace[f]) != 3 or perturb[f] != 12:
            raise ValueError("missing lights or speed")
        if not f.startswith("river") and (
            len(regions[f]) != len(REGIONS) or min(regions[f].values()) < 3
        ):
            raise ValueError(f"poor region balance for {f}")
    return dict(
        seed=SEED,
        count=len(tasks),
        endpoints=len(used),
        min_separation_m=round(nearest, 3),
        other_launch_gap_m=round(previous, 3),
        regions=regions,
        speeds=pace,
        weather=perturb,
        tiles=tiles,
        chord_m={k: round(v, 3) for k, v in lengths.items()},
        km=round(sum(lengths.values()) / 1000, 3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/transfer24")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    rows = read(TASKS)["tasks"] if a.check else layout(a.maps)
    data = dict(**describe(rows), tasks=rows)
    if a.check:
        if read(TASKS) != data:
            raise ValueError("inventory changed")
    else:
        TASKS.write_text(dumps(data) + "\n")
    print(data["count"], data["endpoints"], data["km"], data["min_separation_m"])
