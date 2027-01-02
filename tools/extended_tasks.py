"""Geometry-only design for paired navigation in the Limmat valley and east.

Each family has 24 launches. No flight log, learned predictor or planner is
read. The reference geometry defines the test, never a navigation input.
This is a new route panel on areas previously seen in cue recognition tests.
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
from route_survey import PANELS, ROOT, SURVEY
from sweep_flights import read

from bevflight.mission import Mission
from bevflight.model import Land
from bevflight.report import dumps
from bevflight.route_io import parse_route
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.mosaic import parts

SEED = 5800337
COUNT = 24
FAMILIES = (*GROUPS, "road_box", "river_box")
FOLLOW = ("road", "river", "road_box", "river_box")
REGIONS = {key: panel for panel, keys in PANELS.items() for key in keys}
INVENTORY = SURVEY / "tasks.json"


def roots(p):
    for area in PANELS:
        p.add_argument("--" + area, type=Path, default=ROOT / "runs" / area)


def previous():
    """Also leave space around earlier cue starts and survey endpoints."""
    points = []
    for area in PANELS:
        cases = read(ROOT / "reports" / area / "requests.json")
        for block in cases.values():
            for raw in block.values():
                points.extend(centres(raw["tile"], (raw["start"],)))
        for key in PANELS[area]:
            points.extend(centres(key, ((82.5, 82.5), (82.5, 917.5))))
    for name in ("pairs", "new-launches"):
        for pair in read(ROOT / f"reports/hydro/{name}.json").values():
            q = pair["asked"]
            if q["tile"] in REGIONS:
                points.extend(centres(q["tile"], (q["start"],)))
    return points


def area(tile):
    return REGIONS[tile.removesuffix("+2")]


def describe(rows):
    names = [f"{k}-{i + 1:02d}" for k in FAMILIES for i in range(COUNT)]
    if list(rows) != names:
        raise ValueError("wrong sample inventory")
    points = []
    summary = {}
    for key, ex in rows.items():
        name = ex["group"]
        r, _ = parse_route(ex["task"])
        if (
            key.split("-")[0] != name
            or ex["criterion"] != GROUPS[name.removesuffix("_box")]
            or (name in FOLLOW and not 0.50 <= ex["chord_corridor"] < 0.8)
            or (name.endswith("_box") and (len(r.boxes) != 1 or not ex["chord_fences"]))
            or (name.startswith("across") and (not r.tile.endswith("+2") or ex["chord_m"] < 1200))
        ):
            raise ValueError("invalid design " + key)
        if r.tile.endswith("+2") and any(area(t) != area(r.tile) for t, _, _ in parts(r.tile)):
            raise ValueError("mixed areas")
        points.extend(centres(r.tile, (r.start, r.end)))
        summary.setdefault(name, Counter())[area(r.tile)] += 1
    if any(min(v.values()) < 6 or len(v) != 2 for v in summary.values()):
        raise ValueError("missing regional sample")
    old = previous()
    gap = min(dist(a, b) for a, b in combinations(points, 2))
    prev = min(dist(a, b) for a in points for b in old)
    if min(prev, gap) < 25:
        raise ValueError("reused launch or goal")
    return dict(
        seed=SEED,
        families=summary,
        endpoints=len(points),
        min_separation_m=round(gap, 3),
        earlier_start_gap_m=round(prev, 3),
        perturbed=sum(x["perturb"] for x in rows.values()),
        speeds=Counter(str(int(q["task"]["cruise_mps"])) for q in rows.values()),
        tiles=Counter(q["task"]["tile"] for q in rows.values()),
        chord_km=round(sum(q["chord_m"] for q in rows.values()) / 1000, 3),
    )


def candidates(panel, kind):
    keys = PANELS[panel]
    if kind.startswith("across"):
        return [k + "+2" for k in keys if all(t in keys for t, _, _ in parts(k + "+2"))]
    if kind == "river":
        # Components with a long enough span on the setup map. The label is
        # generic water, i.e. a lake shore or broad channel can count here.
        return [
            k
            for k in keys
            if k
            in {
                "2673-1250",
                "2673-1251",
                "2674-1250",
                "2675-1250",
                "2675-1251",
                "2676-1251",
                "2687-1251",
                "2688-1250",
                "2688-1251",
            }
        ]
    return list(keys)


def restriction(root, spec):
    """Place a no-fly rectangle on the straight line, leaving a static path.

    Connectivity inside the 20 m scoring band is a setup filter. The
    controller does not get that mask, its components or its centre line.
    """
    task = spec["task"]
    s = load_mesh_tile(root, task["tile"], render=False)
    a, b = [s.grid.index(*task[q][:2]) for q in ("start", "goal")]
    x, y = chord(a, b)
    label = Land.ROAD if spec["criterion"] == "road" else Land.WATER
    near = positions_mask(s.semantic == label, 20)
    rng = np.random.default_rng(spec["seed"] + 591)
    x0, y0, x1, y1 = [n // 5 for n in task["crop"]]
    # Prioritise a closure on the requested feature. The entire rectangle
    # stays in the crop and crosses the original line of travel.
    for i in rng.permutation(np.arange(len(x) // 3, 2 * len(x) // 3)):
        if not near[y[i], x[i]]:
            continue
        dx, dy = (4, 3) if spec["seed"] % 2 else (3, 4)
        box = tuple(int(n) * 5 for n in (x[i] - dx, y[i] - dy, x[i] + dx + 1, y[i] + dy + 1))
        block = Mission(no_fly_boxes=(box,)).geofences(s.grid)
        free = near & ~block & (s.top + 2 < task["band"][1])
        _, cc = cv2.connectedComponents(free[y0:y1, x0:x1].astype("uint8"), connectivity=4)
        aa, bb = [cc[j - y0, h - x0] for h, j in (a, b)]
        if aa and aa == bb:
            task["no_fly_boxes"] = [list(box)]
            spec["chord_fences"] = int(block[y, x].sum())
            return True
    return False


def design(a):
    old = previous()
    rows = {}
    for j, family in enumerate(FAMILIES):
        kind = family.removesuffix("_box")
        allocations = Counter()
        for i in range(COUNT):
            # Alternate blocks of six, so that both regions see each
            # available speed in both lighting conditions where possible.
            panel = ("valley", "east")[(i // 6) % 2]
            root = getattr(a, panel)
            candidates_here = candidates(panel, kind)
            keys = sorted(
                candidates_here,
                key=lambda k: (
                    allocations[k],
                    (candidates_here.index(k) - i - j * 3) % len(candidates_here),
                ),
            )
            for n in range(64):
                tile = keys[n % len(keys)]
                x, y = centres(tile, ((0, 0),))[0]
                used = [
                    p for p in old if x - 25 <= p[0] <= x + 2025 and y - 25 <= p[1] <= y + 2025
                ]
                lengths = None
                if kind == "river" and (panel == "east" or n >= len(keys)):
                    lengths = (235, 510)
                try:
                    row = choose(
                        root,
                        kind,
                        i,
                        used,
                        seed_base=SEED + n * 10000 + j * 1000000,
                        district=tile,
                        max_share=0.8,
                        lengths=lengths,
                    )
                except ValueError as exc:
                    if "no feasible" not in str(exc):
                        raise
                    continue
                if family.endswith("_box") and not restriction(root, row):
                    continue
                row.update(group=family, draw_group=n + 1)
                key = f"{family}-{i + 1:02d}"
                old.extend(used[-2:])
                allocations[tile] += 1
                rows[key] = row
                print(key, tile, n + 1, row["chord_m"], row["chord_corridor"], flush=True)
                break
            else:
                raise ValueError("no geometric draw for " + family + " " + str(i))
    return dict(**describe(rows), tasks=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--out", type=Path, default=INVENTORY)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        d = read(a.out)
        tasks = d.pop("tasks")
        if d != describe(tasks):
            raise ValueError("manifest summary disagreement")
        print(len(tasks), d["endpoints"], d["min_separation_m"], d["perturbed"], d["chord_km"])
        return
    data = design(a)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(dumps(data) + "\n")


if __name__ == "__main__":
    main()
