"""Generate closed-loop tests with no goal coordinate in the request.

Use measured geometry to place eligible launches, never flight performance.
Name pairs intentionally share a pose. Other cue poses are at least 55 m
apart. The fixed-endpoint study keeps 25 m away from all of these poses.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
from math import dist
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from command_study import choose
from district_tasks import centres
from hydrography import NAMES, read
from transfer_area import AREA, KEYS, REGIONS, REPORT, ROOT
from transfer_reference import grids
from water_audit import strip, visibility_window
from water_pairs import available, position, search

from bevflight.command import Request
from bevflight.instructions import Leg
from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.water import TYPES, WaterOrder

COMMANDS = REPORT / "requests.json"
PAIRS = REPORT / "pairs.json"
SUMMARY = REPORT / "prompts.json"
SEED = 896121
COUNT = 24
GROUPS = ("building", "tree", "road", "water", "sequence", "four_turns", "absent")
EXCLUSION = (Land.WATER, Land.BUILDING, Land.ROAD, Land.WATER, Land.BUILDING, Land.ROAD)


def patrol_ends():
    return [p for k in KEYS for p in centres(k, ((82.5, 82.5), (82.5, 917.5)))]


def used_points(pairs, prompts):
    return [
        *patrol_ends(),
        *(position(WaterOrder.from_json(v["asked"]).request) for v in pairs.values()),
        *(position(Request.from_json(v)) for v in prompts.values()),
    ]


def names(root):
    maps = grids()
    occupied = patrol_ends()
    a = SimpleNamespace(source={k: "root" for k in KEYS}, root=root)
    rows = {}
    rng = np.random.default_rng(SEED)
    for i, kind in enumerate(TYPES):
        choices = [k for k in KEYS if (maps[k] == NAMES.index(kind)).sum() >= 20]
        freq = Counter()
        others = [t for t in TYPES if t != kind]
        for j in range(COUNT):
            foil = others[j % 2]
            for n in range(16):
                draw = [str(k) for k in rng.permutation(choices)]
                for k in sorted(draw, key=lambda k: freq[k]):
                    seed = SEED + 1000000 * n + 10000 * i + 100 * j + KEYS.index(k)
                    entry = search(k, maps[k], kind, foil, j, seed, np.asarray(occupied), a)
                    if entry is None:
                        continue
                    rec = WaterOrder.from_json(entry["asked"])
                    occupied.append(position(rec.request))
                    freq[k] += 1
                    rows[f"{kind}-{j + 1:02d}"] = entry
                    break
                else:
                    continue
                break
            else:
                raise ValueError(f"missing noun pair {kind} {j} {foil}")
        print(kind, len(freq), dict(freq), flush=True)
    return rows


def language(root, pairs):
    used = used_points(pairs, {})
    rows = {}
    rng = np.random.default_rng(SEED + 345)
    counts = {}
    for k in KEYS:
        q = load_mesh_tile(root, k, render=False)
        counts[k] = Counter(q.semantic.ravel().tolist())
    for g, group in enumerate(GROUPS):
        freq, regions = Counter(), Counter()
        for j in range(COUNT):
            negative = EXCLUSION[j % len(EXCLUSION)]
            standard = "sequence" if group == "four_turns" else group
            cue = {
                "sequence": (Land.BUILDING, Land.TREE)[j % 2],
                "absent": negative,
                "water": Land.WATER,
                "tree": Land.TREE,
                "road": Land.ROAD,
                "building": Land.BUILDING,
            }[standard]
            eligible = [k for k in KEYS if group == "absent" or counts[k][int(cue)] >= 20]
            for cycle in range(4):
                pool = [str(k) for k in rng.permutation(eligible)]
                for k in sorted(pool, key=lambda k: (regions[AREA[k]], freq[k])):
                    seed = SEED + 90000 + cycle * 200000 + 10000 * g + 100 * j + KEYS.index(k)
                    x0, y0 = centres(k, ((0, 0),))[0]
                    other = [
                        (x - x0, y - y0)
                        for x, y in used
                        if abs(x - x0 - 500) <= 555 and abs(y - y0 - 500) <= 555
                    ]
                    try:
                        req = choose(
                            root, standard, k, j % 8, {k: other}, seed, absent_cue=negative
                        )
                    except ValueError as e:
                        if "no bounded survey" not in str(e):
                            raise
                        continue
                    order = req.order
                    if group == "four_turns":
                        side = -order.legs[-1].turn if j % 4 < 2 else order.legs[-1].turn
                        order = replace(order, legs=(*order.legs, Leg(side, 120 + j % 5 * 10)))
                    prompt = order.describe("zh" if (j // 2 + g) % 2 else "en")
                    if order.cue == Land.WATER:
                        prompt = prompt.replace("river", "water").replace("河流", "水体")
                    req = replace(
                        req,
                        prompt=prompt,
                        speed=float((8, 12, 20)[(j + g) % 3]),
                        perturb=bool((j // 4 + j) % 2),
                    )
                    try:
                        req.route()
                    except ValueError:
                        continue
                    if req.order != order:
                        raise ValueError("unfaithful prompt")
                    if group == "four_turns":
                        # The larger relative envelope must satisfy the same setup
                        # geometry criterion as the original two- and three-leg draws.
                        x, y, u, v = [i // 5 for i in req.route().crop]
                        scene = load_mesh_tile(root, k, render=False)
                        alt = 5 * np.ceil((np.quantile(scene.top[y:v, x:u], 0.986) + 8) / 5)
                        if alt > 180:
                            continue
                        req = replace(req, start=(*req.start[:2], float(max(req.start[2], alt))))
                    rows[f"{group}-{j + 1:02d}"] = asdict(req)
                    used.append(position(req))
                    regions[AREA[k]] += 1
                    freq[k] += 1
                    break
                else:
                    continue
                break
            else:
                raise ValueError("no cue " + group + str(j))
        print(group, len(freq), dict(regions), flush=True)
    return rows


def check(root, pairs, prompts):
    maps = grids()
    if list(pairs) != [f"{m}-{j + 1:02d}" for m in TYPES for j in range(COUNT)]:
        raise ValueError("unbalanced noun requests")
    if list(prompts) != [f"{m}-{j + 1:02d}" for m in GROUPS for j in range(COUNT)]:
        raise ValueError("unbalanced general requests")
    old = used_points(pairs, prompts)
    gap = min(dist(a, b) for a, b in combinations(old, 2))
    if gap < 55:
        raise ValueError("overlapping launches")
    freq, sides = Counter(), Counter()
    pair_tiles = {t: Counter() for t in TYPES}
    for key, entry in pairs.items():
        a, b = [WaterOrder.from_json(entry[k]) for k in ("asked", "foil")]
        q = a.request
        m = maps[q.tile]
        if (
            a.kind == b.kind
            or not key.startswith(a.kind + "-")
            or q != b.request
            or q.route() != b.request.route()
            or np.count_nonzero(strip(q) & (m == NAMES.index(a.kind))) < 20
            or np.any(available(q) & (m == NAMES.index(b.kind)))
        ):
            raise ValueError("pair changed " + key)
        pair_tiles[a.kind][q.tile] += 1
        freq[a.kind + "-" + b.kind] += 1
        sides[str(int(q.speed))] += 1
    if (
        len(freq) != 6
        or set(freq.values()) != {COUNT // 2}
        or len(sides) != 3
        or set(sides.values()) != {COUNT}
    ):
        raise ValueError("unbalanced noun contrast")
    settings = {
        g: dict(
            speeds=Counter(), cue=Counter(), regions=Counter(), tiles=Counter(), perturb=0, zh=0
        )
        for g in GROUPS
    }
    labels = {k: load_mesh_tile(root, k, render=False).semantic for k in KEYS}
    for key, item in prompts.items():
        group = key.split("-")[0]
        q = Request.from_json(item)
        q.route()
        target = labels[q.tile] == q.order.cue
        if len(q.order.legs) != {"sequence": 3, "four_turns": 4}.get(group, 2):
            raise ValueError("wrong turn count")
        if group == "absent":
            if np.any(visibility_window(q) & target):
                raise ValueError("not a negative")
        elif (strip(q) & target).sum() < 20:
            raise ValueError("no scan opportunity")
        s = settings[group]
        s["speeds"][str(int(q.speed))] += 1
        s["cue"][q.order.cue.name] += 1
        s["tiles"][q.tile] += 1
        s["regions"][AREA[q.tile]] += 1
        s["perturb"] += int(q.perturb)
        s["zh"] += int("看到" in q.prompt)
    for stats in settings.values():
        if (
            set(stats["speeds"].values()) != {8}
            or stats["perturb"] != stats["zh"]
            or stats["zh"] != 12
        ):
            raise ValueError("lighting, speed or language imbalance")
    return dict(
        seed=SEED,
        general=len(prompts),
        paired=2 * len(pairs),
        unique_positions=len(old) - 2 * len(KEYS),
        closest_m=round(gap, 3),
        families=settings,
        contrasts=freq,
        noun_tiles=pair_tiles,
        pair_speeds=sides,
        main_regions=list(REGIONS),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/transfer24")
    p.add_argument("--check", action="store_true")
    p.add_argument("--reuse-pairs", action="store_true")
    a = p.parse_args()
    trials = read(PAIRS) if a.check or a.reuse_pairs else names(a.maps)
    if not a.check:
        PAIRS.write_text(dumps(trials) + "\n")
    commands = read(COMMANDS) if a.check else language(a.maps, trials)
    summary = check(a.maps, trials, commands)
    if a.check:
        if read(SUMMARY) != summary:
            raise ValueError("prompt summary changed")
    else:
        COMMANDS.write_text(dumps(commands) + "\n")
        SUMMARY.write_text(dumps(summary) + "\n")
    print(summary["general"], summary["paired"], summary["closest_m"])
