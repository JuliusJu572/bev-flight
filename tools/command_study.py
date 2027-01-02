"""Coordinate-free turns. Select feasible scenarios before observing any flight.

Each row has an initial pose, bounded search range, pace and text. There is
no hidden destination. Static layers define survey opportunities offline.
The live cue detector receives only its fused observations and optional RGB.
"""

from __future__ import annotations

import argparse
import gzip
import json
from contextlib import ExitStack
from dataclasses import asdict, replace
from math import ceil, dist
from pathlib import Path

import numpy as np
from score_zurich import score

from bevflight.command import Request, readout
from bevflight.instructions import BOX_WORDS, Instruction, Leg
from bevflight.model import Land
from bevflight.report import dumps, payload
from bevflight.vision.box_client import BoxClient
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_splits import FIELD, RESERVE

SEED = 527213
BUILD = (
    "2680-1248",
    "2679-1249",
    "2683-1247",
    "2684-1246",
    "2681-1245",
    "2679-1247",
    "2682-1246",
    "2682-1247",
)
TREE = (
    "2686-1252",
    "2678-1248",
    "2685-1246",
    "2681-1245",
    "2685-1247",
    "2679-1250",
    "2684-1247",
    "2680-1248",
)
ROAD = (
    "2679-1249",
    "2682-1247",
    "2686-1252",
    "2680-1248",
    "2682-1246",
    "2683-1247",
    "2683-1248",
    "2679-1247",
)
RIVER = (
    "2679-1250",
    "2682-1247",
    "2683-1247",
    "2682-1246",
    "2683-1248",
    "2679-1250",
    "2682-1247",
    "2683-1247",
)
NEG = (
    "2680-1248",
    "2685-1246",
    "2678-1248",
    "2686-1252",
    "2684-1247",
    "2679-1247",
    "2685-1247",
    "2679-1249",
)
GROUPS = {
    "building": BUILD,
    "tree": TREE,
    "road": ROAD,
    "water": RIVER,
    "sequence": TREE[::-1],
    "absent": NEG,
}


def choose(root, group, tile, idx, used, seed, *, absent_cue=Land.WATER):
    cue = {
        "absent": absent_cue,
        "sequence": (Land.BUILDING, Land.TREE)[idx % 2],
        "road": Land.ROAD,
        "water": Land.WATER,
        "tree": Land.TREE,
        "building": Land.BUILDING,
    }[group]
    rng = np.random.default_rng(seed)
    scene = load_mesh_tile(root, tile, render=False)
    x, y = scene.grid.axes()
    j, i = np.nonzero(scene.semantic == cue)
    xp, yp = x[i], y[j]
    # Keep paired scans separate from ordinary examples.
    for trial in range(4500):
        start = tuple(float(v * 5 + 2.5) for v in rng.integers(23, 177, 2))
        if any(dist(start, p) < 55.0 for p in used.get(tile, ())):
            continue
        degree = int(rng.choice(np.arange(0, 360, 15)))
        a = np.deg2rad(degree)
        reach = float(rng.choice([180.0, 205.0, 235.0, 255.0]))
        forward = (xp - start[0]) * np.cos(a) + (yp - start[1]) * np.sin(a)
        lateral = abs((yp - start[1]) * np.cos(a) - (xp - start[0]) * np.sin(a))
        if group == "absent":
            if ((forward >= -95) & (forward <= reach + 205) & (lateral < 130)).any():
                continue
        else:
            # There must be a cluster within view somewhere along the scan.
            # Never pass the selected cell or map labels to the pilot.
            opportunity = (forward >= 55.0) & (forward <= reach + 40.0) & (lateral < 24.0)
            if opportunity.sum() < 20:
                continue
            if idx >= 4 and (opportunity & (forward <= 100)).any() and trial < 100:
                continue
        side = (-1, 1)[(idx + trial // 250) % 2]
        turns = [side, -side]
        if group == "sequence":
            turns.append(-side if idx % 4 < 2 else side)
        legs = tuple(Leg(t, float(rng.integers(12, 19) * 10)) for t in turns)
        order = Instruction(cue, legs)
        speed = float((8, 8, 12, 12, 8, 20, 12, 8)[idx])
        p = Request(
            tile,
            (*start, 75.0),
            degree,
            reach,
            order.describe("en" if idx % 3 == 1 else "zh"),
            speed,
            seed=seed,
            perturb=idx % 2 == 1,
        )
        try:
            r = p.route()
        except ValueError:
            continue
        x0, y0, x1, y1 = [q // 5 for q in r.crop]
        views = scene.top[y0:y1, x0:x1]
        ix, iy = scene.grid.index(*start)
        # The ceiling stays fixed. Use a local high quantile to vary clutter
        # without allowing arbitrary survey positions inside buildings.
        level = (
            ceil(
                max(
                    float(np.quantile(views, 0.986)) + 8.0,
                    float(np.max(scene.top[iy - 1 : iy + 2, ix - 1 : ix + 2])) + 8.0,
                )
                / 5
            )
            * 5
        )
        if level > 180:
            continue
        item = replace(p, start=(*start, float(level)))
        if item.order != order:
            raise ValueError("text round-trip failed")
        used.setdefault(tile, []).append(start)
        return item
    raise ValueError("no bounded survey for " + tile + " " + group)


# A second set of prompts on eight new tiles. RESERVE[6] is almost
# entirely over the lake. The first three have very few water cells.
# The surveys sample distinct origins even when a tile repeats.
TRANSFER = {
    "building": (0, 1, 2, 3, 4, 5, 7, 4),
    "tree": (7, 0, 1, 2, 3, 4, 5, 1),
    "road": (2, 3, 4, 5, 7, 0, 1, 7),
    "water": (4, 5, 6, 7, 5, 4, 7, 6),
    "sequence": (5, 4, 3, 0, 1, 7, 2, 0),
    "absent": (0, 1, 2, 3, 4, 5, 7, 2),
}


# Independent last panel, including urban streets, forest and lake shore.
# Use three non-water absence challenges in the lake survey.
OUTSIDE = {
    "building": (0, 1, 2, 4, 5, 6, 7, 2),
    "tree": (6, 0, 1, 2, 4, 5, 7, 6),
    "road": (4, 5, 1, 2, 7, 4, 0, 5),
    "water": (1, 0, 2, 3, 0, 1, 3, 2),
    "sequence": (5, 6, 7, 2, 1, 4, 2, 0),
    "absent": (4, 3, 6, 3, 7, 3, 5, 6),
}
EMPTY = (
    Land.WATER,
    Land.BUILDING,
    Land.WATER,
    Land.TREE,
    Land.WATER,
    Land.ROAD,
    Land.WATER,
    Land.WATER,
)


def design(root, *, transfer=False, field=False):
    tasks = {}
    used = {}
    groups = GROUPS
    seed = SEED
    if transfer:
        groups = {k: tuple(RESERVE[v] for v in values) for k, values in TRANSFER.items()}
        if set(RESERVE).intersection(t for sites in GROUPS.values() for t in sites):
            raise ValueError("transfer tiles overlap development prompts")
        seed = 651040
    if field:
        if transfer:
            raise ValueError("choose one panel")
        groups = {k: tuple(FIELD[v] for v in values) for k, values in OUTSIDE.items()}
        seed = 803982
    for g, (group, places) in enumerate(groups.items()):
        for i, tile in enumerate(places):
            req = choose(
                root,
                group,
                tile,
                i,
                used,
                seed + g * 101 + i,
                absent_cue=EMPTY[i] if field else Land.WATER,
            )
            tasks[f"{group}-{i + 1:02d}"] = asdict(req)
    return tasks


def audit(orders, cases):
    if list(cases) != list(orders) or len(orders) != 48:
        raise ValueError("check all six task families")
    unique = set()
    finals = set()
    groups = {}
    errors = []
    for name, spec in orders.items():
        group = name.split("-")[0]
        q = Request.from_json(spec)
        r = cases[name]
        if r["request"] != spec or r["order"] != q.order.as_dict():
            raise ValueError("different command")
        launch = (q.tile, *q.start[:2])
        if launch in unique:
            raise ValueError("duplicate starting position")
        unique.add(launch)
        a = r["flight"]
        outcome = r["status"]
        if a["status"] != outcome or a["case"] != name or a["tile"] != q.tile:
            raise ValueError("mismatched flight")
        end = (q.tile, *np.round(r["end"][:2], 1))
        if end in finals:
            raise ValueError("duplicate observed endpoint")
        finals.add(end)
        safe = (
            a["safe"] == 1
            and a["collision_free"] == 1
            and a["min_gap_m"] > 0
            and a["seam_max_jump"] <= 1.0e-4
        )
        if not safe:
            errors.append(name)
        valid = bool(r["followed"])
        if group == "absent":
            valid = (
                outcome == "search_exhausted" and not r["legs"] and a["final_speed_mps"] <= 0.65
            )
        else:
            check = bool(
                outcome == "arrived"
                and r["reference_distance_m"] is not None
                and r["reference_distance_m"] <= 10
                and len(r["legs"]) == len(q.order.legs)
            )
            for leg, order in zip(r["legs"], q.order.legs, strict=False):
                check &= (
                    leg["turn"] == ("left" if order.turn > 0 else "right")
                    and order.metres == leg["metres"]
                    and 0.8 <= leg["along_m"] / order.metres <= 1.2
                    and leg["error_deg"] <= 20.0
                    and leg["aligned_s"] >= 1.0
                )
            if valid != check:
                raise ValueError("turn audit disagrees with telemetry")
        values = groups.setdefault(group, dict(total=0, passed=0, failed=[]))
        values["total"] += 1
        if valid and safe:
            values["passed"] += 1
        else:
            values["failed"].append(name)
    pos = [v for k, v in groups.items() if k != "absent"]
    return dict(
        tiles=len({r["tile"] for r in orders.values()}),
        unique_starts=len(unique),
        unique_final_positions=len(finals),
        groups=groups,
        total=sum(v["total"] for v in pos),
        passed=sum(v["passed"] for v in pos),
        unsafe=errors,
        accepted=not errors and all(v["passed"] / v["total"] > 0.9 for v in groups.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.set_defaults(profile="lite")
    p.add_argument("--manifest", type=Path, default=Path("reports/command-tasks.json"))
    p.add_argument("--map-root", type=Path)
    p.add_argument("--design", action="store_true")
    p.add_argument(
        "--transfer", action="store_true", help="design prompts in the eight reserved tiles"
    )
    p.add_argument(
        "--field", action="store_true", help="design prompts in eight independent geographies"
    )
    p.add_argument("--out", type=Path, default=Path("runs/commands.json"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--only", nargs="+")
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--inspect", type=Path)
    p.add_argument(
        "--turn-preview",
        action="store_true",
        help="leave room during acquisition for an unexpected 90 degree turn",
    )
    p.add_argument(
        "--previous-approach",
        action="store_true",
        help="disable near-side inspection for comparison",
    )
    p.add_argument(
        "--pan-min-support",
        type=float,
        default=0.40,
        help="minimum RGB chart posterior for an actively inspected road or water cell",
    )
    p.add_argument(
        "--pan",
        action="store_true",
        help="aim the inspection camera from the surface prior during the search",
    )
    p.add_argument("--chart", type=Path)
    p.add_argument("--consensus", action="store_true")
    p.add_argument("--cue-geometry", action="store_true")
    p.add_argument("--box-server", type=Path)
    p.add_argument("--detector-interpreter", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--require-box", action="store_true")
    a = p.parse_args()
    maps = a.map_root or a.root
    if a.design:
        a.manifest.parent.mkdir(exist_ok=True, parents=True)
        a.manifest.write_text(
            json.dumps(
                design(maps, transfer=a.transfer, field=a.field), ensure_ascii=False, indent=2
            )
            + "\n"
        )
        return
    orders = json.loads(a.manifest.read_text())
    if a.check:
        data = json.loads(a.out.read_text())
        result = audit(orders, data["cases"])
        if result != data["summary"]:
            raise ValueError("summary mismatch")
        print(result)
        return
    from bevflight.vision.inspection import Inspector

    inspector = Inspector(a.inspect) if a.inspect else None
    net = load_profile(a)
    mode = "require" if a.require_box else "assist" if a.box_server else "bev"
    if a.box_server and a.box_server.stem == "world_tiles":
        mode += "+tiles"
    if inspector:
        import hashlib

        mode += "+oblique-" + hashlib.sha256(a.inspect.read_bytes()).hexdigest()[:12]
    if a.fusion:
        import hashlib

        mode += "+fusion-" + hashlib.sha256(a.fusion.read_bytes()).hexdigest()[:12]
    if not a.previous_approach:
        mode += "+approach"
    if a.turn_preview:
        mode += "+anticipate"
    if a.pan:
        mode += "+pan"
        if a.pan_min_support:
            mode += f"{a.pan_min_support:g}"
    if a.cue_geometry:
        mode += "+geometry"
    elif a.consensus:
        mode += "+spatial"
    if a.chart:
        import hashlib

        mode += "+chart-" + hashlib.sha256((a.chart / "tiles.json").read_bytes()).hexdigest()[:12]
    data = dict(
        profile=a.profile,
        pack=a.deploy.name if a.deploy else None,
        device=net.device,
        mode=mode,
        cases={},
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.cache:
        a.cache.mkdir(parents=True, exist_ok=True)
    previous = None
    with ExitStack() as context:
        detector = None
        for key, obj in orders.items():
            if a.only and key not in a.only and key.split("-")[0] not in a.only:
                continue
            q = Request.from_json(obj)
            entry = a.cache / (key + ".json") if a.cache else None
            if a.resume and entry and entry.exists():
                prior = json.loads(entry.read_text())
                if prior["request"] != obj or prior["runtime"] != {
                    k: v for k, v in data.items() if k != "cases"
                }:
                    raise ValueError("incompatible cached flight")
                data["cases"][key] = prior
                continue
            if a.box_server and previous != q.order.cue:
                context.close()
                detector = context.enter_context(
                    BoxClient(
                        a.box_server, a.weights, BOX_WORDS[q.order.cue], a.detector_interpreter
                    )
                )
                previous = q.order.cue
            run = q.fly(
                maps,
                net,
                name=key,
                viewer=a.cache is not None,
                detector=detector,
                require_box=a.require_box,
                inspector=inspector,
                chart=a.chart,
                consensus=a.consensus,
                cue_geometry=a.cue_geometry,
                turn_preview=a.turn_preview,
                pan=a.pan,
                pan_min_support=a.pan_min_support,
                terminal_view=not a.previous_approach,
            )
            r = readout(run, q)
            r.update(
                flight=score(run, "fixed", q.route()),
                end=run.ticks[-1].state.position,
                runtime={k: v for k, v in data.items() if k != "cases"},
            )
            data["cases"][key] = r
            if entry:
                trace = payload(run)
                if run.search.survey:
                    trace["survey"] = run.search.survey
                if run.search.optical_proof:
                    trace["confirmation"] = run.search.optical_proof
                trace["display_title"] = [q.order.describe("en"), q.order.describe("zh")]
                with gzip.open(
                    a.cache / (key + ".json.gz"), "wt", compresslevel=2, encoding="utf8"
                ) as f:
                    f.write(dumps(trace, compact=True))
                entry.write_text(dumps(r) + "\n")
            print(
                key,
                r["status"],
                r["followed"],
                r["reference_distance_m"],
                "turns",
                len(r["legs"]),
                r["flight"]["time_s"],
                round(r["flight"]["yaw_travel_deg"]),
                "replan",
                r["flight"]["replans"],
                "safe",
                r["flight"]["safe"],
                "box",
                r["cells_reweighted"],
                flush=True,
            )
            del run
    if not a.only:
        data["summary"] = audit(orders, json.loads(dumps(data["cases"])))
        print(data["summary"])
    a.out.write_text(dumps(data) + "\n")


if __name__ == "__main__":
    main()
