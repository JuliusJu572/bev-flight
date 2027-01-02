"""Structured mission handoff for the public Zürich simulator.

All lengths are metres in the local tile frame. A search request gives survey
legs and a detector name, without a hidden target position. Validation happens
before loading an image model. This module has no access to reference labels.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from .airframe import FAST_CRUISE, URBAN_CRUISE, vehicle_limits
from .mission import Mission
from .model import Land
from .zurich_flights import Route

TARGETS = {
    "clay tennis courts": "clay tennis courts",
    "红土网球场": "clay tennis courts",
    "running track stadium": "running track stadium",
    "环形跑道体育场": "running track stadium",
}
KINDS = (Land.OTHER, Land.BUILDING, Land.TREE, Land.WATER, Land.ROAD, Land.FIELD)
FIELDS = {
    "tile",
    "crop",
    "start",
    "goal",
    "via",
    "search",
    "band",
    "cruise_mps",
    "timeout_s",
    "rules",
    "no_fly_boxes",
    "forbid_roofs",
    "launch",
}


def number(v, name):
    if type(v) not in (float, int) or not isfinite(v):
        raise ValueError(f"expected a finite number in {name}")
    return v


def coordinates(v, n, name):
    if not isinstance(v, (tuple, list)) or len(v) != n:
        raise ValueError(f"{name} expects {n} coordinates")
    return tuple(number(x, name) for x in v)


def check_fields(obj, allowed, name):
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be an object")
    if extra := set(obj) - allowed:
        raise ValueError(f"unknown {name} fields {sorted(extra)}")


def parse_route(task):
    check_fields(task, FIELDS, "mission")
    tile = task["tile"]
    if not isinstance(tile, str) or re.fullmatch(r"[0-9]{4}-[0-9]{4}(?:\+2)?", tile) is None:
        raise ValueError("tile must be a Swiss kilometre key such as 2680-1248")
    size = 2000 if tile.endswith("+2") else 1000
    bounds = coordinates(task.get("crop", [0, 0, size, size]), 4, "crop")
    if any(v % 5 for v in bounds) or not (
        0 <= bounds[0] < bounds[2] <= size and 0 <= bounds[1] < bounds[3] <= size
    ):
        raise ValueError("crop must use 5 m edges in the selected kilometre square")
    crop = tuple(map(int, bounds))
    lo, hi = coordinates(task["band"], 2, "band")
    if hi < lo or (hi - lo) % 5:
        raise ValueError("band must have non-negative width in 5 m steps")
    speed = number(task.get("cruise_mps", URBAN_CRUISE), "cruise_mps")
    duration = number(task.get("timeout_s", 210.0), "timeout_s")
    if not 0 < speed <= FAST_CRUISE or duration <= 0:
        raise ValueError("choose a positive cruise speed up to 20 m/s and a positive timeout")
    forbid = task.get("forbid_roofs", False)
    if type(forbid) is not bool:
        raise ValueError("forbid_roofs must be a boolean")
    motion = task.get("launch", {})
    names = ("yaw_offset_deg", "speed_mps", "pitch_deg")
    check_fields(motion, set(names), "launch")
    initial = tuple(
        number(motion.get(k, d), k) for k, d in zip(names, (0.0, 2.0, 0.0), strict=True)
    )
    from math import degrees

    vehicle = vehicle_limits((lo, hi), speed)
    if not (
        0 <= initial[1] <= vehicle.cruise and abs(initial[2]) <= degrees(vehicle.tilt) + 1.0e-6
    ):
        raise ValueError("invalid launch speed or pitch")

    def point(v):
        x, y, z = coordinates(v, 3, "position")
        if not (crop[0] <= x < crop[2] and crop[1] <= y < crop[3]):
            raise ValueError("position outside the crop")
        if not lo <= z <= hi or (z - lo) % 5:
            raise ValueError("position must use a level in the specified vertical band")
        return x, y, z

    start = point(task["start"])
    search = "search" in task
    if search:
        if "goal" in task or "via" in task:
            raise ValueError("search accepts survey legs only. Omit goal and via")
        item = task["search"]
        check_fields(item, {"target", "legs"}, "search")
        key = str(item["target"]).strip().lower()
        if key not in TARGETS:
            raise ValueError(f"no visual detector for {key!r}. Available targets {list(TARGETS)}")
        target = TARGETS[key]
        if not isinstance(item["legs"], list) or not item["legs"]:
            raise ValueError("provide at least one survey leg endpoint")
        *via, end = [point(p) for p in item["legs"]]
    else:
        end = point(task["goal"])
        target = Route.query
        via = [point(p) for p in task.get("via", [])]
    rules = task.get("rules", [])
    for rule in rules:
        check_fields(rule, {"kind", "effect", "weight", "scale", "buffer"}, "rule")
        for field in {"weight", "scale", "buffer"}.intersection(rule):
            number(rule[field], field)
        if not isinstance(rule.get("kind"), str):
            raise ValueError("a rule needs a land class name")
    mission = Mission.parse(
        dict(
            rules=rules,
            no_fly_boxes=[
                coordinates(row, 4, "no_fly_boxes") for row in task.get("no_fly_boxes", [])
            ],
        )
    )
    if any(r.kind not in KINDS for r in mission.rules):
        raise ValueError("the Zürich model supports other, building, tree, water, road and field")
    return Route(
        tile=tile,
        crop=crop,
        start=start,
        end=end,
        band=(lo, hi),
        speed=speed,
        rules=mission.rules,
        boxes=mission.no_fly_boxes,
        roofs=forbid,
        search=search,
        via=tuple(via),
        query=target,
        timeout=duration,
    ), initial


def encode_route(route, launch=(0.0, 2.0, 0.0)):
    spec = dict(
        tile=route.tile,
        crop=list(route.crop),
        start=list(route.start),
        band=list(route.band),
        cruise_mps=route.speed,
        timeout_s=route.timeout,
        launch=dict(yaw_offset_deg=launch[0], speed_mps=launch[1], pitch_deg=launch[2]),
        forbid_roofs=route.roofs,
        no_fly_boxes=[list(b) for b in route.boxes],
        rules=[dict(asdict(rule), kind=rule.kind.name.lower()) for rule in route.rules],
    )
    via = [list(p) for p in route.via]
    if route.search:
        spec["search"] = dict(target=route.query, legs=[*via, list(route.end)])
    else:
        spec.update(via=via, goal=list(route.end))
    return spec


def read_route(path: Path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate keys in mission")
        return obj

    return parse_route(json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique))


def write_route(path: Path, route, launch=(0.0, 2.0, 0.0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(encode_route(route, launch), ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
    )
