"""Give every nominal hover on a height limit the local planner's tracking room.

Repeat both the final hover and any intermediate ones. Do not remove a
refused launch or a trajectory that misses a target. Log sub-millimetre
excursions separately from the existing operational scores.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import policy_repeat
from connected_study import LOCK as PARENT
from connected_study import assembled as parent
from connected_study import review
from connected_study import seal as previous
from extended_trial import ROOT, parse_route
from fused_maps import digest, read
from link_study import overlay
from lookahead_study import OUT
from route_breakdown import PLACES
from sightline_study import assignments

from bevflight.report import dumps
from bevflight.vision.arrival import Arrival, approach

NAME = "arrival"
PREVIOUS = "connected"
PILOT = Arrival
LOCK = OUT / "arrival-protocol.json"


def launches(split):
    tasks, declined, _, _ = assignments(split)
    enabled = []
    controls = {}
    for key, spec in tasks.items():
        if key in declined:
            continue
        route, _ = parse_route(spec["task"])
        if any(approach(g, *route.band, 0.1, 1.75)[2] != g[2] for g in (*route.via, route.end)):
            enabled.append(key)
        else:
            controls.setdefault(route.speed, key)
    return tasks, declined, enabled, list(controls.values())


def seal(write):
    files = [
        Path(__file__),
        PARENT,
        Path(policy_repeat.__file__),
        ROOT / "tools/connected_study.py",
        ROOT / "src/bevflight/vision/arrival.py",
        ROOT / "src/bevflight/navigation.py",
        ROOT / "src/bevflight/zurich_flights.py",
        ROOT / "src/bevflight/interval.py",
    ]
    recipe = dict(
        parent=previous(False),
        origin="Exploratory after four transfer stalls at a ceiling waypoint. Prototyped on transfer/terraces-05. Report every boundary launch in both panels.",
        rule="Refit a nominal hover within the flight band using the local planner's 0.10 m reserve. Keep measured pose, requested point, checked spline, time, speed, hover, hard and soft tests.",
        selection="All eligible terminal and intermediate hovers, one unaffected launch per speed. Keep preflight refusals.",
        rerun={s: launches(s)[2] + launches(s)[3] for s in PLACES},
        files={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    if write:
        with LOCK.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe)) + "\n")
    if read(LOCK)["recipe"] != recipe:
        raise ValueError("boundary repeat changed")
    return digest(LOCK)


def assembled(area, tasks, declined):
    pair, origin = parent(area, tasks, declined)
    overlay(area, pair, origin, NAME, PREVIOUS, LOCK)
    return pair, origin


def measure(spec, trial, path):
    r, _ = parse_route(spec["task"])
    review(trial, r.band[0] == r.band[1])
    count = 0
    for order in trial["orders"]:
        room = order.get("tracking_room")
        if not room:
            continue
        count += 1
        goal = tuple(room["requested"])
        if (
            goal not in (*r.via, r.end)
            or goal == tuple(room["nominal"])
            or tuple(room["nominal"]) != approach(goal, *r.band, 0.10, 1.75)
            or not (room["fitted_s"] > 0 and room["previous_s"] > 0)
        ):
            raise ValueError("wrong hover attribution")
    with np.load(path, allow_pickle=False) as data:
        state = data["state"]
    z = state[:, 3]
    worst = np.maximum(0, np.maximum(r.band[0] - z, z - r.band[1]))
    return count, dict(
        outside_mm=round(float(worst.max()) * 1e3, 6),
        ticks_outside=int(np.sum(worst > 1e-8)),
        z_min=float(z.min()),
        z_max=float(z.max()),
        reached=trial["legs"],
    )


if __name__ == "__main__":
    policy_repeat.main(sys.modules[__name__])
