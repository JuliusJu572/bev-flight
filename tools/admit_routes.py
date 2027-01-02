"""Check initial momentum against declared roof and box restrictions before inference.

No trajectory, model result, observed height or semantic prediction is read.
A negative certificate declines the requested initial state. A retry starting
from rest is a different experiment and cannot replace the original score.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from extended_trial import (
    LOCK,
    ROOT,
    SURVEY,
    area,
    ceiling,
    digest,
    fingerprint,
    read,
    roots,
    verify_lock,
)

from bevflight.departure import forced_entry
from bevflight.governor import launch_scene
from bevflight.report import dumps
from bevflight.route_io import parse_route

TARGET = SURVEY / "control/admission.json"


def decide(scene):
    mask = scene.mission.geofences(scene.grid)
    decision = forced_entry(scene.grid, mask, scene.initial, scene.limits)
    return dict(
        declared=int(mask.sum()),
        initial=asdict(scene.initial),
        certificate=asdict(decision) if decision else None,
    )


def inspect(root, key, spec):
    route, launch = parse_route(spec["task"])
    scene = launch_scene(root, key, route, launch, False, "main", ceiling(route))
    return dict(task=fingerprint(spec), **decide(scene))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roots(parser)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tasks = verify_lock()
    rows = {}
    old = read(TARGET) if args.check else None
    for key, spec in tasks.items():
        if args.check and not args.verify:
            row = old["decisions"][key]
        else:
            row = inspect(getattr(args, area(spec["task"]["tile"])), key, spec)
        if row["task"] != fingerprint(spec):
            raise ValueError("different flight")
        if row["certificate"]:
            c = row["certificate"]
            if c["max_deflection_m"] > c["inset_m"]:
                raise ValueError("invalid infeasibility proof")
            print(key, dumps(c, compact=True))
        rows[key] = row
    doc = dict(
        parent=digest(LOCK),
        implementation=digest(ROOT / "src/bevflight/departure.py"),
        test=digest(Path(__file__)),
        queries=len(rows),
        dt=0.1,
        steps=30,
        rule="Closed square footprint, radius 1 m. Declines count as uncompleted missions. A missing certificate is inconclusive.",
        blocked=[k for k, v in rows.items() if v["certificate"]],
        decisions=rows,
    )
    rendered = dumps(doc) + "\n"
    if args.check:
        if TARGET.read_text() != rendered:
            raise ValueError("initial conditions have changed")
    else:
        TARGET.parent.mkdir(exist_ok=True, parents=True)
        TARGET.write_text(rendered)
    print(len(rows), len(doc["blocked"]))


if __name__ == "__main__":
    main()
