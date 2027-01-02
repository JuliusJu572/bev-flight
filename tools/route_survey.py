"""Make a task-independent map for the two additional navigation regions.

These areas were used earlier for cue recognition. Neither region contributed
a training tile, a camera configuration or a path for the survey study.
No launch sites or destination pairs are loaded in this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from east_panel import EAST, VALLEY
from guard_study import Guard, review
from sweep_flights import MODELS, ROOT, acquire, read, verify
from sweep_forecast import DEFAULT, check, choose, forecast

from bevflight.report import dumps
from bevflight.vision.urban import Networks

PANELS = {"valley": tuple(VALLEY), "east": tuple(EAST)}
SURVEY = ROOT / "reports/extended"
PRIORS = DEFAULT / "extended"


def produce(a):
    names = PANELS[a.area]
    audit = SURVEY / (a.area + "-patrol.json")
    g = Guard(a.guard)
    net = None if a.check else Networks(MODELS)
    published = read(audit) if a.check else {}
    rows = {}
    for key in names:
        if a.check:
            r = published[key]
            if a.verify and r != verify(a.storage, key, guard=g):
                raise ValueError("archive differs " + key)
        else:
            if not a.resume or not (a.storage / key / "log.json").exists():
                acquire(a.maps, key, a.storage, net, guard=g)
            r = verify(a.storage, key, guard=g)
        review(r, key, g)
        rows[key] = r
        print(
            key,
            r["row"]["status"],
            r["observed"],
            r["row"]["replans"],
            len(r["fallbacks"]),
            flush=True,
        )
    if a.check:
        if list(published) != list(names):
            raise ValueError("unmatched tiles")
    else:
        audit.parent.mkdir(exist_ok=True, parents=True)
        audit.write_text(dumps(rows) + "\n")
        forecast(a, a.area, "relief", names, rows)
    check(a, a.area, "relief", names, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--area", required=True, choices=tuple(PANELS))
    p.add_argument("--maps", type=Path)
    p.add_argument("--storage", type=Path, default=ROOT / "runs/extended")
    p.add_argument("--models", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=PRIORS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.set_defaults(guard=20, rolling=False)
    a = p.parse_args()
    a.maps = a.maps or ROOT / "runs" / a.area
    a.storage = a.storage / choose(a)
    produce(a)


if __name__ == "__main__":
    main()
