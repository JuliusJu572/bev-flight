"""Replicate a guarded, long-curve policy on the original 288 Zürich tasks.

These are development repeats. The separate transfer lock controls the
geographically new sample. Prior survey data never confer a right to move.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from admit_routes import TARGET
from course_scores import gated_totals
from extended_audit import aggregate
from extended_trial import ROOT, SURVEY, area, make_net, parse_route, passed, roots
from fused_maps import digest, read
from lookahead_study import GUIDE, OUT, PROTOCOL
from transfer_alignment import record
from transfer_flights import Survey, audit, capture

from bevflight.report import dumps
from bevflight.vision.mosaic import datum
from bevflight.vision.shore import ShoreMap

LOCK = OUT / "passage-protocol.json"
REPORT = OUT / "passage.json"
TRIAL = (
    "road-24",
    "river_box-12",
    "road-12",
    "river_box-21",
    "across_blocked-01",
    "river-02",
    "across-01",
    "low-01",
    "checkpoints-01",
    "roofs-15",
    "relief-03",
    "double-13",
    "canopy-12",
)


def protocol():
    files = [
        TARGET,
        PROTOCOL,
        SURVEY / "tasks.json",
        GUIDE / "tiles.json",
        SURVEY / "valley-patrol.json",
        SURVEY / "east-patrol.json",
        Path(__file__).resolve(),
        ROOT / "tools/transfer_flights.py",
        ROOT / "src/bevflight/vision/passages.py",
        ROOT / "src/bevflight/vision/line_guard.py",
        ROOT / "src/bevflight/vision/lookahead.py",
        ROOT / "tools/lookahead_study.py",
        ROOT / "tools/extended_audit.py",
        ROOT / "tools/servo_audit.py",
        ROOT / "tools/score_zurich.py",
    ]
    return dict(
        scope="Development repeats. 288 assigned, declined launches count as failures.",
        prior="context plus quantized range survey, strictly for preferences",
        clock="Release 1 s + verified stop, 10 Hz controller, local A* on rejection",
        pilot=list(TRIAL),
        files={str(f.relative_to(ROOT)): digest(f) for f in files},
    )


class Review(Survey):
    def __init__(self, a, chart, region):
        self.root = getattr(a, region)
        self.storage = a.storage / "guarded/20"
        self.method = "passage"
        self.local = False
        self.meta = read(SURVEY / (region + "-patrol.json"))
        self.datum = {k: datum(self.root, k) for k in self.meta} if not a.check or a.verify else {}
        self.forecast = chart


def assemble(tasks, blocked, cases, checks, stamp):
    summary = gated_totals(tasks, cases, blocked)
    strict = [
        k
        for k in tasks
        if k in cases and passed(cases[k]) and checks[k].get("unsnapped", "inside") == "inside"
    ]
    total = Counter(tasks[k]["group"] for k in strict)
    summary["also_continuous"] = dict(
        passed=len(strict),
        groups=dict(total),
        failed=[k for k in tasks if k not in strict],
        accepted=bool(
            summary["accepted"]
            and all(10 * total[g] > 9 * r["total"] for g, r in summary["groups"].items())
        ),
    )
    orders = [o for c in cases.values() for o in c["orders"]]
    grants = [g for o in orders for g in o.get("checks", [])]
    summary["permissions"] = dict(
        courses=len(orders),
        accepted=sum(bool(o.get("accepted")) for o in orders),
        continued=sum(bool(o.get("accepted")) and not o.get("fallback") for o in orders),
        renewals=len(grants),
        terminal=sum(g["terminal"] for g in grants),
        largest_join=max((g["join"] for g in grants), default=None),
        rejected=Counter(o["fallback"][1] for o in orders if o.get("fallback")),
    )
    return dict(
        stamp=stamp,
        summary=summary,
        verification=aggregate({"passage": checks})["passage"],
        cases=cases,
        checks=checks,
    )


def execute(a, stamp):
    data = read(SURVEY / "tasks.json")["tasks"]
    gate = read(TARGET)["decisions"]
    if len(data) != 288 or set(data) != set(gate):
        raise ValueError("changed roster")
    blocked = [k for k in data if gate[k]["certificate"]]
    cases, checks = {}, {}
    chart = ShoreMap(GUIDE)
    net = None
    runs = a.storage / ("pilot-passage" if a.pilot else "tracks/passage")
    if not a.check:
        runs.mkdir(parents=True, exist_ok=True)
    reference = read(REPORT) if a.check else None
    sensors = {}
    for i, k in enumerate(a.pilot or data):
        if k in blocked or i % a.partitions != a.index:
            continue
        spec = data[k]
        r, _ = parse_route(spec["task"])
        reg = area(r.tile)
        if reg not in sensors:
            sensors[reg] = Review(a, chart, reg)
        actor = sensors[reg]
        file = runs / (k + ".npz")
        log = file.with_suffix(".json")
        if a.check:
            row = reference["cases"][k]
            if a.verify and row != read(log):
                raise ValueError("recorded run was changed")
        elif a.resume and file.is_file() and log.is_file() and read(log)["stamp"] == stamp:
            row = read(log)
        else:
            if net is None:
                net = make_net("fp8fit")
            row = capture(actor, net, k, spec, file, stamp)
        checks[k] = audit(
            actor,
            k,
            spec,
            row,
            file,
            stamp,
            reference["checks"][k] if a.check and not a.verify else None,
        )
        cases[k] = row
        if not a.check:
            print(
                i + 1,
                k,
                row["status"],
                int(passed(row)),
                row["replans"],
                row["speed_reversals"],
                row["time_s"],
                sum(len(o.get("checks", [])) for o in row["orders"]),
                row["wall_s"],
                flush=True,
            )
    if a.pilot or a.partitions > 1:
        return
    result = assemble(data, blocked, cases, checks, stamp)
    record(REPORT, result, a.check)
    s = result["summary"]
    print(
        "passage",
        s["passed"],
        s["total"],
        s["also_continuous"]["passed"],
        s["failed"],
        s["permissions"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--seal", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", nargs="+")
    p.add_argument("--partitions", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.index < a.partitions or (a.check and (a.partitions > 1 or a.pilot)):
        p.error("invalid partition or partial verification")
    recipe = protocol()
    if a.seal:
        with LOCK.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe)) + "\n")
    elif a.pilot:
        execute(a, "diagnostic")
    else:
        if read(LOCK)["recipe"] != json.loads(dumps(recipe)):
            raise ValueError("changed policy")
        execute(a, digest(LOCK))
