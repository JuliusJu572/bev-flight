"""Measure delayed steering and route adherence for the optional survey controller.

This is a development reflight. Three new geographic strips are evaluated
separately by the transfer driver. The four previous corridor misses may
be inspected during development and retain their outcomes in the archive.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from course_compare import PARITY, tasks
from course_scores import gated_totals
from extended_audit import aggregate, recompute
from extended_trial import (
    area,
    ceiling,
    fingerprint,
    make_net,
    parse_route,
    passed,
    prior_digest,
    roots,
    save_ticks,
    score,
)
from fused_maps import OUTPUT, ROOT, digest, read
from servo_audit import extra, verify_extra
from servo_trial import track_error
from terrain_trial import OUT, TARGET, inputs, path_for

from bevflight.report import dumps
from bevflight.route_loop import test_route as simulate
from bevflight.vision.chart import link_costs
from bevflight.vision.lookahead import Lookahead
from bevflight.vision.shore import ShoreMap

PILOT = ("road-12", "road-24", "river_box-12", "river_box-21")
GUIDE = OUTPUT / "context/maps"
PROTOCOL = OUT / "lookahead-protocol.json"
REPORT = OUT / "lookahead.json"


def fly_hint(root, net, key, spec, chart, readings, *, viewer=False, navigator=Lookahead):
    route, launch = parse_route(spec["task"])
    memory = []
    searches = []

    class Flight(navigator):
        def __init__(self, *args):
            super().__init__(*args, readings=readings)
            self.orders = searches

        def decide(self, *args):
            memory.append(self.guide_bytes)
            return super().decide(*args)

    with link_costs(navigator.gap, 0.0):
        run = simulate(
            root,
            net,
            key,
            route,
            launch,
            ceiling=ceiling(route),
            seed=spec["seed"],
            perturb=spec["perturb"],
            chart=chart,
            priced=True,
            viewer=viewer,
            navigator=Flight,
            interval=True,
        )
    if run.chart_digest != prior_digest(chart):
        raise ValueError("wrong detection source")
    for m, n in zip(run.maps, memory, strict=True):
        m.stored_bytes += n
    return run, searches, max(memory, default=0)


def one(root, net, key, spec, chart, readings, path, method):
    start = perf_counter()
    run, orders, size = fly_hint(root, net, key, spec, chart, readings)
    elapsed = perf_counter() - start
    route, _ = parse_route(spec["task"])
    row = score(run, spec["criterion"], route)
    row.update(
        protocol=method,
        task_sha=fingerprint(spec),
        chart=run.chart_digest,
        cap=run.scene.limits.cruise,
        legs=run.search.leg if route.via else None,
        end=list(run.ticks[-1].state.position),
        wall_s=round(elapsed, 4),
        reasons=Counter(r.reason for r in run.revisions),
        trace_sha256=save_ticks(run, path),
        controller="lookahead",
        reference_error=track_error(path),
        retimed=sum("retimed" in r.reference.method for r in run.revisions),
        readings_bytes=readings.nbytes,
        additional_guide_peak=size,
        orders=orders,
    )
    path.with_suffix(".json").write_text(dumps(row) + "\n")
    return row


def audit(root, key, spec, row, path, method, stamp, existing=None):
    route, _ = parse_route(spec["task"])
    if (
        row["protocol"] != method
        or row["task_sha"] != fingerprint(spec)
        or row["case"] != key
        or row["chart"] != stamp
        or row["controller"] != "lookahead"
        or row["cap"] != ceiling(route)
        or row["replans"] != max(0, sum(row["reasons"].values()) - 1)
    ):
        raise ValueError("inconsistent flight " + key)
    if existing is not None:
        check = existing
    else:
        if digest(path) != row["trace_sha256"]:
            raise ValueError("changed telemetry")
        check = recompute(root, spec, row, path)
        check["extra"] = extra(path)
    verify_extra(check, row)
    return check


def protocol():
    files = [
        PARITY,
        path_for("joint"),
        path_for("relief"),
        Path(__file__).resolve(),
        ROOT / "tools/course_compare.py",
        ROOT / "src/bevflight/vision/lookahead.py",
        ROOT / "src/bevflight/vision/course.py",
        ROOT / "accelerators/rays/course.cpp",
        ROOT / "src/bevflight/vision/shore.py",
        GUIDE / "tiles.json",
        TARGET,
    ]
    return dict(
        pilot=list(PILOT),
        scope="Development, 96 repeated corridors. No landmark search.",
        guide="context",
        gap=Lookahead.gap,
        elasticity=Lookahead.elasticity,
        files={str(p.relative_to(ROOT)): digest(p) for p in files},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--lock", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.lock:
        if PROTOCOL.exists():
            raise ValueError("pre-existing version")
        PROTOCOL.write_text(
            dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=protocol())) + "\n"
        )
        return
    if not a.pilot and read(PROTOCOL)["recipe"] != protocol():
        raise ValueError("changed inputs")
    stamp = "pilot" if a.pilot else digest(PROTOCOL)
    cache = a.storage / ("pilot-axis" if a.pilot else "tracks/lookahead")
    cache.mkdir(exist_ok=True, parents=True)
    candidates = tasks()
    guide = ShoreMap(GUIDE)
    rows = {}
    checks = {}
    previous = read(REPORT) if a.check else {}
    net = None if a.check else make_net("fp8fit")
    for i, key in enumerate(PILOT if a.pilot else candidates, 1):
        spec = candidates[key]
        r, _ = parse_route(spec["task"])
        region = area(r.tile)
        root = getattr(a, region)
        path = cache / (key + ".npz")
        file = cache / (key + ".json")
        if read(TARGET)["decisions"][key]["certificate"]:
            raise ValueError("unexpected preflight refusal")
        if a.check:
            row = previous["cases"][key]
        elif a.resume and file.is_file() and path.is_file():
            row = read(file)
        else:
            z = inputs(root, a.storage / "guarded/20", region, r)
            row = one(root, net, key, spec, guide, z, path, stamp)
        check = audit(
            root,
            key,
            spec,
            row,
            path,
            stamp,
            guide.digest,
            previous["checks"][key] if a.check and not a.verify else None,
        )
        rows[key] = row
        checks[key] = check
        print(
            i,
            key,
            row["status"],
            int(passed(row)),
            round(check["snapped"], 4),
            check["lateral_interval"],
            row["replans"],
            row["wall_s"],
            flush=True,
        )
    if not a.pilot:
        summary = gated_totals(candidates, rows, [])
        data = dict(
            protocol=stamp,
            cases=rows,
            checks=checks,
            summary=summary,
            verification=aggregate({"context": checks})["context"],
        )
        if a.check:
            if json.loads(dumps(data)) != previous:
                raise ValueError("changed study")
        else:
            REPORT.write_text(dumps(data) + "\n")
        print(summary["passed"], summary["total"], summary["failed"])


if __name__ == "__main__":
    main()
