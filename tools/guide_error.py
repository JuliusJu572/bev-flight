"""Separate a survey cue error from a deviation while executing a course.

Reconstruct the actual horizontal hint of each completed follow request,
then price a second hint with the reference class in place of the posterior.
The second calculation has no safety properties. It is a retrospective
sensitivity test on polylines, never a flown controller or a success.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from course_compare import tasks as original
from extended_audit import continuous, load_mesh_tile
from extended_trial import FOLLOW, area, ceiling, parse_route, roots
from fused_maps import digest, read
from lookahead_study import OUT as DEV
from lookahead_study import REPORT as LOOK
from terrain_trial import inputs
from transfer_alignment import atlas, record
from transfer_flights import GATE, OUT, Survey, panel

from bevflight.governor import launch_scene
from bevflight.intent import HeadingGuide
from bevflight.vision.lookahead import Lookahead, axis
from bevflight.vision.terrain_route import read_surface


def audit_points(grid, mask, points):
    xyz = points if points.shape[1] == 3 else np.c_[points, np.zeros(len(points))]
    total = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
    bounds = [continuous(grid, mask, xyz, reach=d) for d in [10.0, 20.0]]
    return dict(
        length=total,
        inside_10=bounds[0],
        inside_20=bounds[1],
        judgment="inside"
        if bounds[1][0] >= 0.8
        else "outside"
        if bounds[1][1] < 0.8
        else "uncertain",
    )


def deviation(xy, path):
    """Exact point-to-polyline distances for each logged position, in local XY."""
    u, v = path[:-1], path[1:]
    edge = v - u
    norms = np.square(edge).sum(1).clip(1e-10)
    result = []
    for i in range(0, len(xy), 96):
        delta = xy[i : i + 96, None, :] - u[None]
        f = ((edge * delta).sum(2) / norms).clip(0, 1)
        d = delta - f[..., None] * edge
        result.extend(np.sqrt(np.square(d).sum(2).min(1)))
    return dict(
        zip(("median", "p90", "peak"), np.percentile(result, [50, 90, 100]).tolist(), strict=True)
    )


def study(root, chart, readings, k, spec, path, row, obs):
    route, launch = parse_route(spec["task"])
    scene = launch_scene(root, k, route, launch, False, "main", ceiling(route))
    truth = load_mesh_tile(root, route.tile, crop=route.crop, render=False)
    rule = next(t for t in route.rules if t.effect == "follow")
    mask = truth.semantic == rule.kind
    forecast = chart.probability(route.tile, route.crop, rule.kind)

    def plan(prob):
        link = HeadingGuide(scene.grid, rule, prob, scene.mission, scene.limits)
        line, result = axis(
            scene.grid,
            scene.initial,
            route.end,
            scene.limits,
            link.fence,
            readings,
            link,
            gap=Lookahead.gap,
        )
        return line, result

    if digest(path) != row["trace_sha256"]:
        raise ValueError("changed 10 Hz trajectory")
    with np.load(path, allow_pickle=False) as stream:
        xyz = stream["state"][:, 1:4]
    measured, order = plan(forecast)
    if len(row["orders"]) != 1:
        raise ValueError("expected a single stop")
    record = row["orders"][0]
    if (
        abs(order.price - record["cost"]) > 1e-6
        or abs(measured.length - record["length"]) > 1e-6
        or len(order.chain) != record["points"]
        or order.heading_pops != record["heading_pops"]
    ):
        raise ValueError("failed to reproduce the published guide")
    alternate, diagnostic = plan(mask.astype(np.float32))
    flown = audit_points(scene.grid, mask, xyz)
    if np.max(np.abs(np.array(flown["inside_20"]) - obs["lateral_interval"])) > 1e-6:
        raise ValueError("changed path audit")
    proposed = audit_points(scene.grid, mask, measured.points)
    reference = audit_points(scene.grid, mask, alternate.points)
    # Keep these distinct even when the task ultimately succeeds.
    return dict(
        group=spec["group"],
        tile=route.tile,
        kind=rule.kind.name.lower(),
        status=row["status"],
        executed=flown,
        proposal=proposed,
        reference=reference,
        error=deviation(xyz[:, :2], measured.points),
        pattern=[v["judgment"] for v in (reference, proposed, flown)],
        projected_cells=order.chain.tolist(),
        diagnostic_cells=diagnostic.chain.tolist(),
        telemetry=digest(path),
    )


def arrange(a):
    held = a.split == "transfer"
    chart = atlas(a.split, "context")
    source = OUT / "survey.json" if held else LOOK
    ledger = read(source)
    sensor = Survey(a.maps, a.storage, "survey") if held else None
    tasks = (
        {k: s for k, s in panel("survey").items() if s["group"] in FOLLOW} if held else original()
    )
    drops = set(read(GATE)["blocked"]) if held else set()
    sub = "transfer/tracks/survey" if held else "extended/tracks/lookahead"
    rows = {}
    for i, (k, spec) in enumerate(tasks.items(), 1):
        if k in drops:
            continue
        r, _ = parse_route(spec["task"])
        if held:
            root = a.maps
            readings = read_surface(sensor.storage, sensor.meta, r.tile, r.crop, sensor.datum)
        else:
            reg = area(r.tile)
            root = getattr(a, reg)
            readings = inputs(root, a.storage / "extended/guarded/20", reg, r)
        file = a.storage / sub / (k + ".npz")
        if ledger["cases"][k]["orders"]:
            rows[k] = study(
                root, chart, readings, k, spec, file, ledger["cases"][k], ledger["checks"][k]
            )
        else:
            rows[k] = dict(
                group=spec["group"], status=ledger["cases"][k]["status"], pattern=["missing"] * 3
            )
        print(i, k, *rows[k]["pattern"], flush=True)
    counter = Counter(" / ".join(r["pattern"]) for r in rows.values())
    report = dict(
        source=digest(source),
        chart=chart.digest,
        requests=len(tasks),
        declined=sorted(k for k in tasks if k in drops),
        rule="Judgments in order: retrospective reference semantics on a horizontal guide, actual survey guide, executed 3-D trajectory. Continuous 20 m proximity must cover at least 80 percent of length. No geometry or safety conclusion about either planar hint.",
        patterns=counter,
        cases=rows,
    )
    target = (OUT if held else DEV) / "guide-error.json"
    record(target, report, a.check)
    print(target, len(rows), counter)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--maps", type=Path)
    p.add_argument("--split", choices=("transfer", "review"), required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.split == "transfer":
        from transfer_lock import frozen

        frozen()
    arrange(a)
