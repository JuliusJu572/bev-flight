"""Separate diagnostic of soft 2D itineraries on the frozen corridor matrix.

A guide is never scored as a flight. The post-hoc label route is deliberately
isolated here, never saved as points, passed to A*, or used in the trial.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bevflight.mission import footprint_distance
from bevflight.route_io import parse_route
from bevflight.vision.chart import Chart, Ribbon, _band
from bevflight.vision.city_renderer import load_mesh_tile


def analyze(guide, scene, reference, route):
    points = guide.points
    x, y = np.array([scene.grid.index(*p) for p in points]).T
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    off = reference[y, x]
    total = max(step.sum(), 1.0e-6)
    return dict(
        within_20=float(step[off[1:] <= 20].sum() / total),
        within_10=float(step[off[1:] <= 10].sum() / total),
        longest_offset_m=float(off.max()),
        length_m=round(float(total), 3),
        obstructed_at_max_z=int((scene.top[y, x] + 1 >= route.band[1]).sum()),
    )


def audit(root, tasks, path=None):
    chart = Chart(path) if path else None
    cases = {}
    for key, spec in tasks.items():
        if spec["group"] not in ("road", "river"):
            continue
        route, _ = parse_route(spec["task"])
        rule = next(r for r in route.rules if r.effect == "follow")
        scene = load_mesh_tile(root, route.tile, crop=route.crop, render=False)
        g = scene.grid
        mask = scene.semantic == rule.kind
        dist = footprint_distance(mask, g.cell)

        def evaluate(prob, g=g, route=route, rule=rule, scene=scene, dist=dist):
            strength = _band(prob, rule.buffer, g.cell)
            proposal = Ribbon.build(g, route.start, route.end, strength)
            return analyze(proposal, scene, dist, route)

        record = dict(
            group=spec["group"],
            chord=spec["chord_corridor"],
            label_only_2d=evaluate(mask.astype(np.float32)),
        )
        if chart:
            prediction = chart.probability(route.tile, route.crop, rule.kind)
            record["aerial_rgb_2d"] = evaluate(prediction)
        cases[key] = record
    groups = {}
    for group in ("road", "river"):
        data = [v for v in cases.values() if v["group"] == group]
        fields = ["label_only_2d", "aerial_rgb_2d"] if chart else ["label_only_2d"]
        groups[group] = {
            name: {
                "n": len(data),
                "within_20": float(np.mean([d[name]["within_20"] for d in data])),
                "count_over_80": sum(d[name]["within_20"] >= 0.8 for d in data),
            }
            for name in fields
        }
    return dict(cases=cases, groups=groups, chart_sha256=chart.digest if chart else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, default=Path("reports/district-tasks.json"))
    cli.add_argument("--map-root", type=Path, required=True)
    cli.add_argument("--chart", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    raw = a.manifest.read_bytes()
    report = audit(a.map_root, json.loads(raw)["tasks"], a.chart)
    report["sha256"] = hashlib.sha256(raw).hexdigest()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["groups"])


if __name__ == "__main__":
    main()
