"""Replay v0.1.0 failures and probe the *same* failing tick offline.

Load the old implementation using PYTHONPATH=runs/v1/src. See FAILURES.md.
Counterfactual maps never enter a simulation or modify the executed flight.
"""

import argparse
import copy
import csv
import json
from dataclasses import replace
from math import isfinite, radians
from pathlib import Path

import numpy as np
from benchmark import STARTS

import bevflight.simulation as sim
from bevflight.costs import CostVolume
from bevflight.geometry import crossed_cells
from bevflight.mapping import WorldMap
from bevflight.model import FlightState, Land
from bevflight.navigation import Navigator
from bevflight.planner import NoPath, _frontiers, reverse_dijkstra
from bevflight.world import load_scene


def probe(nav, state, t, m, change, scene, *, geometry=False, classes=False):
    """Change only measured cells, never visibility, yaw, goals, holds or limits."""
    actor = copy.copy(nav)
    actor.recent = nav.recent.copy()
    sample = copy.deepcopy(m)
    k = m.known
    if geometry:
        sample.top[k] = scene.top[k]
        sample.ground[k] = scene.ground[k]
    if classes:
        sample.probs[k] = np.eye(len(Land))[scene.semantic[k]]
    try:
        revision = Navigator.decide(actor, state, t, sample, change)
        return revision.reference.method if revision else "retained validated reference"
    except NoPath as err:
        return str(err)


def inspect(scene, nav, state, t, m, change, last, err):
    v = CostVolume(m, scene.limits, nav.policy.weights, scene.mission)
    g = m.grid
    sx, sy = g.index(*state.position[:2])
    gx, gy = g.index(*scene.goal[:2])
    start = np.full(g.shape, np.inf)
    start[sy, sx] = 0
    reach = np.isfinite(reverse_dijkstra(v, start))

    def numeric(x):
        return round(float(x), 3) if isfinite(x) else None

    def column(x, y):
        return dict(
            x=int(x),
            y=int(y),
            coarse=bool(m.approx[y, x]),
            top_m=numeric(m.top[y, x]),
            surface_m=numeric(scene.top[y, x]),
            required_m=numeric(v.envelope.required[y, x]),
            reference_required_m=numeric(scene.top[y, x] + scene.limits.clearance),
            estimate=Land(m.labels[y, x]).name if m.known[y, x] else None,
            reference=Land(scene.semantic[y, x]).name,
        )

    p = np.asarray(state.position)
    ahead = p + 2.6 * np.asarray(state.velocity)
    near = [
        column(x, y)
        for x, y, *_ in crossed_cells(g, p, ahead, scene.limits.radius)
        if g.contains(x, y) and m.known[y, x] and v.envelope.required[y, x] > p[2] - 2
    ]
    _, d, c = last
    walls = np.isin(c[0], [Land.BUILDING, Land.TOWER, Land.WALL, Land.ROCK, Land.TREE]) & (
        d[0] > 0
    )
    return dict(
        decision_s=float(t),
        exception=str(err),
        position_m=p.round(3).tolist(),
        velocity_mps=np.round(state.velocity, 3).tolist(),
        goal_m=list(scene.goal),
        hold=m.hold_reason,
        facade_fraction=numeric(walls.mean()),
        upper_fraction=numeric(walls[:8].mean()),
        facade_depth_m=numeric(np.median(d[0][walls])) if walls.any() else None,
        compressed=int(m.approx.sum()),
        compressed_excluded=int((v.excluded & m.approx).sum()),
        goal_cell=column(gx, gy),
        relaxed_goal_reachable=bool(reach[gy, gx]),
        reachable_frontiers=int((_frontiers(v, gx, gy, sx, sy) & reach).sum()),
        near_path=near,
        probes={
            k: probe(nav, state, t, m, change, scene, geometry=a, classes=b)
            for k, a, b in [
                ("unchanged", False, False),
                ("height_only", True, False),
                ("class_only", False, True),
                ("both", True, True),
            ]
        },
    )


def replay(row):
    scene = load_scene(row["scene"])
    if hasattr(WorldMap(scene.grid), "class_bits"):
        raise RuntimeError("Use v0.1.0 modules on PYTHONPATH, see FAILURES.md")
    preset = row["start"]
    if preset != "nominal":
        yaw, speed, pitch = STARTS[preset]
        state = FlightState(
            scene.initial.position, (speed, 0.0, 0.0), radians(yaw), radians(pitch)
        )
        scene = replace(scene, initial=state)
    sensor = sim.make_sensor(scene, "two-stage")
    evidence = {}

    class Audit(Navigator):
        def decide(self, state, time, m, change):
            before = copy.copy(self)
            before.recent = self.recent.copy()
            try:
                return super().decide(state, time, m, change)
            except NoPath as err:
                evidence.update(
                    inspect(scene, before, state, time, m, change, sensor.last_frame, err)
                )
                raise

    original = sim.Navigator
    sim.Navigator = Audit
    try:
        run = sim.simulate(scene, "two-stage", sensor=sensor, keep_maps=False)
    finally:
        sim.Navigator = original
    if run.status != row["status"] or abs(run.ticks[-1].time - float(row["time_s"])) > 1e-5:
        raise RuntimeError(f"baseline mismatch for {scene.name} {preset}")
    if evidence["probes"]["unchanged"] != evidence["exception"]:
        raise RuntimeError("counterfactual replay failed its control")
    return dict(
        scene=scene.name,
        start=preset,
        status=run.status,
        end_s=round(run.ticks[-1].time, 2),
        **evidence,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/failures.json"))
    a = cli.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with Path("reports/two-stage.csv").open() as f:
        failed = [
            r
            for r in csv.DictReader(f)
            if r["expected"] == "reachable" and r["status"] != "arrived"
        ]
    cases = []
    for row in sorted(failed, key=lambda r: (r["scene"], r["start"])):
        result = replay(row)
        cases.append(result)
        a.out.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
        print(result["scene"], result["start"], result["probes"]["both"], flush=True)
