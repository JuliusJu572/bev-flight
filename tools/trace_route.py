"""Explain each replan along a named Zürich challenge flight.

The simulator only saves the plan, observation count and flight states online.
All route-progress measurements below are computed after the run.
"""

from __future__ import annotations

import argparse
import csv
import json
from math import dist
from pathlib import Path

from score_bends import bends
from score_zurich import score
from zurich_cases import cases

from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import fly


def trace(run):
    revisions = {r.time: r for r in run.revisions}
    ticks = run.ticks
    if len(revisions) != len(run.revisions):
        raise ValueError("more than one replan on the same observation")
    last = None
    length = 0.0
    for i, t in enumerate(ticks):
        p = t.state.position
        if i:
            length += dist(ticks[i - 1].state.position, p)
        revision = revisions.get(t.time)
        if not revision and i + 1 != len(ticks):
            continue
        plan = revision.plan if revision else last.plan if last else None
        goal = plan.goal if plan else run.scene.goal
        end = plan.points[-1] if plan else p
        distance = dist(goal[:2], p[:2])
        yield dict(
            t=t.time,
            reason=revision.reason if revision else run.status,
            x=p[0],
            y=p[1],
            z=p[2],
            speed=dist(t.state.velocity, (0, 0, 0)),
            length=length,
            remaining=distance,
            endpoint_x=end[0],
            endpoint_y=end[1],
            endpoint_z=end[2],
            prefix=dist(p[:2], end[:2]) if revision else 0.0,
            towards_goal=distance - dist(goal[:2], end[:2]) if revision else 0.0,
            virtual_tail=plan.tail_cost if revision else 0.0,
            graph_cost=plan.cost if revision else 0.0,
            frontier=int(plan.frontier) if revision else 0,
            recovery=int(revision.progress_recovery) if revision else 0,
            candidates=plan.candidates if revision else 0,
            expanded=plan.expanded if revision else 0,
        )
        if revision:
            last = revision


def write(run, path):
    records = list(trace(run))
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow({k: v if k == "reason" else round(float(v), 4) for k, v in r.items()})


def trajectory(run):
    """One *executed* position per second, plus the true final tick."""
    samples = []
    for tick in run.ticks:
        if samples and tick.time - samples[-1][0] < 1.0 - 1e-6 and tick is not run.ticks[-1]:
            continue
        samples.append([round(x, 3) for x in (tick.time, *tick.state.position)])
    return samples


def main():
    registry = {**cases(), **{k: ("corridor", *v) for k, v in bends().items()}}
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("case", choices=tuple(registry))
    p.add_argument(
        "--variant", choices=("main", "no_follow", "one", "fast", "raw"), default="main"
    )
    p.add_argument(
        "--without-progress", action="store_true", help="replay the pre-recovery corridor policy"
    )
    p.add_argument("--out", type=Path, default=Path("runs/trace.csv"))
    a = p.parse_args()
    net = load_profile(a)
    group, route, launch, perturb, seed = registry[a.case]
    run = fly(
        a.root,
        net,
        a.case,
        a.variant,
        route=route,
        launch=launch,
        seed=seed,
        perturb=perturb,
        viewer=False,
        progress_guard=not a.without_progress,
    )
    write(run, a.out)
    info = dict(
        start=route.start,
        goal=route.end,
        track=trajectory(run),
        profile=a.profile,
        device=net.device,
        variant=a.variant,
        progress_guard=not a.without_progress,
        **score(run, group, route),
    )
    a.out.with_suffix(".json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(a.case, run.status, info["time_s"], info["distance_m"], info["within_20m_water"])


if __name__ == "__main__":
    main()
