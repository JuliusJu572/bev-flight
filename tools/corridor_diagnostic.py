"""Counterfactual experiment for local corridor misses. No deployable results.

Replace only the class distribution of each *currently observed* range
cell with its weak benchmark label. Keep the sensor footprint, range
noise, flight physics, mission requirements, joins and visibility. This
script is deliberately separate from both the planner and the leaderboard.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from district_study import digest, passed, summarize
from score_zurich import score

from bevflight.model import Land
from bevflight.report import dumps
from bevflight.route_io import parse_route
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import fly, scenario


def visible_substitution(reference, observation):
    mask = observation.visible
    if reference.shape != mask.shape or observation.semantic.shape != (*mask.shape, len(Land)):
        raise ValueError("reference and observed cells are not aligned")
    q = observation.semantic.copy()
    q[mask] = np.eye(len(Land), dtype=q.dtype)[reference[mask].astype(int)]
    return replace(observation, semantic=q)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--map-root", type=Path, default=Path("runs/urban"))
    p.add_argument(
        "--out", type=Path, default=Path("reports/ablations/corridor/visible-labels.json")
    )
    p.add_argument("--corridor-guide", action="store_true")
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    records = Path(__file__).resolve().parents[1] / "reports"
    tasks = json.loads((records / "district-tasks.json").read_text())["tasks"]
    tasks = {
        k: q
        for k, q in tasks.items()
        if q["group"] in ("road", "river") and (not a.only or k in a.only)
    }
    net = load_profile(a)
    table = {}
    for name, spec in tasks.items():
        route, launch = parse_route(spec["task"])
        ref = scenario(a.map_root, name, False, route=route).semantic.copy()
        r = fly(
            a.map_root,
            net,
            name,
            route=route,
            launch=launch,
            viewer=False,
            perturb=spec["perturb"],
            seed=spec["seed"],
            corridor_guide=a.corridor_guide,
            terminal_view=False,
            observation_filter=lambda f, ref=ref: visible_substitution(ref, f),
        )
        row = score(r, spec["criterion"], route)
        row.update(task_sha=digest(spec), end=list(r.ticks[-1].state.position))
        table[name] = row
        print(
            name,
            passed(row),
            row["status"],
            row["within_20m_road"] or row["within_20m_water"],
            row["safe"],
            flush=True,
        )
    out = dict(
        intervention="diagnostic only: visible weak labels",
        profile=a.profile,
        local_guide=a.corridor_guide,
        manifest=digest(tasks),
        cases=table,
        summary=summarize(tasks, table),
    )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(dumps(out) + "\n")
    print(out["summary"])


if __name__ == "__main__":
    main()
