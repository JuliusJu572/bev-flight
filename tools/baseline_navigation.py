"""Reproduce the reference series before event-gated planning."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from score_bends import bends
from score_zurich import score
from zurich_cases import cases

from bevflight.heading import heading_metrics
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import fly


@lru_cache(maxsize=1)
def previous_routes():
    folder = Path(__file__).resolve().parents[1] / "reports" / "ablations" / "event-policy"
    return {
        key: item["route"]
        for n in ("urban-bends", "urban-tasks")
        for key, item in json.loads((folder / (n + ".json")).read_text()).items()
    }


def previous_route(key, route):
    source = previous_routes()[key]
    if list(route.start) != source["start"] or list(route.end) != source["end"]:
        raise ValueError("incompatible historical endpoints")
    return replace(route, speed=source["speed"])


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.set_defaults(profile="lite")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keys", nargs="+")
    a = parser.parse_args()
    net = load_profile(a)
    want = {**cases(), **{k: ("corridor", *v) for k, v in bends().items()}}
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("w", newline="") as f:
        writer = None
        for key, (group, route, launch, noise, seed) in want.items():
            if a.keys and key not in a.keys:
                continue
            route = previous_route(key, route)
            flight = fly(
                a.root,
                net,
                key,
                viewer=False,
                route=route,
                launch=launch,
                perturb=noise,
                seed=seed,
                legacy=True,
            )
            metrics = score(flight, group, route)
            row = {
                k: metrics[k]
                for k in [
                    "case",
                    "group",
                    "status",
                    "pass_mission",
                    "safe",
                    "collision_free",
                    "time_s",
                    "distance_m",
                    "cruise_std_mps",
                    "cruise_share",
                    "speed_reversals",
                    "replans",
                    "observations",
                    "comfort_rms",
                    "seam_max_jump",
                ]
            }
            turns = heading_metrics(
                np.array([s.time for s in flight.ticks]),
                np.array([s.state.yaw for s in flight.ticks]),
                np.array([s.state.velocity for s in flight.ticks]),
            )
            row.update({k: round(v, 6) for k, v in turns.items()})
            if not writer:
                writer = csv.DictWriter(f, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            print(key, row["status"], row["replans"], row["yaw_travel_deg"], flush=True)
            f.flush()


if __name__ == "__main__":
    run()
