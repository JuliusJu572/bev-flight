"""Compare search effort and elapsed time on identical frozen maps."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

from bevflight.costs import CostVolume
from bevflight.mapping import WorldMap
from bevflight.planner import NoPath, plan
from bevflight.world import load_scene, names, observe


def compare(scene, mode, repeats, methods):
    sensor = observe(scene, scene.initial, mode)
    world = WorldMap(scene.grid)
    world.update(sensor, 0.0)
    volume = CostVolume(world, scene.limits, mission=scene.mission)
    times = {name: [] for name in methods}
    row = {"scene": scene.name, "mode": mode, "repeats": repeats}
    results = {}
    # Alternate order to reduce cold-cache and background-load bias.
    for rep in range(repeats):
        for name in methods[::-1] if rep % 2 else methods:
            start = perf_counter()
            try:
                p = plan(
                    volume, scene.initial, scene.goal, heuristic=name, max_expansions=2_000_000
                )
            except NoPath as e:
                if "budget" in str(e):
                    raise
                p = None
            times[name].append(1000 * (perf_counter() - start))
            results[name] = p
    ref = results[methods[0]]
    row["status"] = "path" if ref else "blocked"
    for name in methods:
        p = results[name]
        if bool(ref) != bool(p) or (p and abs(ref.cost - p.cost) > 1e-6):
            raise ValueError(f"search result mismatch on {scene.name}: {name}")
        if p and not volume.envelope.clear_path(p.points):
            raise ValueError(f"invalid executable segment in {scene.name}")
        row[name + "_cost"] = round(p.cost, 8) if p else None
        row[name + "_expanded"] = p.expanded if p else 0
        row[name + "_ms"] = round(median(times[name]), 3)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/search.csv"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scenes", choices=names(), nargs="+", default=names())
    parser.add_argument("--mode", choices=("visible", "global"), default="global")
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("expected a positive number of repeats")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as fp:
        for i, n in enumerate(args.scenes):
            row = compare(load_scene(n), args.mode, args.repeats, ("planar", "layered"))
            if not i:
                w = csv.DictWriter(fp, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            fp.flush()
            print(n, row["status"], row["planar_expanded"], row["layered_expanded"], flush=True)


if __name__ == "__main__":
    main()
