"""Paired map faults on the original Zürich simulation tasks, outside the benchmark.

The filter receives only the fused observation. It cannot see reference heights,
the destination, geofences, or future poses. The independent swept-volume scorer
and the physical contact test stay on in every condition. Simulation only.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from score_zurich import score

from bevflight.model import Land
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import ROUTES, fly

TASKS = {
    "grove": "fixed",
    "crossing": "street",
    "campus": "roofs",
    "skyline": "street",
    "relief": "relief",
    "bend": "corridor",
    "canal": "corridor",
    "estuary": "mixed",
}
CONDITIONS = (
    "intact",
    "ambiguous_obstacles",
    "no_classes",
    "low_mean",
    "low_envelope",
    "high_envelope",
    "no_proximity",
    "low_without_proximity",
)


def perturb_map(frame, condition):
    """Inject a persistent fault *after* five-frame fusion. Keep visibility fixed."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    mask = frame.visible
    if condition in ("intact", "no_proximity"):
        return frame
    if condition in ("ambiguous_obstacles", "no_classes"):
        p = frame.semantic.copy()
        if condition == "no_classes":
            p[mask] = 0
            p[..., Land.OTHER][mask] = 1
        else:
            # Remove all evidence distinguishing roofs from trees. Do not change
            # water, the total mass of these obstacles, or the elevation at all.
            mass = p[..., Land.BUILDING] + p[..., Land.TREE]
            for kind in (Land.BUILDING, Land.TREE):
                p[..., kind][mask] = mass[mask] * 0.5
        return replace(frame, semantic=p)

    stats = frame.posterior
    if stats is None or stats.lower is None:
        raise ValueError("requires bounded static range estimates")
    if condition == "low_mean":
        # Stress the point prediction. The mapper still clips it to the
        # intersection of the valid range intervals. Keep uncertainty unchanged.
        biased = np.maximum(stats.mean - 2, frame.ground)
        mean = np.where(mask, biased, stats.mean)
        return replace(frame, posterior=replace(stats, mean=mean))

    # A deliberately broken vertical reference. Ground, lower, mean and upper
    # now fail together, outside the declared sensor model. The aircraft's
    # altitude and the reference evaluator remain in the original datum.
    bias = 2 if condition == "high_envelope" else -2

    def shifted(a):
        return np.where(mask, a + bias, a)

    return replace(
        frame,
        top=shifted(frame.top),
        ground=shifted(frame.ground),
        posterior=replace(stats, mean=shifted(stats.mean), lower=shifted(stats.lower)),
    )


def run_all(a):
    net = load_profile(a)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    names = a.only or TASKS
    conditions = a.conditions or CONDITIONS
    writer = None
    with a.out.open("w", newline="", encoding="utf8") as stream:
        for name in names:
            route = ROUTES[name]
            for c in conditions:
                without = c in ("no_proximity", "low_without_proximity")
                run = fly(
                    a.root,
                    net,
                    name,
                    viewer=False,
                    route=route,
                    observation_filter=lambda frame, c=c: perturb_map(frame, c),
                    proximity=0 if without else None,
                )
                result = score(run, TASKS[name], route)
                row = dict(condition=c, profile=a.profile, device=net.device, **result)
                # A risk-band visit does not turn an otherwise valid arrival
                # into a failure. Keep the contact flag and exposure separately.
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(
                    name,
                    c,
                    run.status,
                    "pass" if result["pass_mission"] else "miss",
                    "band_s",
                    result["time_in_band_s"],
                    "near",
                    result["within_20m_water"],
                    flush=True,
                )
                del run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--out", type=Path, default=Path("runs/map-stress.csv"))
    p.add_argument("--only", choices=tuple(TASKS), nargs="+")
    p.add_argument("--conditions", choices=CONDITIONS, nargs="+")
    run_all(p.parse_args())


if __name__ == "__main__":
    main()
