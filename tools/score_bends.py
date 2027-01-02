"""A stricter, paired corridor test. Every direct chord violates the water criterion."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from score_zurich import score
from zurich_cases import STARTS

from bevflight.airframe import vehicle_limits, within_limits
from bevflight.mission import footprint_distance
from bevflight.model import Land
from bevflight.zurich import CHECK, RIVER
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import ROUTES, SETBACK, WATER, Route, fly, scenario

BENDS = (
    ROUTES["bend"],
    Route(
        RIVER,
        (10, 125, 945, 745),
        (702.5, 357.5, 45.0),
        (182.5, 542.5, 40.0),
        (35, 60),
        (WATER, SETBACK),
    ),
    Route(
        CHECK,
        (175, 15, 985, 990),
        (492.5, 252.5, 45.0),
        (857.5, 892.5, 40.0),
        (35, 60),
        (WATER, SETBACK),
    ),
    Route(
        CHECK,
        (120, 0, 865, 870),
        (307.5, 37.5, 45.0),
        (647.5, 647.5, 45.0),
        (35, 60),
        (WATER, SETBACK),
    ),
)


def bends():
    return {
        f"bend-{i + 1}-{prefix}": (route, launch, noise, 7 + 31 * i + 201 * j)
        for i, route in enumerate(BENDS)
        for j, (prefix, (launch, noise)) in enumerate(STARTS.items())
    }


def chord_share(root, route):
    """Reference measurement only. These data never enter the navigation policy."""
    scene = scenario(root, "bend", viewer=False, route=route)
    d = footprint_distance(scene.semantic == Land.WATER, scene.grid.cell)
    points = np.linspace(route.start, route.end, 1000)
    ids = np.asarray([scene.grid.index(*p[:2]) for p in points])
    return float(np.mean(d[ids[:, 1], ids[:, 0]] <= 20))


def check(rows):
    expected = {(k, v) for k in bends() for v in ("rules", "plain")}
    if len(rows) != len(expected) or {(r["case"], r["variant"]) for r in rows} != expected:
        raise ValueError("expected all 12 bend routes in both modes")
    report = {}
    for v in ("rules", "plain"):
        group = [r for r in rows if r["variant"] == v]
        failed = []
        unsafe = []
        for row in group:
            if float(row["chord_share"]) >= 0.70:
                raise ValueError("a straight line passes too close to the water")
            safe = (
                int(row["safe"]) == 1
                and float(row["band_m"]) == 5.0
                and float(row["hard_offset_m"]) == 0.0
                and int(row["collision_free"]) == 1
                and within_limits(
                    row,
                    vehicle_limits(bends()[row["case"]][0].band, bends()[row["case"]][0].speed),
                )
            )
            if not safe:
                unsafe.append(row["case"])
            if not (
                safe
                and row["status"] == "arrived"
                and float(row["goal_error_m"]) <= 1.75
                and float(row["time_s"]) <= 210.000001
                and float(row["final_speed_mps"]) <= 0.65
                and float(row["seam_max_jump"]) < 1e-4
                and float(row["within_20m_water"]) >= 0.8
                and int(row["pass_mission"]) == 1
            ):
                failed.append(row["case"])
        report[v] = dict(
            total=len(group),
            passed=len(group) - len(failed),
            failed=failed,
            unsafe=unsafe,
            arrivals=sum(r["status"] == "arrived" for r in group),
            mean_share=float(np.mean([float(r["within_20m_water"]) for r in group])),
            mean_chord=float(np.mean([float(r["chord_share"]) for r in group])),
            total_band_s=sum(float(r["time_in_band_s"]) for r in group),
        )
    report["accepted"] = report["rules"]["passed"] / 12 > 0.90 and not report["rules"]["unsafe"]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--out", type=Path, default=Path("runs/bends.csv"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--include", nargs="+")
    p.add_argument("--rules-only", action="store_true")
    p.add_argument("--check", action="store_true", help="check the finished paired CSV")
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.manifest:
        data = {
            k: dict(
                route=asdict(r), launch=launch, perturb=q, seed=s, chord=chord_share(a.root, r)
            )
            for k, (r, launch, q, s) in bends().items()
        }
        a.manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        return
    if not a.check:
        net = load_profile(a)
        with a.out.open("w", newline="") as f:
            writer = None
            for name, (r, launch, q, s) in bends().items():
                if a.include and not {name, name.split("-")[-1]}.intersection(a.include):
                    continue
                share = chord_share(a.root, r)
                if share >= 0.70:
                    raise ValueError("the bend is too straight")
                for variant in ("main",) if a.rules_only else ("main", "no_follow"):
                    begin = time.perf_counter()
                    flight = fly(
                        a.root,
                        net,
                        name,
                        variant,
                        route=r,
                        launch=launch,
                        perturb=q,
                        seed=s,
                        viewer=False,
                    )
                    row = score(flight, "corridor", r)
                    row.update(
                        variant="rules" if variant == "main" else "plain",
                        chord_share=share,
                        profile=a.profile,
                        device=net.device,
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(
                        name,
                        variant,
                        row["pass_mission"],
                        flight.status,
                        round(row["within_20m_water"], 3),
                        row["time_s"],
                        "band_s",
                        row["time_in_band_s"],
                        "wall",
                        round(time.perf_counter() - begin, 1),
                        flush=True,
                    )
        if a.rules_only or a.include:
            return
    with a.out.open(newline="") as f:
        report = check(list(csv.DictReader(f)))
    payload = json.dumps(report, indent=2, allow_nan=False)
    a.out.with_suffix(".json").write_text(payload + "\n")
    print(payload)
    if not report["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
