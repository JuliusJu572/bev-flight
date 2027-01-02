"""Matched speed-planning experiments on pre-existing level launches.

Keep all the measurements, including misses. The four trial switches do
not alter the published default policy or any route's terminal rule.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from baseline_navigation import previous_route
from check_zurich import CONTROLS
from score_bends import bends
from score_zurich import score
from zurich_cases import cases

from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import fly

TESTS = ("steady", "fast", "delayed", "early", "wide")


def trials():
    regular = {k: v for k, v in cases().items() if v[0] not in CONTROLS}
    extra = {k: ("corridor", *v) for k, v in bends().items()}
    for key, value in {**regular, **extra}.items():
        if not key.endswith("-level"):
            continue
        for test in TESTS:
            if test in {"wide", "early"} and not key.endswith("-1-level"):
                continue
            yield key, (value[0], previous_route(key, value[1]), *value[2:]), test


def measure(a, net):
    todo = list(trials())
    a.out.parent.mkdir(exist_ok=True, parents=True)
    writer = None
    with a.out.open("w", newline="", encoding="utf8") as f:
        for i, (key, (group, route, launch, perturb, seed), test) in enumerate(todo):
            start = perf_counter()
            run = fly(
                a.root,
                net,
                key,
                route=route,
                legacy=True,
                launch=launch,
                seed=seed,
                perturb=perturb,
                viewer=False,
                variant="fast" if test == "fast" else "main",
                pace_experiment=None if test in ("fast", "steady") else test,
            )
            rec = score(run, group, route)
            m = run.metrics()
            rec.update(
                profile=a.profile,
                device=net.device,
                variant=test,
                speed_variation_mps=round(m["speed_variation_mps"], 6),
                **{
                    k: round(v, 6)
                    for k, v in m.items()
                    if k.endswith("_rms") and k != "comfort_rms"
                },
            )
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rec, lineterminator="\n")
                writer.writeheader()
            writer.writerow(rec)
            f.flush()
            print(
                f"{i + 1}/{len(todo)}",
                key,
                test,
                rec["status"],
                rec["speed_reversals"],
                rec["time_s"],
                round(perf_counter() - start, 2),
                flush=True,
            )


def summary(rows):
    wanted = {(k, t): value for k, value, t in trials()}
    observed = {(r["case"], r["variant"]): r for r in rows}
    if len(observed) != len(rows) or set(observed) != set(wanted):
        raise ValueError("require the complete matched speed pilot")
    if len({(r["profile"], r["device"]) for r in rows}) != 1:
        raise ValueError("one sensor and backend per matrix")
    for key, row in observed.items():
        group, route, *_ = wanted[key]
        if (
            row["tile"] != route.tile
            or row["group"] != group
            or float(row["band_m"]) != 5
            or float(row["hard_offset_m"]) != 0
            or float(row["cruise_target_mps"]) != route.speed
        ):
            raise ValueError("mission, risk or speed constraint mismatch")
    metrics = [
        "time_s",
        "distance_m",
        "replans",
        "cruise_std_mps",
        "speed_reversals",
        "comfort_rms",
        "cruise_share",
        "speed_variation_mps",
        *(
            f"{axis}_{k}_rms"
            for axis in ("speed_error", "accel", "jerk")
            for k in ("forward", "left", "up")
        ),
    ]

    def group_stats(entries):
        fails = []
        unsafe = []
        for r in entries:
            route = wanted[(r["case"], r["variant"])][1]
            safe = (
                int(r["safe"])
                and int(r["collision_free"])
                and float(r["seam_max_jump"]) < 1e-4
                and float(r["peak_accel_mps2"]) <= 3.000001
                and float(r["peak_jerk_mps3"]) <= 4.000001
            )
            if not safe:
                unsafe.append(r["case"])
            if (
                not safe
                or not int(r["pass_mission"])
                or r["status"] != "arrived"
                or float(r["time_s"]) > route.timeout + 1e-6
            ):
                fails.append(r["case"])
        result = dict(
            total=len(entries), passed=len(entries) - len(fails), failed=fails, unsafe=unsafe
        )
        for tag in metrics:
            arr = np.array([float(r[tag]) for r in entries])
            if not np.isfinite(arr).all():
                raise ValueError("invalid measured value")
            result[tag] = dict(
                mean=round(float(arr.mean()), 6), median=round(float(np.median(arr)), 6)
            )
        return result

    result = dict(profile=rows[0]["profile"], device=rows[0]["device"])
    for mode in ["first", "others", "all"]:
        results = {}
        for test in TESTS:
            if test in ("early", "wide") and mode != "first":
                continue
            seq = [
                r
                for r in rows
                if r["variant"] == test
                and (mode == "all" or (mode == "first") == r["case"].endswith("-1-level"))
            ]
            results[test] = group_stats(seq)
        result[mode] = results
    return result


def verify_paired_default(records, directory):
    """Catch a changed default policy between the published Lite runs."""

    def read(name):
        with (directory / name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    reference = {r["case"]: r for r in read("urban-flights.csv")}
    reference.update({r["case"]: r for r in read("urban-curves.csv") if r["variant"] == "rules"})
    matched = [r for r in records if r["variant"] == "steady"]
    if len(matched) != 32 or any(r["profile"] != "lite" or r["device"] != "onnx" for r in matched):
        raise ValueError("matching requires all 32 level launches with Lite ONNX")
    for r in matched:
        original = reference[r["case"]]
        mismatches = [k for k in list(r)[: list(r).index("profile")] if original[k] != r[k]]
        if mismatches:
            raise ValueError(f"changed default policy for {r['case']} in {mismatches}")
    return len(matched)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.set_defaults(profile="lite")
    p.add_argument("--out", type=Path, default=Path("runs/pace.csv"))
    p.add_argument("--check", action="store_true", help="audit an existing CSV")
    p.add_argument(
        "--compare-lite", type=Path, help="require exact agreement with the reference flights"
    )
    a = p.parse_args()
    if not a.check:
        measure(a, load_profile(a))
    with a.out.open(newline="", encoding="utf8") as f:
        records = list(csv.DictReader(f))
        data = summary(records)
    if a.compare_lite:
        print("Default rows matched", verify_paired_default(records, a.compare_lite))
    a.out.with_suffix(".json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    for k, stats in data["all"].items():
        print(k, stats["passed"], stats["failed"], stats["speed_reversals"]["mean"])


if __name__ == "__main__":
    main()
