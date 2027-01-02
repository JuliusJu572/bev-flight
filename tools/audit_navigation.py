"""Check flight logs and separate flown heading, real steps and reference seams.

Historical and current launches share the same geometry and image seed, but
the speed policy and vehicle also changed. See update_study.py for the
single-factor test of an additional map-change trigger.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, median

from check_zurich import CONTROLS
from score_bends import bends
from score_bends import check as check_curves
from verify_flights import assess
from zurich_cases import cases

from bevflight.airframe import vehicle_limits, within_limits

FIELDS = (
    "time_s",
    "distance_m",
    "observations",
    "replans",
    "speed_reversals",
    "cruise_share",
    "cruise_std_mps",
    "comfort_rms",
    "yaw_travel_deg",
    "yaw_rate_peak_dps",
    "yaw_reversals_10deg",
    "yaw_rate_p95_dps",
    "course_travel_deg",
)
CURRENT = (
    "proposals",
    "risk_updates",
    "retained_joins",
    "frontier_renewals",
    "horizontal_peak_mps",
    "climb_peak_mps",
    "descent_peak_mps",
    "lateral_peak_mps2",
    "tilt_peak_deg",
    "yaw_accel_peak_dps2",
    "peak_accel_mps2",
    "peak_jerk_mps3",
    "switch_yaw_step_deg",
    "switch_velocity_step_mps",
    "switch_speed_step_mps",
    "switch_accel_step_mps2",
    "switch_course_step_deg",
    "switch_course_samples",
    "peak_switch_command_step_mps",
    "peak_switch_dp_m",
    "peak_switch_dv_mps",
    "peak_switch_da_mps2",
)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summary(rows, fields):
    out = {}
    for k in fields:
        values = [float(row[k]) for row in rows if row[k] != ""]
        if len(values) != len(rows) or not all(map(isfinite, values)):
            raise ValueError(f"missing measurements for {k}")
        out[k] = {
            f: round(float(v), 6)
            for f, v in (
                ("total", sum(values)),
                ("mean", mean(values)),
                ("median", median(values)),
                ("max", max(values)),
            )
        }
    return out


def group(key, default):
    return "bend" if key.startswith("bend-") else default


def check_steps(row):
    # The city benchmark is integrated at 10 Hz. These bounds are independent
    # of how many observations or how many revisions the flight contained.
    lim = vehicle_limits((0, 200), 8)
    if not within_limits(row, lim):
        raise ValueError(f"outside simulated body limits {row['case']}")
    caps = {
        "switch_velocity_step_mps": lim.accel * 0.1,
        "switch_speed_step_mps": lim.accel * 0.1,
        "switch_yaw_step_deg": 1.8,
        "switch_accel_step_mps2": lim.jerk * 0.1,
        "peak_switch_dp_m": 0.0001,
        "peak_switch_dv_mps": 0.0001,
        "peak_switch_da_mps2": 0.0001,
    }
    for k, v in caps.items():
        if not 0 <= float(row[k]) <= v + 1e-6:
            raise ValueError(f"{row['case']} {k} outside bound")
    if not (0 <= int(row["retained_joins"]) <= int(row["replans"]) <= int(row["observations"])):
        raise ValueError("inconsistent event counts")


def report(root):
    old = root / "ablations/event-policy"
    prev = read(old / "lite/heading.csv")
    wanted = {**cases(), **{k: ("corridor", *v) for k, v in bends().items()}}
    if Counter(row["case"] for row in prev) != Counter(wanted.keys()):
        raise ValueError("incomplete original heading series")
    for file in ("urban-tasks.json", "urban-bends.json"):
        a, b = [json.loads((folder / file).read_text()) for folder in (old, root)]
        for doc in (a, b):
            for item in doc.values():
                item["route"].pop("speed")
                for rule in item["route"]["rules"]:
                    if rule["effect"] == "follow":
                        rule.pop("buffer", None)
        if a != b:
            raise ValueError(f"geometry, launch or sensor seed changed in {file}")
    previous = {row["case"]: row for row in prev}
    doc = {}
    for profile in ("lite", "portable", "large"):
        folder = root if profile == "large" else root / profile
        base = read(folder / "urban-flights.csv")
        pairs = read(folder / "urban-curves.csv")
        c = assess(base)
        d = check_curves(pairs)["rules"]
        trials = base + [r for r in pairs if r["variant"] == "rules"]
        if Counter(r["case"] for r in trials) != Counter(wanted.keys()):
            raise ValueError("incomplete navigation audit")
        for row in trials:
            check_steps(row)
        moving = [r for r in trials if r["group"] not in CONTROLS]
        if len(moving) != 96:
            raise ValueError("expected 96 positive trials")
        stats = summary(moving, FIELDS + CURRENT)
        types = {}
        labels = {group(r["case"], r["group"]) for r in moving}
        for kind in sorted(labels):
            rows = [r for r in moving if group(r["case"], r["group"]) == kind]
            if len(rows) != 12:
                raise ValueError("each family needs twelve trials")
            tallies = dict(
                tests=len(rows),
                passed=sum(r["case"] not in c["failed"] + d["failed"] for r in rows),
            )
            for key in (
                "observations",
                "replans",
                "proposals",
                "yaw_travel_deg",
                "yaw_reversals_10deg",
                "speed_reversals",
                "comfort_rms",
            ):
                tallies[key] = round(mean(float(r[key]) for r in rows), 6)
            if profile == "lite":
                for key in (
                    "replans",
                    "yaw_travel_deg",
                    "yaw_reversals_10deg",
                    "speed_reversals",
                    "comfort_rms",
                ):
                    tallies["previous_" + key] = round(
                        mean(float(previous[r["case"]][key]) for r in rows), 6
                    )
            types[kind] = tallies
        doc[profile] = dict(
            positive=96,
            controls=15,
            passed=c["arrivals"] + d["passed"],
            accepted=c["accepted"] and d["passed"] >= 11 and not d["unsafe"],
            failed=c["failed"] + d["failed"],
            contact=[r["case"] for r in trials if not int(r["collision_free"])],
            max_proposals=max(trials, key=lambda r: int(r["proposals"]))["case"],
            measurements=stats,
            by_type=types,
        )
    old_rows = [r for r in prev if r["group"] not in CONTROLS]
    before = summary(old_rows, FIELDS)
    new = doc["lite"]["measurements"]
    reductions = {
        k: round(1 - new[k]["mean"] / before[k]["mean"], 6)
        for k in ("replans", "speed_reversals", "yaw_travel_deg", "yaw_reversals_10deg", "time_s")
    }
    return dict(
        scope="96 missions. Holdout geography, speed variants, ablations and negative controls excluded from means.",
        comparison="Whole release change including speed, dynamics and map updates. For a controlled intervention see updates.json.",
        historical_lite=before,
        relative_reduction_lite=reductions,
        profiles=doc,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports/navigation.json"))
    a = p.parse_args()
    results = report(a.root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(results["relative_reduction_lite"])
    for name, profile in results["profiles"].items():
        print(name, profile["passed"], profile["failed"], profile["contact"])
    if not all(p["accepted"] for p in results["profiles"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
