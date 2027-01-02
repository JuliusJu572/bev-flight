"""Check every matched pair in the Zürich post-fusion intervention study."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean

from stress_map import CONDITIONS, TASKS

from bevflight.zurich_flights import ROUTES


def audit(records):
    ids = Counter((r["case"], r["condition"]) for r in records)
    required = {(task, c) for task in TASKS for c in CONDITIONS}
    if set(ids) != required or set(ids.values()) != {1}:
        raise ValueError("require exactly one observation of each mission and condition")
    profiles = {(r["profile"], r["device"]) for r in records}
    if len(profiles) != 1:
        raise ValueError("paired conditions must use a common profile and device")
    for row in records:
        case, cond = row["case"], row["condition"]
        without = cond in ("no_proximity", "low_without_proximity")
        if (
            row["tile"] != ROUTES[case].tile
            or row["group"] != TASKS[case]
            or float(row["band_m"]) != 5
            or float(row["hard_offset_m"]) != 0
            or float(row["band_weight"]) != (0 if without else 0.85)
        ):
            raise ValueError(f"wrong map, task or proximity term in {case} {cond}")
        if any(
            not isfinite(float(row[k]))
            for k in ("time_s", "distance_m", "share_in_band", "time_in_band_s")
        ):
            raise ValueError("non-finite time or distance")
        if not (
            0 <= float(row["share_in_band"]) <= 1
            and 0 <= float(row["time_in_band_s"]) <= float(row["time_s"]) + 1e-6
        ):
            raise ValueError("invalid risk-band samples")
        water = row["within_20m_water"]
        river = row["group"] == "corridor"
        if river != (water not in (None, "")) or (river and not 0 <= float(water) <= 1):
            raise ValueError("expected a water share for each river flight only")
        if int(row["collision_free"]) != int(row["status"] != "collision"):
            raise ValueError("inconsistent contact status")
        arrived = row["status"] == "arrived" and (not river or float(water) >= 0.8)
        if int(row["pass_mission"]) != int(arrived):
            raise ValueError(f"inconsistent arrival rule for {case} {cond}")
    profile, device = next(iter(profiles))
    data = {}
    for condition in CONDITIONS:
        cases = [r for r in records if r["condition"] == condition]
        water = {
            r["case"]: float(r["within_20m_water"]) for r in cases if r["group"] == "corridor"
        }
        total = sum(float(r["distance_m"]) for r in cases)
        data[condition] = dict(
            missions=len(cases),
            passed=sum(int(r["pass_mission"]) for r in cases),
            missed=[r["case"] for r in cases if not int(r["pass_mission"])],
            contacts=[r["case"] for r in cases if not int(r["collision_free"])],
            flags=[r["case"] for r in cases if not int(r["safe"])],
            water=water,
            mean_water_share=mean(water.values()),
            seconds_in_band=round(sum(float(r["time_in_band_s"]) for r in cases), 2),
            fraction_in_band=sum(float(r["distance_in_band_m"]) for r in cases) / max(total, 1e-9),
            statuses={r["case"]: r["status"] for r in cases},
        )
    return dict(profile=profile, device=device, paired_cases=list(TASKS), conditions=data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path("reports/map-stress.csv"))
    p.add_argument("--out", type=Path, default=Path("reports/map-stress.json"))
    a = p.parse_args()
    with a.csv.open(encoding="utf8", newline="") as f:
        data = audit(list(csv.DictReader(f)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for cond, item in data["conditions"].items():
        print(
            cond,
            item["passed"],
            "/",
            item["missions"],
            "contacts",
            item["contacts"],
            "missed",
            item["missed"],
        )


if __name__ == "__main__":
    main()
