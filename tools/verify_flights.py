"""Verify the 5 m soft band on the original, fixed Zürich mission manifest.

check_zurich.py is frozen with the old hard-offset pilot and perception gate.
Keep the two scoring criteria separate. A visit to the soft band is legal.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np
from check_zurich import CONTROLS, perception
from zurich_cases import cases

from bevflight.airframe import vehicle_limits, within_limits


def assess(rows):
    wanted = cases()
    ids = Counter(r["case"] for r in rows)
    if ids != Counter(wanted.keys()):
        raise ValueError("expected each of the 99 manifest rows exactly once")
    counts = Counter()
    passed = Counter()
    unsafe = []
    contacts = []
    entered = []
    failed = []
    strict = 0
    launches = Counter()
    for row in rows:
        name = row["case"]
        group, route, *_ = wanted[name]
        if row["group"] != group or row["tile"] != route.tile:
            raise ValueError(f"{name} group or geography differs from manifest")

        def value(field, r=row):
            x = float(r[field])
            if not isfinite(x):
                raise ValueError(f"invalid {field}")
            return x

        if value("band_m") != 5 or value("hard_offset_m") != 0:
            raise ValueError("require a 5 m soft band with no hard offset")
        in_band = value("time_in_band_s")
        if not 0 <= in_band <= value("time_s") + 1e-6 or not 0 <= value("share_in_band") <= 1:
            raise ValueError("impossible risk-band exposure")
        if in_band > 0:
            entered.append(name)
        free = (
            row["collision_free"] == "1"
            and row["status"] != "collision"
            and value("min_gap_m") >= 0
        )
        if not free:
            contacts.append(name)
        safe = (
            row["safe"] == "1"
            and row["status"] not in ("zone_violation", "outside", "collision")
            and free
            and within_limits(row, vehicle_limits(route.band, route.speed))
            and value("min_z_m") >= route.band[0] - 0.100001
            and value("peak_z_m") <= route.band[1] + 0.100001
        )
        if not safe:
            unsafe.append(name)
        counts[group] += 1
        if value("seam_max_jump") >= 0.0001 and name not in unsafe:
            unsafe.append(name)
        ok = free and row["pass_mission"] == "1" and value("time_s") <= route.timeout + 1.0e-6
        if group in CONTROLS:
            ok &= row["status"] == ("search_exhausted" if group == "absent" else "no_path")
        else:
            ok &= (
                row["status"] == "arrived"
                and value("goal_error_m") <= 1.750001
                and value("final_speed_mps") <= 0.650001
            )
        if group == "corridor":
            ok &= value("within_20m_water") >= 0.8
        if group in ("roofs", "closures"):
            ok &= value("fence_cells_on_chord") > 0
        if group == "search":
            ok &= row["target_error_m"] != "" and value("target_error_m") <= 10.0
        if not ok:
            failed.append(name)
        else:
            passed[group] += 1
            if group not in CONTROLS:
                launches[name.rsplit("-", 1)[-1]] += 1
                strict += int(not name.startswith("roofs-5-"))
    positives = [k for k in counts if k not in CONTROLS]
    n = sum(counts[k] for k in positives)
    success = sum(passed[k] for k in positives)
    if n != 84 or len(positives) != 7 or any(counts[k] != 12 for k in positives):
        raise ValueError("challenge structure changed")
    controls_ok = all(passed[k] == counts[k] for k in CONTROLS)
    passed_gate = (
        not unsafe
        and controls_ok
        and success / n > 0.90
        and all(passed[k] / counts[k] > 0.90 for k in positives)
    )

    def summary(key, group=None):
        x = np.asarray(
            [
                float(r[key])
                for r in rows
                if r["group"] not in CONTROLS
                and (not group or r["group"] == group)
                and r[key] != ""
            ]
        )
        if x.size == 0:
            return None
        if not np.isfinite(x).all():
            raise ValueError(f"invalid {key}")
        return dict(min=float(x.min()), median=float(np.median(x)), max=float(x.max()))

    return dict(
        accepted=passed_gate,
        arrivals=success,
        denominator=n,
        rate=success / n,
        by_type={
            k: dict(passed=passed[k], total=counts[k], rate=passed[k] / counts[k]) for k in counts
        },
        positive_passes_by_launch=dict(launches),
        controls_perfect=controls_ok,
        failed=failed,
        unsafe=unsafe,
        original_including_disconnected=dict(arrivals=strict, total=84, rate=strict / 84),
        contacts=contacts,
        band_m=5,
        entered_band=entered,
        time_in_band_s=summary("time_in_band_s"),
        distance_in_band_m=summary("distance_in_band_m"),
        time_s=summary("time_s"),
        replans=summary("replans"),
        search_error_m=summary("target_error_m", "search"),
        river_share=summary("within_20m_water", "corridor"),
        peak_jerk_mps3=summary("peak_jerk_mps3"),
        peak_accel_mps2=summary("peak_accel_mps2"),
        maximum_seam_jump=summary("seam_max_jump")["max"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--perception", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    with args.csv.open(newline="") as f:
        report = assess(list(csv.DictReader(f)))
    if args.perception:
        checks = perception(json.loads(args.perception.read_text()))
        report["perception"] = checks
        report["accepted"] &= all(all(r.values()) for r in checks.values())
    data = json.dumps(report, allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(data + "\n")
    print(data)
    if not report["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
