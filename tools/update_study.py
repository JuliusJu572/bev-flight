"""Isolate the effect of adding a 4 s new-cell trigger on 32 matched tracks.

All runs retain the same vehicle, 8 m/s target, estimator, directional
terms, obstacle checks, handoff and emergency path. The additional
trigger can only fire on a plan ending at a frontier.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from check_zurich import CONTROLS
from score_bends import bends
from score_zurich import score
from zurich_cases import cases

from bevflight.airframe import vehicle_limits, within_limits
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import fly


def sample():
    data = {**cases(), **{k: ("corridor", *v) for k, v in bends().items()}}
    return {
        key: item
        for key, item in data.items()
        if key.endswith("-level") and item[0] not in CONTROLS
    }


def measure(args):
    net = load_profile(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as f:
        writer = None
        for name, (group, r, launch, perturb, seed) in sample().items():
            for extra in [False, True]:
                run = fly(
                    args.root,
                    net,
                    name,
                    viewer=False,
                    route=r,
                    launch=launch,
                    perturb=perturb,
                    seed=seed,
                    refresh_on_change=extra,
                )
                row = score(run, group, r)
                row.update(
                    profile=args.profile,
                    extra_gate=int(extra),
                    cell_updates=sum(u.reason == "new cells" for u in run.revisions),
                )
                if writer is None:
                    writer = csv.DictWriter(f, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(
                    name,
                    extra,
                    run.status,
                    row["replans"],
                    row["pass_mission"],
                    row["safe"],
                    flush=True,
                )


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def audit(rows, reference=None):
    want = sample()
    if len(want) != 32 or Counter((r["case"], r["extra_gate"]) for r in rows) != Counter(
        (k, n) for k in want for n in ("0", "1")
    ):
        raise ValueError("require every matched launch")
    if len({r["profile"] for r in rows}) != 1:
        raise ValueError("mixed profiles")
    source = {}
    if reference:
        source = {
            r["case"]: r
            for r in read(reference / "urban-flights.csv") + read(reference / "urban-curves.csv")
            if r.get("variant", "rules") == "rules"
        }
    out = {}
    for mode in ("0", "1"):
        group = [r for r in rows if r["extra_gate"] == mode]
        unsafe, failed = [], []
        for row in group:
            key = row["case"]
            kind, route, *_ = want[key]
            if (
                row["group"] != kind
                or row["tile"] != route.tile
                or float(row["cruise_target_mps"]) != route.speed
                or float(row["band_m"]) != 5
                or float(row["hard_offset_m"]) != 0
                or int(row["cell_updates"]) > int(row["replans"])
                or (mode == "0" and int(row["cell_updates"]))
            ):
                raise ValueError("mismatched profile or observation gate")
            if source and mode == "0":
                for field in [
                    "status",
                    "pass_mission",
                    "safe",
                    "time_s",
                    "replans",
                    "proposals",
                    "yaw_travel_deg",
                    "speed_reversals",
                    "distance_m",
                ]:
                    if source[key][field] != row[field]:
                        raise ValueError(f"different default result {key} {field}")
            safe = (
                within_limits(row, vehicle_limits(route.band, route.speed))
                and row["safe"] == "1"
                and row["collision_free"] == "1"
                and float(row["seam_max_jump"]) < 0.0001
            )
            if not safe:
                unsafe.append(key)
            if not (
                safe
                and row["pass_mission"] == "1"
                and row["status"] == "arrived"
                and float(row["time_s"]) <= route.timeout
            ):
                failed.append(key)
        names = [
            "time_s",
            "distance_m",
            "replans",
            "proposals",
            "retained_joins",
            "cell_updates",
            "yaw_travel_deg",
            "yaw_reversals_10deg",
            "speed_reversals",
            "comfort_rms",
            "observations",
        ]

        def aggregate(data, names=names):
            return {k: round(mean(float(r[k]) for r in data), 5) for k in names}

        groups = {"bend" if r["case"].startswith("bend-") else r["group"] for r in group}
        by_type = {
            k: aggregate([r for r in group if r["case"].startswith(k + "-")])
            for k in sorted(groups)
        }
        out["extra" if int(mode) else "events"] = dict(
            total=len(group),
            passed=len(group) - len(failed),
            failed=failed,
            unsafe=unsafe,
            mean=aggregate(group),
            by_type=by_type,
            contacts=[r["case"] for r in group if r["collision_free"] != "1"],
        )
    return dict(profile=rows[0]["profile"], **out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.set_defaults(profile="lite")
    p.add_argument("--out", type=Path, default=Path("runs/update-study.csv"))
    p.add_argument("--compare", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check:
        measure(args)
    result = audit(read(args.out), args.compare)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in ["events", "extra"]:
        print(key, result[key]["passed"], result[key]["mean"])


if __name__ == "__main__":
    main()
