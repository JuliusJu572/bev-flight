"""Factorial Zürich experiment. Change only cruise target inside a matched set.

Each of the twelve predeclared routes is run at 8, 12 and 20 m/s. Test the
road preference against a second set without it. Negative ablations are
held to the same criterion and never counted as additional missions.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from dataclasses import replace
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from build_gallery import LABELS, web_previews
from score_zurich import score

from bevflight.airframe import vehicle_limits, within_limits
from bevflight.gallery import GALLERY, SPEEDS
from bevflight.mission import footprint_distance
from bevflight.model import Land
from bevflight.report import dumps, payload, write_player
from bevflight.route_io import encode_route
from bevflight.zurich_cli import atlas_replay, load_profile, options, panorama
from bevflight.zurich_flights import fly

TRACKS = {
    "road": ("boulevard", "arc", "avenue", "embankment"),
    "corridor": ("bend", "fork", "meander", "canal"),
    "fixed": ("grove", "ring", "spine", "terrace"),
}
GROUPS = {key: group for group, keys in TRACKS.items() for key in keys}


def trials():
    for name, group in GROUPS.items():
        for mode in ("main", "no_follow") if group == "road" else ("main",):
            for speed in SPEEDS:
                route = replace(GALLERY[name], speed=speed, timeout=210.0)
                yield f"{name}-{int(speed)}-{mode}", (group, name, mode, route)


def manifest():
    return {
        trial: dict(group=group, key=name, mode=mode, seed=7, task=encode_route(route))
        for trial, (group, name, mode, route) in trials()
    }


def reference_chord(scene, route, group):
    if group == "fixed":
        return None
    distance = footprint_distance(
        scene.semantic == (Land.ROAD if group == "road" else Land.WATER), scene.grid.cell
    )
    x, y = np.array(
        [scene.grid.index(*p[:2]) for p in np.linspace(route.start, route.end, 1000)]
    ).T
    return float((distance[y, x] <= 20.0).mean())


def match(record, spec, a):
    return (
        record["task"] == spec
        and record["row"]["profile"] == a.profile
        and record.get("timing", "express") == a.timing
    )


def measure(a):
    net = load_profile(a)
    a.cache.mkdir(exist_ok=True, parents=True)
    tests = manifest()
    for trial, (group, name, mode, route) in trials():
        if a.only and name not in a.only and trial not in a.only:
            continue
        started = perf_counter()
        record = a.cache / (trial + ".json")
        file = a.cache / (trial + ".json.gz")
        if a.resume and record.is_file() and (mode != "main" or file.is_file()):
            value = json.loads(record.read_text())
            if match(value, tests[trial], a):
                continue
        run = fly(
            a.root,
            net,
            name,
            mode,
            route=route,
            seed=7,
            viewer=mode == "main",
            express_links=a.timing != "lattice",
            carry_cruise=a.timing in ("carry", "approach"),
            terminal_view=a.timing == "approach",
        )
        row = score(run, group, route)
        m = run.metrics()
        row.update(
            trial=trial,
            variant=mode,
            profile=a.profile,
            device=net.device,
            avg_horizontal_mps=round(
                float(
                    np.linalg.norm(
                        np.diff([t.state.position[:2] for t in run.ticks], axis=0), axis=1
                    ).sum()
                    / max(1.0e-9, m["time_s"])
                ),
                6,
            ),
            speed_variation_mps=round(m["speed_variation_mps"], 6),
            chord_share=reference_chord(run.scene, route, group),
        )
        for k in ("forward", "left", "up"):
            for field in ("speed_error", "accel", "jerk"):
                column = f"{field}_{k}_rms"
                row[column] = round(m[column], 6)
        if mode == "main":
            data = payload(run, "v" + str(int(route.speed)))
            with gzip.open(file, "wt", compresslevel=3, encoding="utf8") as out:
                out.write(dumps(data, compact=True))
        rec = dict(task=tests[trial], row=row, timing=a.timing)
        record.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
        print(
            trial,
            row["status"],
            "mission",
            row["pass_mission"],
            "safe",
            row["safe"],
            "t",
            row["time_s"],
            "replan",
            row["replans"],
            "turns",
            row["yaw_reversals_10deg"],
            "corridor",
            row["within_20m_water"] or row["within_20m_road"],
            "wall",
            round(perf_counter() - started, 1),
            flush=True,
        )


def pack(a):
    rows = []
    for trial, spec in manifest().items():
        record = json.loads((a.cache / (trial + ".json")).read_text())
        if not match(record, spec, a):
            raise ValueError(f"incompatible sample {trial}")
        rows.append(record["row"])
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if a.web:
        for key in GROUPS:
            items = []
            for speed in SPEEDS:
                path = a.cache / f"{key}-{int(speed)}-main.json.gz"
                with gzip.open(path, "rt", encoding="utf8") as f:
                    item = json.load(f)
                if item["scene"] != key or item["metrics"]["cruise_target_mps"] != speed:
                    raise ValueError(f"unexpected flight in {path}")
                item["display_title"] = LABELS[key]["title"][::-1]
                items.append(web_previews(item))
            tile = GALLERY[key].tile
            display = atlas_replay(tile, items) if a.atlas else panorama(a.root, tile, items)
            write_player(
                a.web / f"speed-{key}.html", display, "zh", share_city="atlas" if a.atlas else True
            )


def verify(rows):
    expected = dict(trials())
    if Counter(row["trial"] for row in rows) != Counter(expected.keys()):
        raise ValueError("expected 36 matched flights plus 12 road ablations")
    if len({r["profile"] for r in rows}) != 1:
        raise ValueError("mixed perception profiles")
    outcomes = {}
    unsafe = []
    for r in rows:
        trial = r["trial"]
        group, name, mode, q = expected[trial]
        if (group, name, mode, q.tile, q.speed) != (
            r["group"],
            r["case"],
            r["variant"],
            r["tile"],
            float(r["cruise_target_mps"]),
        ):
            raise ValueError(f"mismatched experiment {trial}")

        def num(k, row=r):
            v = float(row[k])
            if not isfinite(v):
                raise ValueError(f"invalid value for {k}")
            return v

        limits = vehicle_limits(q.band, q.speed)
        safe = (
            within_limits(r, limits)
            and int(r["safe"]) == int(r["collision_free"]) == 1
            and num("seam_max_jump") < 1e-4
            and num("min_gap_m") > 0
            and num("band_m") == 5
            and num("hard_offset_m") == 0
            and num("min_z_m") >= q.band[0] - 0.100001
            and num("peak_z_m") <= q.band[1] + 0.100001
            and r["status"] not in ("outside", "zone_violation", "collision")
        )
        if not safe:
            unsafe.append(trial)
        passed = (
            safe
            and r["status"] == "arrived"
            and num("time_s") <= q.timeout + 1.0e-6
            and num("goal_error_m") <= 1.750001
            and num("final_speed_mps") <= 0.650001
        )
        if group in ("road", "corridor"):
            share = num("within_20m_road" if group == "road" else "within_20m_water")
            if (
                not 0 <= num("within_10m_corridor") <= share <= 1
                or not 0 <= num("chord_share") <= 1
            ):
                raise ValueError(f"invalid corridor share {trial}")
            passed &= share >= 0.8
        outcomes[trial] = bool(passed and int(r["pass_mission"]) == 1)
    main = [r for r in rows if r["variant"] == "main"]

    def tally(items):
        failed = [r["trial"] for r in items if not outcomes[r["trial"]]]
        keys = (
            "time_s",
            "avg_horizontal_mps",
            "horizontal_peak_mps",
            "replans",
            "proposals",
            "yaw_travel_deg",
            "yaw_reversals_10deg",
            "speed_reversals",
            "cruise_share",
            "comfort_rms",
            "within_20m_water",
            "within_20m_road",
        )
        means = {}
        for k in keys:
            data = [float(r[k]) for r in items if r[k] not in ("", None)]
            if data:
                means[k] = round(mean(data), 5)
        return dict(
            total=len(items),
            passed=len(items) - len(failed),
            failed=failed,
            arrivals=sum(r["status"] == "arrived" for r in items),
            means=means,
        )

    by_group = {g: tally([r for r in main if r["group"] == g]) for g in TRACKS}
    by_speed = {
        str(int(v)): tally([r for r in main if float(r["cruise_target_mps"]) == v]) for v in SPEEDS
    }
    cross = {
        g: {
            str(int(v)): tally(
                [r for r in main if r["group"] == g and float(r["cruise_target_mps"]) == v]
            )
            for v in SPEEDS
        }
        for g in TRACKS
    }
    return dict(
        accepted=not unsafe
        and all(q["passed"] / q["total"] > 0.9 for q in [*by_group.values(), *by_speed.values()]),
        profile=rows[0]["profile"],
        overall=tally(main),
        unsafe=unsafe,
        contacts=[r["trial"] for r in rows if not int(r["collision_free"])],
        by_group=by_group,
        by_speed=by_speed,
        matrix=cross,
        road_without_preference=tally([r for r in rows if r["variant"] == "no_follow"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--cache", type=Path, default=Path("runs/speed-study"))
    p.add_argument("--out", type=Path, default=Path("runs/speed-study.csv"))
    p.add_argument("--atlas", action="store_true", help="use the shared ../atlas next to --web")
    p.add_argument("--web", type=Path, help="gallery directory for twelve three-way replays")
    p.add_argument("--manifest", type=Path, help="write missions and exit before loading a model")
    p.add_argument("--only", nargs="+")
    p.add_argument(
        "--timing",
        choices=("lattice", "express", "carry", "approach"),
        default="approach",
        help="A* only, checked sightlines, matched cruise timing, or occlusion-aware approach",
    )
    p.add_argument(
        "--resume", action="store_true", help="reuse own measurements for this same code revision"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--pack", action="store_true")
    a = p.parse_args()
    if a.manifest:
        a.manifest.parent.mkdir(exist_ok=True, parents=True)
        a.manifest.write_text(json.dumps(manifest(), sort_keys=True, indent=2) + "\n")
        return
    if not a.check:
        if not a.pack:
            if a.only and set(a.only) - set(GROUPS) - set(dict(trials())):
                p.error("unknown route or trial")
            measure(a)
            if a.only:
                return
        a.out.parent.mkdir(exist_ok=True, parents=True)
        pack(a)
    with a.out.open(newline="") as stream:
        report = verify(list(csv.DictReader(stream)))
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["overall"], "unsafe", report["unsafe"])
    if not report["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
