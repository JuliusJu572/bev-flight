"""Build a bilingual replay index and audit LV95 endpoint uniqueness.

Replays are different from the timed challenge. The latter repeats launch
conditions on purpose. Here a comparison within a replay is never counted as
another mission. Nor is a survey leg endpoint presented as a visual detection.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from math import dist, isfinite
from pathlib import Path

from demo_labels import GROUPS, labels

from bevflight.gallery import FAMILIES, FAMILY, GALLERY, expected_status, projected
from bevflight.route_io import encode_route, write_route

BASE = Path(__file__).resolve().parents[1]
VIEWS = {
    "fixed": "risk",
    "roofs": "cost",
    "corridor": "cost",
    "road": "cost",
    "mixed": "cost",
    "relief": "world",
    "patrol": "world",
    "search": "world",
    "closures": "cost",
    "comfort": "world",
}
OVERRIDES = {
    "grove": ("risk", "pov"),
    "crossing": ("seen", "pov"),
    "ring": ("seen", "pov"),
    "lakeside": ("risk", "pov"),
    "stadium": ("world", "target"),
    "zurich": ("world", "target"),
    "skyline": ("seen", "sem"),
    "facades": ("seen", "depth"),
    "forest": ("seen", "rgb"),
    "negative": ("world", "target"),
    "courtyard": ("cost", "pov"),
    "island": ("seen", "pov"),
    "weave": ("risk", "pov"),
    "join": ("risk", "pov"),
}


def spacing(items):
    distance, first, second = min(
        (dist(a, b), ka, kb) for (ka, a), (kb, b) in combinations(items.items(), 2)
    )
    return dict(distance_m=round(distance, 3), first=first, second=second)


def measured(name, spec, entry):
    route = GALLERY[name]
    if spec["route"] != encode_route(route) or spec["group"] != FAMILY[name]:
        raise ValueError(f"route changed since {name} was flown")
    variants = spec["variants"]
    primary = next(iter(variants.values()))
    result = primary["assessment"]
    t = result["time_s"]
    track = spec["track"]
    if (
        track[0][1:] != list(route.start)
        or any(len(p) != 4 or not all(map(isfinite, p)) for p in track)
        or abs(track[-1][0] - t) > 0.01
        or result["case"] != name
        or result["tile"] != route.tile
        or result["band_m"] != 5
        or result["hard_offset_m"] != 0
    ):
        raise ValueError(f"invalid trace for {name}")
    # A refusal may have no motion. Visual searches must satisfy the lock,
    # held position and independent 10 m target test, irrespective of scan end.
    expected = expected_status(name)
    passed = bool(
        result["pass_mission"]
        and result["safe"]
        and result["seam_max_jump"] < 1.0e-4
        and result["collision_free"]
        and result["status"] == expected
        and t <= route.timeout + 1e-6
    )
    if expected == "arrived":
        passed &= result["goal_error_m"] <= 1.750001 and result["final_speed_mps"] <= 0.650001
    if FAMILY[name] == "search":
        passed &= result["target_error_m"] <= 10.0
    actual = track[-1][1:]
    entry.update(
        flown=actual,
        passed=passed,
        status=result["status"],
        length_m=round(result["distance_m"], 1),
        seconds=t,
        band_s=result["time_in_band_s"],
        contact=not result["collision_free"],
        replans=result["replans"],
        proposals=result["proposals"],
        peak=result["horizontal_peak_mps"],
        yaw=result["yaw_travel_deg"],
        turns=result["yaw_reversals_10deg"],
        fit=result["within_20m_water"]
        if result["within_20m_water"] is not None
        else result["within_20m_road"],
        variants=list(variants),
    )
    audit = dict(
        group=FAMILY[name],
        tile=route.tile,
        start_lv95=projected(route.tile, route.start),
        request_lv95=projected(route.tile, route.end),
        request_kind="last_survey_fix" if route.search else "destination",
        final_lv95=projected(route.tile, actual),
        local_z_m=[route.start[2], route.end[2], actual[2]],
        expected=expected,
        passed=passed,
        by_210_s=passed and t <= 210.000001,
        status=result["status"],
        seconds=t,
        cruise_mps=route.speed,
        horizontal_peak_mps=result["horizontal_peak_mps"],
        replans=result["replans"],
        distance_m=result["distance_m"],
        target_error_m=result["target_error_m"],
        risk_band_s=result["time_in_band_s"],
        collision_free=bool(result["collision_free"]),
        within_limits=bool(result["safe"] and result["seam_max_jump"] < 1e-4),
        paired_runs=list(variants)[1:],
        model=spec["profile"],
    )
    entry["track"] = [[round(x, 1) for x in p[1:]] for p in track]
    entry["at"] = round(min(36, t * 0.26), 1)
    if route.search and expected == "arrived":
        locks = [s for s, reason in primary["reasons"] if reason == "target confirmed"]
        entry["at"] = max(0, round((locks[0] if locks else t * 0.75) - 6, 1))
    if name == "courtyard":
        entry["at"] = 0
    return audit


def catalog(records):
    items = labels()
    requested = {}
    flown = {}
    rows = {}
    if records is not None and set(records) != set(GALLERY):
        raise ValueError("every gallery route needs exactly one primary trace")
    for name, r in GALLERY.items():
        entry = items[name]
        view, feed = OVERRIDES.get(name, (VIEWS.get(FAMILY[name], "seen"), "pov"))
        entry.update(
            view=view,
            feed=feed,
            tile=r.tile,
            start=r.start,
            end=r.end,
            via=r.via,
            search=r.search,
            roofs=r.roofs,
            boxes=r.boxes,
            speed=r.speed,
            band=r.band,
            at=0,
        )
        requested[name + ".start"] = projected(r.tile, r.start)
        requested[name + ".request"] = projected(r.tile, r.end)
        if records is not None:
            row = measured(name, records[name], entry)
            rows[name] = row
            if row["status"] == "arrived":
                flown[name + ".start"] = row["start_lv95"]
                flown[name + ".stop"] = row["final_lv95"]
    planned = spacing(requested)
    if planned["distance_m"] < 30:
        raise ValueError(f"duplicate or close spatial requests {planned}")
    audit = dict(
        crs="EPSG:2056",
        comparison="All pairs of horizontal start and end positions across all five tiles",
        unique_requested_xy=len(set(requested.values())),
        closest_requests=planned,
        families={k: len(v) for k, v in FAMILIES.items()},
        routes=len(items),
    )
    if rows:
        stops = spacing(flown)
        if stops["distance_m"] < 25:
            raise ValueError(f"repeated start or actual arrival {stops}")

        def tally(group):
            return dict(
                passed=sum(r["passed"] for r in group),
                total=len(group),
                by_210_s=sum(r["by_210_s"] for r in group),
            )

        positive = [r for r in rows.values() if r["expected"] == "arrived"]
        audit.update(
            closest_flown=stops,
            completed=tally(positive),
            controls=tally([r for r in rows.values() if r["expected"] != "arrived"]),
            by_group={k: tally([rows[r] for r in names]) for k, names in FAMILIES.items()},
            comparison_runs=sum(len(r["paired_runs"]) for r in rows.values()),
            contacts=[k for k, r in rows.items() if not r["collision_free"]],
            failed=[k for k, r in rows.items() if not r["passed"]],
            limit_flags=[k for k, r in rows.items() if not r["within_limits"]],
            tasks=rows,
        )
    return dict(groups=GROUPS, items=items), audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reports", type=Path, default=BASE / "reports")
    cli.add_argument("--out", type=Path, default=BASE / "docs" / "gallery-data.js")
    cli.add_argument("--audit", type=Path)
    cli.add_argument("--requests-only", action="store_true")
    a = cli.parse_args()
    records = None
    if not a.requests_only:
        records = json.loads((a.reports / "gallery.json").read_text())
    data, audit = catalog(records)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    for name, route in GALLERY.items():
        write_route(a.out.parent / "missions" / f"{name}.json", route)
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    a.out.write_text(
        "// Generated by tools/build_catalog.py\nwindow.GALLERY=" + body + ";\n",
        encoding="utf8",
    )
    path = a.audit or a.reports / "demo-catalog.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in audit.items() if k not in ("tasks", "by_group")})


if __name__ == "__main__":
    main()
