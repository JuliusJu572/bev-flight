"""Run the frozen district matrix. A camera policy sees no reference surface."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from district_tasks import GROUPS, verify
from score_zurich import score

from bevflight.report import dumps, payload
from bevflight.route_io import parse_route
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import fly


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def passed(r):
    return (
        r["status"] == "arrived"
        and r["pass_mission"] == 1
        and r["safe"] == 1
        and r["collision_free"] == 1
        and r["min_gap_m"] > 0
        and r["seam_max_jump"] <= 1.0e-4
    )


def summarize(tasks, rows):
    if set(tasks) != set(rows):
        raise ValueError("route inventory mismatch")
    stats = dict(
        total=len(rows),
        passed=0,
        arrivals=0,
        unsafe=[],
        failed=[],
        groups={},
        speeds={},
        weather={},
    )
    for name, spec in tasks.items():
        route, launch = parse_route(spec["task"])
        r = rows[name]
        if (
            r["case"] != name
            or r["group"] != spec["criterion"]
            or r["tile"] != route.tile
            or r["task_sha"] != digest(spec)
            or r["cruise_target_mps"] != route.speed
            or r["hard_offset_m"]
            or r["band_m"] != 5.0
        ):
            raise ValueError("unmatched task or settings: " + name)
        if (
            r["safe"] != 1
            or r["collision_free"] != 1
            or r["min_gap_m"] <= 0
            or r["seam_max_jump"] > 1.0e-4
        ):
            stats["unsafe"].append(name)
        if r["group"] in ("corridor", "road"):
            share = r["within_20m_road" if r["group"] == "road" else "within_20m_water"]
            if r["pass_mission"] and share < 0.8:
                raise ValueError("invalid corridor score")
        if (
            r["group"] == "fixed"
            and r["pass_mission"]
            and (
                abs(r["peak_z_m"] - route.start[2]) > 0.1
                or abs(r["min_z_m"] - route.start[2]) > 0.1
            )
        ):
            raise ValueError("altitude changed during a fixed-altitude mission")
        if r["group"] == "patrol" and r["pass_mission"] and r["legs"] != len(route.via):
            raise ValueError("skipped waypoint")
        if r["group"] in ("closures", "roofs") and r["fence_cells_on_chord"] <= 0:
            raise ValueError("empty restriction test")
        result = passed(r)
        stats["passed"] += int(result)
        stats["arrivals"] += int(r["status"] == "arrived")
        if not result:
            stats["failed"].append(name)
        for index, key in [
            ("groups", spec["group"]),
            ("speeds", str(int(route.speed))),
            ("weather", "perturbed" if spec["perturb"] else "clean"),
        ]:
            s = stats[index].setdefault(key, dict(total=0, passed=0))
            s["total"] += 1
            s["passed"] += int(result)
    stats["outcomes"] = dict(Counter(v["status"] for v in rows.values()))
    stats["flown_km"] = round(sum(v["distance_m"] for v in rows.values()) / 1000, 4)
    stats["max_map_bytes"] = max(v["map_bytes"] for v in rows.values())
    stats["accepted"] = not stats["unsafe"] and all(
        s["passed"] / s["total"] > 0.90 for s in stats["groups"].values()
    )
    return stats


def flight(maps, net, name, spec, cache, stamp, a):
    route, launch = parse_route(spec["task"])
    start = perf_counter()
    from bevflight.vision.chart import link_costs

    with link_costs(a.link_price, a.link_turn, oblique=getattr(a, "oblique_guide", False)):
        run = fly(
            maps,
            net,
            name,
            route=route,
            launch=launch,
            viewer=bool(cache),
            perturb=spec["perturb"],
            seed=spec["seed"],
            chart=a.chart,
            inspector=a.inspector,
            corridor_guide=a.corridor_guide,
            express_links=not a.lattice,
            terminal_view=not a.previous_approach,
        )
    elapsed = perf_counter() - start
    row = score(run, spec["criterion"], route)
    row.update(
        task_sha=digest(spec),
        settings_sha=stamp,
        wall_s=round(elapsed, 3),
        legs=run.search.leg if route.via else None,
        end=list(run.ticks[-1].state.position),
    )
    if cache:
        with gzip.open(cache / (name + ".json.gz"), "wt", compresslevel=2, encoding="utf8") as out:
            out.write(dumps(payload(run), compact=True))
        (cache / (name + ".json")).write_text(dumps(row) + "\n")
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    options(cli)
    cli.set_defaults(profile="lite")
    cli.add_argument("--manifest", type=Path, default=Path("reports/district-tasks.json"))
    cli.add_argument("--map-root", type=Path)
    cli.add_argument("--out", type=Path, default=Path("runs/districts.json"))
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--chart", type=Path)
    cli.add_argument("--inspect", type=Path, help="optional oblique RGB verifier for follow tasks")
    cli.add_argument("--corridor-guide", action="store_true")
    cli.add_argument(
        "--oblique-guide", action="store_true", help="use the onboard oblique camera preset"
    )
    cli.add_argument(
        "--previous-approach",
        action="store_true",
        help="disable near-side inspection for comparison",
    )
    cli.add_argument("--lattice", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--only", nargs="+")
    cli.add_argument("--check", action="store_true")
    cli.add_argument(
        "--link-price",
        type=float,
        default=19.0,
        help="maximum 2-D gap surcharge per metre (try 5 for a softer guide)",
    )
    cli.add_argument(
        "--link-turn",
        type=float,
        default=0.0,
        help="optional 2-D intent turn cost in metres per squared 45-degree turn",
    )
    a = cli.parse_args()
    if a.oblique_guide:
        if a.chart or a.inspect:
            cli.error("the oblique guide includes its own verifier and no chart")
        a.corridor_guide = True
        a.inspect = a.root / "inspection-context/surface.onnx"
    data = json.loads(a.manifest.read_text())
    tasks = data["tasks"]
    for k, v in verify(tasks).items():
        if data[k] != v:
            raise ValueError("invalid extent")
    if a.only:
        unknown = set(a.only) - tasks.keys() - GROUPS.keys()
        if unknown:
            raise ValueError(f"unknown tasks {unknown}")
        tasks = {k: v for k, v in tasks.items() if k in a.only or v["group"] in a.only}
    if a.check:
        study = json.loads(a.out.read_text())
        if study["manifest_sha"] != digest(data):
            raise ValueError("manifest changed")
        if any(r["settings_sha"] != digest(study["settings"]) for r in study["cases"].values()):
            raise ValueError("mixed settings")
        stats = summarize(tasks, study["cases"])
        if stats != study["summary"]:
            raise ValueError("district summary disagrees with scores")
        print(stats)
        return
    net = load_profile(a)
    settings = dict(
        profile=a.profile,
        device=net.device,
        half=a.half,
        pack=a.deploy.name if a.deploy else None,
        coreml=a.coreml,
        ort_threads=a.ort_threads,
    )
    a.inspector = None
    if a.inspect:
        from bevflight.vision.inspection import Inspector

        a.inspector = Inspector(a.inspect)
        settings.update(inspector_sha=hashlib.sha256(a.inspect.read_bytes()).hexdigest())
    if a.fusion:
        settings["fusion_sha"] = hashlib.sha256(a.fusion.read_bytes()).hexdigest()
    if a.chart:
        settings.update(
            chart_sha=hashlib.sha256((a.chart / "tiles.json").read_bytes()).hexdigest()
        )
    settings.update(
        corridor_guide=bool(a.corridor_guide or a.chart),
        express_links=not a.lattice,
        carry_cruise=not a.lattice,
    )
    if not a.previous_approach:
        settings["terminal_view"] = True
    if (a.link_price, a.link_turn) != (19.0, 0.0):
        if not (a.corridor_guide or a.chart):
            cli.error("link costs require --chart or --corridor-guide")
        settings.update(link_price=a.link_price, link_turn=a.link_turn)
    if a.oblique_guide:
        settings["oblique_guide"] = True
    if a.fast_texture:
        settings["fast_texture"] = True
    if a.reuse_scan:
        settings["reuse_scan"] = True
    stamp = digest(settings)
    maps = a.map_root or a.root
    if a.cache:
        a.cache.mkdir(parents=True, exist_ok=True)
    rows = {}
    for i, (name, spec) in enumerate(tasks.items(), 1):
        f = a.cache / (name + ".json") if a.cache else None
        if a.resume and f and f.exists() and f.with_suffix(".json.gz").exists():
            r = json.loads(f.read_text())
            if r["task_sha"] != digest(spec) or r["settings_sha"] != stamp:
                raise ValueError("stale cache")
        else:
            r = flight(maps, net, name, spec, a.cache, stamp, a)
        rows[name] = r
        print(
            f"{i}/{len(tasks)}",
            name,
            r["status"],
            "PASS" if passed(r) else "FAIL",
            r["within_20m_road"] if r["group"] == "road" else r["within_20m_water"],
            "safe",
            r["safe"],
            "m",
            round(r["distance_m"]),
            "calls",
            r["replans"],
            "wall",
            r["wall_s"],
            flush=True,
        )
    stats = summarize(tasks, rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        dumps(dict(manifest_sha=digest(data), settings=settings, cases=rows, summary=stats)) + "\n"
    )
    print(stats)


if __name__ == "__main__":
    main()
