"""Render real Zürich mesh, model inputs and the executed 10 Hz route.

All views are produced from a fresh simulation. No reference labels are
passed to the pilot. A declared no-fly footprint is available before launch.
The optional comparison file reports differences from recorded releases,
since a different GPU or rasterizer can change the closed loop.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from admit_routes import inspect
from extended_audit import recompute
from extended_trial import (
    ROOT,
    SURVEY,
    area,
    make_net,
    panel,
    parse_route,
    passed,
    read,
    roots,
    run_case,
    save_ticks,
    score,
    verify_lock,
)
from servo_trial import OUT, fly, track_error

from bevflight.report import dumps, payload, write_player, write_tables
from bevflight.zurich_cli import panorama

PLANS = {
    "standard": ("Original price", "原代价"),
    "heading": ("Heading price", "转向计价"),
    "local": ("This flight only", "仅本次观测"),
    "aerial": ("Orthophoto", "外部航片"),
}
TIMING = {
    "original": ("Original tracking", "原跟踪器"),
    "interval": ("Interval tracking", "周期前馈"),
    "glide": ("Retimed", "局部调速"),
}


def method(name):
    parts = name.split("-")
    timing, source = (
        ("original", name) if len(parts) == 1 else parts if len(parts) == 2 else ("", "")
    )
    if (
        timing not in TIMING
        or source not in PLANS
        or (source == "standard" and timing != "original")
    ):
        raise ValueError("unknown control/source " + name)
    return timing, source


def compare(source, key, timing, row):
    summary = (
        SURVEY / (source + ".json")
        if timing == "original"
        else OUT / (timing + "-" + source + ".json")
    )
    if not summary.is_file():
        return dict(available=False)
    base = read(summary)["cases"][key]
    return dict(
        available=True,
        matched_telemetry=row["trace_sha256"] == base["trace_sha256"],
        status=base["status"],
        replans=base["replans"],
        time_delta_s=round(row["time_s"] - base["time_s"], 3),
        distance_delta_m=round(row["distance_m"] - base["distance_m"], 4),
    )


def render(a):
    tasks = verify_lock()
    if a.case not in tasks:
        raise KeyError("unknown challenge route")
    spec = deepcopy(tasks[a.case])
    root = getattr(a, area(spec["task"]["tile"]))
    a.out.mkdir(exist_ok=True, parents=True)
    if not (root / spec["task"]["tile"].removesuffix("+2") / "tile.json").exists():
        raise FileNotFoundError(f"extract the selected regional archive to {root}")
    if not a.arms or len(set(a.arms)) != len(a.arms):
        raise ValueError("select distinct arms")
    info = dict(
        case=a.case,
        departure=inspect(root, a.case, spec),
        from_rest=a.from_rest,
        runs={},
        submitted=deepcopy(spec["task"]),
    )
    if a.from_rest:
        spec["task"]["launch"]["speed_mps"] = 0.0
        info["retry"] = inspect(root, a.case, spec)
    decision = info.get("retry", info["departure"])
    if decision["certificate"]:
        info.update(status="declined", passed=False)
        (a.out / "challenge.json").write_text(dumps(info) + "\n")
        print("Declined moving start. Not completed.", dumps(decision["certificate"]))
        return 2
    route, _ = parse_route(spec["task"])
    net = make_net("fp8fit")
    films = []
    for name in a.arms:
        timing, source = method(name)
        if a.case not in panel(tasks, source):
            raise ValueError("aerial/local apply only to follow tasks")
        if timing == "original":
            run = run_case(root, net, a.case, spec, source, viewer=not a.tables_only)
        else:
            run = fly(root, net, a.case, spec, source, timing, viewer=not a.tables_only)
        folder = a.out / name
        write_tables(folder, run)
        file = folder / "telemetry.npz"
        row = score(run, spec["criterion"], route)
        row.update(
            trace_sha256=save_ticks(run, file),
            controller=timing,
            prior=source,
            chart_digest=run.chart_digest,
        )
        row["tracking"] = track_error(file)
        row["audit"] = recompute(root, spec, row, file)
        row["release"] = compare(source, a.case, timing, row) if not a.from_rest else None
        if a.strict and (not row["release"] or not row["release"].get("matched_telemetry")):
            raise ValueError("fresh telemetry differs from release " + name)
        info["runs"][name] = row
        if not a.tables_only:
            film = payload(run, name)
            film["display_title"] = [
                f"{p} · {q}" for p, q in zip(PLANS[source], TIMING[timing], strict=True)
            ]
            if a.from_rest:
                film["display_title"] = [
                    film["display_title"][0] + " / restart from rest",
                    film["display_title"][1] + " / 静止重试",
                ]
            films.append(film)
        print(
            name,
            row["status"],
            row["pass_mission"],
            row["safe"],
            row["replans"],
            row["time_s"],
            row["tracking"],
            row["release"],
            flush=True,
        )
        del run
    if films:
        write_player(a.out / "replay.html", panorama(root, route.tile, films), a.lang)
    info.update(status="evaluated", passed=all(passed(v) for v in info["runs"].values()))
    (a.out / "challenge.json").write_text(dumps(info) + "\n")
    print(a.out / ("replay.html" if films else "challenge.json"))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roots(parser)
    parser.add_argument("--case", required=True)
    parser.add_argument("--arms", nargs="+", default=["heading", "interval-heading"])
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/route-replay")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument(
        "--strict", action="store_true", help="require identical archived telemetry"
    )
    parser.add_argument(
        "--from-rest",
        action="store_true",
        help="different initial velocity, separate score outside the panel",
    )
    raise SystemExit(render(parser.parse_args()))


if __name__ == "__main__":
    main()
