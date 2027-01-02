"""Measure the value of a mapping patrol with closed-loop corridor flights.

Follow the same 24 routes in each published panel, including failures. The
gains over onboard-only flight have to be weighed against the full prior
patrol cost. No action, planned route or altitude is transferred.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from district_study import digest as fingerprint
from district_study import passed, summarize
from score_zurich import score
from sweep_flights import BASE, MODELS, ROOT, digest, read, settings, source, tiles
from sweep_forecast import AREAS, DEFAULT, choose, variant

from bevflight.airframe import vehicle_limits
from bevflight.governor import fly_limited
from bevflight.report import dumps, payload
from bevflight.route_io import parse_route
from bevflight.vision.chart import link_costs
from bevflight.vision.swath_map import MODES, SurveyMap
from bevflight.vision.urban import Networks

ARMS = ("cells", "local", *MODES)
PRICE = {"district": 19.0, "expansion": 5.0}


def load(panel):
    name = "district-tasks" if panel == "district" else "expansion/tasks"
    tasks = read(ROOT / "reports" / (name + ".json"))["tasks"]
    group = {k: r for k, r in tasks.items() if r["group"] in {"road", "river"}}
    if len(group) != 24 or set(tiles(panel)) != {r["task"]["tile"] for r in group.values()}:
        raise ValueError("incomplete follow panel")
    return group


def document(panel, mode, tasks, folder):
    prior = SurveyMap(folder / panel / mode) if mode in MODES else None
    if prior and (
        prior.meta["panel"] != panel
        or prior.meta["mode"] != mode
        or set(prior.meta["tiles"]) != set(tiles(panel))
    ):
        raise ValueError("wrong map set")
    spec = dict(
        arm=mode,
        panel=panel,
        tasks=fingerprint(tasks),
        profile="lite",
        weights={p.name: digest(p) for p in sorted(MODELS.glob("*.onnx"))},
        link_price=PRICE[panel],
        link_turn=0.0,
        guide=mode != "cells",
        chart_sha=prior.digest if prior else None,
        terminal_view=True,
    )
    return prior, spec


def one(a, net, name, spec, arm, prior, design, folder):
    route, launch = parse_route(spec["task"])
    limits = vehicle_limits(route.band, route.speed)
    start = perf_counter()
    with link_costs(design["link_price"], design["link_turn"]):
        run = fly_limited(
            source(a, route.tile),
            net,
            name,
            ceiling=limits.cruise,
            route=route,
            launch=launch,
            chart=prior,
            corridor_guide=design["guide"],
            seed=spec["seed"],
            perturb=spec["perturb"],
            viewer=True,
        )
    if (
        run.chart_digest != design["chart_sha"]
        or bool(run.corridor_guide) != design["guide"]
        or run.scene.limits.cruise != limits.cruise
    ):
        raise ValueError("wrong flight configuration")
    row = score(run, spec["criterion"], route)
    row.update(
        task_sha=fingerprint(spec),
        settings_sha=fingerprint(design),
        wall_s=round(perf_counter() - start, 3),
        legs=None,
        end=list(run.ticks[-1].state.position),
        arm=arm,
        chart=run.chart_digest,
    )
    with gzip.open(folder / (name + ".json.gz"), "wt", compresslevel=2, encoding="utf8") as f:
        f.write(dumps(payload(run), compact=True))
    (folder / (name + ".json")).write_text(dumps(row) + "\n")
    return row


def mean_share(sub):
    return float(
        np.mean(
            [r["within_20m_road"] if r["group"] == "road" else r["within_20m_water"] for r in sub]
        )
    )


def evaluate(tasks, design, rows):
    result = summarize(tasks, rows)
    for name, r in rows.items():
        if (
            r["settings_sha"] != fingerprint(design)
            or r["arm"] != design["arm"]
            or r["chart"] != design["chart_sha"]
            or r["task_sha"] != fingerprint(tasks[name])
        ):
            raise ValueError("record mismatch " + name)
    if result["unsafe"]:
        raise ValueError("safety issue " + str(result["unsafe"]))
    result.update(
        mean_in_band={
            k: mean_share([r for name, r in rows.items() if tasks[name]["group"] == k])
            for k in ("road", "river")
        },
        replans=sum(x["replans"] for x in rows.values()),
        distance_m=sum(x["distance_m"] for x in rows.values()),
        elapsed_s=sum(x["time_s"] for x in rows.values()),
        worst_jerk=max(x["peak_jerk_mps3"] for x in rows.values()),
        median_comfort=float(np.median([r["comfort_rms"] for r in rows.values()])),
    )
    if design["panel"] == "district" and design["arm"] == "cells":
        original = read(ROOT / "reports/districts/view-onboard.json")["cases"]
        for key, row in rows.items():
            if any(
                row[m] != original[key][m]
                for m in (
                    "status",
                    "replans",
                    "time_s",
                    "distance_m",
                    "yaw_travel_deg",
                    "within_20m_road",
                    "within_20m_water",
                )
            ):
                raise ValueError("onboard control did not reproduce existing rollout " + key)
    return result


def run(a, tasks, net, arm):
    prior, design = document(a.panel, arm, tasks, a.forecasts)
    out = a.out / a.panel / (arm + ".json")
    if a.check:
        report = read(out)
        rows = report["cases"]
    else:
        storage = a.cache / a.panel / arm
        storage.mkdir(exist_ok=True, parents=True)
        rows = {}
        for name, spec in tasks.items():
            log = storage / (name + ".json")
            if a.resume and log.is_file() and log.with_suffix(".json.gz").is_file():
                r = read(log)
                if r["settings_sha"] != fingerprint(design):
                    raise ValueError("expired rollout " + name)
            else:
                r = one(a, net, name, spec, arm, prior, design, storage)
            rows[name] = r
            print(
                a.panel,
                arm,
                len(rows),
                name,
                r["status"],
                int(passed(r)),
                mean_share([r]),
                r["replans"],
                r["wall_s"],
                flush=True,
            )
    result = evaluate(tasks, design, rows)
    summary = dict(settings=design, cases=rows, summary=result)
    if not a.check:
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_text(dumps(summary) + "\n")
    if read(out) != summary:
        raise ValueError("score mismatch")
    print(arm, result["passed"], result["mean_in_band"], result["failed"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--out", type=Path, default=BASE / "flights")
    p.add_argument("--forecasts", type=Path, default=DEFAULT)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/sweep-flights")
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    variant(p)
    a = p.parse_args()
    if choose(a) != Path():
        if a.out == BASE / "flights":
            a.out = BASE / choose(a) / "flights"
        a.cache = a.cache / choose(a)
        a.forecasts = a.forecasts / choose(a)
        if a.arms == ARMS:
            a.arms = MODES
        if not set(a.arms) <= set(MODES):
            p.error("reuse the two onboard baselines, which have no patrol input")
    if a.panel not in AREAS:
        p.error("select a corridor evaluation panel")
    tasks = load(a.panel)
    net = None if a.check else Networks(MODELS)
    for arm in a.arms:
        run(a, tasks, net, arm)


if __name__ == "__main__":
    main()
