"""A first-pass route test in two regions already used for landmark work.

The primary arms share a single 20 m/s independent mapping survey, a
strict speed governor and four compact ONNX graphs. In each region, each
route has disjoint endpoints from the others. Only the four follow families
may open a map. Repeat measurements are never new independent tasks.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from district_study import digest as fingerprint
from district_study import passed, summarize
from expansion_study import DATA, make_net
from extended_tasks import FOLLOW, INVENTORY, area, describe, roots
from route_survey import PANELS, PRIORS, ROOT, SURVEY
from score_zurich import score
from sweep_flights import digest, read

from bevflight.airframe import vehicle_limits
from bevflight.governor import fly_limited
from bevflight.report import dumps
from bevflight.route_io import parse_route
from bevflight.vision.chart import Chart, link_costs
from bevflight.vision.swath_map import SurveyMap

LOCK = SURVEY / "protocol.json"
WEIGHTS = DATA / "deploy/portable-fp8fit-r1"
ARMS = {
    "standard": ("patrol", False),
    "heading": ("patrol", True),
    "local": ("local", True),
    "aerial": ("aerial", True),
}
STATE = (
    "t",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "yaw",
    "pitch",
    "roll",
    "ax",
    "ay",
    "az",
    "ref_x",
    "ref_y",
    "ref_z",
    "request_vx",
    "request_vy",
    "request_vz",
    "request_yaw_rate",
    "separation",
)
LINK = 5.0


def recipe():
    """Pin inputs that can affect a route. Report-only and CLI tools are separate."""
    code = ROOT / "src/bevflight"
    files = [
        INVENTORY,
        *WEIGHTS.glob("*.onnx"),
        WEIGHTS / "manifest.json",
        DATA / "fusion/fp8fit.onnx",
        DATA / "fusion/manifest.json",
        DATA / "sweeps/relief/prob.onnx",
    ]
    files.extend(
        code / (k + ".py")
        for k in (
            "governor",
            "intent",
            "navigation",
            "trajectory",
            "airframe",
            "comfort",
            "stitch",
            "bezier",
            "planner",
            "geometry",
            "rays",
            "heading",
            "cruise",
            "continuity",
            "costs",
            "model",
            "tracking",
            "mapping",
            "mission",
            "simulation",
            "zurich",
            "zurich_flights",
            "route_io",
            "vision/urban",
            "vision/urban_features",
            "vision/fusion",
            "vision/deployment",
            "vision/chart",
            "vision/swath_map",
            "vision/mosaic",
            "vision/city_renderer",
            "vision/guarded_sweep",
            "vision/line_guard",
        )
    )
    files.extend(
        ROOT / "tools" / (k + ".py")
        for k in (
            "district_tasks",
            "district_study",
            "score_zurich",
            "expansion_study",
            "extended_tasks",
            "extended_trial",
            "route_survey",
            "sweep_forecast",
            "sweep_flights",
            "guard_study",
        )
    )
    files.extend(
        ROOT / "accelerators/rays" / f for f in ("rays.c", "bounds.h", "search.cpp", "texture.c")
    )
    for k, tiles in PANELS.items():
        files.append(SURVEY / (k + "-patrol.json"))
        for folder, cls in ((PRIORS / k / "relief", SurveyMap), (DATA / k, Chart)):
            files.append(folder / "tiles.json")
            prior = cls(folder)
            if sorted(prior.meta["tiles"]) != sorted(tiles):
                raise ValueError("prior does not match area")
            for key in tiles:
                prior.probability(key, (0, 0, 1000, 1000), prior.meta["class_ids"][0])
    return dict(
        condition="New mission pairs, not unseen geography. No route feedback before locking. Prior cue studies used both areas.",
        scoring=">90% in each family and no unsafe flight. Report each first pass without exclusion.",
        map="One guarded 180 m level survey per tile at target 20 m/s. Only six posterior bytes per cell, on follow tasks only.",
        inputs="5 frames. No reference classes. The renderer simulates RGB and bounded range. Explicit bans include no-fly boxes or legally supplied roof footprints.",
        controls="Same strict speed ceiling min(target + 1, airframe). Never use a measured violation as a speed clipping instruction.",
        measures="Zero contacts, physical limits, endpoint, via checks, altitude and exclusions. Follow flights require at least 80% of their 3-D distance within 20 m laterally of mapped features. river denotes any water in these corridor tasks.",
        arms={
            k: dict(source=src, priced=priced, follow_only=k in ("local", "aerial"))
            for k, (src, priced) in ARMS.items()
        },
        fp8="FP8-fit weight storage with FP32 fallback. ONNX single thread, cached projection and native texture statistics.",
        link_price=LINK,
        columns=list(STATE),
        sha256={str(x.relative_to(ROOT)): digest(x) for x in sorted(files)},
    )


def verify_lock():
    lock = read(LOCK)
    if lock["recipe"] != recipe():
        raise ValueError("algorithm or inputs differ from the locked panel")
    doc = read(INVENTORY)
    panel = doc.pop("tasks")
    if doc != describe(panel):
        raise ValueError("task geometry mismatch")
    return panel


def panel(tasks, arm):
    return {
        k: v for k, v in tasks.items() if arm in ("standard", "heading") or v["group"] in FOLLOW
    }


def ceiling(route):
    limits = vehicle_limits(route.band, route.speed)
    return min(limits.cruise, route.speed + 1.0)


def prior_for(spec, arm):
    if spec["group"] not in FOLLOW:
        return None
    folder = area(spec["task"]["tile"])
    src = ARMS[arm][0]
    if src == "local":
        return None
    if src == "patrol":
        return SurveyMap(PRIORS / folder / "relief")
    return DATA / folder


def prior_digest(prior):
    return (
        None if prior is None else (prior if isinstance(prior, SurveyMap) else Chart(prior)).digest
    )


def run_case(root, net, key, spec, arm, viewer=False):
    route, launch = parse_route(spec["task"])
    prior = prior_for(spec, arm)
    guide = spec["group"] in FOLLOW
    with link_costs(LINK, 0.0):
        run = fly_limited(
            root,
            net,
            key,
            ceiling=ceiling(route),
            route=route,
            launch=launch,
            seed=spec["seed"],
            perturb=spec["perturb"],
            viewer=viewer,
            chart=prior,
            corridor_guide=guide,
            price_heading=ARMS[arm][1],
        )
    if run.chart_digest != prior_digest(prior) or bool(run.corridor_guide) != guide:
        raise ValueError("wrong source used")
    return run


def save_ticks(run, path):
    raw = np.array(
        [
            [
                t.time,
                *t.state.position,
                *t.state.velocity,
                t.state.yaw,
                t.state.pitch,
                t.state.roll,
                *t.acceleration,
                *t.reference,
                *t.command,
                t.yaw_rate,
                t.clearance,
            ]
            for t in run.ticks
        ],
        float,
    )
    changes = np.array(
        [
            [r.time, r.plan.expanded, *((r.seam.after) if r.seam else (0.0, 0.0, 0.0))]
            for r in run.revisions
        ],
        float,
    ).reshape(-1, 5)
    budget = np.asarray([[m.time, m.stored_bytes, m.new] for m in run.maps], np.int64).reshape(
        -1, 3
    )
    reasons = np.array([r.reason for r in run.revisions], dtype="U64")
    if raw.shape != (len(run.ticks), len(STATE)):
        raise ValueError("invalid telemetry")
    np.savez_compressed(path, state=raw, plans=changes, reasons=reasons, memory=budget)
    return digest(path)


def record(root, net, key, spec, arm, folder):
    stamp = perf_counter()
    run = run_case(root, net, key, spec, arm)
    elapsed = perf_counter() - stamp
    route, _ = parse_route(spec["task"])
    row = score(run, spec["criterion"], route)
    row.update(
        arm=arm,
        protocol=digest(LOCK),
        task_sha=fingerprint(spec),
        chart=run.chart_digest,
        cap=run.scene.limits.cruise,
        legs=run.search.leg if route.via else None,
        end=list(run.ticks[-1].state.position),
        wall_s=round(elapsed, 4),
        reasons=Counter(r.reason for r in run.revisions),
        trace_sha256=save_ticks(run, folder / (key + ".npz")),
    )
    (folder / (key + ".json")).write_text(dumps(row) + "\n")
    return row


def audit(row, arm, key, spec, folder=None):
    r, _ = parse_route(spec["task"])
    if (
        row["arm"] != arm
        or row["protocol"] != digest(LOCK)
        or row["task_sha"] != fingerprint(spec)
        or row["case"] != key
        or row["chart"] != prior_digest(prior_for(spec, arm))
        or row["cap"] != ceiling(r)
        or (spec["group"].endswith("_box") and row["fence_cells_on_chord"] <= 0)
        or row["replans"] != max(0, sum(row["reasons"].values()) - 1)
    ):
        raise ValueError("mismatched request " + key)
    if folder is not None:
        path = folder / (key + ".npz")
        if row["trace_sha256"] != digest(path):
            raise ValueError("mismatched recording " + key)
        with np.load(path, allow_pickle=False) as raw:
            state = raw["state"]
            plans = raw["plans"]
            mem = raw["memory"]
            if (
                state.shape[1] != len(STATE)
                or not np.allclose(state[:, 0], 0.1 * np.arange(len(state)))
                or not np.allclose(state[-1, 1:4], row["end"])
                or len(mem) != row["observations"]
                or max(mem[:, 1], default=0) != row["map_bytes"]
                or dict(Counter(raw["reasons"])) != row["reasons"]
                or plans[:, 1].sum() != row["expanded"]
                or not np.isclose(plans[:, 2:].max(initial=0), row["seam_max_jump"], atol=1e-6)
                or not np.isclose(
                    np.linalg.norm(np.diff(state[:, 1:4], axis=0), axis=1).sum(),
                    row["distance_m"],
                    atol=1e-6,
                )
            ):
                raise ValueError("track failed checks " + key)


def totals(tasks, rows):
    stats = summarize(tasks, rows)
    over = [k for k, q in rows.items() if q["horizontal_peak_mps"] > q["cap"] + 1e-6]
    stats.update(
        speed_violations=over,
        accepted=bool(stats["accepted"] and not over),
        contacts=[k for k, r in rows.items() if not r["collision_free"]],
        zone_violations=[k for k, r in rows.items() if r["status"] == "zone_violation"],
        replans=sum(r["replans"] for r in rows.values()),
        seconds=sum(r["time_s"] for r in rows.values()),
        worst_seam=max(r["seam_max_jump"] for r in rows.values()),
    )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/extended/tracks")
    p.add_argument("--arm", choices=tuple(ARMS))
    p.add_argument("--lock", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    if a.lock:
        if a.arm or a.check or a.only or LOCK.exists():
            p.error("lock once before any route")
        data = dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe())
        LOCK.write_text(dumps(data) + "\n")
        print(digest(LOCK))
        return
    if not a.arm or (a.check and a.only):
        p.error("select one trial arm")
    tasks = panel(verify_lock(), a.arm)
    folder = a.cache / a.arm
    out = SURVEY / (a.arm + ".json")
    if a.only and not set(a.only) <= set(tasks):
        raise ValueError("unknown subset")
    archived = read(out) if a.check else None
    net = None
    rows = {}
    for i, k in enumerate(a.only or tasks, 1):
        spec = tasks[k]
        local = folder / (k + ".json")
        if a.check:
            row = archived["cases"][k]
        elif a.resume and local.exists() and local.with_suffix(".npz").exists():
            row = read(local)
        else:
            folder.mkdir(parents=True, exist_ok=True)
            if net is None:
                net = make_net("fp8fit")
            row = record(getattr(a, area(spec["task"]["tile"])), net, k, spec, a.arm, folder)
        audit(row, a.arm, k, spec, folder if a.verify or not a.check else None)
        rows[k] = row
        if not a.check:
            print(
                i,
                a.arm,
                k,
                "pass" if passed(row) else row["status"],
                row["safe"],
                row["replans"],
                row["within_20m_water"] if row["group"] == "corridor" else row["within_20m_road"],
                row["wall_s"],
                flush=True,
            )
    if not a.only:
        report = dict(protocol=digest(LOCK), arm=a.arm, cases=rows, summary=totals(tasks, rows))
        if a.check:
            if report != archived:
                raise ValueError("archive summary differs")
        else:
            out.write_text(dumps(report) + "\n")
        s = report["summary"]
        print(a.arm, s["passed"], s["failed"], s["unsafe"], s["contacts"], s["accepted"])


if __name__ == "__main__":
    main()
