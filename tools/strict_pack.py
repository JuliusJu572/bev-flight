"""Fly the optimized Portable deployment under the additional 9 m/s ceiling.

An ablation switches on a 2-D guide computed online from previously seen
semantic probabilities. It has no external chart or extra network. All 123
original launches run at the stricter speed. The 24 corridor tasks and three
roof-restriction tasks with water preferences are flown again with the guide.
The other 96 records are shared explicitly between the two scorecards.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_zurich import CONTROLS
from score_bends import bends, check, chord_share
from score_release import assignment, inputs, inventory, tabulate, write
from score_zurich import score
from verify_flights import assess
from zurich_cases import cases

from bevflight.airframe import vehicle_limits, within_limits
from bevflight.governor import fly_limited, governed
from bevflight.vision.deployment import Pack
from bevflight.vision.fusion import Fusion

FORMATS = ("fp32", "fp16", "fp8", "fp8fit")
ROOT = Path(__file__).resolve().parents[1]
CAP = 9.0


def applies(spec):
    return spec[-1] == "main" and any(r.effect == "follow" and r.weight > 0 for r in spec[2].rules)


def read(path):
    return json.loads(path.read_text())


def evaluate(tasks, records, linked, out, check_only):
    rows = {
        k: records[k + ("-guided" if linked and applies(spec) else "")]
        for k, spec in tasks.items()
    }
    for k, (name, _, route, launch, _, _, variant) in tasks.items():
        v = rows[k]
        limits = governed(vehicle_limits(route.band, route.speed), CAP, launch[1])
        if (
            v["case"] != name
            or v["tile"] != route.tile
            or v["cap_mps"] != CAP
            or v["local"] != (linked and applies(tasks[k]))
            or v["safe"] != 1
            or v["collision_free"] != 1
            or not within_limits(v, limits)
            or v["horizontal_peak_mps"] > CAP + 1e-6
            or v["seam_max_jump"] >= 1e-4
            or (variant == "no_follow" and v["variant"] != "plain")
        ):
            raise ValueError("motion, launch or status mismatch " + k)
    urban = tabulate(out / "missions.csv", [rows[k] for k in cases()], check_only)
    curves = tabulate(
        out / "bends.csv", [r for r in rows.values() if r["case"] in bends()], check_only
    )
    base = assess(urban)
    turns = check(curves)
    positive = [k for k, job in tasks.items() if job[1] not in CONTROLS and job[-1] == "main"]
    failed = [k for k in positive if not rows[k]["pass_mission"]]
    count = base["arrivals"] + turns["rules"]["passed"]
    if len(positive) != 96 or len(positive) - len(failed) != count:
        raise ValueError("inconsistent positive case accounting")
    control = [k for k, q in tasks.items() if q[1] in CONTROLS]
    return dict(
        accepted=bool(base["accepted"] and turns["accepted"]),
        completed=count,
        failed=failed,
        controls=sum(rows[k]["pass_mission"] for k in control),
        max_mps=max(x["horizontal_peak_mps"] for x in rows.values()),
        velocity_jump=max(x["peak_switch_dv_mps"] for x in rows.values()),
        accel_jump=max(x["peak_switch_da_mps2"] for x in rows.values()),
        peak_jerk=max(x["peak_jerk_mps3"] for x in rows.values()),
        median_replans=float(np.median([rows[k]["replans"] for k in positive])),
        median_comfort=float(np.median([rows[k]["comfort_rms"] for k in positive])),
        bends=turns,
        standard=base,
    )


def one(a, net, spec, local):
    name, group, route, launch, perturb, seed, variant = spec
    start = perf_counter()
    flight = fly_limited(
        a.root,
        net,
        name,
        variant,
        ceiling=CAP,
        route=route,
        launch=launch,
        seed=seed,
        perturb=perturb,
        viewer=False,
        corridor_guide=local,
    )
    row = score(flight, group, route)
    guide = flight.corridor_guide
    if (
        flight.chart_digest
        or bool(guide) != local
        or (guide is not None and (guide.posterior is not None or guide.ribbon is None))
    ):
        raise ValueError("unexpected guidance inputs")
    row.update(
        pack=a.precision,
        cap_mps=flight.scene.limits.cruise,
        local=local,
        wall_s=round(perf_counter() - start, 3),
    )
    if name in bends():
        row.update(
            variant="rules" if variant == "main" else "plain",
            chord_share=chord_share(a.root, route),
        )
    return row


def compare(tasks, current, old):
    follow = [k for k, q in tasks.items() if applies(q)]
    before = {k: old["rows"][k] for k in tasks}
    slots = [k for k, q in tasks.items() if q[1] not in CONTROLS and q[-1] == "main"]
    effect = {}
    for key in (
        "within_20m_water",
        "replans",
        "comfort_rms",
        "yaw_travel_deg",
        "time_s",
        "speed_reversals",
        "distance_m",
    ):
        # Three roof-restriction flights also use a water preference. They
        # have no water adherence criterion and are graded on the roof task.
        group = [k for k in follow if key != "within_20m_water" or tasks[k][1] == "corridor"]
        x, y = [
            np.array([current[k + suffix][key] for k in group], dtype=float)
            for suffix in ("", "-guided")
        ]
        if not np.isfinite((x, y)).all():
            raise ValueError(key)
        effect[key] = dict(
            n=len(group),
            before=float(x.mean()),
            after=float(y.mean()),
            greater=int((y > x).sum()),
            lower=int((y < x).sum()),
        )
    return dict(
        shared=len(tasks) - len(follow),
        extra=len(follow),
        original_over=[k for k in slots if before[k]["horizontal_peak_mps"] > CAP + 1e-6],
        original_no_follow_over=[
            k
            for k, q in tasks.items()
            if q[-1] != "main" and before[k]["horizontal_peak_mps"] > CAP + 1e-6
        ],
        gained=[
            k
            for k in follow
            if not current[k]["pass_mission"] and current[k + "-guided"]["pass_mission"]
        ],
        lost=[
            k
            for k in follow
            if current[k]["pass_mission"] and not current[k + "-guided"]["pass_mission"]
        ],
        effect=effect,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "examples/zurich")
    p.add_argument("--out", type=Path, default=ROOT / "reports/fusion/capped")
    p.add_argument("--precision", choices=FORMATS, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    tasks = inventory()
    folder, head, weights = inputs(a.root, a.precision)
    original = read(ROOT / "reports/fusion/flights" / (a.precision + ".json"))
    if (
        original["identity"]["tasks_sha"] != assignment(tasks)
        or original["identity"]["files"] != weights
        or set(original["rows"]) != set(tasks)
    ):
        raise ValueError("requires the complete base experiment")
    spec = dict(**original["identity"], cap_mps=CAP, fast_texture=True, reuse_scan=True)
    out = a.out / a.precision
    out.mkdir(exist_ok=True, parents=True)
    dest = out / "paired.json"
    log = dict(settings=spec, rows={})
    if a.check or (a.resume and dest.exists()):
        log = read(dest)
        if log["settings"] != spec:
            raise ValueError("changed setup")
    data = log["rows"]
    focus = "bend-1-glare"
    order = [focus] + [k for k, q in tasks.items() if applies(q) and k != focus]
    order.extend(k for k in tasks if k not in order)
    planned = [
        (k, flag) for k in order for flag in ((False, True) if applies(tasks[k]) else (False,))
    ]
    if not a.check:
        net = None
        for i, (k, flag) in enumerate(planned, 1):
            key = k + ("-guided" if flag else "")
            if key not in data:
                if net is None:
                    net = Fusion(
                        Pack(folder, "portable", reuse_scan=True), head, fast_texture=True
                    )
                row = data[key] = one(a, net, tasks[k], flag)
                write(dest, log)
                print(
                    i,
                    a.precision,
                    key,
                    row["status"],
                    row["pass_mission"],
                    row["within_20m_water"],
                    row["horizontal_peak_mps"],
                    row["wall_s"],
                    flush=True,
                )
    if set(data) != {k + ("-guided" if flag else "") for k, flag in planned} or len(data) != 150:
        raise ValueError("incomplete paired scores")
    stats = {}
    for name in ("standard", "guided"):
        (out / name).mkdir(exist_ok=True)
        stats[name] = evaluate(tasks, data, name == "guided", out / name, a.check)
    stats["paired"] = compare(tasks, data, original)
    if a.check:
        if log.get("summary") != stats:
            raise ValueError("stale guide comparison")
    else:
        write(dest, dict(log, summary=stats))
    for name in ("standard", "guided"):
        print(
            a.precision,
            name,
            stats[name]["completed"],
            stats[name]["failed"],
            stats[name]["controls"],
            stats[name]["max_mps"],
            stats[name]["accepted"],
        )


if __name__ == "__main__":
    main()
