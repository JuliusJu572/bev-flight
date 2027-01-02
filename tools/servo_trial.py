"""Re-fly a locked Zürich panel, changing only named controller components.

The input protocol and all first tries remain unchanged. These are additional
paired development comparisons on the same tasks. They are not new test data.
Use --parity with no new controller to exercise this runner against archived
commands and positions before interpreting the effect of an intervention.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from extended_trial import (
    ARMS,
    LINK,
    LOCK,
    ROOT,
    SURVEY,
    area,
    audit,
    ceiling,
    digest,
    fingerprint,
    make_net,
    panel,
    passed,
    prior_for,
    read,
    roots,
    save_ticks,
    score,
    totals,
    verify_lock,
)

from bevflight.navigation import Navigator
from bevflight.report import dumps
from bevflight.route_io import parse_route
from bevflight.route_loop import test_route as simulate_route
from bevflight.vision.chart import link_costs

PILOTS = [
    "local/road_box-12",
    "heading/low-01",
    "heading/canopy-08",
    "heading/low-18",
    "local/road-13",
    "aerial/road_box-03",
    "heading/double-03",
]
PARITY = [
    "local/road_box-12",
    "heading/low-01",
    "aerial/road_box-03",
    "standard/double-03",
    "heading/relief-23",
    "heading/checkpoints-08",
    "heading/across_blocked-03",
    "heading/river_box-06",
]
OUT = SURVEY / "control"


def protocol(mode):
    files = [
        LOCK,
        Path(__file__),
        *(ROOT / "src/bevflight" / k for k in ("interval.py", "route_loop.py")),
    ]
    if mode == "glide":
        files.append(ROOT / "src/bevflight/glide.py")
    return dict(
        parent=digest(LOCK),
        mode=mode,
        note="Paired development comparison. Candidate designed after viewing early logs. Same evaluation geometry, cutoffs, measurements and models as parent. No new launches.",
        pilots=PILOTS,
        conditions="Each variant on 288 missions using the autonomous prior only for follow, plus 96 no-prior and 96 external-image controls.",
        change="Velocity difference over a 0.1 s control interval, same position feedback and yaw"
        + (" plus constrained retiming of verified references" if mode == "glide" else ""),
        files={str(x.resolve().relative_to(ROOT)): digest(x) for x in files},
    )


def pilot(mode):
    if mode == "glide":
        from bevflight.glide import Glide

        return Glide
    return Navigator


def fly(root, net, key, spec, source, mode, *, viewer=False):
    route, launch = parse_route(spec["task"])
    with link_costs(LINK, 0.0):
        return simulate_route(
            root,
            net,
            key,
            route,
            launch,
            ceiling=ceiling(route),
            seed=spec["seed"],
            perturb=spec["perturb"],
            chart=prior_for(spec, source),
            priced=ARMS[source][1],
            viewer=viewer,
            navigator=pilot(mode),
            interval=mode != "original",
        )


def track_error(path):
    with np.load(path, allow_pickle=False) as data:
        s = data["state"]
    d = np.linalg.norm(s[:, 1:4] - s[:, 13:16], axis=1)
    return dict(
        mean_m=round(float(d.mean()), 7),
        peak_m=round(float(d.max()), 7),
        seconds_above_4m=int((d > 4).sum()) / 10,
    )


def record(root, net, key, spec, source, mode, lock, folder):
    started = perf_counter()
    run = fly(root, net, key, spec, source, mode)
    cost = perf_counter() - started
    route, _ = parse_route(spec["task"])
    row = score(run, spec["criterion"], route)
    path = folder / (key + ".npz")
    row.update(
        arm=source,
        protocol=digest(LOCK),
        task_sha=fingerprint(spec),
        chart=run.chart_digest,
        cap=run.scene.limits.cruise,
        legs=run.search.leg if route.via else None,
        end=list(run.ticks[-1].state.position),
        wall_s=round(cost, 4),
        reasons=Counter(r.reason for r in run.revisions),
        trace_sha256=save_ticks(run, path),
        controller=mode,
        control_sha=digest(lock),
        reference_error=track_error(path),
        retimed=sum("retimed" in r.reference.method for r in run.revisions),
    )
    path.with_suffix(".json").write_text(dumps(row) + "\n")
    return row


def parity(a, tasks):
    target = OUT / "parity.json"
    cache = a.cache / "parity"
    report = {}
    net = make_net("fp8fit") if not a.check else None
    recorded = read(target) if a.check else {}
    for entry in PARITY:
        src, k = entry.split("/")
        spec = tasks[k]
        if a.check:
            item = recorded[entry]
        else:
            cache.mkdir(parents=True, exist_ok=True)
            flight = fly(getattr(a, area(spec["task"]["tile"])), net, k, spec, src, "original")
            temp = cache / (entry.replace("/", "-") + ".npz")
            save_ticks(flight, temp)
            base = a.cache / src / (k + ".npz")
            with np.load(base, allow_pickle=False) as u, np.load(temp, allow_pickle=False) as v:
                if set(u.files) != set(v.files):
                    raise ValueError("different telemetry types")
                for field in u:
                    np.testing.assert_array_equal(u[field], v[field], err_msg=entry + " " + field)
                item = dict(
                    ticks=len(v["state"]),
                    plans=len(v["plans"]),
                    maps=len(v["memory"]),
                    same=sorted(v.files),
                    source=digest(base),
                )
        if a.check or (SURVEY / (src + ".json")).exists():
            original = read(SURVEY / (src + ".json"))["cases"][k]
            if (
                item["source"] != original["trace_sha256"]
                or item["maps"] != original["observations"]
                or item["ticks"] != round(10 * original["time_s"]) + 1
                or item["plans"] != original["replans"] + 1
                or item["same"] != ["memory", "plans", "reasons", "state"]
            ):
                raise ValueError("wrong comparison " + entry)
        report[entry] = item
        print(entry, item["ticks"], flush=True)
    if not a.check:
        target.write_text(dumps(report) + "\n")
    elif recorded != report:
        raise ValueError("parity inventory changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/extended/tracks")
    p.add_argument("--mode", choices=("interval", "glide"), default="interval")
    p.add_argument("--source", choices=("heading", "local", "aerial"))
    p.add_argument("--lock", action="store_true")
    p.add_argument("--parity", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    all_tasks = verify_lock()
    OUT.mkdir(exist_ok=True)
    if a.parity:
        if a.source or a.only or a.lock:
            p.error("parity uses the predefined comparisons only")
        return parity(a, all_tasks)
    lock = OUT / (a.mode + "-protocol.json")
    if a.lock:
        if lock.exists() or a.source or a.check or a.only:
            p.error("lock once before the paired runs")
        lock.write_text(
            dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=protocol(a.mode))) + "\n"
        )
        print(digest(lock))
        return
    if read(lock)["recipe"] != protocol(a.mode):
        raise ValueError("controller differs from the locked version")
    if not a.source or a.only and a.check:
        p.error("select one source")
    tasks = panel(all_tasks, a.source)
    folder = a.cache / a.mode / a.source
    out = OUT / (a.mode + "-" + a.source + ".json")
    if a.only and not set(a.only) <= set(tasks):
        raise ValueError("unknown sample")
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
            row = record(
                getattr(a, area(spec["task"]["tile"])),
                net,
                k,
                spec,
                a.source,
                a.mode,
                lock,
                folder,
            )
        verify = a.verify or not a.check
        audit(row, a.source, k, spec, folder if verify else None)
        if (
            row["control_sha"] != digest(lock)
            or row["controller"] != a.mode
            or verify
            and row["reference_error"] != track_error(local.with_suffix(".npz"))
        ):
            raise ValueError("incorrect control " + k)
        rows[k] = row
        if not a.check:
            print(
                i,
                a.mode,
                a.source,
                k,
                "pass" if passed(row) else row["status"],
                row["safe"],
                row["replans"],
                row["speed_reversals"],
                row["retimed"],
                row["reference_error"]["peak_m"],
                row["wall_s"],
                flush=True,
            )
    if not a.only:
        report = dict(
            protocol=digest(lock),
            mode=a.mode,
            source=a.source,
            cases=rows,
            summary=totals(tasks, rows),
        )
        if a.check:
            if report != archived:
                raise ValueError("mismatched grade")
        else:
            out.write_text(dumps(report) + "\n")
        s = report["summary"]
        print(
            a.mode, a.source, s["passed"], s["failed"], s["unsafe"], s["contacts"], s["accepted"]
        )


if __name__ == "__main__":
    main()
