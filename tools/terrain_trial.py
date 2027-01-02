"""Paired development study with a separate, earlier range survey.

A declared closure is checked against initial momentum before the first
inference. The earlier patrol can influence a preference but cannot reveal
a single new locally admissible cell. The planner sees no evaluation layer.
A refusal counts once in the original 288, without dummy telemetry.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from admit_routes import TARGET, inspect
from course_scores import gated_totals
from extended_trial import (
    FOLLOW,
    LINK,
    LOCK,
    ROOT,
    STATE,
    SURVEY,
    area,
    ceiling,
    digest,
    fingerprint,
    make_net,
    parse_route,
    passed,
    prior_digest,
    prior_for,
    read,
    roots,
    save_ticks,
    score,
    verify_lock,
)
from fused_maps import OUTPUT
from servo_trial import OUT, track_error
from servo_trial import protocol as controller_recipe

from bevflight.report import dumps
from bevflight.route_loop import test_route as simulate
from bevflight.vision.alignment import AlignedMap
from bevflight.vision.chart import link_costs
from bevflight.vision.mosaic import datum
from bevflight.vision.terrain_route import TerrainNavigator, read_surface

MODES = ("relief", "patrol", "joint")
CANDIDATE = "terrain"
PILOTS = [
    "canopy-08",
    "low-18",
    "roofs-22",
    "river_box-12",
    "road-24",
    "river_box-21",
    "double-03",
    "road_box-12",
    "low-01",
]


def route_set(tasks, mode):
    return {k: v for k, v in tasks.items() if mode == "relief" or v["group"] in FOLLOW}


def path_for(mode):
    return OUT / (CANDIDATE + "-" + mode + "-protocol.json")


def protocol(mode):
    base = OUT / "glide-protocol.json"
    if read(base)["recipe"] != controller_recipe("glide"):
        raise ValueError("controller changed")
    code = ROOT / "src/bevflight"
    files = [
        base,
        LOCK,
        TARGET,
        Path(__file__).resolve(),
        ROOT / "tools/course_scores.py",
        ROOT / "tools/admit_routes.py",
        code / "departure.py",
        code / "vision/terrain_route.py",
        *(SURVEY / (area + "-patrol.json") for area in ("east", "valley")),
    ]
    if mode != "relief":
        files.extend(
            [
                code / "vision/alignment.py",
                OUTPUT / mode / "maps/tiles.json",
                OUTPUT / mode / "prob.onnx",
                OUTPUT / mode / "model.json",
                ROOT / "reports/coverage/forecasts.json",
            ]
        )
    return dict(
        controller=CANDIDATE,
        version=mode,
        purpose="Paired development reflight on previously viewed routes. These are not additional independent tests.",
        changes="Initial momentum check, earlier range survey as soft heading prior, 18 cm tracking uncertainty for reference generation only in declared closures. The live observation mask and evaluated vehicle are unchanged.",
        panel="All 288"
        if mode == "relief"
        else "Repeat the 96 follow requests with different probabilities",
        initial_runs=PILOTS,
        files={str(f.relative_to(ROOT)): digest(f) for f in sorted(files)},
    )


def prior(spec, mode):
    if spec["group"] not in FOLLOW:
        return None
    if mode == "relief":
        return prior_for(spec, "heading")
    return AlignedMap(OUTPUT / mode / "maps")


def inputs(root, folder, region, route):
    manifest = read(SURVEY / (region + "-patrol.json"))
    return read_surface(
        folder, manifest, route.tile, route.crop, {k: datum(root, k) for k in manifest}
    )


def execute(root, net, folder, key, spec, mode, *, viewer=False):
    route, launch = parse_route(spec["task"])
    readings = inputs(root, folder, area(route.tile), route)
    chart = prior(spec, mode)
    live = []

    class Metered(TerrainNavigator):
        def __init__(self, *args):
            super().__init__(*args, readings=readings)

        def decide(self, *args):
            # Mirror the regular map snapshot, which is taken immediately
            # before deciding. HeadingGuide already accounts for its ribbon.
            live.append(self.guide_bytes)
            return super().decide(*args)

    with link_costs(LINK, 0.0):
        run = simulate(
            root,
            net,
            key,
            route,
            launch,
            ceiling=ceiling(route),
            seed=spec["seed"],
            perturb=spec["perturb"],
            chart=chart,
            priced=True,
            viewer=viewer,
            navigator=Metered,
            interval=True,
        )
    if run.chart_digest != prior_digest(chart):
        raise ValueError("different source")
    for frame, extra in zip(run.maps, live, strict=True):
        frame.stored_bytes += extra
    return run, readings.nbytes, max(live, default=0)


def capture(root, net, storage, key, spec, mode, folder):
    start = perf_counter()
    run, size, extra = execute(root, net, storage / "guarded/20", key, spec, mode)
    elapsed = perf_counter() - start
    route, _ = parse_route(spec["task"])
    row = score(run, spec["criterion"], route)
    path = folder / (key + ".npz")
    row.update(
        arm=mode,
        protocol=digest(LOCK),
        task_sha=fingerprint(spec),
        chart=run.chart_digest,
        cap=run.scene.limits.cruise,
        legs=run.search.leg if route.via else None,
        end=list(run.ticks[-1].state.position),
        wall_s=round(elapsed, 4),
        reasons=Counter(r.reason for r in run.revisions),
        trace_sha256=save_ticks(run, path),
        controller=CANDIDATE,
        control_sha=digest(path_for(mode)),
        reference_error=track_error(path),
        retimed=sum("retimed" in r.reference.method for r in run.revisions),
        readings_bytes=size,
        additional_guide_peak=extra,
        decision=digest(TARGET),
    )
    path.with_suffix(".json").write_text(dumps(row) + "\n")
    return row


def audit(row, mode, key, spec, folder=None):
    r, _ = parse_route(spec["task"])
    w, s, e, n = r.crop
    if (
        row["arm"] != mode
        or row["protocol"] != digest(LOCK)
        or row["task_sha"] != fingerprint(spec)
        or row["case"] != key
        or row["chart"] != prior_digest(prior(spec, mode))
        or row["cap"] != ceiling(r)
        or (spec["group"].endswith("_box") and row["fence_cells_on_chord"] <= 0)
        or row["replans"] != max(0, sum(row["reasons"].values()) - 1)
        or row["controller"] != CANDIDATE
        or row["control_sha"] != digest(path_for(mode))
        or row["decision"] != digest(TARGET)
        or row["readings_bytes"] != 3 * ((e - w) // 5) * ((n - s) // 5)
        or not row["readings_bytes"] <= row["additional_guide_peak"] <= row["map_bytes"]
    ):
        raise ValueError("inconsistent launch " + key)
    if folder is None:
        return
    path = folder / (key + ".npz")
    if row["trace_sha256"] != digest(path) or row["reference_error"] != track_error(path):
        raise ValueError("recording differs " + key)
    with np.load(path, allow_pickle=False) as raw:
        state, changes, mem = raw["state"], raw["plans"], raw["memory"]
        if (
            state.shape[1] != len(STATE)
            or not np.allclose(state[:, 0], 0.1 * np.arange(len(state)), rtol=0, atol=1e-7)
            or not np.allclose(state[-1, 1:4], row["end"])
            or len(mem) != row["observations"]
            or max(mem[:, 1], default=0) != row["map_bytes"]
            or dict(Counter(raw["reasons"])) != row["reasons"]
            or changes[:, 1].sum() != row["expanded"]
            or not np.isclose(abs(changes[:, 2:]).max(initial=0), row["seam_max_jump"], atol=1e-6)
            or not np.isclose(
                np.linalg.norm(np.diff(state[:, 1:4], axis=0), axis=1).sum(),
                row["distance_m"],
                atol=1e-6,
                rtol=0,
            )
        ):
            raise ValueError("track failed checks " + key)


def run_batch(a, tasks, mode):
    selected = route_set(tasks, mode)
    lock = path_for(mode)
    if a.lock:
        if lock.exists() or a.check or a.only:
            raise ValueError("register a single version before the flight")
        lock.write_text(
            dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=protocol(mode))) + "\n"
        )
        print(mode, digest(lock))
        return
    if read(lock)["recipe"] != protocol(mode):
        raise ValueError("the registered protocol has changed")
    target = OUT / (CANDIDATE + "-" + mode + ".json")
    previous = read(target) if a.check else {}
    decisions = read(TARGET)["decisions"]
    refused = []
    rows = {}
    net = None
    folder = a.storage / "tracks" / CANDIDATE / mode
    if not a.check:
        folder.mkdir(exist_ok=True, parents=True)
    if a.only and (a.check or not set(a.only) <= selected.keys()):
        raise ValueError("unexpected case")
    for key, spec in selected.items():
        if a.only and key not in a.only:
            continue
        root = getattr(a, area(spec["task"]["tile"]))
        path = folder / (key + ".json")
        gate = decisions[key]
        if (not a.check or a.verify) and json.loads(dumps(inspect(root, key, spec))) != gate:
            raise ValueError("admission rule changed " + key)
        if gate["task"] != fingerprint(spec):
            raise ValueError("different initial conditions")
        if gate["certificate"]:
            refused.append(key)
            if (not a.check or a.verify) and (path.exists() or path.with_suffix(".npz").exists()):
                raise ValueError("refusal has a flight")
            continue
        if a.check:
            row = previous["cases"][key]
        elif path.exists() and a.resume:
            row = read(path)
        else:
            if net is None:
                net = make_net("fp8fit")
            row = capture(root, net, a.storage, key, spec, mode, folder)
        audit(row, mode, key, spec, folder if a.verify or not a.check else None)
        rows[key] = row
        if not a.check:
            print(
                len(rows),
                mode,
                key,
                row["status"],
                int(passed(row)),
                row["replans"],
                row["speed_reversals"],
                row["reference_error"]["peak_m"],
                row["wall_s"],
                flush=True,
            )
    if a.only:
        return
    summary = gated_totals(selected, rows, refused)
    report = dict(protocol=digest(lock), source=mode, summary=summary, cases=rows)
    if a.check:
        if previous != json.loads(dumps(report)):
            raise ValueError("different result")
    else:
        target.write_text(dumps(report) + "\n")
    print(mode, summary["passed"], summary["failed"], summary["unsafe"], summary["accepted"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--storage", type=Path, default=ROOT / "runs/extended")
    p.add_argument("--mode", nargs="+", choices=MODES, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--lock", action="store_true")
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    tasks = verify_lock()
    for mode in a.mode:
        run_batch(a, tasks, mode)
