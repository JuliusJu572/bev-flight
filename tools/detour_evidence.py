"""Package the original fixed-level trap, two unsuccessful ideas and the correction.

The simulator receives one tile (already in transfer24). A survey-enabled
controller can see noisy returns from a different flight. It cannot read
the mesh, the categorical labels, the offline collision layer or a true pose
for an unseen obstacle. The geometric checks below take place after flight.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from build_course import EXHIBIT, FILES, PUBLIC, check_path
from build_gallery import web_previews
from detour_study import LOCK as REPAIR
from elastic_study import LOCK as ELASTIC
from extended_audit import recompute
from extended_trial import STATE, fingerprint
from fused_maps import ROOT, digest, read
from transfer_alignment import record
from transfer_area import MANIFEST
from transfer_flights import TASKS, check_grants, check_telemetry

from bevflight.report import write_player

MAP = ROOT / "examples/transfer"
DEST = PUBLIC / "gap"
NAME = "low-16"
TILE = "2687-1247"
METHODS = ("local", "survey", "passage", "repair", "narrow", "geodesic", "renewal", "elastic")
SHOWN = ("elastic", "repair")


def copy(source, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists() or digest(source) != digest(target):
        shutil.copyfile(source, target)


def assets(maps):
    files = read(MANIFEST)["sha256"]
    entries = {k: v for k, v in files.items() if k.startswith(TILE + "/")}
    for name, h in entries.items():
        if maps:
            if digest(maps / name) != h:
                raise ValueError("wrong source tile")
            copy(maps / name, MAP / name)
        if digest(MAP / name) != h:
            raise ValueError("public tile differs")
    if maps:
        copy(maps / "CREDITS.txt", MAP / "CREDITS.txt")
    if len(entries) < 9 or "swisstopo" not in (MAP / "CREDITS.txt").read_text():
        raise ValueError("attribution or required inputs missing")
    return entries


def stage(storage, source):
    for name in METHODS:
        if name in ("narrow", "geodesic"):
            original = storage / "alternate" / (NAME + "-" + name)
        else:
            original = (
                storage / "transfer/tracks" / ("detour" if name == "repair" else name) / NAME
            )
        for ext in (".npz", ".json"):
            copy(original.with_suffix(ext), DEST / (name + ext))
    for key in SHOWN:
        for n in [*FILES, "permissions.json"]:
            copy(source / ("" if key == "elastic" else key) / n, DEST / key / n)
    copy(source / "request.json", DEST / "request.json")


def verify_camera_track(name, source, archive, row):
    folder = DEST / name
    hashes = {}
    for fn in (*FILES, "permissions.json"):
        h = digest(folder / fn)
        if source and h != digest(source / ("" if name == "elastic" else name) / fn):
            raise ValueError("display log differs")
        hashes[fn] = h
    files = np.loadtxt(folder / "flight.csv", delimiter=",", skiprows=1)
    cols = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 7, 8, 9, 13, 14, 15, 18, 19, 20, 21, 17]
    if not np.array_equal(files[:, cols], archive):
        raise ValueError("controller states or inputs differ")
    info = read(folder / "permissions.json")
    if info["orders"] != row["orders"] or info["prior"] is not None or not info["survey"]:
        raise ValueError("wrong prior or commands")
    if name == "elastic":
        ledger = check_path(folder)
    else:
        if info["releases"]:
            raise ValueError("unexpected grant")
        ledger = {}
    return dict(fields=len(cols), samples=len(files), ledger=ledger, sha=hashes)


def trace_conflicts(spec):
    """Select hits with survey measurements, *then* assign evaluation labels."""
    from bevflight.course_cli import source, speed_cap
    from bevflight.governor import launch_scene
    from bevflight.model import Land
    from bevflight.route_io import parse_route
    from bevflight.vision.detour import conflicts
    from bevflight.vision.lookahead import axis

    route, launch = parse_route(spec["task"])
    survey, chart = source(ROOT / "examples/zurich", MAP, route)
    if chart is not None:
        raise ValueError("expected only an earlier surface measurement")
    scene = launch_scene(MAP, NAME, route, launch, False, "main", speed_cap(route))
    g, limits = scene.grid, scene.limits
    fence = scene.mission.geofences(g)
    guide, _ = axis(g, scene.initial, route.end, limits, fence, survey, None)
    upper = survey.surface_dm.astype(float) / 10.0
    avoid = fence | ((survey.count > 0) & (upper + limits.clearance >= limits.z_max))
    cells = sorted(conflicts(g, guide.points, avoid, limits.radius))
    expected = read(DEST / "elastic.json")["orders"][0]
    if (
        len(cells) != expected["detour"]["conflicts"]
        or abs(guide.length - expected["length"]) > 1e-5
    ):
        raise ValueError("failed to recover the rejected suggestion")
    return [
        dict(
            index=[x, y],
            centre_m=[g.x0 + x * g.cell, g.y0 + y * g.cell],
            previous_count=int(survey.count[y, x]),
            previous_top_m=float(upper[y, x]),
            reference_top_m=float(scene.top[y, x]),
            reference_class=Land(int(scene.semantic[y, x])).name,
        )
        for x, y in cells
    ]


def evidence(a):
    files = assets(a.maps) if a.maps and not a.check else assets(None)
    if not a.check:
        stage(a.storage, a.source)
    spec = read(TASKS)["tasks"][NAME]
    request = read(DEST / "request.json")
    if (
        request["case"] != "transfer/" + NAME
        or request["declined"]
        or request["seed"] != spec["seed"]
        or request["perturb"] != spec["perturb"]
        or request["task"] != spec["task"]
        or request["task"]["tile"] != TILE
        or request["task"]["band"] != [100, 100]
    ):
        raise ValueError("different request")
    results = {}
    seen = {}
    for name in METHODS:
        path = DEST / (name + ".npz")
        row = read(DEST / (name + ".json"))
        if row["task_sha"] != fingerprint(spec) or row["chart"] is not None:
            raise ValueError("different flight inputs")
        if name == "repair" and row["stamp"] != digest(REPAIR):
            raise ValueError("unexpected repair")
        if name in ("elastic", "renewal") and row["stamp"] != dict(
            method=name, version=digest(ELASTIC)
        ):
            raise ValueError("unexpected optimization run")
        check_telemetry(path, row)
        check_grants(row)
        check = recompute(MAP, spec, row, path)
        with np.load(path, allow_pickle=False) as log:
            state = log["state"]
        if not np.allclose(state[:, 3], 100.0, rtol=0, atol=1.0e-6):
            raise ValueError("fixed height was changed")
        if name in SHOWN:
            seen[name] = verify_camera_track(name, a.source, state, row)
        summary = {
            k: row[k]
            for k in (
                "time_s",
                "distance_m",
                "status",
                "replans",
                "observations",
                "speed_reversals",
                "cruise_std_mps",
                "cruise_share",
                "peak_jerk_mps3",
                "yaw_travel_deg",
                "yaw_reversals_10deg",
                "comfort_rms",
                "trace_sha256",
                "seam_max_jump",
                "safe",
            )
        }
        results[name] = dict(**summary, checks=check, sha=digest(DEST / (name + ".json")))
    if results["passage"]["trace_sha256"] != results["survey"]["trace_sha256"]:
        raise ValueError("initial rejection did not restore local control")
    if results["narrow"]["status"] != "timeout" or results["geodesic"]["status"] != "timeout":
        raise ValueError("wrong diagnostic controls")
    return dict(
        task=spec,
        conflicts=trace_conflicts(spec),
        source=digest(TASKS),
        maps=files,
        columns=STATE,
        rows=results,
        displayed=seen,
        scope="One launch selected during development. No aggregate includes the extra ablations.",
    )


def publish(source, check):
    text = (source / "replay.html").read_text()
    token = text.rsplit("\nstartReplay(", 1)[1].split(").catch(e=>", 1)[0]
    runs = json.loads(gzip.decompress(base64.b64decode(json.loads(token))))["runs"]
    if tuple(r["id"] for r in runs) != SHOWN:
        raise ValueError("wrong comparison")
    for run in runs:
        name = run["id"]
        with np.load(DEST / (name + ".npz"), allow_pickle=False) as data:
            count = len(data["state"])
        if (
            run["releases"] != read(DEST / name / "permissions.json")["releases"]
            or len(run["ticks"]) != count
        ):
            raise ValueError("missing control samples")
    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp) / "recovery.html"
        write_player(file, [web_previews(run) for run in runs], "zh")
        dst = EXHIBIT / file.name
        if check:
            if digest(file) != digest(dst):
                raise ValueError("outdated replay")
        else:
            copy(file, dst)
    print("web", dst.name, round(dst.stat().st_size / 2**20, 2), "MiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--maps", type=Path)
    p.add_argument("--storage", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and not all([a.maps, a.storage, a.source]):
        p.error("supply --storage --maps and --source")
    data = evidence(a)
    record(PUBLIC / "recovery.json", data, a.check)
    for k, v in data["rows"].items():
        print(k, v["status"], v["replans"], v["checks"]["ticks"], v["checks"]["geofence_touches"])
    if a.source:
        publish(a.source, a.check)
