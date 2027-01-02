"""Audit the new course player with the same bend and initial condition.

Reopen the unrounded 10 Hz tracks and all stop grants. Check each prefix
against the trajectory used to generate the commands. No extra hover is
counted as flight distance. A stopped reference is not a second flight.
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from build_gallery import web_previews
from extended_audit import continuous, swept
from fused_maps import ROOT, digest, read
from transfer_alignment import record

from bevflight.model import Land
from bevflight.report import write_player
from bevflight.route_io import encode_route, read_route
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.zurich_cli import atlas_replay

PUBLIC = ROOT / "reports/extended/control"
EXHIBIT = ROOT / "docs/courses"
TILE = "2679-1250"
FILES = ("metrics.json", "events.json", "comfort.csv", "flight.csv", "references.csv")
METHODS = ("repair", "local")


def reopen(path):
    text = (path / "replay.html").read_text()
    data = text.rsplit("\nstartReplay(", 1)[1].split(").catch(e=>", 1)[0]
    runs = json.loads(gzip.decompress(base64.b64decode(json.loads(data))))["runs"]
    if [r["id"] for r in runs] != list(METHODS):
        raise ValueError("wrong course comparison")
    return runs


def check_path(log):
    data = read(log / "permissions.json")
    releases = data["releases"]
    events = data["orders"]
    if not data["survey"] or len(events) != 1 or events[0]["fallback"]:
        raise ValueError("unexpected break")
    (order,) = events
    with (log / "references.csv").open() as stream:
        ref = list(csv.DictReader(stream))
    if len(releases) < 2 or len(releases) != len(order["checks"]):
        raise ValueError("missing renewal")
    distance = 0.0
    points = 0
    stopped = 0
    for j, (q, a) in enumerate(zip(releases, order["checks"], strict=True)):
        path = q["path"]
        if not (
            q["time"] == j == a["t"]
            and q["terminal"] == a["terminal"]
            and q["dt"] == 0.1
            and 0 <= q["through"] == round(a["shared"] * 10) < len(path)
            and len(path) == round(a["duration"] * 10) + 1
            and abs(a["final_v"]) <= 1e-8
            and abs(a["final_a"]) <= 1e-8
            and a["join"] <= 1e-5
        ):
            raise ValueError("wrong stop or continuity record")
        if not q["terminal"]:
            if q["through"] < 10 or len(path) <= q["through"] + 1:
                raise ValueError("short permission")
            stopped += 1
        for i, row in enumerate(path[: q["through"] + 1]):
            source = ref[j * 10 + i]
            if source["revision"] != "0" or abs(float(source["time_s"]) - (j + i * 0.1)) > 1e-6:
                raise ValueError("revision timing")
            target = [float(source[k]) for k in "xyz"]
            distance = max(distance, math.dist(row, target))
            points += 1
        distance = max(distance, math.dist(a["stop"], path[-1]))
    if not distance < 0.0001:
        raise ValueError("renderer diverged from reference")
    return dict(
        releases=len(releases),
        brakes=stopped,
        terminal=len(releases) - stopped,
        max_rounding_m=distance,
        prefix_points=points,
        heading_pops=order["heading_pops"],
        relaxed_pops=order["relaxed_pops"],
        suggestion_m=order["length"],
        max_joint=max(z["join"] for z in order["checks"]),
    )


def summarize(path, scene, guarded):
    metrics = read(path / "metrics.json")
    with (path / "flight.csv").open() as f:
        raw = np.array([[float(v) for v in row] for row in list(csv.reader(f))[1:]])
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite flight log")
    xyz = raw[:, 1:4]
    np.testing.assert_allclose(raw[:, 0], np.arange(len(xyz)) * 0.1, rtol=0, atol=1e-7)
    gap, hit, n = swept(scene.grid, scene.top, np.zeros(scene.grid.shape, dtype=bool), xyz, 1.0)
    if (
        hit.any()
        or gap.min() <= 0
        or metrics["status"] != "arrived"
        or abs(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum() - metrics["distance_m"]) > 1e-6
        or abs(gap.min() - metrics["min_gap_m"]) > 1e-6
        or metrics["scene"] != "bend-glare"
    ):
        raise ValueError("unsafe or inconsistent track")
    m = read(path / "permissions.json")
    if not guarded and (m["orders"] or m["releases"] or m["survey"] or m["prior"]):
        raise ValueError("unexpected local evidence")
    band = continuous(scene.grid, scene.semantic == Land.WATER, xyz, 10.0)
    log = {
        k: metrics[k]
        for k in (
            "time_s",
            "distance_m",
            "replans",
            "observations",
            "yaw_travel_deg",
            "yaw_reversals_10deg",
            "comfort_rms",
            "speed_reversals",
            "cruise_share",
            "cruise_std_mps",
            "min_gap_m",
            "peak_jerk_mps3",
            "peak_switch_dv_mps",
            "tracking_rmse_m",
            "expanded",
            "final_speed_mps",
        )
    }
    return dict(
        **log,
        segments=len(xyz) - 1,
        swept_columns=n,
        within_10m=list(band),
        cell_centre=metrics["rules"][0]["within_buffer_fraction"],
        sha={f: digest(path / f) for f in FILES},
    )


def evaluate(path, maps):
    route, launch = read_route(ROOT / "examples/missions/bend-glare.json")
    scene = load_mesh_tile(maps, TILE, crop=route.crop, render=False)
    req = read(path / "request.json")
    if (
        req["task"] != encode_route(route, launch)
        or not req["perturb"]
        or req["seed"] != 409
        or req["declined"]
        or route.boxes
        or route.roofs
    ):
        raise ValueError("unmatched task")
    return dict(
        inputs=req,
        comparison={
            k: summarize(path if k == "repair" else path / k, scene, k == "repair")
            for k in METHODS
        },
        ledger=check_path(path),
    )


def publish(a):
    destination = PUBLIC / "bend"
    if not a.check:
        for key in ("", "local"):
            folder = destination / key
            folder.mkdir(parents=True, exist_ok=True)
            for name in [*FILES, "permissions.json", *([] if key else ["request.json"])]:
                old = a.source / key / name
                new = folder / name
                if not new.exists() or digest(old) != digest(new):
                    shutil.copyfile(old, new)
    doc = evaluate(destination, a.maps)
    record(PUBLIC / "renewals.json", doc, a.check)
    print(json.dumps(doc["ledger"]))
    for k, v in doc["comparison"].items():
        print(k, v["within_10m"], v["swept_columns"])
    if not a.source:
        return
    with tempfile.TemporaryDirectory() as temp:
        runs = reopen(a.source)
        for run in runs:
            folder = destination if run["id"] == "repair" else destination / "local"
            releases = read(folder / "permissions.json")["releases"]
            if run["releases"] != releases:
                raise ValueError("different displayed stops")
            if len(run["ticks"]) != doc["comparison"][run["id"]]["segments"] + 1:
                raise ValueError("truncated display")
        folder = Path(temp)
        write_player(
            folder / "bend.html",
            atlas_replay(TILE, [web_previews(r) for r in runs]),
            "zh",
            share_city="atlas",
        )
        EXHIBIT.mkdir(parents=True, exist_ok=True)
        for asset in folder.iterdir():
            target = EXHIBIT / asset.name
            if not target.exists() or digest(target) != digest(asset):
                if a.check:
                    raise ValueError("stale web replay " + asset.name)
                shutil.copyfile(asset, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=ROOT / "examples/zurich")
    parser.add_argument(
        "--source", type=Path, help="bevflight course --perturb --compare local output"
    )
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    if not a.source and not a.check:
        parser.error("need --source to generate")
    publish(a)
