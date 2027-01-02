"""Reconstruct the two clocks at the blind bend and preserve exploratory variants."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np
from build_course import EXHIBIT, FILES, PUBLIC
from build_gallery import web_previews
from detour_evidence import MAP, copy
from extended_audit import recompute
from extended_trial import STATE, fingerprint
from fused_maps import digest, read
from sightline_study import LOCK, interventions
from transfer_alignment import record
from transfer_area import MANIFEST
from transfer_flights import TASKS, check_grants, check_telemetry

from bevflight.course_cli import clock_notes
from bevflight.report import write_player
from bevflight.trajectory import Trajectory
from bevflight.vision.occlusion import STEP, retime

DEST = PUBLIC / "sight"
KEY = "low_gate-03"
TILE = "2676-1248"
SHOWN = ("sightline", "elastic")
REGISTERED = ("local", "survey", "passage", "elastic", "sightline")
DIAGNOSTICS = (
    "cautious",
    "cover",
    "wait",
    "lead",
    "lead_original",
    "lead_cover",
    "pace60",
    "pace60early",
)
CSV = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 7, 8, 9, 13, 14, 15, 18, 19, 20, 21, 17]


def stage(a):
    for name in REGISTERED + DIAGNOSTICS:
        path = (
            a.storage / "transfer/tracks" / name / KEY
            if name in REGISTERED
            else a.storage / "diagnostic" / (KEY + "-" + name)
        )
        for ext in (".npz", ".json"):
            copy(path.with_suffix(ext), DEST / (name + ext))
    for key in SHOWN:
        for file in [*FILES, "permissions.json"]:
            copy(a.source / ("" if key == SHOWN[0] else key) / file, DEST / key / file)
    copy(a.source / "request.json", DEST / "request.json")


def assets(maps):
    files = {k: h for k, h in read(MANIFEST)["sha256"].items() if k.startswith(TILE + "/")}
    if len(files) < 9:
        raise ValueError("missing tile")
    for name, h in files.items():
        if maps:
            if digest(maps / name) != h:
                raise ValueError("source tile changed")
            copy(maps / name, MAP / name)
        if digest(MAP / name) != h:
            raise ValueError("public tile differs")
    if maps:
        copy(maps / "CREDITS.txt", MAP / "CREDITS.txt")
    if "swisstopo" not in (MAP / "CREDITS.txt").read_text():
        raise ValueError("missing attribution")
    return files


def verify_releases(folder, meta):
    references = np.loadtxt(folder / "references.csv", delimiter=",", skiprows=1)
    events = read(folder / "events.json")
    checks = [(i, c) for i, q in enumerate(meta["orders"]) for c in q["checks"]]
    worst = 0.0
    prefix = 0
    for (event, c), q in zip(checks, meta["releases"], strict=True):
        p = np.asarray(q["path"])
        t = c["t"]
        n = q["through"]
        if (
            q["time"] != t
            or q["dt"] != STEP
            or n != round(c["shared"] / STEP)
            or len(p) != 1 + round(c["duration"] / STEP)
            or q["terminal"] != c["terminal"]
            or not 0 <= n < len(p)
            or (not q["terminal"] and n < 10)
        ):
            raise ValueError("release timing")
        ref = references[references[:, 0] == event]
        idx = round((t - events[event]["time"]) / STEP)
        piece = ref[idx : idx + n + 1]
        if idx < 0 or len(piece) != n + 1 or abs(piece[0, 1] - t) > 1e-6:
            raise ValueError("synchronization")
        difference = np.linalg.norm(piece[:, 3:6] - p[: n + 1], axis=1)
        worst = max(worst, float(difference.max()), float(np.linalg.norm(p[-1] - c["stop"])))
        prefix += len(piece)
    if worst >= 1e-4:
        raise ValueError("prefix mismatch")
    return dict(releases=len(checks), prefix_points=prefix, max_rounding_m=worst)


def clocks():
    """Rebuild the *entire* second reference directly from the first."""
    folder = DEST / "sightline"
    orders = read(folder / "permissions.json")["orders"]
    if len(orders) != 2 or any(o["fallback"] for o in orders):
        raise ValueError("different itinerary")
    table = np.loadtxt(folder / "references.csv", delimiter=",", skiprows=1)
    left, right = [table[table[:, 0] == i, 3:] for i in (0, 1)]
    start = round(orders[1]["time"] / STEP)
    timing = orders[1]["retime"]
    if not np.allclose(left[start], right[0], atol=1e-7, rtol=0):
        raise ValueError("velocity or acceleration jump")
    ref = Trajectory(STEP, *np.split(left, 3, axis=1), "original", True)
    ramp = round(timing["ramp_s"] / STEP)
    verify = retime(ref, start, ramp, timing["rate"], 40)
    comparison = np.hstack([verify.position, verify.velocity, verify.acceleration])
    mismatch = float(abs(comparison - right).max())
    if mismatch > 1e-6 or len(right) != len(left) - start + round(timing["delay_s"] / STEP):
        raise ValueError("clock reconstruction")
    return dict(
        t=orders[1]["time"],
        **timing,
        jump=[float(np.linalg.norm(v)) for v in np.split(left[start] - right[0], 3)],
        columns=9,
        samples=len(right),
        max_abs=mismatch,
    )


def table(a):
    if not a.check:
        stage(a)
    files = assets(None if a.check else a.maps)
    spec = read(TASKS)["tasks"][KEY]
    req = read(DEST / "request.json")
    if (
        req["case"] != "transfer/" + KEY
        or req["declined"]
        or req["task"] != spec["task"]
        or req["seed"] != spec["seed"]
        or req["perturb"] != spec["perturb"]
        or req["task"]["tile"] != TILE
        or req["task"]["band"] != [110, 110]
    ):
        raise ValueError("changed request")
    runs = {}
    replay = {}
    for name in REGISTERED + DIAGNOSTICS:
        path = DEST / (name + ".npz")
        log = DEST / (name + ".json")
        row = read(log)
        if row["case"] != KEY or row["task_sha"] != fingerprint(spec) or row["chart"] is not None:
            raise ValueError("different inputs")
        if name == "sightline":
            if row["stamp"] != digest(LOCK):
                raise ValueError("policy differs")
            interventions(row)
        check_telemetry(path, row)
        check_grants(row)
        details = recompute(MAP, spec, row, path)
        with np.load(path, allow_pickle=False) as f:
            motion = f["state"]
        if not np.allclose(motion[:, 3], 110.0, atol=1e-6, rtol=0):
            raise ValueError("changed height")
        fields = (
            "status",
            "safe",
            "replans",
            "observations",
            "time_s",
            "distance_m",
            "seam_max_jump",
            "peak_jerk_mps3",
            "horizontal_peak_mps",
            "cruise_std_mps",
            "cruise_share",
            "speed_reversals",
            "yaw_travel_deg",
            "yaw_reversals_10deg",
            "comfort_rms",
            "trace_sha256",
        )
        runs[name] = dict(
            {k: row[k] for k in fields},
            diagnostic=name in DIAGNOSTICS,
            checks=details,
            log=digest(log),
        )
        if name in SHOWN:
            folder = DEST / name
            actual = np.loadtxt(folder / "flight.csv", delimiter=",", skiprows=1)
            if not np.array_equal(actual[:, CSV], motion):
                raise ValueError("different commands")
            info = read(folder / "permissions.json")
            if info["orders"] != row["orders"] or not info["survey"] or info["prior"] is not None:
                raise ValueError("unexpected camera inputs")
            replay[name] = dict(
                **verify_releases(folder, info),
                samples=len(motion),
                hashes={n: digest(folder / n) for n in (*FILES, "permissions.json")},
            )
    with np.load(DEST / "sightline.npz") as new, np.load(DEST / "pace60early.npz") as trial:
        for key in ("state", "plans", "memory"):
            if not np.array_equal(new[key], trial[key]):
                raise ValueError("declared policy differs from pilot")
    return dict(
        source=digest(TASKS),
        task=spec,
        maps=files,
        columns=STATE,
        rows=runs,
        displayed=replay,
        clock=clocks(),
        protocol=digest(LOCK),
        scope="One development example. Diagnostic trajectories predate the protocol. Re-timing events were labelled checkpoint during development. Only sightline is the final study.",
    )


def publish(a):
    raw = (a.source / "replay.html").read_text()
    args = raw.rsplit("\nstartReplay(", 1)[1].split(").catch(e=>", 1)[0]
    runs = json.loads(gzip.decompress(base64.b64decode(json.loads(args))))["runs"]
    if tuple(r["id"] for r in runs) != SHOWN:
        raise ValueError("different replay")
    for run in runs:
        name = run["id"]
        info = read(DEST / name / "permissions.json")
        if run["releases"] != info["releases"]:
            raise ValueError("incorrect render data")
        for file in (*FILES, "permissions.json"):
            if digest(a.source / ("" if name == SHOWN[0] else name) / file) != digest(
                DEST / name / file
            ):
                raise ValueError("stale replay logs")
        with np.load(DEST / (name + ".npz"), allow_pickle=False) as f:
            if len(f["state"]) != len(run["ticks"]):
                raise ValueError("incomplete replay")
        if name == SHOWN[0]:
            run["clock_notes"] = clock_notes(info["orders"])
    with tempfile.TemporaryDirectory() as tmp:
        for out, items in (
            (EXHIBIT / "sight.html", [web_previews(r) for r in runs]),
            (a.standalone, runs),
        ):
            if out is None:
                continue
            stage = Path(tmp) / out.name
            write_player(stage, items, "zh")
            if a.check:
                if digest(stage) != digest(out):
                    raise ValueError("stale player")
            else:
                copy(stage, out)
            print(out.name, round(out.stat().st_size / 2**20, 2), "MiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("source", "maps", "storage", "standalone"):
        p.add_argument("--" + item, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and not all((a.source, a.maps, a.storage)):
        p.error("--source, --maps and --storage are needed for generation")
    data = table(a)
    record(PUBLIC / "occlusion.json", data, a.check)
    for k, v in data["rows"].items():
        print(
            k,
            v["status"],
            v["time_s"],
            v["distance_m"],
            v["replans"],
            v["checks"]["geofence_touches"],
        )
    if a.source:
        publish(a)
