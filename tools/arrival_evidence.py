"""Locate a failed handoff and verify the replacement including both hovers.

Read the full control states. The one-second observations alone can miss
the maximum height error. Keep the requested altitude distinct from the
spline's planned stopping height and the physical plant's measured altitude.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from arrival_study import LOCK, measure
from build_course import FILES, PUBLIC
from detour_evidence import MAP, copy
from extended_audit import recompute
from extended_trial import fingerprint, parse_route
from fused_maps import digest, read
from occlusion_evidence import CSV, verify_releases
from road_evidence import replay
from sightline_study import LOCK as ORIGINAL
from transfer_alignment import record
from transfer_area import MANIFEST
from transfer_flights import TASKS, check_grants, check_telemetry

from bevflight.model import EPS

KEY = "terraces-05"
TILE = "2674-1248"
DEST = PUBLIC / "arrival"
METHODS = ("arrival", "sightline")


def assets(maps=None):
    files = {k: v for k, v in read(MANIFEST)["sha256"].items() if k.startswith(TILE + "/")}
    if len(files) < 9 or "swisstopo" not in (MAP / "CREDITS.txt").read_text():
        raise ValueError("missing tile attribution")
    for key, h in files.items():
        if maps:
            if digest(maps / key) != h:
                raise ValueError("changed survey")
            copy(maps / key, MAP / key)
        if digest(MAP / key) != h:
            raise ValueError("wrong map")
    return files


def stage(a):
    copy(a.source / "request.json", DEST / "request.json")
    for method in METHODS:
        path = a.storage / "transfer/tracks" / method / KEY
        for suffix in (".npz", ".json"):
            copy(path.with_suffix(suffix), DEST / (method + suffix))
        for f in (*FILES, "permissions.json"):
            copy(a.source / ("" if method == METHODS[0] else method) / f, DEST / method / f)


def sample(k, spec):
    r = read(DEST / (k + ".json"))
    binary = DEST / (k + ".npz")
    folder = DEST / k
    if r["task_sha"] != fingerprint(spec) or r["stamp"] != digest(
        LOCK if k == "arrival" else ORIGINAL
    ):
        raise ValueError("wrong policy or request")
    check_telemetry(binary, r)
    check_grants(r)
    checked = recompute(MAP, spec, r, binary)
    if not r["safe"] or checked["geofence_touches"] or r["chart"] or r["min_gap_m"] <= 0:
        raise ValueError("changed observations or physical check")
    with np.load(binary, allow_pickle=False) as data:
        state = data["state"]
    meta = read(folder / "permissions.json")
    if meta["orders"] != r["orders"] or meta["prior"] or not meta["survey"]:
        raise ValueError("different grants")
    if not np.array_equal(
        np.loadtxt(folder / "flight.csv", delimiter=",", skiprows=1)[:, CSV], state
    ):
        raise ValueError("pilot and evaluator differ")
    edits, tracking = measure(spec, r, binary)
    route, _ = parse_route(spec["task"])
    limit = route.band[1]
    handoff = r["orders"][1]["time"]
    reached = state[round(10 * handoff)]
    if abs(reached[0] - handoff) > 1e-7 or route.via[0][2] != limit:
        raise ValueError("incorrect clock or waypoint")
    ref = np.loadtxt(folder / "references.csv", delimiter=",", skiprows=1)
    terminal = ref[ref[:, 0] == 0][-1]
    after = k == "arrival"
    if after:
        if not (
            edits == 1
            and r["pass_mission"]
            and tracking["outside_mm"] == 0
            and r["legs"] == 2
            and r["replans"] == 2
            and len(checked["settled"]) == 3
            and r["seam_max_jump"] <= 1e-5
        ):
            raise ValueError("incorrect rerun")
    elif edits or r["status"] != "no_path" or reached[3] <= limit + EPS or r["legs"] != 1:
        raise ValueError("no original height error")
    if abs(terminal[5] - limit + 0.10 * int(after)) > 1e-6:
        raise ValueError("unexpected planned height")
    return dict(
        checks=checked,
        time_s=r["time_s"],
        status=r["status"],
        releases=verify_releases(folder, meta),
        joins=r["seam_max_jump"],
        handoff=handoff,
        requested=route.via[0],
        measured=reached[1:4].tolist(),
        planned_m=terminal[5],
        peak_time=state[np.argmax(state[:, 3]), 0],
        **tracking,
        trace=digest(binary),
        report=digest(DEST / (k + ".json")),
        files={name: digest(folder / name) for name in (*FILES, "permissions.json")},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("storage", "maps", "source", "standalone"):
        p.add_argument("--" + name, type=Path)
    for name in ("check", "tile"):
        p.add_argument("--" + name, action="store_true")
    a = p.parse_args()
    if not a.check and (not a.maps or (not a.tile and (not a.source or not a.storage))):
        p.error("original tile and flight logs required")
    manifest = assets(a.maps if not a.check else None)
    if a.tile:
        print(TILE, len(manifest))
        return
    if not a.check:
        stage(a)
    spec = read(TASKS)["tasks"][KEY]
    req = read(DEST / "request.json")
    if req["case"] != "transfer/" + KEY or any(
        req[q] != spec[q] for q in ("task", "perturb", "seed")
    ):
        raise ValueError("different assignment")
    data = dict(case=KEY, tile=manifest, rows={k: sample(k, spec) for k in METHODS})
    record(PUBLIC / "ceiling.json", data, a.check)
    for k, t in data["rows"].items():
        print(k, t["handoff"], t["measured"][2], t["planned_m"], t["outside_mm"], t["status"])
    if a.source:
        replay(a, METHODS, DEST, "arrival.html")


if __name__ == "__main__":
    main()
