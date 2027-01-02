"""An independent post-flight check of the level return around a wall.

The octile distances here are diagnostic. They read the reference only
after flight. They ignore acceleration, the cost of headings, vehicle
width and live measurement errors. They cannot certify a route.
"""

from __future__ import annotations

import argparse
from heapq import heappop, heappush
from math import hypot, inf
from pathlib import Path

import numpy as np
from build_course import FILES, PUBLIC
from connected_study import LOCK, review
from detour_evidence import copy
from detour_study import LOCK as DETOUR
from elastic_study import LOCK as ELASTIC
from extended_audit import recompute
from extended_trial import ROOT, STATE, fingerprint
from fused_maps import digest, read
from occlusion_evidence import CSV, verify_releases
from passage_study import LOCK as PASSAGE
from road_evidence import replay
from transfer_alignment import record
from transfer_flights import check_grants, check_telemetry

from bevflight.course_cli import registered, source, speed_cap
from bevflight.geometry import crossed_cells
from bevflight.governor import launch_scene
from bevflight.model import Land

KEY = "low-18"
TILE = "2673-1251"
MAP = ROOT / "examples/valley"
DEST = PUBLIC / "barrier"
SHOW = ("connected", "elastic")
METHODS = ("passage", "detour", "elastic", "fixed", "tail", "geo", "connected")


def distance(blocked, goal, cell):
    """Reference implementation with no diagonals through a closed corner."""
    if blocked.ndim != 2 or blocked.dtype != np.bool_ or cell <= 0:
        raise ValueError("Boolean 2D mask and positive spacing required")
    h, w = blocked.shape
    x, y = goal
    if not (0 <= x < w and 0 <= y < h and not blocked[y, x]):
        raise ValueError("infeasible goal in distance audit")
    d = np.full((h, w), inf)
    d[y, x] = 0.0
    queue = [(0.0, x, y)]
    steps = [(a, b, cell * hypot(a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    while queue:
        cost, i, j = heappop(queue)
        if cost > d[j, i]:
            continue
        for dx, dy, step in steps:
            a, b = i + dx, j + dy
            if not (0 <= a < w and 0 <= b < h):
                continue
            if blocked[b, a] or blocked[b, i] or blocked[j, a]:
                continue
            if cost + step < d[b, a]:
                d[b, a] = cost + step
                heappush(queue, (cost + step, a, b))
    return d


def remaining():
    key, r, launch, _, _ = registered(ROOT / "reports", "review/" + KEY)
    s = launch_scene(MAP, key, r, launch, False, "main", speed_cap(r))
    g = s.grid
    if r.roofs or r.boxes or r.via or r.band[0] != r.band[1]:
        raise ValueError("requires a single level leg without an exclusion")
    target = g.index(*r.end[:2])
    prev, _ = source(ROOT / "examples/zurich", MAP, r)
    h = distance((prev.count > 0) & (prev.surface_dm / 10.0 >= r.band[1]), target, g.cell)
    actual = distance(s.top >= r.band[-1], target, g.cell)

    def measure(state):
        p = state[1:3]
        x, y = g.index(*p)

        def reachable(d):
            return round(float(d[y, x]), 4) if np.isfinite(d[y, x]) else None

        obstacles = [
            dict(
                cell=[i, j],
                top_m=round(float(s.top[j, i]), 3),
                category=Land(s.semantic[j, i]).name.lower(),
            )
            for i, j, _, _ in crossed_cells(g, p, r.end[:2])
            if s.top[j, i] >= r.band[1]
        ]
        return dict(
            line_blocked_by=obstacles,
            t=round(float(state[0]), 1),
            cell=[x, y],
            direct_m=round(float(np.linalg.norm(p - r.end[:2])), 4),
            grid_reference_m=reachable(actual),
            grid_survey_m=reachable(h),
        )

    return measure, r.end[:2]


def stage(a):
    for method in METHODS:
        path = (
            a.storage / "diagnostic" / ("review-" + KEY + "-" + method)
            if method in ("fixed", "tail", "geo")
            else a.storage / "extended/tracks" / method / KEY
        )
        for suffix in (".npz", ".json"):
            copy(path.with_suffix(suffix), DEST / (method + suffix))
    copy(a.source / "request.json", DEST / "request.json")
    for policy in SHOW:
        for name in [*FILES, "permissions.json"]:
            copy(a.source / ("" if policy == SHOW[0] else policy) / name, DEST / policy / name)


def evaluate(a):
    hashes = {
        k: v
        for k, v in read(ROOT / "reports/valley-tiles.json")["sha256"].items()
        if k.startswith(TILE + "/")
    }
    if len(hashes) < 9 or "swisstopo" not in (MAP / "CREDITS.txt").read_text():
        raise ValueError("missing source or attribution")
    for p, h in hashes.items():
        if digest(MAP / p) != h:
            raise ValueError("different map")
    if not a.check:
        stage(a)
    req = read(DEST / "request.json")
    spec = read(PUBLIC.parent / "tasks.json")["tasks"][KEY]
    if req["case"] != "review/" + KEY or any(
        req[k] != spec[k] for k in ("task", "perturb", "seed")
    ):
        raise ValueError("unexpected request")
    expected = dict(
        connected=digest(LOCK),
        elastic=dict(version=digest(ELASTIC), method="elastic"),
        passage=digest(PASSAGE),
        detour=digest(DETOUR),
    )
    table = {}
    series = {}
    measure, goal = remaining()
    for method in METHODS:
        log = DEST / (method + ".json")
        binary = log.with_suffix(".npz")
        r = read(log)
        if r["stamp"] != expected.get(method, dict(variant="pilot")) or r[
            "task_sha"
        ] != fingerprint(spec):
            raise ValueError("source recipe " + method)
        check_telemetry(binary, r)
        check_grants(r)
        checked = recompute(MAP, spec, r, binary)
        if not r["safe"] or checked["geofence_touches"] or r["chart"]:
            raise ValueError("unsafe history or unexpected semantic prior")
        keep = (
            "status",
            "time_s",
            "distance_m",
            "horizontal_peak_mps",
            "cruise_std_mps",
            "speed_reversals",
            "peak_jerk_mps3",
            "seam_max_jump",
            "replans",
            "yaw_reversals_10deg",
            "safe",
            "trace_sha256",
            "expanded",
            "cruise_share",
        )
        with np.load(binary, allow_pickle=False) as f:
            state = series[method] = f["state"]
            ticks = np.rint(f["plans"][:, 0] * 10).astype(int)
        near = int(np.argmin(np.linalg.norm(state[:, 1:3] - goal, axis=1)))
        table[method] = dict(
            {k: r[k] for k in keep},
            checks=checked,
            closest=measure(state[near]),
            last=measure(state[-1]),
            remaining=[measure(state[i]) for i in ticks],
            source=digest(log),
        )
        if method in SHOW:
            folder = DEST / method
            meta = read(folder / "permissions.json")
            raw = np.loadtxt(folder / "flight.csv", delimiter=",", skiprows=1)
            if meta["orders"] != r["orders"] or meta["prior"] or not meta["survey"]:
                raise ValueError("different motion grants")
            if not np.array_equal(raw[:, CSV], state):
                raise ValueError("flight trace differs from re-run")
            table[method]["grants"] = verify_releases(folder, meta)
            table[method]["files"] = {n: digest(folder / n) for n in (*FILES, "permissions.json")}
    if not np.array_equal(series["connected"], series["geo"]):
        raise ValueError("formal replication differs from prototype")
    common = min(len(series[s]) for s in SHOW)
    u, v = (series[s][:common] for s in SHOW)

    def first(a, b):
        idx = np.flatnonzero((a != b).any(axis=1))
        return round(int(idx[0]) / 10, 1) if len(idx) else None

    trial = read(DEST / "connected.json")
    count, solved = review(trial, True)
    times = trial["orders"][0]["detour"]["estimates"]
    if not count or solved > count:
        raise ValueError("no evidence of a reverse search")
    return dict(
        scope="One retrospective development example, including earlier successful alternatives. The diagnostic reference path never enters control.",
        task=spec,
        maps=hashes,
        columns=STATE,
        rows=table,
        estimates=times,
        queries=count,
        priced=solved,
        first_state_change_s=first(u, v),
        first_position_change_s=first(u[:, 1:4], v[:, 1:4]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("storage", "source", "standalone"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and not (a.storage and a.source):
        p.error("supply --storage and --source")
    data = evaluate(a)
    record(PUBLIC / "barrier.json", data, a.check)
    for k in SHOW:
        q = data["rows"][k]
        print(k, q["time_s"], q["closest"], q["last"])
    print(
        data["first_state_change_s"],
        data["first_position_change_s"],
        data["queries"],
        data["priced"],
    )
    if a.source:
        replay(a, SHOW, DEST, "barrier.html")
