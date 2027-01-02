"""Recalculate safety, tracking and smoothness without the planner.

A per-trial source manifest makes a missing sample detectable. With --check
the published JSON suffices. --check --verify reads the raw recordings and
post-flight meshes as well. --partial is read-only, for design diagnostics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from admit_routes import TARGET
from course_scores import gated_totals
from extended_audit import aggregate, recompute
from extended_trial import (
    LOCK,
    ROOT,
    SURVEY,
    area,
    audit,
    digest,
    panel,
    read,
    roots,
    totals,
    verify_lock,
)
from servo_trial import OUT, protocol, track_error
from terrain_trial import (
    CANDIDATE,
    MODES,
    path_for,
    route_set,
)
from terrain_trial import audit as audit_course
from terrain_trial import protocol as course_protocol

from bevflight.report import dumps

SETUPS = {
    "original": ("standard", "heading", "local", "aerial"),
    "interval": ("heading", "local", "aerial"),
    "glide": ("heading", "local", "aerial"),
    CANDIDATE: MODES,
}


def arm_name(mode, src):
    return mode + "-" + src


def paths(mode, src):
    label = arm_name(mode, src)
    report = SURVEY / (src + ".json") if mode == "original" else OUT / (label + ".json")
    target = OUT / (label + "-audit.json")
    return report, target


def base(mode, src):
    if mode == "original":
        return LOCK
    if mode == CANDIDATE:
        path = path_for(src)
        now = course_protocol(src)
    else:
        path = OUT / (mode + "-protocol.json")
        now = protocol(mode)
    if read(path)["recipe"] != now:
        raise ValueError("version has changed")
    return path


def extra(path):
    """Velocity and acceleration before/after replacement, in physical time.

    The zero-time C2 join and a sample step of the actual plant are distinct.
    Measure the executed velocity direction over a 1 s window centred on each
    change. Reject low-speed pairs where course angle is ill-defined.
    """
    with np.load(path, allow_pickle=False) as f:
        s = f["state"]
        plans = f["plans"]
        mem = f["memory"]
    p = s[:, 1:4]
    v = s[:, 4:7]
    centre = np.rint(10 * plans[1:, 0]).astype(int)
    valid = centre[(centre >= 5) & (centre + 5 < len(v))]
    before = v[valid - 5, :2]
    after = v[valid + 5, :2]
    speed = np.linalg.norm(v[:, :2], axis=1)
    moving = (speed[valid - 5] >= 2) & (speed[valid + 5] >= 2)
    dot = (before * after).sum(1)
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    angle = np.degrees(abs(np.arctan2(cross[moving], dot[moving])))
    shift = np.linalg.norm(v[valid + 5] - v[valid - 5], axis=1)
    error = p - s[:, 13:16]
    return dict(
        tracking=track_error(path),
        tracking_sq_m2=round(float(np.square(error).sum()), 8),
        peak_bytes=int(mem[:, 1].max(initial=0)),
        moving_direction_deg=np.round(angle, 6).tolist(),
        velocity_change_mps=np.round(shift, 6).tolist(),
        usable_pairs=int(moving.sum()),
        total_pairs=len(centre),
        speed_drop_mps=np.round(np.maximum(0, speed[valid - 5] - speed[valid + 5]), 6).tolist(),
    )


def verify_extra(obs, row):
    motion = obs["extra"]
    if (
        obs["ticks"] != round(10 * row["time_s"]) + 1
        or obs["min_gap"] != row["min_gap_m"]
        or motion["peak_bytes"] != row["map_bytes"]
        or motion["total_pairs"] != row["replans"]
        or motion["usable_pairs"] != len(motion["moving_direction_deg"])
        or not 0 <= motion["usable_pairs"] <= motion["total_pairs"]
        or ("reference_error" in row and motion["tracking"] != row["reference_error"])
        or (obs["geofence_touches"] > 0) != (row["status"] == "zone_violation")
    ):
        raise ValueError("inconsistent telemetry")


def batch(a, all_tasks, mode, src):
    key = arm_name(mode, src)
    lock = base(mode, src)
    original = mode == "original"
    folder = a.cache if original else a.cache / mode
    folder = folder / src
    report, target = paths(mode, src)
    tasks = route_set(all_tasks, src) if mode == CANDIDATE else panel(all_tasks, src)
    decisions = read(TARGET)["decisions"]
    blocked = [k for k in tasks if decisions[k]["certificate"]]
    refused = blocked if mode == CANDIDATE else []
    if a.partial:
        doc = {}
        cases = {
            k: read(folder / (k + ".json")) for k in tasks if (folder / (k + ".json")).exists()
        }
    else:
        doc = read(report)
        cases = doc["cases"]
        if doc["protocol"] != digest(lock) or set(cases) != set(tasks) - set(refused):
            raise ValueError("wrong protocol or roster")
        raw = gated_totals(tasks, cases, refused) if mode == CANDIDATE else totals(tasks, cases)
        if json.loads(dumps(raw)) != doc["summary"]:
            raise ValueError("wrong original outcome")
    observations = {}
    cached = read(target) if a.check else None
    trace = not a.check or a.verify
    for name, row in cases.items():
        spec = tasks[name]
        if mode == CANDIDATE:
            audit_course(row, src, name, spec, folder if trace else None)
        else:
            audit(row, src, name, spec, folder if trace else None)
            if not original and (row["controller"] != mode or row["control_sha"] != digest(lock)):
                raise ValueError("incorrect controller")
        path = folder / (name + ".npz")
        try:
            if trace:
                observed = recompute(getattr(a, area(spec["task"]["tile"])), spec, row, path)
                observed["extra"] = extra(path)
            else:
                observed = cached["checks"][name]
            verify_extra(observed, row)
            observations[name] = observed
        except Exception as error:
            raise ValueError(key + " audit failed for " + name) from error
    measured = aggregate({key: observations})[key]
    print(key, measured, flush=True)
    if a.partial:
        return
    admitted = gated_totals(tasks, {k: r for k, r in cases.items() if k not in blocked}, blocked)
    result = dict(
        protocol=digest(lock),
        source=digest(report),
        gate=digest(TARGET),
        performed=mode == CANDIDATE,
        note="Only the terrain arm declined before take-off. For earlier arms this table is a counterfactual. Actual historical incursions remain in totals and in the original report.",
        gated=admitted,
        totals=measured,
        checks=observations,
    )
    if a.check:
        if json.loads(dumps(result)) != cached:
            raise ValueError("different derived records " + key)
    else:
        target.write_text(dumps(result) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/extended/tracks")
    p.add_argument("--mode", nargs="+", choices=SETUPS, default=tuple(SETUPS))
    p.add_argument("--source", nargs="+")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.partial and a.check:
        p.error("partial runs have no official grade")
    if a.source and any(not set(a.source) <= set(SETUPS[m]) for m in a.mode):
        p.error("select a valid source for the chosen mode")
    tasks = verify_lock()
    for mode in a.mode:
        for src in a.source or SETUPS[mode]:
            batch(a, tasks, mode, src)


if __name__ == "__main__":
    main()
