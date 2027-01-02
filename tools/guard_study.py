"""Fly and audit an unchanged level survey intent with short stopping permits.

The route, airframe, starting condition and random seed are shared with
sweep_flights. The 8 and 12 m/s arms get longer simulated timeouts. The raw
archive retains distinct ledgers for camera frames, permission checks, and
actual curve changes. Every scored failure remains in its panel.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from sweep_flights import (
    BASE,
    MODELS,
    SEED,
    acquire,
    digest,
    patrol,
    protocol,
    read,
    settings,
    source,
    tiles,
    validate,
    verify,
)

from bevflight.report import dumps
from bevflight.vision import guarded_sweep, line_guard
from bevflight.vision.urban import Networks

SPEEDS = (20, 12, 8)
FIELDS = (
    "second",
    "shared_s",
    "duration_s",
    "terminal",
    "jet_jump",
    "stop_x_m",
    "stop_y_m",
    "stop_z_m",
    "stop_mps",
    "stop_mps2",
)


@dataclass(frozen=True)
class Guard:
    speed: int

    def setup(self, key):
        if self.speed not in SPEEDS:
            raise ValueError("unknown flight profile")
        route = replace(
            patrol(key),
            speed=float(self.speed),
            timeout={20: 840, 12: 1100, 8: 1450}[self.speed],
        )
        design = protocol()
        design.update(
            path=asdict(replace(route, tile="same-local-route")),
            guarded_sha256=digest(Path(guarded_sweep.__file__)),
            admission_sha256=digest(Path(line_guard.__file__)),
            period_s=line_guard.PERIOD,
            controller_s=line_guard.STEP,
            ledger=FIELDS,
        )
        return route, design

    def execute(self, root, net, route, record):
        run, checks, failures = guarded_sweep.execute(root, net, route, SEED, record)
        return run, dict(
            permits=checks,
            fallbacks=failures,
            events=[(r.time, r.reason, r.plan.expanded) for r in run.revisions],
        )

    def audit(self, row, key, path):
        """Check the entire ledger before dropping raw permits from a summary."""
        data = row.pop("permits")
        checks = np.asarray(data, float).reshape(-1, len(FIELDS))
        events = row["events"]
        flights = row["row"]
        route = self.setup(key)[0]
        if (
            not np.isfinite(checks).all()
            or len(checks) > flights["observations"]
            or (np.diff(checks[:, 0]) <= 0).any()
            or not np.allclose(checks[:, 0], np.round(checks[:, 0]))
            or (checks[:, 1] < 0).any()
            or (checks[:, 2] < checks[:, 1] - 1e-6).any()
            or (checks[checks[:, 3] == 0, 1] < line_guard.PERIOD).any()
            or (abs(checks[:, 4]) > 1e-5).any()
            or (abs(checks[:, 7] - route.start[2]) > 1e-5).any()
            or (abs(checks[:, 8:]) > 1e-5).any()
            or len(events) != flights["replans"] + 1
            or (np.diff([e[0] for e in events]) <= 0).any()
            or abs(path[0, 0]) > 1e-7
            or not np.allclose(np.diff(path[:, 0]), line_guard.STEP)
            or not np.allclose(path[0, 1:4], route.start, atol=1e-4, rtol=0)
        ):
            raise ValueError("invalid guard ledger " + key)
        if flights["status"] == "arrived" and np.linalg.norm(path[-1, 1:4] - route.end) > 2:
            raise ValueError("incomplete patrol")
        # No gap in the safety clock may return directly to the same intent.
        # After handoff A* owns that leg until a real checkpoint is reached.
        starts = {e[0] for e in row["aims"] if e[3] == "checkpoint"}
        released = set(checks[:, 0])
        failures = {q[0] for q in row["fallbacks"]}
        active = True
        for t in range(flights["observations"]):
            if t in starts:
                active = True
            if t in failures:
                if not active:
                    raise ValueError("repeated handoff")
                active = False
            if active != (t in released):
                raise ValueError("unexplained guard gap " + key)
        row["guard"] = dict(
            checks=len(checks),
            terminal=int(checks[:, 3].sum()),
            with_brakes=int((checks[:, 3] == 0).sum()),
            under_astar=flights["observations"] - len(checks),
            jump=float(abs(checks[:, 4]).max(initial=0)),
            final_speed=float(abs(checks[:, 8]).max(initial=0)),
            final_accel=float(abs(checks[:, 9]).max(initial=0)),
            ledger_sha256=hashlib.sha256(dumps(data, compact=True).encode()).hexdigest(),
        )


def review(r, k, guard):
    validate(r, k, guard=guard)
    s = r["row"]
    audit = r["guard"]
    if (
        audit["checks"] + audit["under_astar"] != s["observations"]
        or audit["terminal"] + audit["with_brakes"] != audit["checks"]
        or max(audit["jump"], audit["final_speed"], audit["final_accel"]) > 1e-5
        or len(r["events"]) != s["replans"] + 1
        or (not r["fallbacks"] and (s["expanded"] or audit["under_astar"]))
        or r["visited"] != sum(ev[3] == "checkpoint" for ev in r["aims"])
        or (s["status"] == "arrived" and r["visited"] != 10)
    ):
        raise ValueError("inconsistent guard accounting " + k)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--speed", type=int, choices=SPEEDS, default=20)
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--only", nargs="+")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    g = Guard(a.speed)
    keys = tiles(a.panel)
    if a.only and (a.check or not set(a.only) <= set(keys)):
        p.error("invalid subset")
    folder = a.storage / "guarded" / str(g.speed)
    out = a.out / "guarded" / str(g.speed) / (a.panel + ".json")
    published = read(out) if a.check else None
    if a.check and list(published) != list(keys):
        raise ValueError("coverage differs")
    net = None if a.check else Networks(MODELS)
    rows = {}
    for k in a.only or keys:
        if a.check:
            r = published[k]
            if a.verify and r != verify(folder, k, guard=g):
                raise ValueError("different raw archive " + k)
        else:
            if not a.resume or not (folder / k / "log.json").is_file():
                acquire(source(a, k), k, folder, net, guard=g)
            r = verify(folder, k, guard=g)
        review(r, k, g)
        rows[k] = r
        s = r["row"]
        print(
            a.panel,
            k,
            g.speed,
            s["status"],
            s["time_s"],
            r["observed"],
            s["replans"],
            r["guard"]["checks"],
            len(r["fallbacks"]),
            r["elapsed_s"],
            flush=True,
        )
    if not a.check and not a.only:
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_text(dumps(rows) + "\n")


if __name__ == "__main__":
    main()
