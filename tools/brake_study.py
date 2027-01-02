"""A separately reported, mechanically gated departure experiment.

A flight with a first revision never entered the new exception handler.
Replay every launch with zero revisions plus three normal regression cases.
Keep the other records with their original hashes. The official trials are
immutable. All results in this file are paired supplemental observations.
"""

from __future__ import annotations

import argparse
from copy import copy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from admit_routes import TARGET
from extended_trial import ROOT, area, make_net, parse_route
from fused_maps import digest, read
from lookahead_study import GUIDE, OUT, fly_hint
from passage_study import Review
from route_breakdown import PLACES, grade, strata
from transfer_alignment import record
from transfer_flights import GATE, Survey, audit, capture
from transfer_lock import frozen

from bevflight.report import dumps
from bevflight.vision.launch_guard import GuardedLookahead, GuardedPassage
from bevflight.vision.shore import ShoreMap
from bevflight.vision.terrain_route import read_surface

LOCK = OUT / "brake-protocol.json"
SENTINELS = ("low-01", "roofs-01", "canopy-01")
CANDIDATES = {"passage": GuardedPassage, "survey": GuardedLookahead}


def seal(create):
    files = [
        Path(__file__),
        ROOT / "src/bevflight/vision/launch_guard.py",
        ROOT / "tools/route_breakdown.py",
        ROOT / "tools/passage_study.py",
        ROOT / "tools/transfer_flights.py",
        TARGET,
        GATE,
    ]
    material = dict(
        parent=frozen(),
        change="At initial NoPath only, try a closed-loop screened brake with the original physical footprint. All other replans and stops retain the nominal 18 cm uncertainty allowance at exclusions.",
        observed="Developed on the locally observed roofs-07 failure in the original 288. No change to any primary or its denominator.",
        panels={"review": ["passage"], "transfer": ["survey", "passage"]},
        reuse="If a first plan was issued, no initial NoPath exception occurred. Reuse these corresponding records. Execute every request with a launch but no first plan. Also run three fixed parity sentinels for each panel and policy.",
        sentinels=list(SENTINELS),
        files={str(f.relative_to(ROOT)): digest(f) for f in files},
    )
    if create:
        with LOCK.open("x") as f:
            f.write(
                dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=material)) + "\n"
            )
    if read(LOCK)["recipe"] != material:
        raise ValueError("changed supplemental procedure")
    return digest(LOCK)


class Trial:
    def __init__(self, args, spec):
        self.method = args.arm
        self.local = False
        self.evidence = None
        if args.split == "transfer":
            self.base = Survey(args.maps, args.storage, args.arm)
        else:
            r, _ = parse_route(spec["task"])
            opt = copy(args)
            opt.storage = args.storage / "extended"
            self.base = Review(opt, ShoreMap(GUIDE), area(r.tile))
        self.root = self.base.root

    def chart(self, spec):
        return self.base.chart(spec)

    def execute(self, net, key, spec):
        b = self.base
        r, _ = parse_route(spec["task"])
        readings = read_surface(b.storage, b.meta, r.tile, r.crop, b.datum)
        outer = self

        class Measured(CANDIDATES[self.method]):
            def decide(self, *args):
                rx = super().decide(*args)
                v = self.launch_trial
                if v is not None and outer.evidence is None:
                    if args[1] != 0 or rx is None or v.trajectory is not rx.reference:
                        raise ValueError("screen displaced an accepted departure")
                    outer.evidence = dict(
                        seconds=v.trajectory.duration,
                        pad_m=v.pad,
                        peak_error_m=v.peak_error,
                        settling_mps=v.ending_speed,
                        steps=v.steps,
                        physical_radius_m=self.tracker.limits.radius,
                        position=list(v.trajectory.position[-1]),
                    )
                return rx

        run, orders, peak = fly_hint(
            self.root, net, key, spec, b.chart(spec), readings, navigator=Measured
        )
        return run, orders, peak, readings.nbytes


def compare_tracks(original, replica):
    with np.load(original, allow_pickle=False) as a, np.load(replica, allow_pickle=False) as b:
        if set(a.files) != set(b.files) or any(not np.array_equal(a[k], b[k]) for k in a.files):
            raise ValueError("an unrelated flight changed: " + original.stem)


def execute(a, stamp):
    if a.split == "review" and a.arm != "passage":
        raise ValueError("the older lookahead set includes only followers")
    folder = PLACES[a.split]
    parent = folder / (a.arm + ".json")
    file = folder / ("brake-" + a.arm + ".json")
    tasks = read(folder.parent / "tasks.json")["tasks"]
    blocked = read(TARGET if a.split == "review" else GATE)["blocked"]
    if not a.only:
        old = read(parent)
        cases, checks = old["cases"], old["checks"]
        if set(cases) != set(checks) or set(cases) != (set(tasks) - set(blocked)):
            raise ValueError("incomplete baseline")
        trials = [k for k in cases if not cases[k]["reasons"] or k in SENTINELS]
    else:
        if a.check or set(a.only) - (set(tasks) - set(blocked)):
            raise ValueError("invalid early replay")
        trials = a.only
        cases, checks = {}, {}
    storage = a.storage / ("extended" if a.split == "review" else "transfer") / "tracks"
    out = storage / ("brake-" + a.arm)
    if not a.check:
        out.mkdir(exist_ok=True, parents=True)
    details = {}
    net = None
    for k in trials:
        actor = Trial(a, tasks[k])
        path = out / (k + ".npz")
        log = path.with_suffix(".json")
        aux = path.with_suffix(".screen.json")
        if a.check or (a.resume and all(p.exists() for p in (log, path, aux))):
            trial = read(log)
            proof = read(aux)
        else:
            if net is None:
                net = make_net("fp8fit")
            trial = capture(actor, net, k, tasks[k], path, stamp)
            proof = actor.evidence
            aux.write_text(dumps(proof) + "\n")
        audit_row = audit(actor, k, tasks[k], trial, path, stamp)
        if proof and not (
            proof["physical_radius_m"] == 1
            and 0 < proof["peak_error_m"] + 0.005 < proof["pad_m"] < 0.18
            and proof["settling_mps"] < 0.005
        ):
            raise ValueError("invalid live brake screen")
        old = cases.get(k)
        same = bool(old and old["reasons"])
        if same:
            if proof is not None:
                raise ValueError("unexpected intervention")
            base = storage / a.arm / path.name
            if digest(base) != old["trace_sha256"]:
                raise ValueError("uncommitted reference path")
            compare_tracks(base, path)
        details[k] = dict(
            original=old["trace_sha256"] if old else None,
            status=old["status"] if old else None,
            parity=same,
            proof=proof,
            case=trial,
            check=audit_row,
        )
        cases[k], checks[k] = trial, audit_row
        print(k, trial["status"], audit_row["geofence_touches"], proof or "no change", flush=True)
    if a.only:
        return
    groups = {name: grade(ids, cases, checks) for name, ids in strata(a.split, tasks).items()}
    result = dict(
        protocol=stamp,
        primary=digest(parent),
        reused=len(cases) - len(details),
        executed=len(details),
        replays=details,
        groups=groups,
        accepted=all(v["above_target"] for k, v in groups.items() if k.startswith("family/")),
    )
    record(file, result, a.check)
    print(
        a.split,
        a.arm,
        groups["all"]["combined"],
        "of",
        len(tasks),
        result["accepted"],
        groups["all"]["diagnoses"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", action="store_true")
    p.add_argument("--split", choices=PLACES, default="review")
    p.add_argument("--arm", choices=CANDIDATES, default="passage")
    p.add_argument("--only", nargs="+")
    for k in ("storage", "maps", "valley", "east"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.verify = True
    version = seal(a.seal)
    if a.seal:
        print(version)
    else:
        execute(a, version)
