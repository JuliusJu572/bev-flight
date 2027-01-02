"""Rerun every level assignment with a reverse-distance cost after a detour.

Also run a disabled control at every other speed. No motion may be
authorised by the distance grid. The new price is only consulted on a
local planning event. Data from earlier policies are never read by the
flight controller, even in --resume mode.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path

from brake_study import compare_tracks
from elastic_study import Flight
from extended_trial import ROOT, make_net, parse_route
from fused_maps import digest, read
from link_study import LOCK as PARENT
from link_study import assess, evaluated, overlay
from link_study import seal as previous
from lookahead_study import OUT
from route_breakdown import PLACES, compare, effort, grade, strata
from sightline_study import assignments
from transfer_alignment import record
from transfer_flights import audit, capture

from bevflight.report import dumps
from bevflight.vision.connected import Connected

LOCK = OUT / "connected-protocol.json"


def launches(split):
    tasks, declined, _, _ = assignments(split)
    fixed = []
    controls = {}
    for key, spec in tasks.items():
        if key in declined:
            continue
        r, _ = parse_route(spec["task"])
        if r.band[0] == r.band[1]:
            fixed.append(key)
        else:
            controls.setdefault(r.speed, key)
    return tasks, declined, fixed, list(controls.values())


def seal(write):
    files = [
        Path(__file__),
        PARENT,
        ROOT / "tools/link_study.py",
        ROOT / "src/bevflight/vision/connected.py",
        ROOT / "src/bevflight/vision/detour.py",
        ROOT / "src/bevflight/vision/terrain_route.py",
    ]
    recipe = dict(
        parent=previous(False),
        origin="Exploratory. Selected after the timeout on review/low-18. Both panels are design repeats.",
        rule="Use reverse distance at local decision epochs on a level detour. Retiming keeps the initial detour. Preserve existing pricing if disconnected.",
        selection="All fixed-height launches. One disabled control per other profile. Include preflight refusals in the denominator.",
        rerun={s: launches(s)[2] + launches(s)[3] for s in PLACES},
        files={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    if write:
        with LOCK.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe)) + "\n")
    if read(LOCK)["recipe"] != recipe:
        raise ValueError("reverse price study changed")
    return digest(LOCK)


def review(data, enabled):
    assess(data)
    observations = []
    for o in data["orders"]:
        detour = o.get("detour", {})
        for t, d in detour.get("estimates", []):
            if not enabled or not detour.get("conflicts") or not 0 <= t <= data["time_s"]:
                raise ValueError("unexpected reverse solve")
            if d is not None and not (d >= 0 and math.isfinite(d)):
                raise ValueError("invalid remaining distance")
            observations.append((t, d))
    if sorted(t for t, _ in observations) != [t for t, _ in observations]:
        raise ValueError("unordered estimate log")
    return len(observations), sum(d is not None for _, d in observations)


def assembled(area, tasks, declined):
    pair, origin = evaluated(area, tasks, declined, final=True)
    overlay(area, pair, origin, "connected", "link", LOCK)
    return pair, origin


def run(a, stamp):
    tasks, declined, fixed, controls = launches(a.split)
    area = PLACES[a.split]
    collect = a.collect or a.only or a.partitions > 1
    keys = fixed + controls
    if a.only:
        if set(a.only) - set(keys) or a.partitions > 1:
            raise ValueError("missing assignment")
        keys = a.only
    if not collect:
        base, origin = evaluated(area, tasks, declined, final=True)
        rows, checks = (d.copy() for d in base)
    folder = a.storage / ("transfer" if a.split == "transfer" else "extended") / "tracks"
    net = None
    reports = {}
    for k in keys[a.index :: a.partitions]:
        actor = Flight(a, tasks[k])
        actor.policy = Connected
        path = folder / "connected" / (k + ".npz")
        log = path.with_suffix(".json")
        if a.check or (a.resume and path.exists() and log.exists()):
            trial = read(log)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            if net is None:
                net = make_net("fp8fit")
            trial = capture(actor, net, k, tasks[k], path, stamp)
        verified = audit(actor, k, tasks[k], trial, path, stamp)
        queries, priced = review(trial, k in fixed)
        print(k, trial["status"], trial["time_s"], trial["replans"], queries, priced, flush=True)
        if collect:
            continue
        old = folder / origin[k] / (k + ".npz")
        original = rows[k]["trace_sha256"]
        if digest(old) != original:
            raise ValueError("different baseline archive")
        same = trial["trace_sha256"] == original
        if not priced or k in controls:
            compare_tracks(old, path)
            same = True
        rows[k], checks[k] = trial, verified
        reports[k] = dict(
            original=original,
            parity=same,
            case=trial,
            check=verified,
            queries=queries,
            priced=priced,
        )
    if collect:
        return
    groups = {k: grade(ids, rows, checks) for k, ids in strata(a.split, tasks).items()}
    result = dict(
        protocol=stamp,
        parent=digest(area / "link.json"),
        assigned=len(tasks),
        declines=declined,
        executed=len(keys),
        reused=len(rows) - len(keys),
        eligible=len(fixed),
        queries=sum(q["queries"] for q in reports.values()),
        priced=sum(q["priced"] for q in reports.values()),
        changed=[k for k, v in reports.items() if not v["parity"]],
        reports=reports,
        groups=groups,
        paired=compare(list(tasks), base, (rows, checks)),
        fixed=compare(fixed, base, (rows, checks)),
        effort=effort(rows),
        accepted=all(v["above_target"] for k, v in groups.items() if k.startswith("family/")),
    )
    record(area / "connected.json", result, a.check)
    print(
        a.split,
        groups["all"]["combined"],
        len(tasks),
        result["accepted"],
        groups["all"]["diagnoses"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=PLACES, default="review")
    for name in ("storage", "valley", "east", "maps"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--only", nargs="+")
    for flag in ("seal", "resume", "check", "collect"):
        p.add_argument("--" + flag, action="store_true")
    p.add_argument("--partitions", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.index < a.partitions:
        p.error("invalid index")
    a.arm = "passage"
    a.verify = True
    token = seal(a.seal)
    if a.seal:
        print(token)
    else:
        run(a, token)
