"""Run an intervention wherever it can apply, comparing all other launches by parity."""

from __future__ import annotations

import argparse
from pathlib import Path

from brake_study import compare_tracks
from elastic_study import Flight
from extended_trial import make_net
from fused_maps import digest, read
from route_breakdown import PLACES, compare, effort, grade, strata
from transfer_alignment import record
from transfer_flights import audit, capture


def evaluate(a, study):
    stamp = study.seal(a.seal)
    if a.seal:
        print(stamp)
        return
    tasks, declined, eligible, controls = study.launches(a.split)
    area = PLACES[a.split]
    collect = a.collect or a.only or a.partitions > 1
    if collect and a.check:
        raise ValueError("check the complete intervention")
    keys = eligible + controls
    if len(keys) != len(set(keys)) or set(keys) - (set(tasks) - set(declined)):
        raise ValueError("invalid assignments")
    if a.only:
        if set(a.only) - set(keys) or a.partitions > 1:
            raise ValueError("missing assignment")
        keys = a.only
    if not collect:
        base, origin = study.parent(area, tasks, declined)
        rows, checks = (d.copy() for d in base)
    folder = a.storage / ("transfer" if a.split == "transfer" else "extended") / "tracks"
    net = None
    reports = {}
    for k in keys[a.index :: a.partitions]:
        actor = Flight(a, tasks[k])
        actor.policy = study.PILOT
        path = folder / study.NAME / (k + ".npz")
        log = path.with_suffix(".json")
        if a.check or (a.resume and path.exists() and log.exists()):
            trial = read(log)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            if net is None:
                net = make_net("fp8fit")
            trial = capture(actor, net, k, tasks[k], path, stamp)
        verified = audit(actor, k, tasks[k], trial, path, stamp)
        count, metrics = study.measure(tasks[k], trial, path)
        if count and k not in eligible:
            raise ValueError("decision outside the intervention")
        print(k, trial["status"], trial["time_s"], trial["replans"], count, metrics, flush=True)
        if collect:
            continue
        old = folder / origin[k] / (k + ".npz")
        signature = rows[k]["trace_sha256"]
        if digest(old) != signature:
            raise ValueError("different baseline archive")
        same = trial["trace_sha256"] == signature
        if not count:
            compare_tracks(old, path)
            same = True
        _, before = study.measure(tasks[k], rows[k], old)
        rows[k], checks[k] = trial, verified
        reports[k] = dict(
            original=signature,
            parity=same,
            case=trial,
            check=verified,
            count=count,
            before=before,
            after=metrics,
        )
    if collect:
        return
    groups = {k: grade(ids, rows, checks) for k, ids in strata(a.split, tasks).items()}
    result = dict(
        protocol=stamp,
        parent=digest(area / (study.PREVIOUS + ".json")),
        assigned=len(tasks),
        declines=declined,
        executed=len(keys),
        reused=len(rows) - len(keys),
        eligible=len(eligible),
        controls=controls,
        actions=sum(q["count"] for q in reports.values()),
        changed=[k for k, v in reports.items() if not v["parity"]],
        reports=reports,
        groups=groups,
        paired=compare(list(tasks), base, (rows, checks)),
        affected=compare(eligible, base, (rows, checks)) if eligible else {},
        effort=effort(rows),
        accepted=all(v["above_target"] for k, v in groups.items() if k.startswith("family/")),
    )
    record(area / (study.NAME + ".json"), result, a.check)
    print(
        a.split,
        groups["all"]["combined"],
        len(tasks),
        result["accepted"],
        groups["all"]["diagnoses"],
    )


def main(study):
    p = argparse.ArgumentParser(description=study.__doc__)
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
    if not a.storage and not a.seal:
        p.error("storage is required for the simulations")
    a.arm = "passage"
    a.verify = True
    evaluate(a, study)
