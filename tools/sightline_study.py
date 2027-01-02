"""Re-evaluate every assignment whose speed can enable sight-distance control.

Flights are collected without consulting the results of another policy.
Compare with the previous controller only after verifying the logs.
The public controls are from a development repeat, not a fresh test.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from admit_routes import TARGET
from brake_study import compare_tracks
from elastic_study import LOCK as PARENT
from elastic_study import Flight, events, study_reference
from elastic_study import seal as previous
from extended_trial import ROOT, make_net, parse_route
from fused_maps import digest, read
from lookahead_study import OUT
from route_breakdown import PLACES, compare, effort, grade, strata
from transfer_alignment import record
from transfer_flights import GATE, audit, capture

from bevflight.airframe import vehicle_limits
from bevflight.report import dumps
from bevflight.vision.occlusion import Sightline, sight_distance

LOCK = OUT / "sightline-protocol.json"


def enabled(spec):
    r, _ = parse_route(spec["task"])
    limits = vehicle_limits(r.band, r.speed)
    # All profiles in the two experiments cap the reference speed at or
    # below this value. Rerunning unnecessary flights is harmless.
    return sight_distance(limits.cruise, limits) > 100


def assignments(split):
    tasks = read(PLACES[split].parent / "tasks.json")["tasks"]
    declines = read(TARGET if split == "review" else GATE)["blocked"]
    pool = [k for k in tasks if k not in declines]
    pending = [k for k in pool if enabled(tasks[k])]
    controls = {}
    for k in pool:
        if k not in pending:
            r, _ = parse_route(tasks[k]["task"])
            controls.setdefault(r.speed, k)
    return tasks, declines, pending, list(controls.values())


def seal(write):
    src = [
        Path(__file__),
        ROOT / "src/bevflight/vision/occlusion.py",
        PARENT,
        ROOT / "tools/elastic_study.py",
    ]
    parts = {}
    for split in PLACES:
        tasks, declined, run, controls = assignments(split)
        parts[split] = dict(
            assigned=len(tasks), declined=sorted(declined), rerun=run, controls=controls
        )
    recipe = dict(
        parent=previous(False),
        origin="After observing transfer/low_gate-03. Both panels are repeats for controller design.",
        rule="The sight-distance trigger is active above a 100 m response estimate. Try a measured level bend if needed. Slow on the same line only with a new swept brake.",
        accounting="Each retiming is a new revision. All launches with an eligible profile rerun irrespective of earlier outcomes. Replay one disabled control per other speed.",
        panels=parts,
        files={str(p.relative_to(ROOT)): digest(p) for p in src},
    )
    if write:
        with LOCK.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe)) + "\n")
    if read(LOCK)["recipe"] != recipe:
        raise ValueError("sight-distance procedure changed")
    return digest(LOCK)


def restore(area, tasks, declined):
    d, origin = study_reference(area, tasks, declined)
    prev = read(area / "elastic.json")
    if prev["protocol"] != digest(PARENT) or prev["parent"] != digest(area / "detour.json"):
        raise ValueError("invalid source policy")
    for k, trial in prev["reports"].items():
        if d[0][k]["trace_sha256"] != trial["original"]:
            raise ValueError("changed control")
        d[0][k], d[1][k] = trial["case"], trial["check"]
        origin[k] = "elastic"
    return d, origin


def interventions(trial):
    record = Counter()
    for order in trial["orders"]:
        if order.get("measured_bend"):
            record["bend"] += 1
        tweak = order.get("retime")
        if not tweak:
            continue
        if not order["checks"] or not order["accepted"] or order["heading_pops"]:
            raise ValueError("retiming without release")
        if tweak["delay_s"] <= 0 or not 0 <= tweak["risk_s"] < tweak["switch_s"]:
            raise ValueError("unpriced retiming")
        if tweak["prior"] == "valid":
            if not 0 <= tweak["unseen_m"] <= tweak["trigger_m"]:
                raise ValueError("unexpected slowdown")
        elif tweak["prior"] != "blocked":
            raise ValueError("a veto may not be overridden")
        record[tweak["prior"]] += 1
    if record["valid"] + record["blocked"] != trial["reasons"].get("sight distance", 0):
        raise ValueError("clock adjustment cause was lost")
    if record["valid"] + record["blocked"] > trial["replans"]:
        raise ValueError("clock updates missing from plan count")
    return record


def study(a, signature):
    area = PLACES[a.split]
    tasks, declined, run, controls = assignments(a.split)
    all_keys = run + controls
    keys = all_keys[a.index :: a.partitions]
    collect = a.collect or a.partitions > 1
    if a.only:
        if a.partitions > 1 or set(a.only) - set(all_keys):
            raise ValueError("unknown test flight")
        keys, collect = a.only, True
    storage = a.storage / ("extended" if a.split == "review" else "transfer") / "tracks"
    net = None
    if not collect:
        baseline, origin = restore(area, tasks, declined)
        rows, checks = (d.copy() for d in baseline)
    replays = {}
    effects = Counter()
    for k in keys:
        actor = Flight(a, tasks[k])
        actor.policy = Sightline
        path = storage / "sightline" / (k + ".npz")
        log = path.with_suffix(".json")
        if a.check or (a.resume and path.exists() and log.exists()):
            trial = read(log)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if net is None:
                net = make_net("fp8fit")
            trial = capture(actor, net, k, tasks[k], path, signature)
        reviewed = audit(actor, k, tasks[k], trial, path, signature)
        events(trial)
        counts = interventions(trial)
        print(
            k,
            trial["status"],
            trial["replans"],
            reviewed["geofence_touches"],
            dict(counts),
            flush=True,
        )
        if collect:
            continue
        initial = rows[k]["trace_sha256"]
        old = storage / origin[k] / (k + ".npz")
        if digest(old) != initial:
            raise ValueError("missing parent trajectory")
        same = initial == trial["trace_sha256"]
        if k in controls or not counts:
            compare_tracks(old, path)
            same = True
        rows[k], checks[k] = trial, reviewed
        effects.update(counts)
        replays[k] = dict(
            original=initial, parity=same, interventions=counts, case=trial, check=reviewed
        )
    if collect:
        return
    groups = {k: grade(ids, rows, checks) for k, ids in strata(a.split, tasks).items()}
    report = dict(
        protocol=signature,
        parent=digest(area / "elastic.json"),
        assigned=len(tasks),
        declined=declined,
        executed=len(keys),
        reused=len(rows) - len(keys),
        changed=[k for k, v in replays.items() if not v["parity"]],
        reports=replays,
        groups=groups,
        interventions=effects,
        paired=compare(list(tasks), baseline, (rows, checks)),
        effort=effort(rows),
        accepted=all(v["above_target"] for k, v in groups.items() if k.startswith("family/")),
    )
    record(area / "sightline.json", report, a.check)
    print(
        a.split,
        groups["all"]["combined"],
        len(tasks),
        report["accepted"],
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
        p.error("index outside partition set")
    a.arm = "passage"
    a.verify = True
    sig = seal(a.seal)
    if a.seal:
        print(sig)
    else:
        study(a, sig)
