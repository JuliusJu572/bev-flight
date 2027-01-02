"""Compare the corridor second opinion on all follow assignments in each set.

The trigger is based on measured preflight posteriors. The rerun set is
determined by the mission, independently of both outcome and target score.
Do not discard preflight refusals or count repeated launches as new tasks.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from brake_study import compare_tracks
from elastic_study import Flight, events
from extended_trial import FOLLOW, ROOT, make_net
from fused_maps import digest, read
from lookahead_study import OUT
from route_breakdown import PLACES, compare, effort, grade, strata
from sightline_study import LOCK as PARENT
from sightline_study import assignments, interventions, restore
from sightline_study import seal as previous
from transfer_alignment import record
from transfer_flights import audit, capture

from bevflight.report import dumps
from bevflight.vision.link_review import LinkReview, prefer

LOCK = OUT / "link-protocol.json"


def collection(split):
    tasks, blocked, _, _ = assignments(split)
    follow = [k for k, v in tasks.items() if k not in blocked and v["group"] in FOLLOW]
    controls = [k for k, v in tasks.items() if k not in blocked and v["group"] not in FOLLOW][:2]
    return tasks, blocked, follow, controls


def seal(write):
    paths = (
        Path(__file__),
        ROOT / "src/bevflight/vision/link_review.py",
        PARENT,
        ROOT / "tools/sightline_study.py",
    )
    recipe = dict(
        parent=previous(False),
        scope="After examining review/road-24. The new branch is a development comparison, never an independent holdout result.",
        rule="Try a second measured route for road and water with mean deficit above exp(-3). Require a lower absolute deficit and no more than 5% additional time and path length on the proposed references.",
        selection="Every follow task and the first two unrelated launches on each panel. Report all assignments including preflight refusals.",
        panels={s: collection(s)[2] + collection(s)[3] for s in PLACES},
        files={str(p.relative_to(ROOT)): digest(p) for p in paths},
    )
    if write:
        with LOCK.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe)) + "\n")
    if read(LOCK)["recipe"] != recipe:
        raise ValueError("corridor review changed")
    return digest(LOCK)


def overlay(area, pair, origin, name, previous, lock):
    stage = read(area / (name + ".json"))
    if stage["protocol"] != digest(lock) or stage["parent"] != digest(area / (previous + ".json")):
        raise ValueError("changed parent")
    for k, attempt in stage["reports"].items():
        if pair[0][k]["trace_sha256"] != attempt["original"]:
            raise ValueError("different parent trajectory")
        pair[0][k], pair[1][k] = attempt["case"], attempt["check"]
        origin[k] = name


def evaluated(area, tasks, declined, *, final=False):
    base, origin = restore(area, tasks, declined)
    overlay(area, base, origin, "sightline", "elastic", PARENT)
    if final:
        overlay(area, base, origin, "link", "sightline", LOCK)
    return base, origin


def assess(trial):
    events(trial)
    interventions(trial)
    reviewed = [o["support_review"] for o in trial["orders"] if "support_review" in o]
    for item in reviewed:
        if item["chosen"] != ("after" in item and prefer(item["before"], item["after"])):
            raise ValueError("wrong route choice")
    return len(reviewed), sum(bool(x["chosen"]) for x in reviewed)


def run(a, stamp):
    area = PLACES[a.split]
    tasks, declined, follow, controls = collection(a.split)
    collect = a.partitions > 1 or a.collect or a.only
    keys = follow + controls
    if a.only:
        if set(a.only) - set(keys) or a.partitions > 1:
            raise ValueError("unknown pilot")
        keys = a.only
    if not collect:
        base, origin = evaluated(area, tasks, declined)
        rows, checks = (d.copy() for d in base)
    folder = a.storage / ("transfer" if a.split == "transfer" else "extended") / "tracks"
    net = None
    reports = {}
    for k in keys[a.index :: a.partitions]:
        actor = Flight(a, tasks[k])
        actor.policy = LinkReview
        path = folder / "link" / (k + ".npz")
        log = path.with_suffix(".json")
        if a.check or (a.resume and path.exists() and log.exists()):
            trial = read(log)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            if net is None:
                net = make_net("fp8fit")
            trial = capture(actor, net, k, tasks[k], path, stamp)
        verified = audit(actor, k, tasks[k], trial, path, stamp)
        queried, accepted = assess(trial)
        print(
            k,
            trial["status"],
            queried,
            accepted,
            trial["replans"],
            verified.get("snapped"),
            verified.get("unsnapped"),
            flush=True,
        )
        if collect:
            continue
        old = folder / origin[k] / (k + ".npz")
        original = rows[k]["trace_sha256"]
        if digest(old) != original:
            raise ValueError("unexpected flight archive")
        parity = trial["trace_sha256"] == original
        if k in controls or not accepted:
            compare_tracks(old, path)
            parity = True
        rows[k], checks[k] = trial, verified
        reports[k] = dict(
            original=original,
            parity=parity,
            case=trial,
            check=verified,
            tried=queried,
            selected=accepted,
        )
    if collect:
        return
    groups = {k: grade(ids, rows, checks) for k, ids in strata(a.split, tasks).items()}
    result = dict(
        protocol=stamp,
        parent=digest(area / "sightline.json"),
        assigned=len(tasks),
        declines=declined,
        executed=len(keys),
        reused=len(rows) - len(keys),
        eligible=len(follow),
        chosen=sum(q["selected"] for q in reports.values()),
        changed=[k for k, q in reports.items() if not q["parity"]],
        reports=reports,
        groups=groups,
        paired=compare(list(tasks), base, (rows, checks)),
        follow=compare(follow, base, (rows, checks)),
        effort=effort(rows),
        accepted=all(v["above_target"] for k, v in groups.items() if k.startswith("family/")),
    )
    record(area / "link.json", result, a.check)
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
        p.error("index outside partition set")
    a.arm = "passage"
    a.verify = True
    signature = seal(a.seal)
    if a.seal:
        print(signature)
    else:
        run(a, signature)
