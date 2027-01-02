"""Test a route repair on every triggering departure in both motion panels.

A new proposal may influence a flight only after Passage._propose returns
None. In the parent's ledger that exact call records "local planner".
Keep the original successful and failed trials in place. Execute every
possible trigger and three controls per panel, including declined requests
in the scores. Development evidence, including the named pilot, stays visible.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from admit_routes import TARGET
from brake_study import LOCK as DEPARTURE
from brake_study import SENTINELS, Trial, compare_tracks
from brake_study import seal as previous
from extended_trial import ROOT, make_net, parse_route
from fused_maps import digest, read
from lookahead_study import OUT, fly_hint
from route_breakdown import PLACES, compare, grade, strata
from transfer_alignment import record
from transfer_flights import GATE, audit, capture

from bevflight.report import dumps
from bevflight.vision.detour import Detour
from bevflight.vision.terrain_route import read_surface

LOCK = OUT / "detour-protocol.json"


def seal(write):
    inputs = [
        DEPARTURE,
        Path(__file__).resolve(),
        ROOT / "tools/brake_study.py",
        ROOT / "src/bevflight/vision/detour.py",
        ROOT / "src/bevflight/vision/passages.py",
        ROOT / "tools/route_breakdown.py",
        TARGET,
        GATE,
    ]
    instruction = dict(
        parent=previous(False),
        policy="On a rejected course crossing a measured obstruction, prefer an alternative on connected measured cells. It cannot grant a movement. The 5 m influence is soft.",
        selection="Execute every baseline with a local planner rejection, even if its mission passed. Retry missing proposals too. Include the fixed parity controls. Otherwise reuse the unchanged trace.",
        pilot="Selected after seeing low-16 on transfer. Both panels are development repeats here. The original registration stays separate.",
        controls=list(SENTINELS),
        files={str(f.relative_to(ROOT)): digest(f) for f in inputs},
    )
    if write:
        with LOCK.open("x") as stream:
            stream.write(
                dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=instruction)) + "\n"
            )
    if read(LOCK)["recipe"] != instruction:
        raise ValueError("repair study changed")
    return digest(LOCK)


class Walk(Trial):
    def execute(self, net, key, spec):
        b = self.base
        r, _ = parse_route(spec["task"])
        readings = read_surface(b.storage, b.meta, r.tile, r.crop, b.datum)
        run, orders, peak = fly_hint(
            self.root, net, key, spec, b.chart(spec), readings, navigator=Detour
        )
        return run, orders, peak, readings.nbytes


def eligible(row):
    return not row["orders"] or any(
        o.get("fallback") and o["fallback"][1] == "local planner" for o in row["orders"]
    )


def baseline(folder, tasks, blocked):
    parent = folder / "passage.json"
    screen = folder / "brake-passage.json"
    panel, supplement = read(parent), read(screen)
    if supplement["primary"] != digest(parent) or supplement["protocol"] != digest(DEPARTURE):
        raise ValueError("wrong departure supplement")
    rows, checks = panel["cases"], panel["checks"]
    if set(rows) != set(checks) or set(rows) != set(tasks) - set(blocked):
        raise ValueError("incomplete parent")
    for key, delta in supplement["replays"].items():
        if rows[key]["trace_sha256"] != delta["original"]:
            raise ValueError("wrong departure trace")
        rows[key], checks[key] = delta["case"], delta["check"]
    return (rows, checks), supplement


def test(a, protocol):
    area = PLACES[a.split]
    tasks = read(area.parent / "tasks.json")["tasks"]
    blocked = read(TARGET if a.split == "review" else GATE)["blocked"]
    if a.only:
        if a.check or set(a.only) - (set(tasks) - set(blocked)):
            raise ValueError("invalid pilot")
        cases, values = {}, {}
        select = a.only
    else:
        base, departure = baseline(area, tasks, blocked)
        cases, values = (d.copy() for d in base)
        select = [k for k, row in cases.items() if k in SENTINELS or eligible(row)]
    storage = a.storage / ("extended" if a.split == "review" else "transfer") / "tracks"
    out = storage / "detour"
    if not a.check:
        out.mkdir(exist_ok=True, parents=True)
    net = None
    details = {}
    for k in select:
        spec = tasks[k]
        actor = Walk(a, spec)
        path = out / (k + ".npz")
        log = path.with_suffix(".json")
        if a.check or (a.resume and path.exists() and log.exists()):
            result = read(log)
        else:
            if net is None:
                net = make_net("fp8fit")
            result = capture(actor, net, k, spec, path, protocol)
        check = audit(actor, k, spec, result, path, protocol)
        old = cases.get(k)
        interventions = [q["detour"] for q in result["orders"] if "detour" in q]
        parity = bool(old and not interventions)
        if old:
            if not eligible(old) and interventions:
                raise ValueError("unexpected branch")
            scope = "brake-passage" if k in departure["replays"] else "passage"
            trace = storage / scope / path.name
            if digest(trace) != old["trace_sha256"]:
                raise ValueError("wrong baseline trace")
            if parity:
                compare_tracks(trace, path)
        details[k] = dict(
            original=old["trace_sha256"] if old else None,
            parity=parity,
            interventions=interventions,
            case=result,
            check=check,
        )
        print(
            k,
            old["status"] if old else "-",
            result["status"],
            len(interventions),
            result["replans"],
            check["geofence_touches"],
            flush=True,
        )
        cases[k], values[k] = result, check
    if a.only:
        return
    groups = {name: grade(keys, cases, values) for name, keys in strata(a.split, tasks).items()}
    paired = compare(list(tasks), base, (cases, values))
    if sum(x["parity"] for x in details.values()) < 3:
        raise ValueError("not enough parity checks")
    result = dict(
        protocol=protocol,
        parent=digest(area / "brake-passage.json"),
        assigned=len(tasks),
        declines=blocked,
        reused=len(cases) - len(select),
        executed=len(select),
        changed=[k for k, v in details.items() if v["interventions"]],
        replays=details,
        groups=groups,
        paired=paired,
        accepted=all(s["above_target"] for k, s in groups.items() if k.startswith("family/")),
    )
    record(area / "detour.json", result, a.check)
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
    p.add_argument("--seal", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.arm = "passage"
    a.verify = True
    protocol = seal(a.seal)
    if a.seal:
        print(protocol)
    else:
        test(a, protocol)
