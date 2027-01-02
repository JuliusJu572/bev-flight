"""Development repeat of the same registered routes after diagnosing low-16.

Keep the locked controls intact. Rerun every launch whose decisions might
change under either new branch. Do not select by final success. Accepted
curves without an alert use the identical parent controller.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from admit_routes import TARGET
from brake_study import SENTINELS, Trial, compare_tracks
from detour_study import LOCK as PARENT
from detour_study import baseline
from detour_study import seal as previous
from extended_trial import ROOT, make_net, parse_route
from fused_maps import digest, read
from lookahead_study import OUT, fly_hint
from route_breakdown import PLACES, compare, effort, grade, strata
from transfer_alignment import record
from transfer_flights import GATE, audit, capture

from bevflight.report import dumps
from bevflight.vision.elastic import ElasticCourse
from bevflight.vision.renewal import Renewal, consider
from bevflight.vision.terrain_route import read_surface

LOCK = OUT / "elastic-protocol.json"
METHODS = {"elastic": ElasticCourse, "renewal": Renewal}


def seal(write):
    files = [
        Path(__file__),
        PARENT,
        ROOT / "tools/detour_study.py",
        *[
            ROOT / "src/bevflight/vision" / f"{name}.py"
            for name in ("elastic", "renewal", "line_guard")
        ],
    ]
    recipe = dict(
        parent=previous(False),
        panels=dict(review=288, transfer=360),
        origin="After seeing transfer/low-16. Both panels are development replays. Preserve all previous results.",
        method="A new constrained fit after a failed smooth survey curve. A distant veto can be rechecked for three intervals while the full local braking path remains valid.",
        eligible="All launches with a rejected fit, a distant or close risk veto or no proposals, plus the three parity controls. Other flights use the checked parent traces.",
        controls=list(SENTINELS),
        ablation="For the development example only, replay the tighter unconstrained fit with the same short release rule.",
        files={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    if write:
        with LOCK.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe)) + "\n")
    if read(LOCK)["recipe"] != recipe:
        raise ValueError("renewal or smoothing procedure changed")
    return digest(LOCK)


class Flight(Trial):
    def execute(self, net, key, spec):
        b = self.base
        r, _ = parse_route(spec["task"])
        readings = read_surface(b.storage, b.meta, r.tile, r.crop, b.datum)
        run, orders, peak = fly_hint(
            self.root, net, key, spec, b.chart(spec), readings, navigator=self.policy
        )
        return run, orders, peak, readings.nbytes


def eligible(row):
    return not row["orders"] or any(
        o.get("fallback") and o["fallback"][1] in ("local planner", "new risk")
        for o in row["orders"]
    )


def study_reference(folder, tasks, declined):
    pair, departure = baseline(folder, tasks, declined)
    pilot = read(folder / "detour.json")
    if (
        pilot["protocol"] != digest(PARENT)
        or pilot["parent"] != digest(folder / "brake-passage.json")
        or len(tasks) != pilot["assigned"]
    ):
        raise ValueError("changed detour baseline")
    origin = {k: ("brake-passage" if k in departure["replays"] else "passage") for k in pair[0]}
    for k, row in pilot["replays"].items():
        if pair[0][k]["trace_sha256"] != row["original"]:
            raise ValueError("mixed references")
        pair[0][k], pair[1][k] = row["case"], row["check"]
        origin[k] = "detour"
    return pair, origin


def events(row):
    attempts = []
    for order in row["orders"]:
        support = {g["t"]: g for g in order["checks"]}
        for signal in order.get("alerts", []):
            value = signal["decision"]
            t = signal["t"]
            if value in ("recheck", "priced", "cleared"):
                if t not in support:
                    raise ValueError("no stop for continuation")
            elif not order["fallback"] or order["fallback"][0] != t:
                raise ValueError("missing handoff after veto")
            if "alert_m" in signal:
                expected = consider(
                    signal["alert_m"],
                    signal["response_m"],
                    signal["streak"],
                    signal["risk_s"],
                    signal["switch_s"],
                )
                if expected != value:
                    raise ValueError("incorrect response")
            attempts.append(value)
    return Counter(attempts)


def test(a, signature):
    area = PLACES[a.split]
    tasks = read(area.parent / "tasks.json")["tasks"]
    declined = read(TARGET if a.split == "review" else GATE)["blocked"]
    if a.only:
        if a.check or set(a.only) - (set(tasks) - set(declined)):
            raise ValueError("invalid pilot")
        rows, checks = {}, {}
        select = a.only
    else:
        base, origin = study_reference(area, tasks, declined)
        rows, checks = (d.copy() for d in base)
        select = [k for k, row in rows.items() if k in SENTINELS or eligible(row)]
    storage = a.storage / ("extended" if a.split == "review" else "transfer") / "tracks"
    cases = {}
    net = None
    signals = Counter()
    for k in select:
        methods = ["elastic"]
        if a.split == "transfer" and k == "low-16":
            methods.append("renewal")
        original = rows.get(k)
        stamp = dict(version=signature)
        actor = Flight(a, tasks[k])
        old = None
        if original:
            old = storage / origin[k] / (k + ".npz")
            if digest(old) != original["trace_sha256"]:
                raise ValueError("missing reference track")
        for name in methods:
            actor.policy = METHODS[name]
            path = storage / name / (k + ".npz")
            stamp["method"] = name
            if not a.check:
                path.parent.mkdir(parents=True, exist_ok=True)
            log = path.with_suffix(".json")
            if a.check or (a.resume and log.is_file() and path.is_file()):
                trial = read(log)
            else:
                if net is None:
                    net = make_net("fp8fit")
                trial = capture(actor, net, k, tasks[k], path, stamp)
            metrics = audit(actor, k, tasks[k], trial, path, stamp)
            signals_here = events(trial)
            print(
                name,
                k,
                trial["status"],
                trial["replans"],
                metrics["geofence_touches"],
                dict(signals_here),
                flush=True,
            )
            if name == "renewal":
                cases[k]["supplement"] = dict(case=trial, check=metrics)
                continue
            signals.update(signals_here)
            change = sum(
                "elastic" in q or q.get("detour", {}).get("subcell_fit", False)
                for q in trial["orders"]
            )
            parity = bool(original and original["trace_sha256"] == trial["trace_sha256"])
            if original and (not eligible(original) or (not change and not signals_here)):
                compare_tracks(old, path)
                parity = True
            cases[k] = dict(
                original=original["trace_sha256"] if original else None,
                parity=parity,
                altered_proposals=change,
                alerts=signals_here,
                case=trial,
                check=metrics,
            )
            rows[k], checks[k] = trial, metrics
    if a.only:
        return
    groups = {name: grade(keys, rows, checks) for name, keys in strata(a.split, tasks).items()}
    paired = compare(list(tasks), base, (rows, checks))
    stable = sum(q["parity"] for q in cases.values())
    if not stable:
        raise ValueError("no matching controls")
    report = dict(
        protocol=signature,
        parent=digest(area / "detour.json"),
        assigned=len(tasks),
        declines=declined,
        executed=len(cases),
        reused=len(rows) - len(cases),
        changed=[k for k, v in cases.items() if not v["parity"]],
        reports=cases,
        groups=groups,
        paired=paired,
        alerts=signals,
        effort=effort(rows),
        accepted=all(q["above_target"] for k, q in groups.items() if k.startswith("family/")),
    )
    record(area / "elastic.json", report, a.check)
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
    p.add_argument("--seal", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    a.arm = "passage"
    a.verify = True
    signature = seal(a.seal)
    if a.seal:
        print(signature)
    else:
        test(a, signature)
