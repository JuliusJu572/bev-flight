"""Locked Zürich transfer. Keep refusals, constraint failures and missed goals.

Motion and proximity are independently reconstructed from unrounded 10 Hz
state logs. Repeated arms never increase the count of unique launch tasks.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from admit_routes import inspect
from course_scores import gated_totals
from extended_audit import aggregate, recompute
from extended_trial import (
    FOLLOW,
    STATE,
    ceiling,
    fingerprint,
    make_net,
    parse_route,
    passed,
    prior_digest,
    save_ticks,
    score,
)
from fused_maps import digest, read
from lookahead_study import fly_hint
from servo_audit import extra, verify_extra
from servo_trial import track_error
from transfer_alignment import atlas, record
from transfer_area import AREA, KEYS, REPORT
from transfer_routes import ALL, TASKS
from transfer_survey import OUT as SURVEYS

from bevflight.glide import Glide
from bevflight.report import dumps
from bevflight.route_loop import test_route
from bevflight.vision.lookahead import Lookahead
from bevflight.vision.mosaic import datum
from bevflight.vision.passages import Passage
from bevflight.vision.terrain_route import read_surface

OUT = REPORT / "routes"
GATE = OUT / "admission.json"
ARMS = {
    # local is the terrain-blind control on all the same requests.
    "local": None,
    "survey": "context",
    "passage": "context",
    "patrol": "patrol",
    "joint": "joint",
    "student": "distil",
}
COMPLETE = ("survey", "local", "passage")


def panel(mode):
    tasks = read(TASKS)["tasks"]
    if Counter(v["group"] for v in tasks.values()) != {k: 24 for k in ALL}:
        raise ValueError("changed geography or task counts")
    return {k: v for k, v in tasks.items() if mode in COMPLETE or v["group"] in FOLLOW}


def admit(a, version):
    tasks = panel("survey")
    entries = {}
    for k, spec in tasks.items():
        row = inspect(a.maps, k, spec)
        proof = row["certificate"]
        if proof is not None and proof["max_deflection_m"] > proof["inset_m"]:
            raise ValueError("invalid refusal")
        entries[k] = row
    blocked = [k for k, q in entries.items() if q["certificate"]]
    record(GATE, dict(protocol=version, blocked=blocked, decisions=entries), a.check)
    print(len(entries), "requests,", blocked, "declined before sensing")


class Survey:
    def __init__(self, maps, storage, mode):
        self.root = maps
        self.storage = storage / "transfer/survey"
        self.method = mode
        self.local = mode == "local"
        self.meta = None if self.local else read(SURVEYS)
        self.datum = None if self.local else {k: datum(self.root, k) for k in KEYS}
        self.forecast = None if self.local else atlas("transfer", ARMS[mode])

    def chart(self, spec):
        return self.forecast if spec["group"] in FOLLOW else None

    def execute(self, net, key, spec, *, viewer=False):
        route, launch = parse_route(spec["task"])
        if self.local:
            run = test_route(
                self.root,
                net,
                key,
                route,
                launch,
                ceiling=ceiling(route),
                seed=spec["seed"],
                perturb=spec["perturb"],
                chart=None,
                priced=True,
                viewer=viewer,
                navigator=Glide,
                interval=True,
            )
            return run, [], 0, 0
        raw = read_surface(self.storage, self.meta, route.tile, route.crop, self.datum)
        run, orders, size = fly_hint(
            self.root,
            net,
            key,
            spec,
            self.chart(spec),
            raw,
            viewer=viewer,
            navigator=Passage if self.method == "passage" else Lookahead,
        )
        return run, orders, size, raw.nbytes


def capture(survey, net, key, spec, path, stamp):
    start = perf_counter()
    run, orders, size, raw = survey.execute(net, key, spec)
    cost = perf_counter() - start
    route, _ = parse_route(spec["task"])
    row = score(run, spec["criterion"], route)
    row.update(
        stamp=stamp,
        task_sha=fingerprint(spec),
        chart=run.chart_digest,
        cap=run.scene.limits.cruise,
        legs=run.search.leg if route.via else None,
        end=list(run.ticks[-1].state.position),
        wall_s=round(cost, 4),
        reasons=Counter(r.reason for r in run.revisions),
        trace_sha256=save_ticks(run, path),
        reference_error=track_error(path),
        retimed=sum("retimed" in r.reference.method for r in run.revisions),
        readings_bytes=raw,
        additional_guide_peak=size,
        orders=orders,
    )
    manifest = path.with_suffix(".json")
    manifest.write_text(dumps(row) + "\n")
    return read(manifest)


def check_telemetry(path, row):
    if digest(path) != row["trace_sha256"]:
        raise ValueError("wrong trace hash")
    with np.load(path, allow_pickle=False) as src:
        state, changes, mem = src["state"], src["plans"], src["memory"]
        if (
            state.shape[1] != len(STATE)
            or not np.allclose(state[:, 0], 0.1 * np.arange(len(state)), rtol=0, atol=1e-7)
            or not np.allclose(state[-1, 1:4], row["end"])
            or len(mem) != row["observations"]
            or max(mem[:, 1], default=0) != row["map_bytes"]
            or dict(Counter(src["reasons"])) != row["reasons"]
            or changes[:, 1].sum() != row["expanded"]
            or not np.isclose(abs(changes[:, 2:]).max(initial=0), row["seam_max_jump"], atol=1e-6)
            or not np.isclose(
                np.linalg.norm(np.diff(state[:, 1:4], axis=0), axis=1).sum(),
                row["distance_m"],
                atol=1e-6,
            )
        ):
            raise ValueError("inconsistent state table")


def check_grants(row):
    """A renewal cannot advance more than the checked prefix of the previous grant."""
    count = 0
    last = -1
    for order in row["orders"]:
        checks = order.get("checks", [])
        if bool(order.get("accepted")) != bool(checks):
            raise ValueError("accepted course with no release")
        if order.get("fallback") is not None:
            when, reason = order["fallback"]
            if when != order["time"] + len(checks) or not reason:
                raise ValueError("rejection did not restore the previous release")
        for i, grant in enumerate(checks):
            t = grant["t"]
            if (
                abs(t - (order["time"] + i)) > 1e-7
                or not last < t <= row["time_s"]
                or not 0 <= grant["join"] <= 1e-5
                or not 0 <= grant["shared"] <= grant["duration"] + 1e-6
                or (not grant["terminal"] and grant["shared"] < 1)
                or max(abs(grant["final_v"]), abs(grant["final_a"])) > 1e-5
                or len(grant["stop"]) != 3
                or not np.isfinite(grant["stop"]).all()
            ):
                raise ValueError("invalid permission or discontinuity")
            count += 1
            last = t
    if count > row["observations"]:
        raise ValueError("more permissions than supporting observations")


def audit(survey, k, spec, row, path, stamp, existing=None):
    if not survey.local and survey.method == "passage":
        check_grants(row)
    route, _ = parse_route(spec["task"])
    w, s, e, n = route.crop
    raw = 0 if survey.local else 3 * ((e - w) // 5) * ((n - s) // 5)
    if (
        row["case"] != k
        or row["task_sha"] != fingerprint(spec)
        or row["stamp"] != stamp
        or row["chart"] != prior_digest(survey.chart(spec))
        or row["cap"] != ceiling(route)
        or row["replans"] != max(0, sum(row["reasons"].values()) - 1)
        or row["readings_bytes"] != raw
        or not raw <= row["additional_guide_peak"] <= row["map_bytes"]
        or (survey.local and row["orders"])
    ):
        raise ValueError("mismatched flight " + k)
    if existing is None:
        check_telemetry(path, row)
        observation = recompute(survey.root, spec, row, path)
        observation["extra"] = extra(path)
    else:
        observation = existing
    verify_extra(observation, row)
    return observation


def batch(a, version):
    mode = a.arm
    tasks = panel(mode)
    gate = read(GATE)
    if gate["protocol"] != version or any(
        fingerprint(q) != gate["decisions"][k]["task"] for k, q in tasks.items()
    ):
        raise ValueError("wrong departure table")
    folder = a.storage / "transfer/tracks" / mode
    target = OUT / (mode + ".json")
    if a.partitions > 1 and a.check:
        raise ValueError("verify the complete list at once")
    if not a.check:
        folder.mkdir(exist_ok=True, parents=True)
    previous = read(target) if a.check else {}
    skipped = [k for k in tasks if k in gate["blocked"]]
    survey = Survey(a.maps, a.storage, mode)
    stamp = dict(
        protocol=version,
        gate=digest(GATE),
        method=mode,
        prior=None if survey.local else digest(SURVEYS),
        chart=prior_digest(survey.forecast),
    )
    net = None
    rows, checks = {}, {}
    for i, (k, spec) in enumerate(tasks.items()):
        if i % a.partitions != a.index or k in skipped:
            continue
        path = folder / (k + ".npz")
        meta = path.with_suffix(".json")
        if a.check:
            row = previous["cases"][k]
            if a.verify and row != read(meta):
                raise ValueError("retained trial differs from archive")
        elif a.resume and path.is_file() and meta.is_file():
            row = read(meta)
        else:
            if net is None:
                net = make_net("fp8fit")
            row = capture(survey, net, k, spec, path, stamp)
        checks[k] = audit(
            survey,
            k,
            spec,
            row,
            path,
            stamp,
            previous["checks"][k] if a.check and not a.verify else None,
        )
        rows[k] = row
        if not a.check:
            print(
                mode,
                i + 1,
                k,
                row["status"],
                int(passed(row)),
                row["replans"],
                row["wall_s"],
                flush=True,
            )
    if a.partitions > 1:
        return
    stats = gated_totals(tasks, rows, skipped)
    audit_totals = aggregate({mode: checks})[mode]
    strict = [
        k
        for k, r in rows.items()
        if passed(r) and checks[k].get("unsnapped", "inside") == "inside"
    ]
    strict_counts = Counter(tasks[k]["group"] for k in strict)
    stats["also_continuous"] = dict(
        passed=len(strict),
        groups={g: strict_counts[g] for g in stats["groups"]},
        failed=[k for k in tasks if k not in strict],
        accepted=bool(
            stats["accepted"]
            and all(10 * strict_counts[k] > 9 * v["total"] for k, v in stats["groups"].items())
        ),
    )
    for region in sorted(set(AREA.values())):
        ids = [k for k, v in tasks.items() if AREA[v["task"]["tile"].removesuffix("+2")] == region]
        stats.setdefault("areas", {})[region] = dict(
            total=len(ids),
            passed=sum(k not in stats["failed"] for k in ids),
            continuous=sum(k in strict for k in ids),
        )
    result = dict(stamp=stamp, summary=stats, verification=audit_totals, cases=rows, checks=checks)
    if a.check:
        if previous != json.loads(dumps(result)):
            raise ValueError("changed results")
    else:
        record(target, result, False)
    print(mode, stats["total"], stats["passed"], len(strict), stats["accepted"], stats["failed"])


if __name__ == "__main__":
    from transfer_lock import LOCK, frozen

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--admit", action="store_true")
    p.add_argument("--partitions", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if bool(a.admit) == bool(a.arm) or not 0 <= a.index < a.partitions:
        p.error("select one stage and a valid partition")
    frozen()
    (admit if a.admit else batch)(a, digest(LOCK))
