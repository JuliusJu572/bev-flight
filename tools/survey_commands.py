"""Run the same 576 coordinate-free prompts with compact eight-byte surveys.

The six-way map alone goes into the prior slot. For historical comparability,
a river prompt in this panel still scores against generic water. See
water_study.py for the stricter matched-noun evaluation. No command contains
a destination or a reference mask.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import numpy as np
from city_survey import settings
from command_study import audit
from cue_outcomes import reason
from cue_statistics import SCOPES
from forecast_alignment import INDEX
from fused_maps import DEST, KIT, OUTPUT, ROOT, TILES, digest, read
from hydrography import locations
from score_zurich import score
from topology_study import EAST_LOCK, INSPECT, LOCK, PANELS, output, requests
from water_study import trace

from bevflight.active_survey import fly_active
from bevflight.command import Request, readout
from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.alignment import AlignedMap
from bevflight.vision.inspection import Inspector
from bevflight.vision.topology import SUPPORTED, verifier
from bevflight.vision.urban import Networks

OUT = DEST / "commands"
ARMS = ("patrol", "joint")
SCENE = {p: key for key, group in SCOPES.items() for p in group}
FAMILIES = ("building", "tree", "road", "water", "sequence", "absent")


def inventory():
    cases = {p: requests(p) for p in PANELS}
    launches = [
        (spec["tile"], *spec["start"][:2]) for group in cases.values() for spec in group.values()
    ]
    if (
        len(launches) != 576
        or len(set(launches)) != 576
        or set(SCENE) != set(cases)
        or {k[0] for k in launches} != set(locations()) - set(TILES)
    ):
        raise ValueError("unexpected command list")
    return cases


def recipe():
    cases = inventory()
    files = [
        LOCK,
        EAST_LOCK,
        INDEX,
        ROOT / INSPECT,
        Path(__file__).resolve(),
        ROOT / "tools/water_study.py",
        ROOT / "src/bevflight/vision/alignment.py",
        ROOT / "src/bevflight/active_survey.py",
        ROOT / "src/bevflight/instructions.py",
        ROOT / "tools/command_study.py",
        ROOT / "tools/cue_outcomes.py",
        ROOT / "tools/score_zurich.py",
        *(KIT / "compact").glob("*.onnx"),
    ]
    for m in ARMS:
        files.extend(
            [OUTPUT / m / "maps/tiles.json", OUTPUT / m / "model.json", OUTPUT / m / "prob.onnx"]
        )
        if AlignedMap(OUTPUT / m / "maps").digest != read(INDEX)["packs"][m]["sha256"]:
            raise ValueError("predicted maps changed")
    return dict(
        scenario="Development reflight, 576 historical prompts, 55 non-fitting tiles. No new geographic holdout.",
        smoke_test=["east1/water-01", "east1/water-02", "east1/tree-02", "east1/absent-05"],
        arms=list(ARMS),
        panels=list(PANELS),
        architecture="Compact five-frame sensing and independent oblique verifier, unchanged. Only the previous chart is replaced.",
        scoring="Use the existing generic-water score. Three distinct positions within five seconds. 10 m localization, requested turns, final position and motion checks. No turn if absent.",
        command_hash=hashlib.sha256(dumps(cases, compact=True).encode()).hexdigest(),
        files={str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
    )


def flight(root, key, spec, net, ins, guide):
    request = Request.from_json(spec)
    optical = verifier(ins, request.order.cue)
    return fly_active(root, net, request, optical, guide, name=key, viewer=True)


def capture(run, spec, stamp, path):
    request = Request.from_json(spec)
    row = readout(run, request)
    proof = run.search.optical_proof
    record = trace(run)
    record["steps"] = [
        [round(t.time, 3), *np.round(t.acceleration, 5), round(t.clearance, 6)] for t in run.ticks
    ]
    if run.chart_digest != stamp["prior"]:
        raise ValueError("different survey")
    path.write_bytes(gzip.compress(dumps(record, compact=True).encode(), compresslevel=3, mtime=0))
    row.update(
        flight=score(run, "fixed", request.route()),
        end=run.ticks[-1].state.position,
        map_used=request.order.cue in SUPPORTED,
        proof=[{k: v for k, v in frame.items() if k != "photo"} for frame in proof],
        runtime=stamp,
        archive=digest(path),
    )
    return json.loads(dumps(row))


def check_row(row, stamp, spec, path=None):
    order = Request.from_json(spec)
    if (
        row["request"] != spec
        or row["order"] != order.order.as_dict()
        or row["runtime"] != stamp
        or len(row["archive"]) != 64
        or row["map_used"] != (order.order.cue in SUPPORTED)
    ):
        raise ValueError("mismatched request")
    proof = row["proof"]
    if row["legs"]:
        times = [x["time"] for x in proof]
        if len(times) != 3 or times != sorted(set(times)) or times[-1] - times[0] > 5:
            raise ValueError("invalid evidence window")
        if order.order.cue in (Land.ROAD, Land.WATER) and any(f["pixel"] is None for f in proof):
            raise ValueError("out-of-view surface")
    elif proof:
        raise ValueError("unexpected turn")
    if path is None:
        return
    if digest(path) != row["archive"]:
        raise ValueError("different flight")
    raw = json.loads(gzip.decompress(path.read_bytes()))
    obs = [{k: v for k, v in frame.items() if k != "photo"} for frame in raw["proof"]]
    t = np.asarray(raw["track"])
    dynamics = np.asarray(raw["steps"])
    if (
        obs != proof
        or len(t) != len(dynamics)
        or not np.isfinite(t).all()
        or not np.isfinite(dynamics).all()
        or abs(t[-1, 0] - row["flight"]["time_s"]) > 0.0001
        or not np.allclose(t[:, 0], np.arange(len(t)) * 0.1, rtol=0, atol=1e-6)
        or not np.allclose(t[-1, 1:4], row["end"], rtol=0, atol=1e-4)
        or abs(dynamics[:, -1].min() - row["flight"]["min_gap_m"]) > 1e-5
    ):
        raise ValueError("unmatched trajectory")
    if proof:
        indices = [round(f["time"] * 10) for f in proof]
        if np.min(np.linalg.norm(np.diff(t[indices, 1:3], axis=0), axis=1)) < 3 - 0.0002:
            raise ValueError("a repeated image was counted as a new view")


def run_panel(a, mode, p, stamp, tasks, guide, runtime):
    dest = OUT / mode / (p + ".json")
    folder = a.storage / "aligned-cues" / mode / p
    if not a.check:
        folder.mkdir(parents=True, exist_ok=True)
    previous = read(dest) if a.check else {}
    cases = {}
    for key, spec in tasks.items():
        log = folder / (key + ".json")
        raw = folder / (key + ".json.gz")
        if a.check:
            row = previous["cases"][key]
        elif a.resume and log.exists() and raw.exists():
            row = read(log)
        else:
            root = getattr(a, locations()[spec["tile"]][0])
            run = flight(root, key, spec, *runtime, guide)
            row = capture(run, spec, stamp, raw)
            log.write_text(dumps(row) + "\n")
        check_row(row, stamp, spec, raw if a.verify or not a.check else None)
        cases[key] = row
        if not a.check:
            print(
                mode, p, key, reason(key, row), row["status"], row["flight"]["time_s"], flush=True
            )
    summary = audit(tasks, cases)
    report = dict(runtime=stamp, panel=p, summary=summary, cases=cases)
    if a.check:
        if previous != report:
            raise ValueError("command grades changed")
    else:
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(dumps(report) + "\n")
    print(
        mode,
        p,
        summary["passed"],
        summary["groups"]["absent"]["passed"],
        summary["unsafe"],
        flush=True,
    )


def statistics(rows):
    summary = {}
    for arm in ("topology", *ARMS):
        missed = [r["id"] for r in rows if r[arm] != "pass"]
        counts = Counter(r[arm] for r in rows)
        recovery = [r["id"] for r in rows if r["topology"] != "pass" and r[arm] == "pass"]
        loss = [r["id"] for r in rows if r["topology"] == "pass" and r[arm] != "pass"]
        summary[arm] = dict(
            n=len(rows),
            passed=counts["pass"],
            missed=missed,
            outcomes=dict(counts),
            recovered=recovery,
            lost=loss,
            safe=sum(r[arm + "_safe"] for r in rows),
            collision=sum(not r[arm + "_free"] for r in rows),
            seconds=round(sum(r[arm + "_time"] for r in rows), 3),
            replans=sum(r[arm + "_replans"] for r in rows),
        )
    return summary


def compare(cases, check):
    table = []
    for p, items in cases.items():
        logs = {
            "topology": read(output(p, "topology")),
            **{m: read(OUT / m / (p + ".json")) for m in ARMS},
        }
        for key, spec in items.items():
            record = dict(
                id=p + "/" + key,
                region=SCENE[p],
                tile=spec["tile"],
                family=key.split("-")[0],
                prompt=spec["prompt"],
            )
            for m, report in logs.items():
                r = report["cases"][key]
                if r["request"] != spec:
                    raise ValueError("unmatched command")
                f = r["flight"]
                record.update(
                    {
                        m: reason(key, r),
                        m + "_time": f["time_s"],
                        m + "_safe": f["safe"],
                        m + "_free": f["collision_free"],
                        m + "_replans": f["replans"],
                        m + "_trigger_s": r["legs"][0]["time"] if r["legs"] else None,
                        m + "_error_m": r["reference_distance_m"],
                    }
                )
            table.append(record)
    groups = {}
    for scope in ("all", *SCOPES):
        subset = [r for r in table if scope == "all" or r["region"] == scope]
        group = {k: statistics([r for r in subset if r["family"] == k]) for k in FAMILIES}
        whole = statistics(subset)
        for m, v in whole.items():
            v["passed_all"] = (
                v["safe"] == v["n"]
                and not v["collision"]
                and all(10 * d[m]["passed"] > 9 * d[m]["n"] for d in group.values())
            )
        groups[scope] = dict(all=whole, families=group)
    stream = StringIO()
    w = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    for ext, data in (("csv", stream.getvalue()), ("json", dumps(groups) + "\n")):
        file = OUT / ("comparison." + ext)
        if check:
            if file.read_text() != data:
                raise ValueError("comparison changed")
        else:
            file.write_text(data)
    for m, entry in groups["all"]["all"].items():
        print(m, entry["passed"], entry["outcomes"], entry["passed_all"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--mode", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--panel", choices=PANELS, nargs="+", default=PANELS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--lock", action="store_true")
    p.add_argument("--compare", action="store_true")
    a = p.parse_args()
    file = OUT / "protocol.json"
    if a.lock:
        if file.exists() or a.check:
            p.error("already registered")
        OUT.mkdir(exist_ok=True, parents=True)
        file.write_text(
            dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe())) + "\n"
        )
        return
    if read(file)["recipe"] != recipe():
        raise ValueError("changed trial inputs")
    cases = inventory()
    if a.compare:
        return compare(cases, a.check)
    runtime = (None, None) if a.check else (Networks(KIT / "compact"), Inspector(ROOT / INSPECT))
    for mode in a.mode:
        guide = AlignedMap(OUTPUT / mode / "maps")
        stamp = dict(mode=mode, protocol=digest(file), prior=guide.digest)
        for panel in a.panel:
            run_panel(a, mode, panel, stamp, cases[panel], guide, runtime)


if __name__ == "__main__":
    main()
