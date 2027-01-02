"""Repeat the landmark panels with a separately versioned corroboration policy.

No destination coordinates. Optional outer panels use an immutable inventory
and the same estimator, thresholds, three-pose rule and turn audit everywhere.
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

from command_study import audit, choose
from field_trial import INSPECT, ROOT, digest, load, protocol
from outer_panel import OUTER, area
from score_zurich import score

from bevflight.active_survey import fly_active
from bevflight.command import Request, readout
from bevflight.model import Land
from bevflight.report import dumps, payload
from bevflight.vision.chart import Chart
from bevflight.vision.inspection import Inspector
from bevflight.vision.urban import Networks

BASE = ROOT / "reports"
MODELS = ROOT / "examples" / "zurich"
PANELS = dict(
    development="command-tasks",
    transfer="commands-transfer",
    field="commands-field",
    north="commands-north",
    south="commands-south",
    west="commands-west",
)
NEW = ("north", "south", "west")
LABELS = ("building", "tree", "road", "water", "sequence", "absent")
PROFILES = ("development", "transfer", "field")


def layout(panel):
    return BASE / (PANELS[panel] + ".json")


def source(panel):
    return "outer" if panel in NEW else "field" if panel == "field" else "charts"


def metadata(panel):
    path = MODELS / source(panel) / "tiles.json"
    return dict(
        profile="lite",
        pack=None,
        device="onnx",
        mode="corroborated-"
        + digest(ROOT / "src/bevflight/active_survey.py")[:12]
        + "-"
        + digest(ROOT / INSPECT)[:12]
        + "-"
        + digest(path)[:12],
    )


def design(root):
    """Fixed distribution of classes. Aerial reference *only* for task design.

    The names of the three draws label replicates. All eight tiles occur
    in each draw. One assignment per speed/height slot and cue family.
    """
    area(False, True)
    used = {}
    for rep, panel in enumerate(NEW):
        tasks = {}
        for index, group in enumerate(LABELS):
            for i in range(8):
                # Some areas contain no rivers. Prefer the lakeshore and
                # its tributaries for positive water tasks. Forest and
                # dense urban tiles also supply challenging negatives.
                j = (i + 3 * index + rep * 3) % 8
                if group == "water":
                    j = (0, 1, 2, 3, 6, 0, 1, 6)[(i + rep * 3) % 8]
                negative = Land.WATER
                if group == "absent":
                    j = (3, 4, 2, 5, 7, 0, 6, 3)[(i + rep * 3) % 8]
                    if j == 3:
                        negative = Land.BUILDING if (i + rep) % 2 else Land.ROAD
                    if j == 0:
                        negative = Land.ROAD
                seed = 903200 + rep * 1000 + index * 100 + i
                # Change the tile only if no scan of this physical class
                # and budget can be posed. Never consult a model or outcome.
                options = (0, 1, 2, 3, 6) if group == "water" else tuple(range(8))
                for k in dict.fromkeys([j, *options]):
                    try:
                        req = choose(root, group, OUTER[k], i, used, seed, absent_cue=negative)
                        break
                    except ValueError as err:
                        if "no bounded survey" not in str(err):
                            raise
                else:
                    raise ValueError("cannot construct a bounded survey")
                tasks[f"{group}-{i + 1:02d}"] = asdict(req)
            print(panel, group, flush=True)
        yield panel, tasks


def registry():
    data = protocol()
    files = [ROOT / p for p in data["sha256"] if not p.startswith("reports/")]
    files.extend(
        [
            ROOT / "src/bevflight/active_survey.py",
            ROOT / "src/bevflight/vision/chart.py",
            ROOT / "tools/active_study.py",
            ROOT / "tools/outer_panel.py",
            BASE / "outer-tiles.json",
        ]
    )
    files.extend(layout(key) for key in NEW)
    priors = load(MODELS / "outer/tiles.json")
    chart = Chart(MODELS / "outer")
    if priors["model_sha256"] != digest(MODELS / "charts/decoder.safetensors") or set(
        priors["tiles"]
    ) != set(OUTER):
        raise ValueError("outer model mismatch")
    files.append(MODELS / "outer/tiles.json")
    for name in OUTER:
        chart.probability(name, (0, 0, 1000, 1000), Land.WATER)
    starts = set()
    for panel in NEW:
        tasks = load(layout(panel))
        if {v["tile"] for v in tasks.values()} != set(OUTER) or len(tasks) != 48:
            raise ValueError("incomplete geographic coverage")
        for s in tasks.values():
            q = Request.from_json(s)
            starts.add((q.tile, *q.start[:2]))
    if len(starts) != 144:
        raise ValueError("duplicate launches")
    return dict(
        tiles=list(OUTER),
        families=list(LABELS),
        replicates=list(NEW),
        per_family=24,
        min_pass_fraction_exclusive=0.90,
        max_unsafe=0,
        sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(files))},
    )


def verify(panel, report):
    meta = metadata(panel)
    if any(report.get(k) != v for k, v in meta.items()) or any(
        v["runtime"] != meta for v in report["cases"].values()
    ):
        raise ValueError("policy changed")
    result = audit(load(layout(panel)), report["cases"])
    if result != report.get("summary"):
        raise ValueError("results mismatch")
    return result


def aggregate(folder, panels):
    counts = {k: dict(passed=0, total=0, failed=[]) for k in LABELS}
    unsafe = []
    starts = set()
    ends = set()
    for panel in panels:
        d = load(folder / (panel + ".json"))
        stats = verify(panel, d)
        unsafe.extend(panel + "/" + k for k in stats["unsafe"])
        for k, c in stats["groups"].items():
            counts[k]["passed"] += c["passed"]
            counts[k]["total"] += c["total"]
            counts[k]["failed"].extend(panel + "/" + v for v in c["failed"])
        for q in d["cases"].values():
            r = q["request"]
            starts.add((r["tile"], *r["start"][:2]))
            ends.add((r["tile"], *(round(v, 1) for v in q["end"][:2])))
    return dict(
        groups=counts,
        unique_starts=len(starts),
        unique_final_positions=len(ends),
        total=sum(v["total"] for k, v in counts.items() if k != "absent"),
        passed=sum(v["passed"] for k, v in counts.items() if k != "absent"),
        unsafe=unsafe,
        accepted=not unsafe and all(v["passed"] > 0.90 * v["total"] for v in counts.values()),
    )


def fly_panel(a, panel):
    folder = a.cache / panel if a.cache else None
    if folder:
        folder.mkdir(exist_ok=True, parents=True)
    data = metadata(panel)
    path = MODELS / source(panel)
    maps = a.outer if panel in NEW else a.field if panel == "field" else a.maps
    model = Networks(MODELS / "compact")
    inspection = Inspector(ROOT / INSPECT)
    prior = Chart(path)
    tasks = load(layout(panel))
    cases = {}
    for name, spec in tasks.items():
        req = Request.from_json(spec)
        log = folder / (name + ".json") if folder else None
        if a.resume and log and log.is_file() and log.with_suffix(".json.gz").is_file():
            row = load(log)
            if row["request"] != spec or row["runtime"] != data:
                raise ValueError("stale cache")
        else:
            run = fly_active(maps, model, req, inspection, prior, name=name, viewer=bool(folder))
            row = readout(run, req)
            row.update(
                flight=score(run, "fixed", req.route()),
                end=run.ticks[-1].state.position,
                runtime=data,
                additional_votes=run.search.windows,
            )
            if folder:
                trace = payload(run)
                if run.search.optical_proof:
                    trace["confirmation"] = run.search.optical_proof
                trace["display_title"] = [req.order.describe("en"), req.order.describe("zh")]
                with gzip.open(log.with_suffix(".json.gz"), "wt", compresslevel=2) as fp:
                    fp.write(dumps(trace, compact=True))
                log.write_text(dumps(row) + "\n")
            del run
            row = json.loads(dumps(row))
        cases[name] = row
        event = row["legs"][0]["landmark"] if row["legs"] else {}
        print(
            panel,
            name,
            row["status"],
            row["followed"],
            row["reference_distance_m"],
            event.get("source"),
            "safe",
            row["flight"]["safe"],
            flush=True,
        )
    result = dict(**data, cases=cases, summary=audit(tasks, cases))
    out = a.out / (panel + ".json")
    a.out.mkdir(exist_ok=True, parents=True)
    out.write_text(dumps(result) + "\n")
    print(panel, verify(panel, load(out)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    p.add_argument("--field", type=Path, default=ROOT / "runs/field")
    p.add_argument("--outer", type=Path, default=ROOT / "runs/outer")
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, default=BASE / "active")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--panels", nargs="+", choices=list(PANELS))
    p.add_argument("--design", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    lock = BASE / "outer-lock.json"
    if a.design:
        if lock.exists():
            p.error("use the frozen inventories")
        for panel, tasks in design(a.outer):
            layout(panel).write_text(dumps(tasks) + "\n")
        return
    if a.freeze:
        if lock.exists() or any((a.out / (q + ".json")).exists() for q in NEW):
            p.error("outer evaluation already exists")
        lock.write_text(dumps(registry()) + "\n")
        print(digest(lock))
        return
    if not a.panels:
        p.error("select --panels")
    if set(a.panels).intersection(NEW) and registry() != load(lock):
        raise ValueError("outer protocol is frozen")
    if a.summarize:
        if tuple(a.panels) not in (NEW, PROFILES):
            p.error("choose three panels in their published order")
        result = aggregate(a.out, a.panels)
        dst = a.out / ("outer.json" if tuple(a.panels) == NEW else "feedback.json")
        if a.check:
            if result != load(dst):
                raise ValueError("mismatched aggregate")
        else:
            dst.write_text(dumps(result) + "\n")
        print(result)
        return
    for panel in a.panels:
        if a.check:
            print(verify(panel, load(a.out / (panel + ".json"))))
        else:
            fly_panel(a, panel)


if __name__ == "__main__":
    main()
