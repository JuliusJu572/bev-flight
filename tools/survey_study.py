"""Independent run using an additional OGD-ZH land-cover prior.

Every route is flown again. Scoring, motion, RGB models, cue gates and
pose-spaced confirmation remain those of the frozen outer study. All panels
share one policy. The first outer draw informed the choice of this ablation.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from active_study import (
    BASE,
    INSPECT,
    LABELS,
    MODELS,
    NEW,
    PANELS,
    PROFILES,
    ROOT,
    layout,
    registry,
    source,
)
from command_study import audit
from field_trial import digest, load
from score_zurich import score

from bevflight.active_survey import fly_active
from bevflight.command import Request, readout
from bevflight.model import Land
from bevflight.report import dumps, payload
from bevflight.vision.chart import Chart
from bevflight.vision.cover import Cover, SurveyGuide
from bevflight.vision.inspection import Inspector
from bevflight.vision.urban import Networks

DEST = BASE / "canton"
LOCK = DEST / "protocol.json"
SURVEY = MODELS / "survey-map"


def config():
    if registry() != load(BASE / "outer-lock.json"):
        raise ValueError("original policy changed")
    paths = [
        ROOT / "tools/survey_study.py",
        ROOT / "tools/cadastral.py",
        ROOT / "src/bevflight/vision/cover.py",
        BASE / "outer-lock.json",
        BASE / "field-lock.json",
        SURVEY / "tiles.json",
        *[layout(k) for k in PANELS],
        *[MODELS / v / "tiles.json" for v in ("field", "outer", "charts")],
    ]
    cover = Cover(SURVEY)
    keys = {q["tile"] for p in PANELS for q in load(layout(p)).values()}
    if not keys.issubset(set(cover.keys)):
        raise ValueError("incomplete land cover")
    for key in keys:
        cover.read(key, (0, 0, 1000, 1000))
    return dict(
        arm="Lite+oblique+aerial+AV",
        inspected=["development", "transfer", "field", "north"],
        further_draws=["south", "west"],
        notice="Further launches on the same eight outer tiles. No new geographic holdout.",
        minimum_confirmations=3,
        allowed_unsafe=0,
        min_group_exclusive=0.90,
        sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
    )


def verify(panel, d):
    orders = load(layout(panel))
    protocol = digest(LOCK)
    if protocol != d["protocol"] or panel != d["panel"] or set(orders) != set(d["cases"]):
        raise ValueError("unmatched input")
    for key, row in d["cases"].items():
        if row["request"] != orders[key] or row["runtime"]["protocol"] != protocol:
            raise ValueError("different request or policy")
        cue = Request.from_json(orders[key]).order.cue
        if row["map_used"] != (cue in (Land.WATER, Land.ROAD)):
            raise ValueError("prior mixed into unsupported cue")
        proof = row["proof"]
        if row["legs"]:
            point = row["legs"][0]["landmark"]["point"]
            # Only map-assisted linear cues require the oblique view.
            # The ordinary BEV may see a tree or roof outside this camera.
            if len(proof) != 3 or any(
                (view["pixel"] is None and row["map_used"])
                or (
                    view["pixel"] is not None
                    and not (0 <= view["pixel"][0] < 512 and 0 <= view["pixel"][1] < 336)
                )
                for view in proof
            ):
                raise ValueError("missing camera confirmations " + key)
            t = [q["time"] for q in proof]
            if sorted(set(t)) != t or t[-1] - t[0] > 5 or len(point) != 3:
                raise ValueError("invalid event window")
        elif proof:
            raise ValueError("orphan confirmation")
    a = audit(orders, d["cases"])
    if d["summary"] != a:
        raise ValueError("invalid mission score")
    return a


def combined(panels):
    counts = {k: dict(passed=0, total=0, failed=[]) for k in LABELS}
    unsafe = []
    for panel in panels:
        report = load(DEST / (panel + ".json"))
        s = verify(panel, report)
        unsafe += [panel + "/" + k for k in s["unsafe"]]
        for key, sg in s["groups"].items():
            counts[key]["total"] += sg["total"]
            counts[key]["passed"] += sg["passed"]
            counts[key]["failed"] += [panel + "/" + k for k in sg["failed"]]
    return dict(
        groups=counts,
        unsafe=unsafe,
        total=sum(c["total"] for k, c in counts.items() if k != "absent"),
        passed=sum(c["passed"] for k, c in counts.items() if k != "absent"),
        accepted=not unsafe and all(c["passed"] > 0.90 * c["total"] for c in counts.values()),
    )


def fly(a, panel):
    tasks = load(layout(panel))
    root = a.outer if panel in NEW else (a.field if panel == "field" else a.maps)
    guide = SurveyGuide(Chart(MODELS / source(panel)), Cover(SURVEY))
    net = Networks(MODELS / "compact")
    inspector = Inspector(ROOT / INSPECT)
    cache = a.cache / panel
    cache.mkdir(exist_ok=True, parents=True)
    stamp = digest(LOCK)
    cases = {}
    for k, spec in tasks.items():
        req = Request.from_json(spec)
        log = cache / (k + ".json")
        if a.resume and log.exists() and log.with_suffix(".json.gz").exists():
            r = load(log)
            if r["request"] != spec or r["runtime"]["protocol"] != stamp:
                raise ValueError("stale cache")
        else:
            run = fly_active(root, net, req, inspector, guide, name=k, viewer=True)
            r = readout(run, req)
            proof = run.search.optical_proof
            evidence = [{k: v for k, v in e.items() if k != "photo"} for e in proof]
            r.update(
                flight=score(run, "fixed", req.route()),
                end=run.ticks[-1].state.position,
                runtime=dict(protocol=stamp, sources=guide.digest),
                map_used=req.order.cue in (Land.WATER, Land.ROAD),
                proof=evidence,
            )
            trace = payload(run)
            trace["confirmation"] = proof
            trace["display_title"] = [req.order.describe("en"), req.order.describe("zh")]
            trace["survey_prior"] = r["map_used"]
            with gzip.open(
                log.with_suffix(".json.gz"), "wt", compresslevel=2, encoding="utf8"
            ) as fp:
                fp.write(dumps(trace, compact=True))
            del trace, run
            log.write_text(dumps(r) + "\n")
            r = json.loads(dumps(r))
        cases[k] = r
        print(
            panel,
            k,
            r["status"],
            r["followed"],
            r["reference_distance_m"],
            r["flight"]["safe"],
            flush=True,
        )
    d = dict(protocol=stamp, panel=panel, cases=cases, summary=audit(tasks, cases))
    s = verify(panel, d)
    (DEST / (panel + ".json")).write_text(dumps(d) + "\n")
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    p.add_argument("--field", type=Path, default=ROOT / "runs/field")
    p.add_argument("--outer", type=Path, default=ROOT / "runs/outer")
    p.add_argument("--cache", type=Path, default=ROOT / "runs/canton-flights")
    p.add_argument("--panels", nargs="+", choices=list(PANELS), default=list(PANELS))
    p.add_argument("--resume", action="store_true")
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--freeze", action="store_true")
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.freeze:
        if LOCK.exists() or DEST.exists() and list(DEST.glob("*.json")):
            p.error("already frozen")
        DEST.mkdir(exist_ok=True)
        LOCK.write_text(dumps(config()) + "\n")
        print("protocol", digest(LOCK))
        return
    if config() != load(LOCK):
        raise ValueError("frozen inputs changed")
    if not a.check and not a.summarize:
        for panel in a.panels:
            print(panel, fly(a, panel), flush=True)
        return
    result = {
        k: combined(q) for k, q in [("feedback", PROFILES), ("outer", NEW), ("remaining", NEW[1:])]
    }
    target = DEST / "summary.json"
    if a.check:
        if load(target) != result:
            raise ValueError("aggregate mismatch")
    else:
        target.write_text(dumps(result) + "\n")
    print(result)


if __name__ == "__main__":
    main()
