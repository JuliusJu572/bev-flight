"""Fitted survey alignment, a third arm for all coordinate-free requests.

No route, render, camera vote or turn threshold is changed. Execute even
unchanged cues to test that the extra model does not alter them. Repeated
flights are paired controls and do not increase the distinct mission count.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from active_study import BASE, INSPECT, MODELS, NEW, ROOT, layout, source
from command_study import audit
from cue_outcomes import SCOPES, checked, compare, reason
from field_trial import digest, load
from survey_study import SURVEY
from valley_study import (
    AERIAL,
    COVER,
    PANEL,
    REPEAT,
    record,
)
from valley_study import LOCK as VALLEY_LOCK
from valley_study import protocol as previous
from verify_tiles import verify

from bevflight.report import dumps
from bevflight.vision.chart import Chart
from bevflight.vision.cover import Cover
from bevflight.vision.inspection import Inspector
from bevflight.vision.registration import RegisteredGuide, Registration
from bevflight.vision.urban import Networks

PANELS = sum(SCOPES.values(), ())
DEST = BASE / "registered"
LOCK = DEST / "protocol.json"
MODEL = MODELS / "registration"
WEIGHTS = MODEL / "registration.onnx"


def requests(p):
    return load(PANEL)[p] if p in REPEAT else load(layout(p))


def archive(p):
    return (
        "valley" if p in REPEAT else "outer" if p in NEW else "field" if p == "field" else "urban"
    )


def model(p):
    rgb = Chart(AERIAL if p in REPEAT else MODELS / source(p))
    geo = Cover(COVER if p in REPEAT else SURVEY)
    return RegisteredGuide(rgb, geo, Registration(WEIGHTS))


def protocol():
    if previous() != load(VALLEY_LOCK):
        raise ValueError("changed trial inputs")
    d = load(MODEL / "training.json")
    train = set(d["fit"])
    valid = set(d["calibration_tiles"])
    tiles = {r["tile"] for p in PANELS for r in requests(p).values()}
    if (
        len(train) != 16
        or len(valid) != 3
        or train & valid
        or (train | valid) & tiles
        or d["sha256"] != digest(WEIGHTS)
        or d["sources"] != digest(MODELS / "training-cover/tiles.json")
    ):
        raise ValueError("geographic overlap or different weights")
    items = [
        VALLEY_LOCK,
        ROOT / "tools/registered_study.py",
        ROOT / "tools/train_registration.py",
        ROOT / "src/bevflight/vision/registration.py",
        ROOT / "tools/cue_outcomes.py",
        WEIGHTS,
        MODEL / "training.json",
        MODELS / "training-cover/tiles.json",
        *(BASE / f"{a}-tiles.json" for a in ("valley", "field", "urban", "outer")),
    ]
    return dict(
        inspected=["review", "outer"],
        new=["valley"],
        affects=["water", "road"],
        sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in items},
        n_requests=sum(len(requests(p)) for p in PANELS),
        evaluation_tiles=sorted(tiles),
        unchanged="Replay all other cues. Compare their end positions, legs and flight scores.",
        rule="Use exactly the same physical and task checks as the two earlier arms.",
    )


def run(a, p):
    folder = a.cache / p
    folder.mkdir(parents=True, exist_ok=True)
    net, ins = Networks(MODELS / "compact"), Inspector(ROOT / INSPECT)
    guide = model(p)
    name = archive(p)
    root = getattr(a, name)
    verify(root, BASE / f"{name}-tiles.json")
    stamp = dict(arm="registered", panel=p, protocol=digest(LOCK), source=guide.digest)
    orders = requests(p)
    rows = {}
    for k, s in orders.items():
        log = folder / (k + ".json")
        g = folder / (k + ".json.gz")
        if a.resume and log.exists() and g.exists():
            r = load(log)
            if r["runtime"] != stamp or r["request"] != s or r["archive"] != digest(g):
                raise ValueError("different flight snapshot")
        else:
            r, t = record(root, k, s, "survey", net, ins, guide)
            with gzip.open(g, "wt", compresslevel=2, encoding="utf8") as fp:
                fp.write(dumps(t, compact=True))
            del t
            r.update(runtime=stamp, archive=digest(g))
            log.write_text(dumps(r) + "\n")
            r = load(log)
        rows[k] = r
        print(
            p,
            k,
            reason(k, r),
            r["status"],
            r["reference_distance_m"],
            r["flight"]["safe"],
            flush=True,
        )
    d = dict(runtime=stamp, cases=rows, summary=audit(orders, rows))
    (DEST / (p + ".json")).write_text(dumps(d) + "\n")
    print(p, d["summary"], flush=True)


def differences(p):
    orders = requests(p)
    data = load(DEST / (p + ".json"))
    meta = data["runtime"]
    guide = model(p)
    if meta != dict(arm="registered", panel=p, protocol=digest(LOCK), source=guide.digest):
        raise ValueError("invalid provenance")
    baseline, _ = checked(p, "survey")
    rows = data["cases"]
    if data["summary"] != audit(orders, rows):
        raise ValueError("stale scores")
    for k, r in rows.items():
        x = baseline[k]
        if r["runtime"] != meta or r["request"] != x["request"] or r["map_used"] != x["map_used"]:
            raise ValueError("changed request or prior")
        same = all(x[q] == r[q] for q in ("legs", "flight", "end", "status"))
        if not r["map_used"] and not same:
            raise ValueError("unrelated cue changed")
        if r["legs"]:
            times = [v["time"] for v in r["proof"]]
            if len(times) != 3 or times != sorted(set(times)) or times[-1] - times[0] > 5:
                raise ValueError("incomplete three-pose confirmation")
            if r["map_used"] and any(v["pixel"] is None for v in r["proof"]):
                raise ValueError("off-screen linear cue")
        elif r["proof"]:
            raise ValueError("orphan views")
        a, b = reason(k, x), reason(k, r)
        change = {
            ("pass", "pass"): "both_pass",
            ("pass", "miss"): "lost",
            ("miss", "pass"): "recovered",
            ("miss", "miss"): "both_failed",
        }[("pass" if a == "pass" else "miss", "pass" if b == "pass" else "miss")]
        yield dict(
            id=p + "/" + k,
            tile=r["request"]["tile"],
            group=k.split("-")[0],
            change=change,
            identical_flight_summary=same,
            map_used=r["map_used"],
            survey_outcome=a,
            registered_outcome=b,
            safe=r["flight"]["safe"],
        )


def compare_arm(rows):
    return compare(rows, ("survey", "registered"))


def summarize(panels):
    rows = [r for k in panels for r in differences(k)]
    groups = {
        k: compare_arm([r for r in rows if r["group"] == k])
        for k in sorted({r["group"] for r in rows})
    }
    good = all(g["registered"]["passed"] > 0.90 * g["n"] for g in groups.values())
    unsafe = [r["id"] for r in rows if not r["safe"]]
    return dict(
        groups=groups,
        positive=compare_arm([r for r in rows if r["group"] != "absent"]),
        negative=groups["absent"],
        unsafe=unsafe,
        accepted=not unsafe and good,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("urban", "field", "outer", "valley"):
        p.add_argument("--" + x, type=Path, default=ROOT / "runs" / x)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/registered")
    p.add_argument("--panels", nargs="+", choices=list(PANELS), default=list(PANELS))
    p.add_argument("--resume", action="store_true")
    choice = p.add_mutually_exclusive_group()
    for action in ("check", "summarize", "freeze"):
        choice.add_argument("--" + action, action="store_true")
    a = p.parse_args()
    if a.freeze:
        if DEST.exists() and any(DEST.glob("*.json")):
            p.error("freeze before any flight")
        DEST.mkdir(exist_ok=True)
        LOCK.write_text(dumps(protocol()) + "\n")
        print("protocol", digest(LOCK))
        return
    if load(LOCK) != protocol():
        raise ValueError("changed inputs")
    if not a.summarize and not a.check:
        for panel in a.panels:
            run(a, panel)
        return
    result = {s: summarize(group) for s, group in SCOPES.items()}
    path = DEST / "comparison.json"
    if a.check:
        if result != load(path):
            raise ValueError("stale summary")
    else:
        path.write_text(dumps(result) + "\n")
    for k, v in result.items():
        print(k, v["positive"]["registered"], v["negative"]["registered"], v["accepted"])


if __name__ == "__main__":
    main()
