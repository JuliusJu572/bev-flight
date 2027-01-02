"""Map-assisted comparison for 168 new, coordinate-free requests.

Keep this experiment apart from the two rigid cameras. The inspection
camera here can turn. A class distribution may guide it. The reference
is inaccessible until the flight ends. No YOLO result is used in this arm.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from cue_outcomes import reason
from extended_audit import swept
from fused_maps import KIT, ROOT, digest, read
from survey_commands import INSPECT, capture, check_row, flight
from transfer_alignment import atlas, record
from transfer_area import AREA, REGIONS, REPORT
from transfer_prompts import COMMANDS, GROUPS

from bevflight.command import Request
from bevflight.vision.inspection import Inspector
from bevflight.vision.urban import Networks

OUT = REPORT / "inspection"
METHODS = ("patrol", "context", "distil")


def judge(key, row):
    r = Request.from_json(row["request"])
    if row["flight"]["case"] != key or row["flight"]["tile"] != r.tile:
        raise ValueError("incorrect flight")
    c = row["swept"]
    if c["contact"] or c["fence"]:
        return "physical"
    for leg, rule in zip(row["legs"], r.order.legs, strict=False):
        if (
            leg["turn"] != ("left" if rule.turn > 0 else "right")
            or leg["metres"] != rule.metres
            or leg["valid"]
            != (
                0.8 <= leg["along_m"] / rule.metres <= 1.2
                and leg["error_deg"] <= 20
                and leg["aligned_s"] >= 1
            )
        ):
            raise ValueError("movement audit failed")
    if row["followed"] and len(row["legs"]) != len(r.order.legs):
        raise ValueError("missing turn")
    return reason(key, row)


def description(rows):
    counts = Counter(r["outcome"] for r in rows)
    return dict(
        total=len(rows),
        passed=counts["pass"],
        safe=sum(r["outcome"] != "physical" for r in rows),
        collisions=sum(r["swept"]["contact"] for r in rows),
        geofences=sum(r["swept"]["fence"] for r in rows),
        outcomes=counts,
        misses=[r["flight"]["case"] for r in rows if r["outcome"] != "pass"],
        searches=sum(r["inspection_frames"] for r in rows),
        replans=sum(r["flight"]["replans"] for r in rows),
        seconds=round(sum(r["flight"]["time_s"] for r in rows), 1),
    )


def summary(records):
    rows = list(records.values())
    families = {
        g: description([v for k, v in records.items() if k.rsplit("-", 1)[0] == g]) for g in GROUPS
    }
    if any(v["total"] != 24 for v in families.values()):
        raise ValueError("unbalanced experiment")
    end = {(v["request"]["tile"], *np.round(v["end"][:2], 1)) for v in rows}
    full = description(rows)
    return dict(
        all=full,
        families=families,
        areas={
            s: description([v for v in rows if AREA[v["request"]["tile"]] == s]) for s in REGIONS
        },
        endpoints=len(end),
        accepted=full["safe"] == len(rows)
        and all(10 * v["passed"] > 9 * v["total"] for v in families.values()),
    )


def run(a, version):
    tasks = read(COMMANDS)
    guide = atlas("transfer", a.arm)
    stamp = dict(prior=guide.digest, protocol=version, method=a.arm)
    folder = a.storage / "transfer/inspection" / a.arm
    target = OUT / (a.arm + ".json")
    old = read(target) if a.check else {}
    if not a.check:
        folder.mkdir(exist_ok=True, parents=True)
        runtime = (Networks(KIT / "compact"), Inspector(ROOT / INSPECT))
    rows = {}
    for i, (k, spec) in enumerate(tasks.items(), 1):
        path = folder / (k + ".gz")
        file = path.with_suffix(".json")
        if a.check:
            row = old["cases"][k]
        elif a.resume and path.exists() and file.exists():
            row = read(file)
        else:
            raw = flight(a.maps, k, spec, *runtime, guide)
            row = capture(raw, spec, stamp, path)
            g = raw.scene.grid
            xyz = np.array([v.state.position for v in raw.ticks])
            gap, ban, n = swept(
                g, raw.scene.top, raw.scene.mission.geofences(g), xyz, raw.scene.limits.radius
            )
            row["swept"] = dict(
                columns=n,
                contact=bool(gap.min() <= 0),
                fence=bool(ban.any()),
                gap_m=round(float(gap.min()), 6),
            )
            row["outcome"] = judge(k, row)
            record(file, row, False)
        check_row(row, stamp, spec, path if a.verify else None)
        if judge(k, row) != row["outcome"] or (a.verify and row != read(file)):
            raise ValueError("changed inspection record")
        rows[k] = row
        if not a.check:
            print(a.arm, i, k, row["outcome"], row["status"], len(row["legs"]), flush=True)
    result = summary(rows)
    record(target, dict(stamp=stamp, cases=rows, summary=result), a.check)
    print(a.arm, result["all"]["passed"], result["accepted"], result["all"]["misses"])


if __name__ == "__main__":
    from transfer_lock import LOCK, frozen

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--arm", required=True, choices=METHODS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    frozen()
    run(a, digest(LOCK))
