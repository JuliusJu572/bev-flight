"""Describe matched four-way decisions after the flights.

Each new region contains only eight tiles. Instead of treating launches, camera
poses or 5 m cells as independent aircraft, report how the paired difference
changes if each tile in turn is left out. These are sensitivity ranges,
not confidence intervals. Inputs are the unfiltered per-flight logs.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from io import StringIO
from itertools import combinations

from active_study import BASE, LABELS
from cue_outcomes import SCOPES as ORIGINAL_SCOPES
from cue_outcomes import path, reason
from field_trial import load
from registered_study import DEST
from topology_study import ALL, FINAL, inspect, output

from bevflight.report import dumps

METHODS = ALL
SCOPES = dict(**ORIGINAL_SCOPES, east=FINAL)
PAIR = tuple(combinations(METHODS, 2))
JSON = BASE / "cue-statistics.json"
CSV = BASE / "cue-statistics.csv"


def points(rows, before, after):
    changes = Counter()
    by_tile = Counter()
    count = Counter()
    for r in rows:
        a, b = (int(r[k] == "pass") for k in (before, after))
        changes[b - a] += 1
        by_tile[r["tile"]] += b - a
        count[r["tile"]] += 1
    gain = changes[1] - changes[-1]
    omit = {
        key: round(100 * (gain - by_tile[key]) / (len(rows) - n), 4)
        for key, n in sorted(count.items())
        if n < len(rows)
    }
    return dict(
        recovered=changes[1],
        lost=changes[-1],
        pp=round(100 * gain / len(rows), 4),
        without_tile_pp=omit,
    )


def source_report(p, m):
    if p in FINAL or m == "topology":
        return output(p, m)
    if m == "registered":
        return DEST / (p + ".json")
    return path(p, m)


def collect(scope, panels):
    for p in panels:
        data = [
            (inspect(p, m) if p in FINAL or m == "topology" else load(source_report(p, m)))[
                "cases"
            ]
            for m in METHODS
        ]
        if len(data[0]) != 48 or any(set(d) != set(data[0]) for d in data):
            raise ValueError(f"{p}: different task sets")
        for k in data[0]:
            req = data[0][k]["request"]
            family = k.split("-")[0]
            record = dict(
                id=p + "/" + k,
                scope=scope,
                family=family,
                tile=req["tile"],
                label=data[0][k]["order"]["cue"],
                prompt=req["prompt"],
                start_x=req["start"][0],
                start_y=req["start"][1],
                start_z=req["start"][2],
                heading_deg=req["yaw_deg"],
                speed_mps=req["speed"],
                perturbed=req["perturb"],
                scan_m=req["scan_m"],
            )
            if record["label"] == "tree":
                for field in ("flight", "end", "legs", "status"):
                    if not all(d[k][field] == data[0][k][field] for d in data[1:]):
                        raise ValueError("unexpected change to a tree flight")
            for method, d in zip(METHODS, data, strict=True):
                r = d[k]
                if r["request"] != req:
                    raise ValueError("unmatched prompt")
                first = r["legs"][0] if r["legs"] else None
                f = r["flight"]
                record[method] = reason(k, r)
                values = dict(
                    state=r["status"],
                    x=r["end"][0],
                    y=r["end"][1],
                    z=r["end"][2],
                    safe=int(f["safe"]),
                    contact=int(not f["collision_free"]),
                    km=f["distance_m"] / 1000,
                    time_s=f["time_s"],
                    scans=f["observations"],
                    replans=f["replans"],
                    first_s=first["time"] if first else None,
                    lock_x=first["landmark"]["point"][0] if first else None,
                    lock_y=first["landmark"]["point"][1] if first else None,
                    error_m=r["reference_distance_m"],
                )
                record.update({method + "_" + key: value for key, value in values.items()})
            yield record


def group(rows):
    result = dict(n=len(rows))
    for m in METHODS:
        counter = Counter(r[m] for r in rows)
        values = {(r["tile"], round(r[m + "_x"], 1), round(r[m + "_y"], 1)) for r in rows}
        result[m] = dict(
            passed=counter.pop("pass", 0),
            errors=dict(counter),
            endpoints=len(values),
            contacts=sum(r[m + "_contact"] for r in rows),
            unsafe=sum(not r[m + "_safe"] for r in rows),
            distance_km=round(sum(r[m + "_km"] for r in rows), 4),
            scans=sum(r[m + "_scans"] for r in rows),
            replans=sum(r[m + "_replans"] for r in rows),
        )
    for a, b in PAIR:
        result[a + "_to_" + b] = points(rows, a, b)
    return result


def describe(rows):
    positive = [r for r in rows if r["family"] != "absent"]
    groups = {name: group([r for r in rows if r["family"] == name]) for name in LABELS}
    by_speed = {
        str(int(s)): group([r for r in positive if r["speed_mps"] == s])
        for s in sorted({r["speed_mps"] for r in positive})
    }
    lighting = {
        name: group([r for r in positive if r["perturbed"] == flag])
        for flag, name in ((True, "perturbed"), (False, "clean"))
    }
    return dict(
        requests=len(rows),
        starts=len({(r["tile"], r["start_x"], r["start_y"]) for r in rows}),
        tiles=len({r["tile"] for r in rows}),
        all=group(rows),
        positive=group(positive),
        groups=groups,
        by_speed=by_speed,
        lighting=lighting,
        accepted={
            m: all(
                10 * d[m]["passed"] > 9 * d["n"] and d[m]["unsafe"] == 0 for d in groups.values()
            )
            for m in METHODS
        },
    )


def audit(r, ab, bc):
    for family, d in r["groups"].items():
        if d["n"] != 24:
            raise ValueError("family size")
        for m in METHODS[:3]:
            source = bc if m == "registered" else ab
            ref = source["groups"][family][m]
            if d[m]["passed"] != ref["passed"] or d[m]["errors"] != ref["reasons"]:
                raise ValueError("per-cue discrepancy")
    if r["accepted"]["registered"] != bc["accepted"] or any(
        r["accepted"][m] != ab[m]["accepted"] for m in METHODS[:2]
    ):
        raise ValueError("acceptance mismatch")


def build():
    ab, bc = load(BASE / "cue-comparison.json"), load(DEST / "comparison.json")
    all_rows = []
    out = {}
    for scope, panels in SCOPES.items():
        rows = list(collect(scope, panels))
        stats = describe(rows)
        if scope != "east":
            audit(stats, ab[scope], bc[scope])
        if stats["starts"] != 144 or any(v["n"] != 24 for v in stats["groups"].values()):
            raise ValueError("wrong launch or family count")
        out[scope] = stats
        all_rows.extend(rows)
    if len({r["id"] for r in all_rows}) != 576:
        raise ValueError("trial IDs")
    out["pooled"] = describe(all_rows)
    body = StringIO()
    w = csv.DictWriter(body, fieldnames=list(all_rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(all_rows)
    return out, body.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    stats, csv_data = build()
    if args.check:
        if load(JSON) != stats or CSV.read_text(encoding="utf8") != csv_data:
            raise ValueError("stale decision table")
    else:
        JSON.write_text(dumps(stats) + "\n", encoding="utf8")
        CSV.write_text(csv_data, encoding="utf8")
    for k, d in stats.items():
        print(
            k,
            d["starts"],
            d["tiles"],
            *[
                str(d["positive"][m]["passed"]) + "+" + str(d["groups"]["absent"][m]["passed"])
                for m in METHODS
            ],
            d["accepted"],
        )


if __name__ == "__main__":
    main()
