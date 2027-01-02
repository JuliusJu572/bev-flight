"""Post-flight river-vs-water audit on the frozen command set.

Keep the original denominator and broad scores. A pool alone should not be
evidence of a river. Tag the original scan geometry before looking at which
cell won. Consecutive launches can intersect the same geographical feature.
"""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter

import numpy as np
from cue_statistics import METHODS, SCOPES, reason, source_report
from hydrography import NAMES, OUT, SIZE, grids, read
from topology_study import requests

from bevflight.command import Request
from bevflight.report import dumps

AXIS = (np.arange(SIZE) + 0.5) * 5


def coordinate_frame(q):
    a = np.deg2rad(q.yaw_deg)
    dx, dy = AXIS[None, :] - q.start[0], AXIS[:, None] - q.start[1]
    return (
        dx * np.cos(a) + dy * np.sin(a),
        np.abs(dy * np.cos(a) - dx * np.sin(a)),
    )


def strip(q):
    f, d = coordinate_frame(q)
    return (f >= 55.0) & (f <= q.scan_m + 40.0) & (d < 24.0)


def visibility_window(q):
    f, d = coordinate_frame(q)
    return (f >= -95) & (f <= q.scan_m + 205) & (d < 130)


def nearest(q, planes, point, layer=None):
    """Distance to the closest reference cell footprint, same as command.readout."""
    x0, y0, x1, y1 = q.route().crop
    field = planes[y0 // 5 : y1 // 5, x0 // 5 : x1 // 5]
    j, i = np.nonzero(field == layer if layer is not None else field)
    if not len(j):
        return "none", None
    delta = np.hypot(
        np.maximum(abs(x0 + AXIS[i] - point[0]) - 2.5, 0.0),
        np.maximum(abs(y0 + AXIS[j] - point[1]) - 2.5, 0.0),
    )
    idx = int(delta.argmin())
    return NAMES[int(field[j[idx], i[idx]])], float(delta[idx])


def describe(q, planes):
    # The task generator uses the same prospective strip. This is not a
    # field of view or proof that the aircraft can see beneath a tree.
    prospective = strip(q)
    candidates = planes * prospective
    counts = np.bincount(candidates.ravel(), minlength=len(NAMES))
    if counts[1:].sum() < 20:
        raise ValueError("different task design")
    dominant = int(1 + np.argmax(counts[1:]))
    return {
        "opportunity": NAMES[dominant],
        "river_opportunity": bool(counts[1] >= 20),
        **{v + "_cells": int(counts[i]) for i, v in enumerate(NAMES) if i},
    }


def outcome(name, q, record, m):
    reason_code = reason(name, record)
    closest = "none"
    river_gap = None
    if record["legs"]:
        pt = record["legs"][0]["landmark"]["point"]
        closest, gap = nearest(q, m, pt)
        _, river_gap = nearest(q, m, pt, 1)
        if gap != record["reference_distance_m"]:
            raise ValueError("original footprint distance mismatch")
        if gap is not None and gap > 10:
            closest = "outside"
    passed = reason_code == "pass"
    literal = bool(passed and river_gap is not None and river_gap <= 10)
    return dict(
        result=reason_code,
        nearest=closest,
        river_pass=literal,
        river_gap_m=None if river_gap is None else round(river_gap, 3),
    )


def audit():
    maps = grids()
    all_rows = []
    for scope, panels in SCOPES.items():
        for panel in panels:
            orders = requests(panel)
            reports = {s: read(source_report(panel, s))["cases"] for s in METHODS}
            for name, raw in orders.items():
                if not name.startswith("water-"):
                    continue
                q = Request.from_json(raw)
                grid = maps[q.tile]
                row = dict(
                    scope=scope,
                    panel=panel,
                    case=name,
                    tile=q.tile,
                    prompt=q.prompt,
                    **describe(q, grid),
                )
                for method, records in reports.items():
                    r = records[name]
                    if raw != r["request"]:
                        raise ValueError("different design")
                    row.update({method + "_" + k: v for k, v in outcome(name, q, r, grid).items()})
                all_rows.append(row)
    if len(all_rows) != 96:
        raise ValueError("missing requests")
    data = io.StringIO()
    csv_out = csv.DictWriter(data, fieldnames=list(all_rows[0]), lineterminator="\n")
    csv_out.writeheader()
    csv_out.writerows(all_rows)
    return all_rows, data.getvalue()


def summarize(rows):
    result = dict(
        n=len(rows),
        dominant=dict(Counter(r["opportunity"] for r in rows)),
        river_opportunity=sum(r["river_opportunity"] for r in rows),
    )
    for m in METHODS:
        result[m] = dict(
            broad=sum(r[m + "_result"] == "pass" for r in rows),
            literal=sum(r[m + "_river_pass"] for r in rows),
            opportunities_passed=sum(
                r[m + "_river_pass"] and r["river_opportunity"] for r in rows
            ),
            matches=dict(Counter(r[m + "_nearest"] for r in rows if r[m + "_result"] == "pass")),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    rows, table = audit()
    analysis = {s: summarize([q for q in rows if q["scope"] == s]) for s in SCOPES}
    analysis["pooled"] = summarize(rows)
    for s, summary in analysis.items():
        print(
            s,
            summary["dominant"],
            summary["river_opportunity"],
            [
                (m, summary[m]["broad"], summary[m]["literal"], summary[m]["opportunities_passed"])
                for m in METHODS
            ],
        )
    for file, text in [("original.json", dumps(analysis) + "\n"), ("original.csv", table)]:
        f = OUT / file
        if a.check:
            if f.read_text("utf8") != text:
                raise ValueError("stale " + file)
        else:
            f.write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()
