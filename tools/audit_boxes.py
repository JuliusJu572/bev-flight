"""Audit registered boxes against the map only after flight.

This reads the public, independently viewable evidence, not the simulation
state. Count every projected cell over the inclusion threshold, including
nearby classes inside big rectangles. A repeatedly seen cell counts once
per frame here. Also report one accepted location per request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from bevflight.model import Land
from bevflight.vision.city_renderer import load_mesh_tile

ROOT = Path(__file__).resolve().parents[1]


def read(path, variable):
    s = path.read_text(encoding="utf8").strip()
    if not s.startswith(variable + "=") or not s.endswith(";"):
        raise ValueError(path)
    return json.loads(s[len(variable) + 1 : -1])


def inspect(root, item, flight):
    city = load_mesh_tile(root, item["tile"])
    target = Land[item["kind"].upper()]
    grid = city.grid
    cells = Counter()
    unique = {}
    weights = []

    def cls(x, y):
        i, j = grid.index(x, y)
        if not grid.contains(i, j) or not np.allclose(grid.centre(i, j), [x, y]):
            raise ValueError("unregistered measurement")
        return Land(city.semantic[j, i]).name.lower()

    for f in flight["views"]:
        for x, y, _, u, v, q, _, _, _ in f["cells"]:
            if q < 0.015 or not (0 <= u <= 512 and 0 <= v <= 336):
                raise ValueError("unexpected projected box")
            # Each cell is credited at most once in a single view.
            name = cls(x, y)
            cells[name] += 1
            unique[x, y] = name
            weights.append(q)
    cue = flight["cue"]
    label = None
    if cue:
        x, y = cue["point"][:2]
        label = cls(x, y)
        j, i = np.nonzero(city.semantic == target)
        xs, ys = grid.axes()
        dist = np.hypot(
            np.maximum(0.0, abs(xs[i] - x) - grid.cell / 2),
            np.maximum(0.0, abs(ys[j] - y) - grid.cell / 2),
        ).min()
        if abs(dist - item["gap"]) > 1e-5 or (x, y) not in unique:
            raise ValueError("localization or box mismatch")
    return dict(
        key=item["key"],
        tile=item["tile"],
        cue=item["kind"],
        frames=len(flight["views"]),
        samples=len(weights),
        classes=dict(cells),
        unique=dict(Counter(unique.values())),
        admitted_frames=sum(f["voted"] for f in flight["views"]),
        recognized=cue is not None,
        trigger_label=label,
        trigger_gap_m=item["gap"],
        peak_box=cue["peak_box"] if cue else None,
        followed=item["passed"],
        safe=item["safe"],
    )


def summary(rows):
    total = sum(r["samples"] for r in rows)
    unique = sum(sum(r["unique"].values()) for r in rows)
    hit = sum(r["classes"].get(r["cue"], 0) for r in rows)
    distinct = sum(r["unique"].get(r["cue"], 0) for r in rows)
    weights = [r["peak_box"] for r in rows if r["recognized"]]
    return dict(
        flights=len(rows),
        frames=sum(r["frames"] for r in rows),
        admitted=sum(r["admitted_frames"] for r in rows),
        cells=total,
        same_class=hit,
        share=hit / total if total else None,
        distinct_per_request=unique,
        same_class_distinct=distinct,
        median_peak=median(weights) if weights else None,
        exact_trigger=sum(r["trigger_label"] == r["cue"] for r in rows),
        near_trigger=sum(r["recognized"] and r["trigger_gap_m"] <= 10.0 for r in rows),
        passed=sum(r["followed"] and r["safe"] for r in rows),
    )


def audit(site, root):
    inventory = read(site / "landmark-data.js", "window.BOX_INDEX")
    tasks = json.loads((ROOT / "reports/command-tasks.json").read_text())
    keys = [k for k in tasks if k.split("-")[0] in {"building", "tree", "sequence"}]
    if list(inventory) != keys or len(keys) != 24:
        raise ValueError("unexpected or missing commands")
    rows = []
    for k in keys:
        p = site / "boxes" / (k + ".js")
        v = read(p, "window.BOX_SURVEYS[" + json.dumps(k) + "]")
        report = inspect(root, inventory[k], v)
        rows.append(dict(**report, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return dict(
        overall=summary(rows),
        cues={
            cue: summary([r for r in rows if r["cue"] == cue])
            for cue in sorted({r["cue"] for r in rows})
        },
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-root", type=Path, default=Path("runs/urban"))
    parser.add_argument("--site", type=Path, default=ROOT / "docs")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/boxes.json")
    args = parser.parse_args()
    data = audit(args.site, args.map_root)
    args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["overall"])
