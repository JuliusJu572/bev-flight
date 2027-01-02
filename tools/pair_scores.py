"""Compare complete coordinate-free flights and separately audit the fused 3-D points."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from io import StringIO

import numpy as np
from air_pairs import OUT, digest, plans, read
from pair_protocol import LOCK, RADII, approved, arms, frozen, outcome

from bevflight.report import dumps


def item(key, row):
    checks = row["checks"]
    steps = row["legs"]
    hit = steps[0]["landmark"] if steps else None
    stamps = {v["time"] for v in checks}
    boxed = {v["time"] for v in checks if v["supported"]}
    xyz = [v["estimate_error_m"] for v in checks if v["estimate_error_m"] is not None]
    good = [v for v in checks if v["exact_class"]]
    cams = {r["camera"] for r in checks}
    f = row["flight"]
    return dict(
        id=key,
        family=key.split("_", 1)[-1].rsplit("-", 1)[0],
        method=row["design"] + "-" + row["mode"],
        tile=row["request"]["tile"],
        prompt=row["request"]["prompt"],
        expected=not row["absent"],
        trigger=bool(hit),
        turns=len(steps),
        status=row["status"],
        nominal=row["verdict"],
        strict=outcome(row),
        direct=bool(boxed),
        both=len(cams) == 2,
        votes=len(stamps),
        boxes=len(boxed),
        views=" ".join(sorted(cams)),
        rays=len(checks),
        exact=len(good),
        anchors=sum(r["anchor"] for r in checks),
        matches_3d=approved(checks),
        no_anchor_3d=approved(checks, exclude_anchors=True),
        trigger_s=steps[0]["time"] if hit else None,
        frames=row["frames"],
        median_3d_m=float(np.median(xyz)) if xyz else None,
        nearest_xy_m=row["reference_distance_m"],
        elapsed_s=f["time_s"],
        replans=f["replans"],
        stop_mps=f["final_speed_mps"],
        contact=row["swept_contact"],
        fence=row["fence"],
        safe=bool(f["safe"]) and not row["swept_contact"] and not row["fence"],
        min_gap_m=f["min_gap_m"],
        trace=row["track"],
        **{"within_" + str(r): outcome(row, r) for r in RADII},
    )


def frac(k, n):
    return k / n if n else None


def describe(data):
    total = len(data)
    yes = [x for x in data if x["expected"]]
    triggered = [x for x in yes if x["trigger"]]
    direct = [x for x in triggered if x["direct"]]
    diff = [x["median_3d_m"] for x in triggered if x["median_3d_m"] is not None]
    rays = sum(x["rays"] for x in data)
    commands = Counter(r["nominal"] for r in data)
    precise = Counter(r["strict"] for r in data)
    return dict(
        n=total,
        positive=len(yes),
        negative=total - len(yes),
        triggers=len(triggered),
        false_turns=sum(x["trigger"] and not x["expected"] for x in data),
        unconfirmed=len(yes) - len(triggered),
        nominal=commands["pass"],
        strict=precise["pass"],
        positive_nominal=sum(x["nominal"] == "pass" for x in yes),
        positive_precise=sum(x["strict"] == "pass" for x in yes),
        both_views=sum(r["both"] for r in triggered),
        box_confirmed=len(direct),
        box_confirmed_pass=sum(x["strict"] == "pass" for x in direct),
        fallback_pass=sum(x["strict"] == "pass" and not x["direct"] for x in triggered),
        votes_without_anchors=sum(x["no_anchor_3d"] for x in triggered),
        quantiles_of_median_m=np.quantile(diff, [0.5, 0.9]).tolist() if diff else None,
        rays=rays,
        exact_pixels=frac(sum(x["exact"] for x in data), rays),
        anchors=sum(x["anchors"] for x in data),
        sensitivity={str(r): sum(x["within_" + str(r)] == "pass" for x in data) for r in RADII},
        reasons=dict(commands),
        strict_reasons=dict(precise),
        contacts=sum(x["contact"] for x in data),
        incursions=sum(x["fence"] for x in data),
        safe=sum(x["safe"] for x in data),
        replans=sum(x["replans"] for x in data),
        seconds=round(sum(x["elapsed_s"] for x in data), 2),
        scan_pairs=sum(x["frames"] for x in data),
    )


def matched(left, right):
    if left.keys() != right.keys():
        raise ValueError("missing matched case")
    out = {}
    for name in ("nominal", "strict"):
        win = [k for k in left if left[k][name] != "pass" and right[k][name] == "pass"]
        loss = [k for k in left if left[k][name] == "pass" and right[k][name] != "pass"]
        out[name] = dict(recovered=win, lost=loss, net=len(win) - len(loss))
    return out


def panel(rows):
    families = sorted({e["family"] for e in rows})
    summary = describe(rows)
    groups = {f: describe([r for r in rows if r["family"] == f]) for f in families}
    for level in ("nominal", "strict"):
        summary[level + "_above_90_all"] = all(
            v[level] * 10 > v["n"] * 9 and v["safe"] == v["n"] for v in groups.values()
        )
    return dict(all=summary, families=groups)


def write_pair(folder, data, table, check):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    for ext, content in (("csv", stream.getvalue()), ("json", dumps(data) + "\n")):
        path = folder / ("comparison." + ext)
        if check:
            if path.read_text() != content:
                raise ValueError("stale comparison")
        else:
            path.write_text(content)


def summary(folder, methods, tasks, pairs, version, check):
    table = []
    datasets = {}
    panels = {}
    hashes = {}
    for method in methods:
        report = folder / (method + ".json")
        logs = read(report)
        entries = logs["rows"]
        if set(entries) != set(tasks) or any(
            entries[k]["request"] != spec or entries[k]["key"] != k for k, spec in tasks.items()
        ):
            raise ValueError("command mismatch")
        hashes[method] = digest(report)
        items = {k: item(k, entries[k]) for k in tasks}
        measures = panel(list(items.values()))
        if (
            any(r["method"] != method for r in items.values())
            or measures["all"]["contacts"] != logs["contacts"]
            or measures["all"]["reasons"] != logs["reasons"]
        ):
            raise ValueError("changed scoring rules")
        s = measures["all"]
        print(
            method,
            "nominal",
            s["nominal"],
            "strict",
            s["strict"],
            "out of",
            s["n"],
            "direct",
            s["box_confirmed_pass"],
            "fallback",
            s["fallback_pass"],
            s["strict_reasons"],
        )
        datasets[method] = items
        panels[method] = measures
        table.extend(items.values())
    cross = {a + " vs " + b: matched(datasets[a], datasets[b]) for a, b in pairs}
    write_pair(
        folder, dict(version=version, sources=hashes, panels=panels, changes=cross), table, check
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("pilot", "review"), required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.split == "pilot":
        methods = ["compact-pair", "compact-hybrid"]
        pairs = [tuple(methods)]
        version = "development"
    else:
        winner = frozen()
        methods = [d + "-" + m for d, m in arms(winner)]
        pairs = [
            (winner + "-" + left, winner + "-" + right)
            for left, right in (
                ("front", "pair"),
                ("down", "pair"),
                ("pair", "repeat"),
                ("dense", "hybrid"),
                ("pair", "hybrid"),
            )
        ]
        pairs += [
            (d + "-" + m, winner + "-" + m)
            for d in ("compact", "image", "range", "attention")
            if d != winner
            for m in ("hybrid", "pair")
        ]
        version = digest(LOCK)
    summary(OUT / a.split, methods, plans(a.split), pairs, version, a.check)


if __name__ == "__main__":
    main()
