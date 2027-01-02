"""Paired changes in flight experience for the same requested manoeuvres.

The main score always includes failures. Motion is compared separately on
matched safe arrivals, including arrivals which subsequently missed their
corridor target. A stop at takeoff must not masquerade as a smooth flight.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
from admit_routes import TARGET
from extended_trial import FOLLOW, LOCK, area, digest, parse_route, passed, read, verify_lock
from servo_audit import SETUPS, arm_name, paths
from servo_trial import OUT

from bevflight.report import dumps

DEST = OUT / "comparison.json"
PAIRS = (
    ("original-standard", "original-heading"),
    ("original-heading", "interval-heading"),
    ("interval-heading", "glide-heading"),
    ("original-heading", "glide-heading"),
    ("original-local", "interval-local"),
    ("interval-local", "glide-local"),
    ("original-aerial", "interval-aerial"),
    ("interval-aerial", "glide-aerial"),
    ("glide-heading", "terrain-relief"),
    ("original-heading", "terrain-relief"),
    ("terrain-relief", "terrain-patrol"),
    ("terrain-patrol", "terrain-joint"),
    ("terrain-relief", "terrain-joint"),
    ("original-local", "terrain-joint"),
    ("original-aerial", "terrain-joint"),
)


def num(v):
    return float(np.round(v, 7))


def select(x, q):
    return num(np.percentile(x, q)) if len(x) else None


def reached(row):
    return (
        row["status"] == "arrived"
        and row["safe"] == 1
        and row["collision_free"] == 1
        and row["min_gap_m"] > 0
        and row["seam_max_jump"] <= 1e-4
        and row["horizontal_peak_mps"] <= row["cap"] + 1e-6
    )


def comfort(data):
    # Mission-balanced means keep a slow route from outweighing a short one.
    common = [r["common_scales"] for r in data]
    keys = sorted({name for r in common for name in r})
    result = {name: num(np.mean([r[name] for r in common if name in r])) for name in keys}
    return result


def metrics(rows, checks, names):
    if not names:
        return {"n": 0}
    group = [rows[k] for k in names]
    data = [checks[k] for k in names]
    extra = [q["extra"] for q in data]
    reason = Counter()
    for f in group:
        reason.update(f["reasons"])
    km = sum(q["distance_m"] for q in group) / 1000
    turns = [x for r in extra for x in r["moving_direction_deg"]]
    jumps = [x for r in extra for x in r["velocity_change_mps"]]
    drops = [x for r in extra for x in r["speed_drop_mps"]]
    peaks = [r["tracking"]["peak_m"] for r in extra]
    ticks = sum(q["ticks"] for q in data)
    n = sum(q["replans"] for q in group)
    if not km or not ticks:
        raise ValueError("zero motion")

    def total(k):
        return sum(row[k] for row in group)

    out = dict(
        n=len(names),
        km=num(km),
        seconds=num(total("time_s")),
        ticks=ticks,
        mean_speed_mps=num(1000 * km / total("time_s")),
        replans=n,
        replans_km=num(n / km),
        triggers=dict(reason),
        retained=total("retained_joins"),
        retimed=sum(r.get("retimed", 0) for r in group),
        a_star_expanded=total("expanded"),
        a_star_per_km=num(total("expanded") / km),
        cruise_n=sum(r["cruise_share"] is not None for r in group),
        yaw_reversals=total("yaw_reversals_10deg"),
        yaw_reversals_km=num(total("yaw_reversals_10deg") / km),
        yaw_degrees_km=num(total("yaw_travel_deg") / km),
        speed_reversals=total("speed_reversals"),
        speed_reversals_km=num(total("speed_reversals") / km),
        comfort=comfort(data),
        band_5m=num(total("distance_in_band_m") / (km * 1000)),
        memory_bytes=max(q["map_bytes"] for q in group),
        tracking_rms_m=num(np.sqrt(sum(r["tracking_sq_m2"] for r in extra) / ticks)),
        peak_m=max(peaks),
        peak_median_m=select(peaks, 50),
        peak_p95_m=select(peaks, 95),
        peak_above_4m=sum(x > 4 for x in peaks),
        join_n=len(jumps),
        course_n=len(turns),
        course_p95_deg=select(turns, 95),
        course_max_deg=max(turns, default=None),
        delta_v_p95=select(jumps, 95),
        drop_p95=select(drops, 95),
        switch_dp_m=max(row["peak_switch_dp_m"] for row in group),
        switch_dv_mps=max(row["peak_switch_dv_mps"] for row in group),
        switch_da_mps2=max(row["peak_switch_da_mps2"] for row in group),
    )
    if any("snapped" in r for r in data):
        corridors = [r for r in data if "snapped" in r]
        out["follow"] = dict(
            n=len(corridors),
            share=num(np.mean([r["snapped"] for r in corridors])),
            unsnapped=num(np.mean([r["lateral_interval"][0] for r in corridors])),
            close=num(
                np.mean(
                    [
                        r["within_10m_corridor"]
                        for r in group
                        if r["within_10m_corridor"] is not None
                    ]
                )
            ),
        )
    return out


def quality(tasks, rows, checks):
    keys = [k for k in tasks if k in rows]
    arrived = [k for k in keys if reached(rows[k])]
    strict = [k for k in arrived if passed(rows[k])]
    continuous = [
        k
        for k in arrived
        if checks[k].get("unsnapped", "inside") == "inside"
        and ("snapped" in checks[k] or passed(rows[k]))
    ]
    return dict(
        requests=len(tasks),
        launched=len(keys),
        reached=len(arrived),
        passed=len(strict),
        continuous=len(continuous),
        ambiguous=[k for k in keys if checks[k].get("unsnapped") == "uncertain"],
        missed=[k for k in tasks if k not in strict],
        continuous_misses=[k for k in tasks if k not in continuous],
        unsafe=[
            k
            for k in keys
            if not rows[k]["safe"]
            or not rows[k]["collision_free"]
            or checks[k]["geofence_touches"]
        ],
        motion=metrics(rows, checks, arrived),
    )


def partitions(tasks):
    yield "all", list(tasks)
    groups = {}
    for k, item in tasks.items():
        route, _ = parse_route(item["task"])
        for name in (
            "family/" + item["group"],
            "speed/" + str(int(route.speed)),
            "area/" + area(route.tile),
            "condition/" + ("perturbed" if item["perturb"] else "clean"),
            "set/" + ("follow" if item["group"] in FOLLOW else "other"),
        ):
            groups.setdefault(name, []).append(k)
    yield from groups.items()


def paired(left, right, tasks):
    a, ca = left
    b, cb = right
    names = [k for k in tasks if k in a and k in b]
    eligible = [k for k in names if reached(a[k]) and reached(b[k])]
    changed = {}
    for label, f in (
        ("replans", lambda r, c: r["replans"]),
        ("yaw", lambda r, c: r["yaw_reversals_10deg"]),
        ("speed", lambda r, c: r["speed_reversals"]),
        ("time", lambda r, c: r["time_s"]),
        ("distance", lambda r, c: r["distance_m"]),
        ("tracking", lambda r, c: c["extra"]["tracking"]["peak_m"]),
        ("comfort", lambda r, c: c["common_scales"]["comfort_rms"]),
        ("cruise", lambda r, c: c["common_scales"]["cruise_share"]),
    ):
        diff = np.array([f(b[k], cb[k]) - f(a[k], ca[k]) for k in eligible])
        changed[label] = dict(
            lower=int((diff < -1e-6).sum()),
            higher=int((diff > 1e-6).sum()),
            same=int((abs(diff) <= 1e-6).sum()),
            mean=num(diff.mean()) if len(diff) else None,
            median=select(diff, 50),
        )
    return dict(
        common=len(names),
        excluded=[k for k in tasks if k not in eligible],
        paired_success_gain=[k for k in names if not passed(a[k]) and passed(b[k])],
        paired_success_loss=[k for k in names if passed(a[k]) and not passed(b[k])],
        before=metrics(a, ca, eligible),
        after=metrics(b, cb, eligible),
        changes=changed,
    )


def build(tasks, *, partial=False):
    summaries = {}
    pairs = {}
    versions = {}
    inputs = {}
    blocked = read(TARGET)["blocked"]
    for mode, options in SETUPS.items():
        for src in options:
            path, audit = paths(mode, src)
            if partial and not audit.is_file():
                continue
            label = arm_name(mode, src)
            report = read(path)
            analysed = read(audit)
            rows = report["cases"]
            cases = analysed["checks"]
            if (
                analysed["source"] != digest(path)
                or analysed["gate"] != digest(TARGET)
                or set(rows) != set(cases)
                or analysed["protocol"] != report["protocol"]
            ):
                raise ValueError("unpaired observations " + label)
            inputs[label] = dict(score=digest(path), motion=digest(audit))
            sample = {
                k: f for k, f in tasks.items() if k in rows or k in analysed["gated"]["declined"]
            }
            if len(sample) not in (96, 288):
                raise ValueError("wrong sample")
            full = quality(sample, rows, cases)
            deployment = analysed["gated"]
            safe = {k: v for k, v in rows.items() if k not in blocked}
            groups = {group: quality(keys, safe, cases) for group, keys in partitions(sample)}
            if (
                deployment["passed"] != groups["all"]["passed"]
                or full["passed"] != report["summary"]["passed"]
                or full["missed"] != report["summary"]["failed"]
                or deployment["failed"] != groups["all"]["missed"]
                or set(full["unsafe"]) != set(report["summary"]["unsafe"])
            ):
                raise ValueError("unmatched score " + label)
            summaries[label] = dict(
                raw=full,
                admission_active=analysed["performed"],
                gated=groups,
                passed_all=deployment["accepted"],
            )
            versions[label] = (rows, cases)
    for start, end in PAIRS:
        if partial and (start not in versions or end not in versions):
            continue
        chosen = {
            k: s
            for k, s in tasks.items()
            if (k in versions[start][0] and k in versions[end][0])
            or (k in blocked and all(len(versions[v][0]) > 96 for v in (start, end)))
        }
        pairs[start + "--" + end] = paired(versions[start], versions[end], chosen)
    if "terrain-joint" in versions:
        # The joint policy only replaces probabilities for follow requests.
        # Report linkage explicitly so these flights cannot be counted twice.
        spec = "terrain-relief"
        if spec in versions:

            def combined(i):
                return {**versions[spec][i], **versions["terrain-joint"][i]}

            r, c = combined(0), combined(1)
            if set(r) != set(tasks) - set(blocked):
                raise ValueError("incomplete joint policy")
            q = {name: quality(keys, r, c) for name, keys in partitions(tasks)}
            summaries["course-joint"] = dict(
                recipe="terrain-relief on non-follow, terrain-joint on follow. Composed from previously listed flights, no new observations.",
                raw=q["all"],
                gated=q,
                admission_active=True,
                passed_all=not q["all"]["unsafe"]
                and all(
                    10 * f["passed"] > 9 * f["requests"]
                    for name, f in q.items()
                    if name.startswith("family/")
                ),
            )
            for start in ("original-standard", "original-heading", "glide-heading"):
                if start in versions:
                    pairs[start + "--course-joint"] = paired(versions[start], (r, c), tasks)
    return dict(
        inventory=digest(LOCK),
        gate=digest(TARGET),
        sources=inputs,
        note="Same 288 requests. Follow subset contains 96 of these. Historical reports show actual starts, then a counterfactual admission screen. Only terrain used the screen before takeoff. Declines count as missed.",
        units="Matched safe arrivals for motion, irrespective of corridor success. Rate denominators use distance actually flown. Comfort is a per-mission mean on equal scales. Tracking RMS pools ticks. 1 s course windows require both endpoints at least 2 m/s. Cruise excludes first and last four seconds, plus or minus 0.75 m/s. Reversal deadbands are 0.6 m/s and 10 degrees.",
        arms=summaries,
        pairs=pairs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    result = build(verify_lock(), partial=a.partial)
    for mode, q in result["arms"].items():
        x = q["raw"]
        print(
            mode,
            x["requests"],
            x["reached"],
            x["passed"],
            x["continuous"],
            x["unsafe"],
            q["passed_all"],
        )
    if a.partial:
        return
    if a.check:
        if json.loads(dumps(result)) != read(DEST):
            raise ValueError("comparison differs")
    else:
        DEST.write_text(dumps(result) + "\n")


if __name__ == "__main__":
    main()
