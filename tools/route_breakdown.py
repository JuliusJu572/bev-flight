"""Motion and mission denominators for guarded 3-D trials.

Record all failures, including preflight declines. Compare motion only on
the same safe arrivals. The continuous path check needs the ordinary mission
pass too. Keep separate panels, distinct requests and repeated flights apart.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np
from extended_trial import FOLLOW, SURVEY, area, passed
from fused_maps import digest, read
from servo_compare import paired, quality, reached
from transfer_alignment import record
from transfer_area import AREA, REPORT
from transfer_flights import ARMS, COMPLETE

CONTROL = SURVEY / "control"
PLACES = {"review": CONTROL, "transfer": REPORT / "routes"}
REVIEW = ("glide-heading", "terrain-relief", "lookahead", "passage")


def origins(split, spec):
    tile = spec["task"]["tile"]
    return area(tile) if split == "review" else AREA[tile.removesuffix("+2")]


def strata(split, tasks):
    groups = defaultdict(list)
    for k, item in tasks.items():
        raw = item["task"]
        corridor = item["group"] in FOLLOW
        for label in (
            "all",
            "family/" + item["group"],
            "set/" + ("follow" if corridor else "other"),
            "speed/" + str(int(raw["cruise_mps"])),
            "area/" + origins(split, item),
            "capture/" + ("perturbed" if item["perturb"] else "standard"),
        ):
            groups[label].append(k)
    return groups


def outcome(key, rows, checks):
    if key not in rows:
        return "declined"
    row, obs = rows[key], checks[key]
    if not row["collision_free"] or row["min_gap_m"] <= 0:
        return "contact"
    if obs["geofence_touches"]:
        return "exclusion"
    if row["horizontal_peak_mps"] > row["cap"] + 1e-6:
        return "airspeed"
    if row["seam_max_jump"] > 1e-4:
        return "discontinuous"
    if row["status"] != "arrived":
        return row["status"]
    if not reached(row):
        return "unsafe"
    if not passed(row):
        return "corridor" if "snapped" in obs else "condition"
    if obs.get("unsnapped", "inside") != "inside":
        return "continuous-" + obs["unsnapped"]
    return "pass"


def grade(keys, rows, checks):
    data = quality(keys, rows, checks)
    reasons = {k: outcome(k, rows, checks) for k in keys}
    data["combined"] = sum(v == "pass" for v in reasons.values())
    data["diagnoses"] = {k: why for k, why in reasons.items() if why != "pass"}
    data["counts"] = Counter(reasons.values())
    data["above_target"] = data["combined"] * 10 > 9 * len(keys) and not data["unsafe"]
    return data


def compare(keys, first, second):
    a, b = first, second
    stats = paired(a, b, keys)
    keep = [k for k in keys if k not in stats["excluded"]]
    if not keep:
        return stats

    # Ratios of totals weight long routes. The per-flight sign and median
    # retain a view on the many shorter routes. Include zero-replan flights.
    def motion(x, k):
        row, audit = x[0][k], x[1][k]
        since = row["distance_m"] / 1000
        return np.array(
            [
                row["replans"] / since,
                row["yaw_reversals_10deg"] / since,
                row["speed_reversals"] / since,
                audit["common_scales"]["comfort_rms"],
                audit["common_scales"]["cruise_share"],
            ]
        )

    delta = np.stack([motion(b, k) - motion(a, k) for k in keep])
    differences = {}
    for j, name in enumerate(("replans_km", "yaw_km", "speed_km", "comfort", "cruise")):
        x = delta[:, j]
        differences[name] = dict(
            lower=int(np.sum(x < -1e-6)),
            higher=int(np.sum(x > 1e-6)),
            equal=int(np.sum(np.abs(x) <= 1e-6)),
            median=round(float(np.median(x)), 6),
        )
    stats["mission_balanced"] = differences
    stats["gain"] = [k for k in keys if outcome(k, *a) != "pass" and outcome(k, *b) == "pass"]
    stats["loss"] = [k for k in keys if outcome(k, *a) == "pass" and outcome(k, *b) != "pass"]
    return stats


def effort(rows):
    """A one-second motion grant is never another global or local A* solve."""
    proposals = [o for row in rows.values() for o in row["orders"]]
    accepted = [o for o in proposals if o.get("accepted")]
    grants = [g for o in proposals for g in o.get("checks", [])]
    return dict(
        proposals=len(proposals),
        accepted=len(accepted),
        retained=sum(not o.get("fallback") for o in accepted),
        fallback=Counter(o["fallback"][1] for o in proposals if o.get("fallback")),
        grants=len(grants),
        terminal=sum(g["terminal"] for g in grants),
        largest_join=max((g["join"] for g in grants), default=None),
    )


def analyse(split, labels):
    dest = PLACES[split]
    task_file = dest.parent / "tasks.json"
    tasks = read(task_file)["tasks"]
    info = {}
    data = {}
    totals = {}
    groups = {}
    tables = {}
    for arm in labels:
        path = dest / (arm + ".json")
        source = read(path)
        rows = source["cases"]
        info[arm] = dict(file=digest(path))
        if "checks" in source:
            checks = source["checks"]
        else:
            ledger = dest / (arm + "-audit.json")
            audit = read(ledger)
            if audit["source"] != info[arm]["file"]:
                raise ValueError("wrong audit input")
            info[arm]["audit"] = digest(ledger)
            checks = audit["checks"]
        only_follow = arm == "lookahead" if split == "review" else arm not in COMPLETE
        selection = {k: s for k, s in tasks.items() if not only_follow or s["group"] in FOLLOW}
        if set(rows) != set(checks) or not set(rows) <= set(selection):
            raise ValueError("wrong flight ledger " + arm)
        score = source["summary"]
        if len(selection) != score["total"] or set(selection) - set(rows) != set(
            score.get("declined", [])
        ):
            raise ValueError("missing launch " + arm)
        divisions = strata(split, selection)
        stats = {name: grade(keys, rows, checks) for name, keys in divisions.items()}
        overall = stats["all"]
        if overall["passed"] != score["passed"] or set(overall["missed"]) != set(score["failed"]):
            raise ValueError("changed grid pass " + arm)
        if (
            "also_continuous" in score
            and overall["combined"] != score["also_continuous"]["passed"]
        ):
            raise ValueError("changed joint pass " + arm)
        strict = all(q["above_target"] for k, q in stats.items() if k.startswith("family/"))
        totals[arm] = dict(groups=stats, all_types_above_target=strict)
        if arm == "passage":
            totals[arm]["grants"] = effort(rows)
        frozen = set(selection)
        groups[arm] = frozen
        data[arm] = rows, checks
    candidates = [
        ("glide-heading", "terrain-relief"),
        ("terrain-relief", "lookahead"),
        ("glide-heading", "passage"),
        ("terrain-relief", "passage"),
        ("lookahead", "passage"),
        ("local", "survey"),
        ("survey", "passage"),
        ("local", "passage"),
        ("patrol", "survey"),
        ("joint", "survey"),
        ("survey", "student"),
        ("patrol", "student"),
    ]
    for left, right in candidates:
        if left not in data or right not in data:
            continue
        common = groups[left] & groups[right]
        selection = {k: s for k, s in tasks.items() if k in common}
        tables[left + "--" + right] = {
            name: compare(keys, data[left], data[right])
            for name, keys in strata(split, selection).items()
        }
    return dict(
        split=split,
        inputs=info,
        tasks=digest(task_file),
        definition="Combined = mission, continuous path audit and physical checks. Declines count as failures. Repeated arms use identical requests. Motion comparisons condition on shared safe arrivals. A permit renewal is not a replan.",
        arms=totals,
        contrasts=tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=PLACES, required=True)
    parser.add_argument(
        "--preview", nargs="+", help="provisional local check only; no publication"
    )
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    designs = REVIEW if opt.split == "review" else list(ARMS)
    if opt.preview and set(opt.preview) - set(designs):
        parser.error("unexpected arm")
    result = analyse(opt.split, opt.preview or designs)
    for arm, stats in result["arms"].items():
        all_cases = stats["groups"]["all"]
        print(arm, all_cases["counts"], stats["all_types_above_target"])
    if not opt.preview:
        record(PLACES[opt.split] / "paired-motion.json", result, opt.check)
