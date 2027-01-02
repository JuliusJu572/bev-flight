"""Recount the geographic transfer panels from published rows using only Python.

This checks denominators, declared inputs, motion verdicts and first-hit votes.
It needs neither the training set nor a live renderer. It does not independently
ray-cast or re-simulate the archived measurements.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "reports" / "transfer24"


def read(name):
    return json.loads((HERE / (name + ".json")).read_text(encoding="utf8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
    return h.hexdigest()


def inputs():
    rules = read("protocol")["rules"]
    for path, expected in rules["files"].items():
        p = (ROOT / path).resolve()
        check(p.is_relative_to(ROOT) and digest(p) == expected, path)
    check(rules["routes"]["primary"] == "survey", "route policy")
    check(rules["search"]["primary"] == "adaptive-hybrid", "camera policy")
    check(rules["typed"]["primary"] == "temporal", "water policy")
    print(len(rules["files"]), "registered inputs verified")
    return rules


def routes(rules):
    manifest = read("tasks")
    jobs = manifest["tasks"]
    check(
        Counter(x["group"] for x in jobs.values()) == {k: 24 for k in rules["routes"]["groups"]},
        "route inventory",
    )
    gate = set(read("routes/admission")["blocked"])
    check(gate <= set(jobs), "extra refusals")
    stages = json.loads((HERE.parent / "missions/transfer.json").read_text())["stages"]
    for mode, key in (("local", "reference"), ("survey", "survey")):
        book = read("routes/" + mode)
        rows, audit = book["cases"], book["checks"]
        check(set(rows) == set(audit) == set(jobs) - gate, "missing flights")
        passed, full = set(), set()
        for k, r in rows.items():
            check(r["case"] == k, k)
            if (
                r["status"] == "arrived"
                and r["pass_mission"] == 1
                and r["safe"] == 1
                and r["collision_free"] == 1
                and r["min_gap_m"] > 0
                and r["seam_max_jump"] <= 1e-4
            ):
                passed.add(k)
                if (
                    audit[k].get("unsnapped", "inside") == "inside"
                    and not audit[k]["geofence_touches"]
                    and r["horizontal_peak_mps"] <= r["cap"] + 1e-6
                ):
                    full.add(k)
        total = stages[key]["outcomes"]["all"]
        check(set(jobs) - passed == set(book["summary"]["failed"]), mode + " grid")
        check(set(jobs) - full == set(total["diagnoses"]), mode + " trajectory")
        for label, n in [
            ("requests", len(jobs)),
            ("passed", len(passed)),
            ("combined", len(full)),
            ("launched", len(rows)),
        ]:
            check(total[label] == n, label)
        print(
            "routes",
            mode,
            len(passed),
            "mission",
            len(full),
            "audited of",
            len(jobs),
            "declined",
            len(gate),
        )


def pixels(rows):
    seen, valid = set(), set()
    for r in rows:
        check(
            r["camera"] in ("front", "down") and 0 <= r["u"] < 480 and 0 <= r["v"] < 480,
            "pixel bounds",
        )
        seen.add(r["time"])
        if (
            r["exact_class"]
            and r["estimate_error_m"] is not None
            and 0 <= r["estimate_error_m"] <= 5
        ):
            valid.add(r["time"])
    return len(valid) >= 3 and 3 * len(valid) >= 2 * len(seen)


def correct(r):
    f = r["flight"]
    if (
        not f["safe"]
        or not f["collision_free"]
        or f["min_gap_m"] <= 0
        or f["seam_max_jump"] > 1e-4
        or r["swept_contact"]
        or r["fence"]
    ):
        return False
    if r["absent"]:
        return (
            not r["recognized"]
            and r["status"] == "search_exhausted"
            and f["final_speed_mps"] <= 0.65
        )
    return (
        r["recognized"]
        and r["reference_distance_m"] is not None
        and r["reference_distance_m"] <= 10
        and r["followed"]
    )


def commands(rules):
    jobs = {"new_" + k: v for k, v in read("requests").items()}
    check(
        Counter(k[4:].rsplit("-", 1)[0] for k in jobs)
        == {k: 24 for k in rules["search"]["groups"]},
        "command inventory",
    )
    book = read("onboard/columns/comparison")
    for method, expected in book["sources"].items():
        check(digest(HERE / "onboard" / (method + ".json")) == expected, method)
        rows = read("onboard/" + method)["rows"]
        check(set(rows) == set(jobs), method + " requests")
        count = Counter(n=len(rows))
        for k, r in rows.items():
            check(r["request"] == jobs[k] and r["key"] == k and not r.get("chart_sha256"), k)
            ok = correct(r)
            check(ok == (r["verdict"] == "pass"), k + " motion")
            precise = pixels(r["checks"])
            if ok:
                count["nominal"] += 1
                if r["absent"] or precise:
                    count["strict"] += 1
                    if not r["absent"]:
                        boxed = any(p["supported"] for p in r["checks"])
                        count["box_confirmed_pass" if boxed else "fallback_pass"] += 1
        report = book["panels"][method]["all"]
        for label in ("nominal", "n", "strict", "box_confirmed_pass", "fallback_pass"):
            check(report[label] == count[label], method + " " + label)
        print(method, count["nominal"], "mission", count["strict"], "strict of", count["n"])


def words():
    jobs = read("pairs")
    data = read("water/transfer-temporal")
    check(set(data["pairs"]) == set(jobs), "noun pairs")
    strict = both = 0
    for k, pair in data["pairs"].items():
        case = jobs[k]
        check(set(pair) == set(case) == {"asked", "foil"}, k)
        check({j for j, x in case["asked"].items() if case["foil"][j] != x} == {"prompt"}, k)
        for side, row in pair.items():
            check(row["original"] == case[side] and row["source"] == k, k + " " + side)
            check(
                row["strict"] == (row["passed"] and (side == "foil" or pixels(row["typed"]))),
                k + " evidence",
            )
        both += all(x["passed"] for x in pair.values())
        strict += all(x["strict"] for x in pair.values())
    report = data["summary"]
    check(strict == report["strict_pairs"] and both == report["overall"]["both"], "pair score")
    print("water", both, "pairs", strict, "strict of", len(jobs))


if __name__ == "__main__":
    rules = inputs()
    sizes = rules["denominators"]
    check(
        (len(read("tasks")["tasks"]), len(read("requests")), len(read("pairs")))
        == (sizes["routes"], sizes["search"], sizes["noun_pairs"])
        == (360, 168, 72),
        "frozen request counts",
    )
    routes(rules)
    commands(rules)
    words()
