"""Score differences between each pair of completed landmark trials.

All error attribution here takes place after flight. A wrong cell can be
caused by an annotation mismatch, a faulty prediction or both. The log does
not establish which geographic product is more accurate in the real world.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from io import StringIO

from active_study import BASE, LABELS, NEW, PROFILES
from command_study import audit
from field_trial import load
from valley_study import REPEAT

from bevflight.report import dumps

SCOPES = {"review": PROFILES, "outer": NEW, "valley": REPEAT}
ARMS = ("aerial", "survey")
REPORT = BASE / "cue-comparison.json"
FLIGHTS = BASE / "cue-comparison.csv"


def path(panel, arm):
    if panel in REPEAT:
        return BASE / "valley" / f"{arm}-{panel}.json"
    return BASE / ("active" if arm == "aerial" else "canton") / (panel + ".json")


def checked(panel, arm):
    data = load(path(panel, arm))
    rows = data["cases"]
    prompts = {k: v["request"] for k, v in rows.items()}
    if len(rows) != 48 or audit(prompts, rows) != data["summary"]:
        raise ValueError("invalid report")
    failed = {k for s in data["summary"]["groups"].values() for k in s["failed"]}
    reasons = {k: reason(k, r) for k, r in rows.items()}
    if {k for k, v in reasons.items() if v != "pass"} != failed:
        raise ValueError("classification changed the score")
    return rows, reasons


def reason(k, r):
    f = r["flight"]
    if not (
        f["safe"] and f["collision_free"] and f["min_gap_m"] > 0 and f["seam_max_jump"] <= 1e-4
    ):
        return "physical"
    if k.startswith("absent-"):
        if r["legs"]:
            return "false_turn"
        return (
            "pass"
            if r["status"] == "search_exhausted" and f["final_speed_mps"] <= 0.65
            else "stop"
        )
    if not r["legs"]:
        return "unconfirmed"
    if r["reference_distance_m"] is None or r["reference_distance_m"] > 10:
        return "wrong_cell"
    if any(not step["valid"] for step in r["legs"]):
        return "displacement"
    return "pass" if r["followed"] else "incomplete"


def detail(r, why):
    f = r["flight"]
    data = dict(
        outcome=why,
        status=r["status"],
        trigger_s=None if not r["legs"] else r["legs"][0]["time"],
        reference_m=r["reference_distance_m"],
        time_s=f["time_s"],
        distance_m=f["distance_m"],
        scans=f["observations"],
        replans=f["replans"],
        safe=f["safe"],
        at_rest=f["final_speed_mps"] <= 0.65,
        final_x_m=round(r["end"][0], 3),
        final_y_m=round(r["end"][1], 3),
    )
    for j in ("base", "observed", "chart", "support", "score"):
        data[j] = None if not r["legs"] else r["legs"][0]["landmark"].get(j)
    return data


def entries(panel):
    a, av = checked(panel, "aerial")
    b, bv = checked(panel, "survey")
    for k, x in a.items():
        y = b[k]
        if x["request"] != y["request"] or x["order"] != y["order"]:
            raise ValueError("unpaired trial")
        changed = bool(y["map_used"])
        unchanged = all(x[key] == y[key] for key in ("end", "legs", "status", "flight"))
        if not changed and not unchanged:
            raise ValueError("unaffected cue changed")
        status = {
            (False, False): "both_failed",
            (True, False): "lost",
            (False, True): "recovered",
            (True, True): "both_pass",
        }[(av[k] == "pass", bv[k] == "pass")]
        p = x["request"]
        d = dict(
            id=panel + "/" + k,
            group=k.split("-")[0],
            cue=x["order"]["cue"],
            tile=p["tile"],
            speed_mps=p["speed"],
            noise=p["perturb"],
            start_x_m=p["start"][0],
            start_y_m=p["start"][1],
            start_z_m=p["start"][2],
            scan_m=p["scan_m"],
            prompt=p["prompt"],
            map_used=changed,
            identical_flight_summary=unchanged,
            change=status,
        )
        for tag, r, w in (("aerial", x, av[k]), ("survey", y, bv[k])):
            d.update({tag + "_" + n: v for n, v in detail(r, w).items()})
        yield d


def compare(rows, arms=ARMS):
    ls = [row["id"] for row in rows]
    if len(set(ls)) != len(ls):
        raise ValueError("duplicate")
    d = dict(
        n=len(rows),
        map_used=sum(r["map_used"] for r in rows),
        identical_summaries=sum(r["identical_flight_summary"] for r in rows),
        both_pass=sum(r["change"] == "both_pass" for r in rows),
    )
    for label in ("recovered", "lost", "both_failed"):
        d[label] = [r["id"] for r in rows if r["change"] == label]
    d["affected_tiles"] = sorted({r["tile"] for r in rows if r["change"] != "both_pass"})
    for arm in arms:
        counter = Counter(r[arm + "_outcome"] for r in rows)
        d[arm] = dict(passed=counter.pop("pass", 0), reasons=dict(counter))
    return d


def summary(rows):
    post = [r for r in rows if r["group"] != "absent"]
    inactive = [r for r in rows if r["group"] == "absent"]
    if len(post) != 120 or len(inactive) != 24:
        raise ValueError("incomplete set")
    starts = {(r["tile"], r["start_x_m"], r["start_y_m"]) for r in rows}
    result = dict(
        positive=compare(post),
        negative=compare(inactive),
        starts=len(starts),
        groups={k: compare([r for r in rows if r["group"] == k]) for k in LABELS},
        tiles=sorted({r["tile"] for r in rows}),
    )
    if any(z["n"] != 24 for z in result["groups"].values()):
        raise ValueError("wrong family count")
    for arm in ARMS:
        result[arm] = dict(
            accepted=all(v[arm]["passed"] > 0.90 * v["n"] for v in result["groups"].values())
            and all(r[arm + "_safe"] for r in rows),
            unsafe=[r["id"] for r in rows if not r[arm + "_safe"]],
            ends=len(
                {
                    (r["tile"], round(r[arm + "_final_x_m"], 1), round(r[arm + "_final_y_m"], 1))
                    for r in rows
                }
            ),
            distance_km=round(sum(r[arm + "_distance_m"] for r in rows) / 1000, 3),
            replans=sum(r[arm + "_replans"] for r in rows),
            scans=sum(r[arm + "_scans"] for r in rows),
        )
    return result


def table(items):
    s = StringIO()
    w = csv.DictWriter(s, fieldnames=list(items[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return s.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--panels", nargs="+", choices=list(sum(SCOPES.values(), ())), help="Print diagnostic only"
    )
    a = p.parse_args()
    if a.panels:
        for part in a.panels:
            items = list(entries(part))
            print(part, compare(items))
        return
    records = []
    reports = {}
    for scope, panels in SCOPES.items():
        rows = [r for panel in panels for r in entries(panel)]
        reports[scope] = summary(rows)
        records.extend(dict(scope=scope, **r) for r in rows)
        print(
            scope,
            *(
                f"{key} {reports[scope]['positive'][key]['passed']}/120 + {reports[scope]['negative'][key]['passed']}/24"
                for key in ARMS
            ),
        )
    if a.check:
        if load(REPORT) != reports or table(records) != FLIGHTS.read_text(encoding="utf8"):
            raise ValueError("outdated audit")
    else:
        REPORT.write_text(dumps(reports) + "\n")
        FLIGHTS.write_text(table(records), encoding="utf8")


if __name__ == "__main__":
    main()
