"""Check the 21 original failure probes and the complete historical CPU/MPS matrix."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    out = {(r["scene"], r["start"]): r for r in rows}
    if len(out) != 100 or len(rows) != 100:
        raise ValueError(f"missing or duplicate scene/launch in {path}")
    return out


def audit(root):
    original = read(root / "two-stage.csv")
    before = read(root / "ablations/legacy/two-stage-89.csv")
    cpu = read(root / "two-stage-v2.csv")
    mps = read(root / "torch-bev-v2.csv")
    logs = json.loads((root / "failures.json").read_text(encoding="utf8"))
    probes = {(r["scene"], r["start"]): r for r in logs}
    reachable = {k for k, v in original.items() if v["expected"] == "reachable"}
    missing = {k for k in reachable if original[k]["status"] != "arrived"}
    if len(reachable) != 90 or len(missing) != 21 or len(logs) != 21 or set(probes) != missing:
        raise ValueError("the original missed-arrival set must be probed exactly once")
    causes = Counter()
    for k, log in probes.items():
        p = log["probes"]
        if p["unchanged"] != log["exception"] or log["status"] != original[k]["status"]:
            raise ValueError(f"{k}: probe could not reproduce failure")
        fixed = [p[name] != p["unchanged"] for name in ("height_only", "class_only", "both")]
        family = {
            (True, False, True): "height",
            (False, True, True): "semantic",
            (False, False, False): "alarm",
        }.get(tuple(fixed))
        if not family or (family == "alarm" and not log["hold"]):
            raise ValueError(f"{k}: unclassified probe")
        causes[family] += 1
    for matrix in (before, cpu, mps):
        if matrix.keys() != original.keys():
            raise ValueError("changed matrix")
        for key, row in matrix.items():
            if any(row[c] != original[key][c] for c in ("comfort", "handoff", "seed", "expected")):
                raise ValueError(f"{key}: changed specification")
    for device, matrix in (("cpu", cpu), ("mps", mps)):
        for k, r in matrix.items():
            if (
                r["device"] != device
                or r["status"] in ("collision", "zone_violation", "outside")
                or int(r["below_required_ticks"])
            ):
                raise ValueError(f"invalid platform or constraint violation {device} {k}")
            if (
                float(r["clearance_required_m"]) != float(before[k]["clearance_required_m"])
                or float(r["min_gap_m"]) <= 0
                or max(
                    float(r[c])
                    for c in ("peak_switch_dp_m", "peak_switch_dv_mps", "peak_switch_da_mps2")
                )
                > 1e-4
            ):
                raise ValueError(f"geometric check or continuity failed {k}")
            if r["status"] == "arrived" and k not in reachable:
                raise ValueError("blocked case arrived")
    changed = [k for k in cpu if cpu[k]["status"] != mps[k]["status"]]
    time_deltas = [abs(float(cpu[k]["time_s"]) - float(mps[k]["time_s"])) for k in cpu]

    def count(matrix):
        return sum(matrix[k]["status"] == "arrived" for k in reachable)

    return dict(
        reachable=len(reachable),
        original=count(original),
        intermediate=count(before),
        cpu_arrivals=count(cpu),
        mps_arrivals=count(mps),
        retained=sum(cpu[k]["status"] == "arrived" for k in reachable - missing),
        recovered=sum(cpu[k]["status"] == "arrived" for k in missing),
        probe_counts=dict(causes),
        statuses_differ=changed,
        max_time_difference_s=round(max(time_deltas), 6),
        controls=dict(Counter(cpu[k]["status"] for k in cpu.keys() - reachable)),
        sampled_driver_mib=max(int(v["sampled_driver_mib"]) for v in mps.values()),
        passed=not changed
        and count(cpu) >= 86
        and all(cpu[k]["status"] == "arrived" for k in reachable - missing),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    summary = audit(a.reports)
    body = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False)
    if a.out:
        a.out.write_text(body + "\n", encoding="utf8")
    print(body)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
