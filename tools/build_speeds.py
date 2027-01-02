"""Make the bilingual speed lab from full precision score rows and flight ticks."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from speed_study import GROUPS, LABELS, SPEEDS, verify


def compact(item, row):
    """Keep the time base, measured position, heading and complete body traces."""
    trace = np.asarray(item["ticks"], dtype=float)
    body = np.asarray(item["dynamics"], dtype=float)
    t = trace[:, 0]
    if (
        body.shape != (len(t), 10)
        or abs(t[-1] - float(row["time_s"])) > 0.0001
        or not np.allclose(np.diff(t), 0.1)
        or item["scene"] != row["case"]
        or item["metrics"]["cruise_target_mps"] != float(row["cruise_target_mps"])
    ):
        raise ValueError("time base or trial mismatch")
    # Quantise only display coordinates and telemetry after scoring.
    data = np.column_stack((trace[:, 1:3] * 10, trace[:, 4] * 1000, body * 1000))
    rev = [round(o["time"] * 10) for o in item["events"][1:] if o["time"] < t[-1]]
    if len(rev) != int(row["replans"]):
        raise ValueError("replan mismatch")

    def num(name):
        return float(row[name]) if row[name] else None

    return dict(
        data=np.rint(data).astype(int).tolist(),
        events=rev,
        seconds=float(t[-1]),
        pass_task=bool(int(row["safe"]) and int(row["pass_mission"])),
        yaw=num("yaw_travel_deg"),
        jerk=num("peak_jerk_mps3"),
        distance=num("distance_m"),
        mean=num("avg_horizontal_mps"),
        peak=num("horizontal_peak_mps"),
        corridor=num("within_20m_road") if row["group"] == "road" else num("within_20m_water"),
        share=num("cruise_share"),
        comfort=num("comfort_rms"),
        reversals=int(row["speed_reversals"]),
        jump=max(
            num(k) for k in ("peak_switch_dp_m", "peak_switch_dv_mps", "peak_switch_da_mps2")
        ),
    )


def build(cache, path):
    with path.open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    summary = verify(all_rows)
    rows = {r["trial"]: r for r in all_rows}
    items = {}
    for key, group in GROUPS.items():
        rec = dict(group=group, name=LABELS[key]["title"], runs={})
        for speed in SPEEDS:
            trial = f"{key}-{int(speed)}-main"
            row = rows[trial]
            with gzip.open(cache / (trial + ".json.gz"), "rt", encoding="utf8") as f:
                item = json.load(f)
            entry = compact(item, row)
            if group == "road":
                entry["without"] = float(rows[f"{key}-{int(speed)}-no_follow"]["within_20m_road"])
            rec["tile"] = row["tile"]
            rec["runs"][str(int(speed))] = entry
        items[key] = rec
    return dict(
        profile=summary["profile"],
        digest=hashlib.sha256(path.read_bytes()).hexdigest(),
        accepted=summary["accepted"],
        passed=summary["overall"]["passed"],
        items=items,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--csv", type=Path, default=Path("reports/speed-study.csv"))
    cli.add_argument("--out", type=Path, default=Path("docs/speed-data.js"))
    a = cli.parse_args()
    data = build(a.cache, a.csv)
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("window.SPEEDS=" + raw + ";\n")
    print(data["profile"], len(data["items"]), data["passed"], a.out.stat().st_size)


if __name__ == "__main__":
    main()
