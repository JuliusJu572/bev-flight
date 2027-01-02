"""Populate the bilingual article from the measured runs, including failed runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from score_bends import check as check_bends
from verify_flights import assess

FIELDS = (
    "case",
    "group",
    "tile",
    "status",
    "pass_mission",
    "time_s",
    "goal_error_m",
    "distance_m",
    "time_in_band_s",
    "collision_free",
    "share_in_band",
    "min_z_m",
    "peak_z_m",
    "peak_jerk_mps3",
    "replans",
    "cruise_std_mps",
    "comfort_rms",
    "within_20m_water",
    "fence_cells_on_chord",
    "target_error_m",
    "cruise_share",
    "speed_reversals",
    "peak_accel_mps2",
)


def compact(r):
    return {
        k: v if k in {"case", "group", "tile", "status"} else round(float(v), 4) if v else None
        for k in FIELDS
        if (v := r[k]) or k not in ("within_20m_water", "target_error_m")
    }


def recovery_pair(root):
    """Pack two runs of the very same route including their failure and terminal times."""
    data = {}
    for name in ("loop", "recovery"):
        base = root / "ablations/risk-band" / ("large-" + name)
        raw = json.loads(base.with_suffix(".json").read_text(encoding="utf8"))
        with base.with_suffix(".csv").open(encoding="utf8", newline="") as f:
            events = list(csv.DictReader(f))
        track = raw["track"]
        if not (
            raw["case"] == "bend-2-rest"
            and raw["profile"] == "large"
            and raw["device"] == "mps"
            and raw["tile"] == "2679-1250"
            and raw["progress_guard"] == (name == "recovery")
            and raw["collision_free"] == 1
            and track[0][1:] == raw["start"]
            and track[-1][0] == raw["time_s"]
            and all(0 < q[0] - p[0] <= 1.00001 for p, q in zip(track, track[1:], strict=False))
        ):
            raise ValueError("incomplete trace pair")
        times = [float(e["t"]) for e in events if float(e["recovery"])]
        data[name] = dict(
            track=[[t, x, y] for t, x, y, _ in track],
            start=raw["start"][:2],
            goal=raw["goal"][:2],
            status=raw["status"],
            seconds=raw["time_s"],
            distance=raw["distance_m"],
            share=raw["within_20m_water"],
            changes=times,
        )
    old, new = data.values()
    if (
        old["status"] != "timeout"
        or new["status"] != "arrived"
        or old["start"] != new["start"]
        or old["goal"] != new["goal"]
        or not new["changes"]
        or old["changes"]
    ):
        raise ValueError("unexpected policy comparison")
    return data


def flight_rows(root):
    doc = {}
    with (root / "urban-flights.csv").open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    report = assess(rows)
    with (root / "urban-curves.csv").open(newline="", encoding="utf8") as f:
        pairs = list(csv.DictReader(f))
    curves = check_bends(pairs)["rules"]
    doc["failed"] = report["failed"] + curves["failed"]
    rows += [dict(row, group="bend") for row in pairs if row["variant"] == "rules"]
    doc["flights"] = [compact(r) for r in rows]
    if len(set(r["case"] for r in rows)) != 111:
        raise ValueError("expected 96 distinct flight IDs and 15 controls")
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("docs/records.js"))
    args = p.parse_args()
    doc = flight_rows(args.reports)
    doc["alternatives"] = {name: flight_rows(args.reports / name) for name in ("portable", "lite")}
    for profile in doc["alternatives"].values():
        if {(r["case"], r["tile"], r["group"]) for r in profile["flights"]} != {
            (r["case"], r["tile"], r["group"]) for r in doc["flights"]
        }:
            raise ValueError("mismatched mission comparison")
    gallery = json.loads((args.reports / "gallery.json").read_text(encoding="utf8"))
    doc["cell"] = gallery["river"]["cell"]
    doc["recovery"] = recovery_pair(args.reports)
    if [r["n"] for r in doc["cell"]["frames"]] != list(range(1, 6)):
        raise ValueError("cell illustration requires five distinct observations")
    data = json.dumps(doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    args.out.write_text(
        "// Rebuild with python tools/build_records.py\nwindow.RECORDS=" + data + ";\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
