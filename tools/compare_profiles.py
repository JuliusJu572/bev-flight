"""Audit complete, paired Zürich flight logs separately from camera timing trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from check_zurich import CONTROLS
from city_scores import challenge, read, table

PROFILES = {"large": "mps", "portable": "onnx", "lite": "onnx"}
TIMINGS = ("lite-onnx", "portable-onnx", "portable-mps", "small-mps", "base-mps", "large-mps")


def profiles(root: Path):
    flights = {}
    sets = {}
    for key, device in PROFILES.items():
        path = root if key == "large" else root / key
        report = challenge(path, key, manifests=root)
        if report["device"] != [device]:
            raise ValueError(f"unexpected runtime for {key}")
        main = [r for r in table(path / "urban-flights.csv") if r["group"] not in CONTROLS]
        bends = [r for r in table(path / "urban-curves.csv") if r["variant"] == "rules"]
        sets[key] = {r["case"]: r for r in main + bends}
        if set(sets[key]) != set(sets["large"]):
            raise ValueError("profiles cannot be compared across different missions")
        flights[key] = report
    paired = {}
    for key in ("lite", "portable"):
        both = sorted(
            set(sets[key]) - set(flights[key]["failed"]) - set(flights["large"]["failed"])
        )
        deltas = {}
        for field in (
            "time_s",
            "distance_m",
            "replans",
            "cruise_std_mps",
            "comfort_rms",
            "speed_reversals",
        ):
            delta = np.array(
                [float(sets[key][i][field]) - float(sets["large"][i][field]) for i in both]
            )
            if len(delta):
                deltas[field] = dict(
                    median=round(float(np.median(delta)), 6),
                    mean=round(float(delta.mean()), 6),
                    higher=int((delta > 0).sum()),
                    lower=int((delta < 0).sum()),
                    equal=int((delta == 0).sum()),
                )
        paired[key + "_minus_large"] = dict(completed_in_both=len(both), differences=deltas)
    return dict(flights=flights, paired=paired)


def timings(root: Path):
    summary = {}
    reference = None
    for name in TIMINGS:
        item = read(root / "profiles" / (name + ".json"))
        data = item["samples"]
        marker = (
            item["seed"],
            item["poses_sha256"],
            [(r["tile"], r["clip"], r["t"]) for r in data],
        )
        if reference is None:
            reference = marker
        if not (
            marker == reference
            and item["updates"] == len(data) == 75
            and item["warmup_per_tile"] == 5
            and name == item["profile"] + "-" + item["device"]
            and item["cameras"] == (2 if name.startswith("lite-") else 5)
            and len(set(marker[-1])) == 75
            and all(r["sensor_ms"] >= r["stage_ms"] > 0 for r in data)
        ):
            raise ValueError(f"unmatched pose sequence or measurement for {name}")
        for key, column in [("sensor", "sensor_ms"), ("inference_and_projection", "stage_ms")]:
            values = [r[column] for r in data]
            stats = list(np.percentile(values, [50, 95, 100]))
            logged = [item[key][f] for f in ("median_ms", "p95_ms", "max_ms")]
            if not np.allclose(stats, logged, atol=0.00051, rtol=0):
                raise ValueError(f"disagreement with timing log for {name}")
        model = item["model"]
        if (
            sum(model["task_files_bytes"].values()) + model["encoder_file_bytes"]
            != model["loaded_files_bytes"]
        ):
            raise ValueError(f"model sizes do not match for {name}")
        summary[name] = dict(
            cameras=item["cameras"],
            updates=len(data),
            trainable=model["trained_active"],
            frozen_encoder_elements=model["frozen_elements"],
            model_files_bytes=model["loaded_files_bytes"],
            median_ms=item["sensor"]["median_ms"],
            p95_ms=item["sensor"]["p95_ms"],
            median_inference_ms=item["inference_and_projection"]["median_ms"],
            sampled_driver_mib=item["sampled_driver_mib"],
            process_peak_rss_kib=item["process_peak_rss_kib"],
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("runs/profile-comparison.json"))
    p.add_argument("--flights-only", action="store_true")
    a = p.parse_args()
    result = profiles(a.root)
    if not a.flights_only:
        result["timing"] = timings(a.root)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for profile, r in result["flights"].items():
        print(
            profile,
            r["successes"],
            "/",
            r["missions"],
            "controls",
            r["controls"]["passed"],
            "collisions",
            r["contacts"],
            "misses",
            r["failed"],
        )


if __name__ == "__main__":
    main()
