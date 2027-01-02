"""Audit lossless raw inputs, live inference and actual turns in five new runs.

The original demonstration retains its own input and score ledger. These
are paired origin checks on the two same requests, not independent tasks.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from air_pairs import KIT, OUT, digest, read
from check_landmark import calculate
from live_reprojection import readout
from transfer_alignment import record

TRIALS = {
    "compact": ("pupil-frames-trace", "pupil-frames", "dense", None),
    "boxed": ("pupil-frames-pair", "pupil-frames", "pair", None),
    "small": ("small-pair", "small", "pair", None),
    "named": ("pupil-frames-typed-hybrid", "pupil-frames", "hybrid", "context"),
    "typed-control": ("pupil-frames-typed-dense", "pupil-frames", "dense", "context"),
}


def table(storage):
    original = read(OUT / "reprojection.json")["trials"]
    stats = {}
    with TemporaryDirectory(dir=storage) as temporary:
        for key, (name, head, mode, prior) in TRIALS.items():
            folder = storage / ("locate-" + name)
            log = read(folder / "localization.json")
            source = log["provenance"]
            with (folder / "flight.csv").open() as f:
                states = {float(r["time_s"]): r for r in csv.DictReader(f)}
            command = read(folder / "command.json")
            independent = calculate(command, log, states)
            if (
                source["reader"] != "surface"
                or source["previous"] != prior
                or source["head"] != head
                or source["graph"] != digest(KIT / "surfaces" / head / "head.onnx")
                or bool(source["external_encoder"]) != (key == "small")
                or ((source["chart_sha256"] is not None) != (prior is not None))
                or log["mode"] != mode
                or mode == "pair"
                and not independent["boxed"]
            ):
                raise ValueError("inconsistent live model")
            trial = readout(folder, key, Path(temporary), instrumented=True)
            ref = original["adaptive" if prior is None else "named"]["rgb"]
            size = min(len(ref), len(trial["rgb"]))
            if (
                not size
                or trial["rgb"][:size] != ref[:size]
                or independent["boxed"] != trial["box_rays"]
            ):
                raise ValueError("wrong exposure, source or box attribution")
            trial.update(same_initial_pairs=size, provenance=source, inputs=log["inputs"])
            stats[key] = trial
            print(
                key,
                trial["time"],
                trial["votes"],
                trial["box_rays"],
                trial["strict"],
                round(trial["mean_error"], 3),
                flush=True,
            )
    same = {}
    for label, x, y in (
        ("compact", "compact", "boxed"),
        ("water", "named", "typed-control"),
        ("encoder", "boxed", "small"),
    ):
        a, b = stats[x], stats[y]
        same[label] = dict(
            pair=[x, y],
            exposures=a["rgb"] == b["rgb"],
            flight=a["hashes"]["flight.csv"] == b["hashes"]["flight.csv"],
            confirmation=a["world"] == b["world"],
        )
    return dict(
        note="Two launches. No independent generalization estimate. The named water runs also use prior context for ranking the measured rays. Three building runs have no prior. Scores use the original first-hit test.",
        same=same,
        trials=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", required=True, type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = table(args.storage)
    record(OUT / "locate.json", data, args.check)
    print(data["same"])
