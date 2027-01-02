"""Recover the exact YOLO inputs of the two published examples after landing.

Only the two recorded flights, their saved hashes and the simulator on the
bundled tiles are needed. Alternate detectors and new flights cannot change
the original records. For a new flight use 'bevflight locate --save-rgb'.
"""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from air_pairs import KIT, OUT, ROOT, digest, read
from check_landmark import calculate
from transfer_alignment import record

from bevflight.command import Request
from bevflight.model import FlightState
from bevflight.optical_record import export, signature
from bevflight.paired import acquire, launch


def rebuild(name, trial, dest):
    folder = ROOT / "examples" / "onboard" / name
    for filename in ("localization.json", "command.json", "flight.csv"):
        if digest(folder / filename) != trial["hashes"][filename]:
            raise ValueError("changed input to reconstruction")
    log = read(folder / "localization.json")
    commands = read(folder / "command.json")
    with (folder / "flight.csv").open() as f:
        states = {float(row["time_s"]): row for row in csv.DictReader(f)}
    proof = calculate(commands, log, states)
    if log["external_prior"] or proof["boxed"] != trial["box_rays"]:
        raise ValueError("mismatched flight")
    req = Request.from_json(commands["request"])
    scene = launch(KIT, name, req)
    log.update(
        regenerated=True,
        inputs=[],
        launch=dict(
            commands["request"], prompt=commands.get("prompt", commands["request"]["prompt"])
        ),
    )
    with TemporaryDirectory(dir=dest) as temp:
        d = Path(temp)
        (d / "rgb").mkdir()
        for i, (step, h, box) in enumerate(
            zip(log["history"], trial["rgb"], log["boxes"], strict=True)
        ):
            if step["t"] != i:
                raise ValueError("different clock")
            s = states[float(i)]
            xyz = tuple(float(s[k]) for k in "xyz")
            velocity = tuple(float(s["v" + k]) for k in "xyz")
            pose = FlightState(
                xyz, velocity, *(float(s[k + "_rad"]) for k in ("yaw", "pitch", "roll"))
            )
            data = acquire(scene, pose, req.seed + i * 1000, req.perturb)
            raw = data.rgb.tobytes()
            entry = signature(raw, i)
            if not entry["rgb"] == h == box["rgb"]:
                raise ValueError(f"RGB mismatch at {i} s in {name}")
            (d / "rgb" / f"{i:04d}.rgb").write_bytes(raw)
            log["inputs"].append(entry)
        (d / "command.json").write_bytes((folder / "command.json").read_bytes())
        (d / "localization.json").write_text(json.dumps(log))
        target = export(d, out=dest / ("Zurich-RGB-" + name.title() + ".html"))
    return dict(exposures=log["inputs"], boxed=proof["boxed"], source=name, file=target.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="also save standalone RGB viewers")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.out and not a.check:
        a.out.mkdir(exist_ok=True, parents=True)
    results = {}
    trials = read(OUT / "reprojection.json")["trials"]
    with nullcontext(a.out) if a.out and not a.check else TemporaryDirectory() as root:
        for name, k in (("building", "adaptive"), ("pond", "named")):
            row = rebuild(name, trials[k], Path(root))
            path = Path(root) / row["file"]
            public = ROOT / "docs/onboard" / ("rgb-" + name + ".html")
            if a.check:
                if digest(public) != digest(path) or (
                    a.out and digest(a.out / path.name) != digest(path)
                ):
                    raise ValueError("stale lossless player")
            else:
                public.parent.mkdir(parents=True, exist_ok=True)
                copyfile(path, public)
            print(name, len(row["exposures"]), row["boxed"], row["file"])
            results[k] = row
    record(
        OUT / "inputs.json",
        dict(examples=results, source=digest(OUT / "reprojection.json")),
        a.check,
    )


if __name__ == "__main__":
    main()
