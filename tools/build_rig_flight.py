"""Publish the six-shutter dual-camera example and compare two live runs."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from air_pairs import OUT, ROOT, digest, read
from build_gallery import web_previews

from bevflight.report import dumps, write_player
from bevflight.rig_cli import example
from bevflight.zurich_cli import atlas_replay

DEST = ROOT / "docs/onboard"


def recover(path):
    text = (path / "replay.html").read_text()
    data = text.rsplit("\nstartReplay(", 1)[1].split(").catch(e=>", 1)[0]
    runs = json.loads(gzip.decompress(base64.b64decode(json.loads(data))))["runs"]
    (run,) = runs
    return run


def evidence(path):
    p = read(path / "localization.json")
    request = read(path / "command.json")
    t = read(path / "metrics.json")
    if (
        p["external_prior"]
        or p["mode"] != "pair"
        or not request["followed"]
        or request["box_frames"] != 6
        or t["status"] != "arrived"
        or len(request["legs"]) != 2
        or not all(request["request"][k] == v for k, v in example().items())
    ):
        raise ValueError("different mission")
    q = request["legs"][0]
    a = p["proof"]
    if (
        len(a) != 4
        or [item["time"] for item in a] != [2, 3, 4, 5]
        or len(p["boxes"]) != 6
        or {r["camera"] for r in a[-1]["observations"]} != {"front", "down"}
        or q["landmark"]["votes"] != len(a)
        or q["landmark"]["box_views"] != ["down", "front"]
    ):
        raise ValueError("unexpected camera evidence")
    return dict(
        weights=p["engine"]["weights"],
        versions=p["engine"]["versions"],
        rgb=[item["rgb"] for item in p["boxes"]],
        box_counts=[[len(b) for b in tick["boxes"]] for tick in p["boxes"]],
        driver=max(r["driver"] for r in p["boxes"]),
        point=q["landmark"]["point"],
        body=q["landmark"]["body"],
        time=q["time"],
        hashes={
            f.name: digest(f) for f in sorted(path.glob("*")) if f.suffix in (".json", ".csv")
        },
    )


def build(cpu, mps, temp):
    sample = recover(mps)
    control, main = evidence(cpu), evidence(mps)
    if (
        control["rgb"] != main["rgb"]
        or control["weights"] != main["weights"]
        or main["driver"] <= 0
        or len(sample["rig"]["frames"]) != 6
        or sample["rig"]["confirmed"]["point"] != main["point"]
    ):
        raise ValueError("unmatched device runs")
    files = ("flight.csv", "references.csv", "comfort.csv", "metrics.json", "events.json")
    for name in files:
        if control["hashes"][name] != main["hashes"][name]:
            raise ValueError("changed flight log " + name)
    delta = float(np.linalg.norm(np.subtract(control["point"], main["point"])))
    if delta > 0.01:
        raise ValueError("mismatched coordinates")
    web = web_previews(sample)
    write_player(
        temp / "flight.html",
        atlas_replay(example()["tile"], [web]),
        "zh",
        share_city="atlas",
    )
    return dict(
        source="Two online flights with fresh RGB and an external detector process, no chart.",
        scope="ONNX Runtime CPU for geometry. CPU vs Apple MPS for YOLO-World only.",
        example=example(),
        mps=main,
        cpu=control,
        coordinate_difference_m=delta,
        identical_outputs=list(files),
        flight=read(mps / "metrics.json"),
        web={f.name: digest(f) for f in sorted(temp.glob("*"))},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", type=Path, required=True)
    p.add_argument("--mps", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)
        row = build(a.cpu, a.mps, temp)
        file = OUT / "live.json"
        if a.check:
            if read(file) != row:
                raise ValueError("changed flight report")
            for path in temp.glob("*"):
                if digest(path) != digest(DEST / path.name):
                    raise ValueError("changed web asset")
        else:
            DEST.mkdir(exist_ok=True, parents=True)
            file.write_text(dumps(row) + "\n")
            for path in temp.glob("*"):
                shutil.copyfile(path, DEST / path.name)
        print("front and down", row["mps"]["body"], row["coordinate_difference_m"])


if __name__ == "__main__":
    main()
