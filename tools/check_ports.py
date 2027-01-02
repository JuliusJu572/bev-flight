"""Verify live camera bytes and selected rays without the simulator.

From the expanded onboard package, use python3 check_ports.py .
Or run python3 tools/check_ports.py path/to/bev-flight-onboard.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from check_landmark import inspect


def sha(block):
    return hashlib.sha256(block).hexdigest()


def check_camera(reader, directory, row, inputs):
    log = json.loads(reader(directory + "/localization.json"))
    seen = inspect(reader, directory, row)
    boxes = log["boxes"]
    if (
        inputs != log["inputs"]
        or len(log["history"]) != len(inputs)
        or log["provenance"] != row["provenance"]
    ):
        raise ValueError("wrong camera manifest")
    if len(boxes) != (0 if log["mode"] == "dense" else len(inputs)):
        raise ValueError("wrong detector mode")
    for i, e in enumerate(inputs):
        raw = reader("rgb/" + e["rgb"] + ".rgb")
        size = 480 * 480 * 3
        if len(raw) != 2 * size or not sha(raw) == row["rgb"][i] == e["rgb"]:
            raise ValueError("wrong RGB pair")
        if boxes and boxes[i]["rgb"] != e["rgb"]:
            raise ValueError("different detector input")
        if (
            e["time"] != i
            or e["time"] != log["history"][i]["t"]
            or e["front"] != sha(raw[:size])
            or e["down"] != sha(raw[size:])
        ):
            raise ValueError("wrong pose clock or camera order")
    return seen


def verify(reader):
    stats = json.loads(reader("locate.json"))
    rows = {}
    for name, row in stats["trials"].items():
        rows[name] = check_camera(reader, "locate/" + name, row, row["inputs"])
    for comparison in stats["same"].values():
        first, second = [stats["trials"][i] for i in comparison["pair"]]
        if (
            comparison["exposures"] != (first["rgb"] == second["rgb"])
            or comparison["flight"]
            != (first["hashes"]["flight.csv"] == second["hashes"]["flight.csv"])
            or comparison["confirmation"] != (first["world"] == second["world"])
        ):
            raise ValueError("different paired conclusion")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    a = p.parse_args()
    if a.path.is_file():
        with ZipFile(a.path) as z:
            report = verify(lambda name: z.read("onboard/" + name))
    else:
        report = verify(lambda name: (a.path / name).read_bytes())
    for name, r in report.items():
        print(
            name,
            r["poses"],
            "poses",
            r["boxed"],
            "boxed rays",
            " / ".join(f"{c:+.3f}" for c in r["body"]),
            "m",
        )


if __name__ == "__main__":
    main()
