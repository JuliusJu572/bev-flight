"""Verify the published clip viewer and optional training download offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bevflight.collection import EXTRA, LENGTHS, training_tiles


def verify(docs, reports, samples=None):
    summary = json.loads((reports / "collection.json").read_text(encoding="utf8"))
    info = json.loads((reports / "collection-files.json").read_text(encoding="utf8"))
    expected = training_tiles(EXTRA)
    folder = docs / "samples"
    index = (folder / "index.js").read_text(encoding="utf8").removeprefix("window.sampleTiles=")
    if (
        list(expected) != summary["tiles"]
        or list(expected) != json.loads(index)
        or set(expected) != set(info["pages"])
        or tuple(summary["windows"]) != LENGTHS
        or len(expected) != len(summary["flights"])
    ):
        raise ValueError("unexpected training regions or window lengths")
    records = len(expected) * sum(LENGTHS)
    if (
        summary["fingerprint_matches"] != records
        or summary["saved_frames"] != records
        or summary["camera_images"] != 5 * records
        or sum(summary["label_pixels"]) != 96 * 64 * 5 * records
    ):
        raise ValueError("inconsistent collection totals")
    for tile, flight in zip(expected, summary["flights"], strict=True):
        body = (folder / f"{tile}.js").read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if flight["route"]["tile"] != tile or info["pages"][tile] != dict(
            size=len(body), sha256=digest
        ):
            raise ValueError(f"different collected inputs on {tile}")
        obj = json.loads(
            body.decode().strip().removeprefix("window.receiveSamples(").removesuffix(")")
        )
        times = [p["t"] for p in obj["poses"]]
        if (
            obj["tile"] != tile
            or len(times) != sum(LENGTHS)
            or not np.all(np.diff(times) > 0)
            or times[-1] > flight["elapsed_s"] + 0.001
            or any(len(a["rays"]) != 5 for a in obj["poses"])
        ):
            raise ValueError(f"unexpected poses on {tile}")
    if samples:
        if hashlib.sha256(samples.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("different training archive")
        with ZipFile(samples) as archive:
            names = {
                "auto-clips/README.txt",
                "auto-clips/train.json",
                "auto-clips/collection.json",
            }
            names.update(f"auto-clips/{i:06d}.npz" for i in range(records))
            if (
                names != set(archive.namelist())
                or len(names) != len(archive.namelist())
                or archive.testzip()
            ):
                raise ValueError("missing or damaged samples")
    print(f"{len(expected)} sorties · {records} poses · {5 * records} views · ©swisstopo")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--zip", type=Path)
    a = p.parse_args()
    verify(a.docs, a.reports, a.zip)
