"""Prepare two equal-sized flight collections for the rare class comparison."""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from collect_tail import ARMS, DEFAULT, FILENAME, review
from sortie_data import SENSOR, N, digest, extract, read

from bevflight.vision.urban import History, Networks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("runs") / FILENAME)
    p.add_argument("--report", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/sorties"))
    p.add_argument("--native", action="store_true")
    a = p.parse_args()
    summary = json.loads(a.report.read_text())
    if a.archive.stat().st_size != summary["bytes"] or digest(a.archive) != summary["sha256"]:
        raise ValueError("collection checksum mismatch")
    base = json.loads((a.out / "collection.json").read_text())
    if base["native"] != a.native:
        raise ValueError("texture implementations should match the base")
    net = Networks(SENSOR)
    meta = {"sha256": summary["sha256"], "base": digest(a.out / "collection.json"), "runs": {}}
    with ZipFile(a.archive) as z:
        data = json.loads(z.read("collection.json"))
        if data["pairs"] != summary["pairs"] or review(data) != summary["additional"]:
            raise ValueError("changed collection data")
        for key in ARMS:
            features, cells, labels = [], [], []
            for tile, pair in data["pairs"].items():
                for item in pair[key]["frames"]:
                    if item["frame"] == 0:
                        history = [History(5) for _ in range(3)]
                    x, pix = extract(
                        net, read(z, item), history, item, N + len(features), a.native
                    )
                    with np.load(
                        BytesIO(z.read("auto-clips/" + item["file"])), allow_pickle=False
                    ) as d:
                        y = d["target"]
                    if len(y) != len(pix):
                        raise ValueError("unmatched labels and feature positions")
                    features.append(x)
                    cells.append(pix)
                    labels.append(y)
                print(key, tile, len(features), flush=True)
            count = np.bincount(np.concatenate(labels), minlength=6).tolist()
            if len(features) != 90 or count != summary["additional"][key]:
                raise ValueError("missing observations")
            file = a.out / (key + ".npz")
            np.savez(
                file,
                features=np.concatenate(features, axis=1),
                pix=np.concatenate(cells),
                labels=np.concatenate(labels),
                offsets=np.r_[0, np.cumsum(list(map(len, labels)))],
            )
            meta["runs"][key] = dict(sha256=digest(file), labels=count, poses=len(features))
    (a.out / "extra.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
