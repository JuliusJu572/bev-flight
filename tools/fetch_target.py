"""Fetch a verified optional text or box checkpoint independently of the core simulator."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from probe_targets import YOLO_SHA

from bevflight.vision.grounding import CLIP_SHA, verify

SOURCES = {
    "clip": (
        "ViT-B-32.pt",
        f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/ViT-B-32.pt",
        CLIP_SHA,
    ),
    "world": (
        "yolov8m-worldv2.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-worldv2.pt",
        YOLO_SHA,
    ),
}


def fetch(root, kind):
    name, url, digest = SOURCES[kind]
    path = root / name
    if path.exists():
        verify(path, digest)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=root, delete=False) as temp:
        part = Path(temp.name)
    try:
        with urlopen(Request(url), timeout=150) as source, part.open("wb") as out:
            while block := source.read(1024 * 1024):
                out.write(block)
                if out.tell() > 450 * 1024 * 1024:
                    raise ValueError("file larger than expected")
        verify(part, digest)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=tuple(SOURCES), default="clip")
    p.add_argument("--dir", type=Path, default=Path("runs/targets"))
    a = p.parse_args()
    print("Verified", fetch(a.dir, a.model))
