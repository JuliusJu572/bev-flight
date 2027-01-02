"""Record only the two lossless RGB arrays wired to the landmark detector.

One file per search shutter, in front/down order. The optional offline
viewer is generated from those files after the flight has ended.
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

SIDE = 480
SIZE = SIDE * SIDE * 3


def signature(raw, time):
    pixels = memoryview(raw).cast("B")
    if len(pixels) != 2 * SIZE:
        raise ValueError("one synchronized RGB pair required")
    return dict(
        time=float(time),
        front=hashlib.sha256(pixels[:SIZE]).hexdigest(),
        down=hashlib.sha256(pixels[SIZE:]).hexdigest(),
        rgb=hashlib.sha256(pixels).hexdigest(),
    )


class Recorded:
    """Mixin recording the recognizer port, even in the detector-free control."""

    def __init__(self, *args, folder=None, **kw):
        super().__init__(*args, **kw)
        self.inputs = []
        self.folder = folder
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)

    def paired(self, state, t, packet, common):
        if packet.rgb.dtype != np.uint8 or packet.rgb.shape != (2, SIDE, SIDE, 3):
            raise ValueError("expected two full RGB arrays")
        raw = np.ascontiguousarray(packet.rgb)
        entry = signature(raw, t)
        index = len(self.inputs)
        if self.folder is not None:
            (self.folder / f"{index:04d}.rgb").write_bytes(memoryview(raw).cast("B"))
        super().paired(state, t, packet, common)
        if self.detector is not None:
            history = self.detector.log
            if len(history) != index + 1 or history[index]["rgb"] != entry["rgb"]:
                raise ValueError("the detector did not consume this exposure")
        if self.trace[-1]["t"] != t:
            raise ValueError("different pose clock")
        self.inputs.append(entry)


def checked(folder, entries, boxes):
    if not entries or (boxes and len(entries) != len(boxes)):
        raise ValueError("missing input or mismatched detector log")
    for i, entry in enumerate(entries):
        raw = (folder / f"{i:04d}.rgb").read_bytes()
        if signature(raw, entry["time"]) != entry or entry["time"] != i:
            raise ValueError("different exposure")
        if boxes and boxes[i]["rgb"] != entry["rgb"]:
            raise ValueError("wrong detector input")
        yield raw


def safe(obj):
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def export(directory, language="zh", *, out=None):
    """Bound the writer's peak memory to a single compressed pair."""
    log = json.loads((directory / "localization.json").read_bytes())
    cmd = json.loads((directory / "command.json").read_bytes())
    inputs = log["inputs"]
    boxes = log["boxes"]
    if (log["mode"] == "dense") == bool(boxes) or len(inputs) != len(log["history"]):
        raise ValueError("inconsistent detection metadata")
    mark = cmd["legs"][0]["landmark"] if cmd["legs"] else None
    if bool(mark) != bool(log["proof"]):
        raise ValueError("inconsistent record of the turn")
    model = log.get("provenance", {})
    meta = dict(
        language=language,
        prompt=log["launch"]["prompt"],
        method=log["mode"],
        prior=model.get("previous"),
        frames=inputs,
        boxes=boxes,
        history=log["history"],
        proof=log["proof"],
        mark=mark,
        labels=log["engine"]["prompts"] if boxes else [],
        device=log.get("detector_device"),
        head=log.get("pixel_head"),
        from_archive=log.get("regenerated", False),
    )
    path = out or directory / "cameras.html"
    body = Path(__file__).with_name("cameras.html").read_text()
    prefix, suffix = body.split("/*RAW*/")
    temporary = path.with_suffix(".partial")
    try:
        with temporary.open("w", encoding="utf-8") as target:
            target.write(prefix.replace("/*RECORD*/", safe(meta)))
            for i, raw in enumerate(checked(directory / "rgb", inputs, boxes)):
                if i:
                    target.write(",")
                target.write('"' + base64.b64encode(zlib.compress(raw, 3)).decode("ascii") + '"')
            target.write(suffix)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
