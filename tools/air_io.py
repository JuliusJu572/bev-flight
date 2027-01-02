"""A content-addressed interface from recorded image-plane boxes to live observations."""

from __future__ import annotations

import numpy as np
from air_pairs import read, tag, unseal
from pair_boxes import SIZE, THRESHOLD, VOCAB, WEIGHTS, WORDS

from bevflight.model import Land
from bevflight.vision.ground_pair import Box

KIND = {w: Land[k.upper()] for k, group in VOCAB.items() for w in group}


def decode(row):
    def boxes(items):
        return [Box(WORDS[k], KIND[WORDS[k]], q, tuple(coords)) for k, q, *coords in items]

    return boxes(row["front"]), boxes(row["down"])


class Source:
    """One query per sensor tick. Access stops permanently on the first turn."""

    def __init__(self, folder, key, spec, device="mps"):
        self.data = folder / "input" / key
        self.index = read(folder / "index" / (key + ".json"))
        engine = folder / ("boxes-" + device)
        self.settings = read(engine / "engine.json")
        self.boxes = read(engine / (key + ".json"))
        if (
            self.index["spec"] != spec
            or self.settings["prompts"] != list(WORDS)
            or self.settings["weights"] != WEIGHTS
            or self.settings["pixels"] != SIZE
            or self.settings["confidence"] != THRESHOLD
            or self.settings["device"] != device
            or len(self.boxes) != len(self.index["frames"])
        ):
            raise ValueError("inconsistent input record")
        self.offset = 0
        self.most_recent = None

    def __call__(self, state, t):
        row = self.index["frames"][self.offset]
        pose = row["pose"]
        actual = [*state.position, *state.velocity, state.yaw, state.pitch, state.roll]
        wanted = [*pose["position"], *pose["velocity"], pose["yaw"], pose["pitch"], pose["roll"]]
        if row["t"] != t or not np.allclose(actual, wanted, rtol=0, atol=1.0e-7):
            raise ValueError(f"off recorded path at {t}, render and detect a new frame")
        packet = unseal(self.data / row["shutter"])
        stamp = tag(packet)
        if stamp != row["rgb"] or self.boxes[self.offset]["rgb"] != stamp:
            raise ValueError("detector input changed")
        self.most_recent = stamp
        self.offset += 1
        return packet

    def predict(self, rgb):
        import hashlib

        if (
            self.most_recent is None
            or hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest() != self.most_recent
        ):
            raise ValueError("expected this tick's RGB pair")
        self.most_recent = None
        return decode(self.boxes[self.offset - 1])
