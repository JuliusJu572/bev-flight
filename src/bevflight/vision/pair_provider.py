"""One RGB pair in, two tagged sets of detections out, via local pipes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..model import Land
from .ground_pair import Box
from .rig_pair import SIDE


class Provider:
    def __init__(self, script: Path, weights: Path, *, python=None, device="cpu", memory_gib=1.8):
        if not memory_gib > 0 or not np.isfinite(memory_gib):
            raise ValueError("positive memory budget required")
        self.args = [
            str(python or sys.executable),
            str(script.resolve(strict=True)),
            "--weights",
            str(weights.resolve(strict=True)),
            "--device",
            device,
            "--memory-gib",
            str(memory_gib),
        ]
        self.log = []

    def __enter__(self):
        self.proc = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.details = self.read()
            if self.details.get("size") != SIDE or self.details.get("ready") is not True:
                raise RuntimeError("unexpected image geometry")
            self.names = self.details["prompts"]
            by_name = {
                word: Land[tag.upper()]
                for tag, words in self.details["groups"].items()
                for word in words
            }
            self.classes = [by_name[word] for word in self.names]
            if len(self.names) != len(set(self.names)) or not self.names:
                raise ValueError("expected unique detector prompts")
        except BaseException:
            self.close()
            raise
        return self

    def read(self):
        while line := self.proc.stdout.readline():
            if line.startswith(b"RIG "):
                return json.loads(line[4:])
        raise RuntimeError("external detector stopped before returning a frame")

    def __call__(self, rgb):
        if rgb.dtype != np.uint8 or rgb.shape != (2, SIDE, SIDE, 3):
            raise ValueError("expected synchronized uint8 front/down RGB")
        raw = rgb.tobytes()
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()
        row = self.read()
        if row["rgb"] != hashlib.sha256(raw).hexdigest() or len(row["boxes"]) != 2:
            raise ValueError("detector returned a different exposure")
        self.log.append(row)
        return tuple([self.decode(*entry) for entry in group] for group in row["boxes"])

    def decode(self, k, score, *xyxy):
        if type(k) is not int or not 0 <= k < len(self.names):
            raise ValueError("unknown detector word")
        return Box(self.names[k], self.classes[k], score, tuple(xyxy))

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        finally:
            self.proc.stdout.close()

    def __exit__(self, *args):
        self.close()
