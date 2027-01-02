"""Local, optional RGB-only subprocess protocol for open-vocabulary boxes."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


class BoxClient:
    """The subprocess receives prompt words and RGB only. No privileged buffers."""

    def __init__(self, script: Path, weights: Path, words, python=None):
        self.script = script.resolve(strict=True)
        self.weights = weights.resolve(strict=True)
        self.words = words
        self.python = str(python or sys.executable)

    def __enter__(self):
        self.proc = subprocess.Popen(
            [
                self.python,
                str(self.script),
                "--serve",
                "--weights",
                str(self.weights),
                "--words",
                *self.words,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            init = self.read()
            self.wide = init.get("wide", False)
            if type(self.wide) is not bool or init.get("ready") != list(self.words):
                raise RuntimeError("unexpected box provider")
        except BaseException:
            self.close()
            raise
        return self

    def read(self):
        while line := self.proc.stdout.readline():
            if line.startswith(b"BEVBOX "):
                return json.loads(line[len(b"BEVBOX ") :])
        raise RuntimeError("local detector stopped before supplying boxes")

    def __call__(self, rgb):
        if rgb.shape != (336, 512, 3) or not np.isfinite(rgb).all():
            raise ValueError("expected the 512 x 336 front view")
        image = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        self.proc.stdin.write(base64.b64encode(image.tobytes()) + b"\n")
        self.proc.stdin.flush()
        return self.read()["boxes"]

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        finally:
            self.proc.stdout.close()

    def __exit__(self, *args):
        self.close()
