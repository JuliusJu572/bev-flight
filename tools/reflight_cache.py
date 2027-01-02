"""Exact CPU graph memoization for *repeated offline ablations* only.

Never cache poses, decisions, class thresholds, corrections, or trajectories.
A hit requires identical ordered named arrays, shape, dtype, architecture,
ORT build and graph bytes. These are local scratch files, not release inputs.
The default live and performance paths never consult this cache.
"""

from __future__ import annotations

import hashlib
import os
import platform
import tempfile
from pathlib import Path

import numpy as np


def feed_hash(base, arrays):
    key = base.copy()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        if a.dtype.hasobject:
            raise ValueError("expected plain tensors")
        key.update(repr((name, a.dtype.str, a.shape)).encode())
        key.update(memoryview(a).cast("B"))
    return key


class Reuse:
    """A drop-in wrapper for full CPU forward passes on trusted local scratch."""

    def __init__(self, folder: Path, graph: Path, session):
        import onnxruntime as ort

        providers = session.get_providers()
        if providers != ["CPUExecutionProvider"]:
            raise ValueError("only exact CPU comparisons can share outputs")
        self.session = session
        self.base = hashlib.sha256(graph.read_bytes())
        self.base.update(
            repr((ort.__version__, ort.get_build_info(), platform.machine(), providers)).encode()
        )
        self.folder = folder / self.base.hexdigest()
        self.folder.mkdir(exist_ok=True, parents=True)
        self.hits = self.runs = 0
        self.names = [o.name for o in session.get_outputs()]

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, outputs, data):
        if outputs is not None:
            return self.session.run(outputs, data)
        key = feed_hash(self.base, data)
        path = self.folder / (key.hexdigest() + ".npz")
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                saved = {k: z[k] for k in self.names}
                if z["digest"].item() != feed_hash(key, saved).hexdigest():
                    raise ValueError("mismatched graph cache body")
            self.hits += 1
            return [saved[k] for k in self.names]
        result = self.session.run(None, data)
        self.runs += 1
        state = dict(zip(self.names, result, strict=True))
        fd, temp = tempfile.mkstemp(dir=self.folder, suffix=".pending")
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, digest=feed_hash(key, state).hexdigest(), **state)
            os.replace(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)
        return result


def share(depth, filename, folder):
    depth.sess = Reuse(folder, filename, depth.sess)


def surface_session(filename, folder):
    from bevflight.vision.pixel_head import Residual

    return Reuse(folder, filename, Residual(filename).sess)
