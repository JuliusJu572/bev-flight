"""Compact survey decoders with optional north-up RGB input.

Teacher features never enter deployment. Their only downstream product is
a training loss. No simulator, flight label, or command is needed to compute
a posterior map from an already collected RGB mosaic.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..zurich import IDS
from .alignment import FORMAT, NAMES, AlignedMap

MODELS = ("extend", "patch", "distil", "patch-distil")


class StudentMap(AlignedMap):
    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / "tiles.json").read_bytes()
        self.meta = json.loads(raw)
        if (
            self.meta.get("format") != FORMAT
            or self.meta.get("mode") not in MODELS
            or self.meta.get("class_ids") != IDS.tolist()
            or self.meta.get("subtypes") != list(NAMES)
            or not self.meta.get("tiles")
        ):
            raise ValueError("invalid compact survey")
        self.digest = hashlib.sha256(raw).hexdigest()
        self.source_label = "compact survey / " + self.meta["mode"]


class Student:
    def __init__(self, folder):
        import onnxruntime as ort

        folder = Path(folder)
        model = json.loads((folder / "model.json").read_bytes())
        record = json.loads((folder / "export.json").read_bytes())
        graph = folder / "prob.onnx"
        if (
            model["mode"] not in MODELS
            or hashlib.sha256((folder / "model.json").read_bytes()).hexdigest() != record["model"]
            or hashlib.sha256(graph.read_bytes()).hexdigest() != record["onnx_sha256"]
        ):
            raise ValueError("unregistered model")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.engine = ort.InferenceSession(str(graph), opts, providers=["CPUExecutionProvider"])
        names = [q.name for q in self.engine.get_inputs()]
        if names != record["inputs"] or names not in (["features"], ["features", "rgb"]):
            raise ValueError("unexpected compact graph")
        self.rgb = "rgb" in names
        self.digest = record["onnx_sha256"]

    def __call__(self, features, rgb=None):
        if features.shape != (44, 200, 200) or not np.isfinite(features).all():
            raise ValueError("expected 44 aligned channels")
        data = {"features": np.ascontiguousarray(features[None], np.float32)}
        if self.rgb:
            if rgb is None or rgb.dtype != np.uint8 or rgb.shape != (2000, 2000, 3):
                raise ValueError("expected 0.5 m RGB mosaic")
            # Convert north-up RGB to the same south-to-north order as the grid.
            data["rgb"] = (
                np.ascontiguousarray(rgb[::-1].transpose(2, 0, 1)[None], np.float32) / 127.5 - 1
            )
        elif rgb is not None:
            raise ValueError("the model needs only precomputed channels")
        out = self.engine.run(None, data)
        prob = np.concatenate(out, axis=1)[0].transpose(1, 2, 0)
        if (
            prob.shape != (200, 200, 9)
            or not np.isfinite(prob).all()
            or prob.min() < 0
            or abs(prob[..., :6].sum(-1) - 1).max() > 1.0e-5
            or abs(prob[..., 6:].sum(-1) - prob[..., 3]).max() > 1.0e-5
        ):
            raise ValueError("invalid output mass")
        return prob
