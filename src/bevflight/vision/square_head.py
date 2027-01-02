"""Optional optical-depth and class refinement on the actual detector field of view.

The camera model is selected by its ONNX input signature. Deployment models
have one or two inputs and use no external network. Passing a teacher graph
requires an explicit RGB-only token function for the third input.
"""

from __future__ import annotations

import numpy as np

from .pixel_head import Refined, Residual, features
from .rig_pair import Prediction
from .urban_features import probabilities


def photo_input(packet):
    return np.ascontiguousarray(packet.rgb.transpose(0, 3, 1, 2), np.float32) / 127.5 - 1.0


class HighResolution:
    def __init__(self, session, encoder=None):
        self.sess = session
        self.encoder = encoder
        names = [entry.name for entry in self.sess.get_inputs()]
        use_tokens = names == ["features", "rgb", "tokens"]
        if not use_tokens and names != ["features", "rgb"]:
            raise ValueError("unexpected camera network")
        if use_tokens != (encoder is not None):
            raise ValueError("only the teacher needs external calibrated ViT tokens")
        self.distance_confidence = None

    def predict(self, x, packet, enabled):
        rgb = photo_input(packet)
        for c in set((0, 1)) - set(enabled):
            rgb[c] = 0
        data = {"features": x, "rgb": rgb}
        if self.encoder is not None:
            data["tokens"] = self.encoder(rgb)
        logits, z, scale, evidence = self.sess.run(None, data)
        p = probabilities(logits)
        d, b = z[:, 0], scale[:, 0]
        reliability = 1.0 / (1 + np.exp(-np.clip(evidence[:, 0], -30, 30)))
        if not all(np.isfinite(v).all() for v in (reliability, p, d, b)) or (b <= 0).any():
            raise ValueError("nonfinite refinement or nonpositive uncertainty")
        for c in set((0, 1)) - set(enabled):
            p[c] = 0
            p[c, -1] = 1
            d[c] = 0
            reliability[c] = 0
        self.distance_confidence = reliability
        return p, d, b

    def __call__(self, grid, state, packet, pred):
        x = features(grid, state, packet, pred)
        p, z, b = self.predict(x, packet, pred.enabled)
        return Refined(Prediction(p, z, pred.columns, pred.enabled), b, x[:, 22] * 100)


def load(path, encoder=None):
    if path is None:
        return None
    base = Residual(path)
    if len(base.sess.get_inputs()) == 1:
        if encoder is not None:
            raise ValueError("compact residual model has no external inputs")
        return base
    return HighResolution(base.sess, encoder)
