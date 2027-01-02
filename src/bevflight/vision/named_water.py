"""Choose a water cue on measured camera rays.

The broad command can run without a map. For the optional map-assisted
comparison a type posterior may corroborate or veto a live ray. It is
never a destination, never an input to the detector and never a substitute
for a depth estimate. Each vote names its pixel and its source.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..model import Land
from ..water import TYPES
from .alignment import WATER_INDEX
from .paired_cues import PairedPilot
from .pixel_head import Refined, Residual, features
from .precision import Quality, RankedMatches
from .rig_pair import CROPS, Prediction
from .square_head import HighResolution, photo_input
from .urban_features import probabilities

LABELS = ("none", *TYPES)
WORDS = {"river": "river", "lake": "lake", "pool": "swimming pool"}


class Names:
    """The class, camera depth and water heads share the same 44-channel input."""

    def __init__(self, depth, path):
        self.depth = depth
        self.names = path if hasattr(path, "get_inputs") else Residual(path).sess
        if [k.name for k in self.names.get_inputs()] != ["features", "rgb"]:
            raise ValueError("unexpected water head")
        self.distance_confidence = None
        self.scores = None
        self.wet = None

    def __call__(self, grid, state, packet, pred):
        if tuple(pred.enabled) != (0, 1):
            raise ValueError("the water comparison uses both cameras")
        x = features(grid, state, packet, pred)
        args = {"features": x, "rgb": photo_input(packet)}
        scores, wet = self.names.run(None, args)
        self.scores = probabilities(scores)
        self.wet = 1 / (1 + np.exp(-np.clip(wet[:, 0], -24.0, 24.0)))
        if not np.isfinite(self.scores).all() or not np.isfinite(self.wet).all():
            raise ValueError("invalid subtype probabilities")
        if isinstance(self.depth, HighResolution):
            p, z, b = self.depth.predict(x, packet, pred.enabled)
            self.distance_confidence = self.depth.distance_confidence
        else:
            logits, depth, scale = self.depth.infer(x)
            p, z, b = probabilities(logits), depth[:, 0], scale[:, 0]
        # Treat the expert as a second opinion on water, without changing
        # predicted range or any column used to authorize aircraft motion.
        new = 0.43 * p[:, WATER_INDEX] + 0.37 * (1 - self.scores[:, 0]) + 0.20 * self.wet
        old = p[:, WATER_INDEX]
        out = p * ((1 - new) / (1 - old).clip(1e-7))[:, None]
        out[:, WATER_INDEX] = new
        out /= out.sum(1, keepdims=True).clip(1e-7)
        return Refined(Prediction(out, z, pred.columns, pred.enabled), b, x[:, 22] * 100)


def subset(e, keep):
    return type(e)(**{k: (v if k == "camera" else v[keep]) for k, v in vars(e).items()})


class WaterMatches(RankedMatches):
    """Reject an unsupported noun before consensus and retain the evidence behind it."""

    def __init__(self, mode, reader, kind, prior):
        super().__init__(mode, Land.WATER, reader)
        if kind not in (*TYPES, "water"):
            raise ValueError("unknown water noun")
        self.noun = kind
        self.index = None if kind == "water" else LABELS.index(kind)
        if prior is not None and (
            prior.ndim != 2 or not np.isfinite(prior).all() or prior.min() < 0 or prior.max() > 1
        ):
            raise ValueError("expected a posterior plane")
        self.prior = prior
        self.history = {}
        self.counts = []

    def advance(self, tick):
        head = self.reader.head
        if self.prior is not None and self.prior.shape != tick.eligible.shape:
            raise ValueError("incompatible type predictions")
        self.history = {t: v for t, v in self.history.items() if tick.time - t <= 5}
        self.history[tick.time] = (head.scores, head.wet)
        strength = np.zeros(tick.eligible.shape, np.float32)
        updated = []
        support = np.zeros_like(strength)
        for e in tick.bank:
            u, v = e.pixel.T // 5
            scores = head.scores[e.camera, :, v, u]
            seen = 1 - scores[:, 0]
            wet = head.wet[e.camera, v, u]
            if self.index is None:
                name = seen
                keep = (seen >= 0.20) | (wet >= 0.24) | (e.probability >= 0.59)
            else:
                name = scores[:, self.index]
                # Categorical and binary predictions are strongly correlated.
                # No second vote is awarded for local agreement.
                keep = (name >= 0.29) & (name >= 0.58 * seen)
            level = 0.68 * name + 0.18 * wet + 0.14 * e.probability
            if self.prior is not None:
                near = self.prior.flat[e.cell]
                keep = (near >= 0.32) & ((name >= 0.055) | (wet >= 0.15) | (e.probability >= 0.28))
                level = 0.43 * level + 0.57 * near
            # Both branches must still pass the full upstream per-ray and
            # geometry tests and the 3-pose, 5-second 3-D association rule.
            evidence = subset(e, keep)
            np.maximum.at(strength.ravel(), evidence.cell, level[keep])
            np.maximum.at(support.ravel(), evidence.cell, evidence.box)
            updated.append(
                replace(evidence, quality=evidence.quality * (0.63 + 0.37 * level[keep]))
            )
        eligible = tick.eligible & (strength > 0)
        self.counts.append(int(eligible.sum()))
        gated = replace(
            tick,
            eligible=eligible,
            rank=0.52 * tick.rank + 0.72 * strength,
            bank=tuple(updated),
            matched=support,
        )
        return super().advance(gated)

    def proof(self, k):
        rows = super().proof(k)
        for r in rows:
            scores, wet = self.history[r["time"]]
            r["noun"] = self.noun
            r["type_prior"] = float(self.prior.flat[k]) if self.prior is not None else None
            for claim in r["observations"]:
                u, v = claim["pixel"]
                cam = CROPS.index(claim["camera"])
                claim["surface"] = scores[cam, :, v // 5, u // 5].tolist()
                claim["broad_water"] = float(wet[cam, v // 5, u // 5])
        return rows


def configure(pilot: PairedPilot, kind, name_head, prior=None):
    if pilot.order.cue != Land.WATER or pilot.head is None or pilot.trace:
        raise ValueError("configure a fresh water pilot")
    reader = Quality(Names(pilot.head, name_head))
    pilot.head = reader
    pilot.matches = WaterMatches(pilot.mode, reader, kind, prior)
    return pilot
