"""BEV stage two. Inputs are observed geometry and first-stage class votes only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..mapping import Observation
from ..model import Land
from .portable import ASSETS


def features(obs: Observation) -> np.ndarray:
    """Channel-first BEV tensor. Empty pixels carry no fabricated heights."""
    hit = obs.visible
    g, t = obs.ground, obs.top
    bounded = np.isfinite(obs.free_above)
    free = np.where(bounded, obs.free_above, 0.0)
    planes = np.stack(
        [
            hit,
            np.where(hit, g, 0) / 20,
            np.where(hit, t, 0) / 40,
            np.where(hit, t - g, 0) / 40,
            bounded,
            free / 40,
        ]
    )
    votes = obs.semantic.transpose(2, 0, 1)
    return np.concatenate([planes, votes * hit]).astype(np.float32)


def corrected(obs: Observation, output, *, guard=True) -> Observation:
    """Allow class changes and height corrections, never invent visibility.

    Navigation preserves conservative maxima on partly observed columns.
    A raw regression is evaluated separately, without this one-sided floor.
    """
    logits, ground, top = output
    ground, top = ground[0], top[0]
    values = logits[0].transpose(1, 2, 0)
    p = np.exp(values - values.max(axis=-1, keepdims=True))
    p = p / p.sum(axis=-1, keepdims=True)
    if guard:
        top = np.maximum(top, obs.top)
    top = np.where(obs.visible, top, np.nan)
    ground = np.minimum(top, ground)
    return replace(obs, ground=ground, top=top, semantic=np.where(obs.visible[..., None], p, 0))


class Refiner:
    def __init__(self, path: Path = ASSETS / "bev.onnx"):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def __call__(self, obs):
        output = self.session.run(None, {"evidence": features(obs)[None]})
        if output[0].shape[1] != len(Land):
            raise ValueError("unexpected BEV class count")
        return corrected(obs, output)


def load_refiner(device="cpu", path=ASSETS / "bev.safetensors"):
    """Same trained spatial correction and guard, with a PyTorch backend."""
    import torch
    from safetensors.torch import load_file

    from .bev_model import BEVHead

    net = BEVHead()
    net.load_state_dict(load_file(str(path)))
    net.to(device).eval()

    @torch.inference_mode()
    def refine(obs):
        x = torch.from_numpy(features(obs)[None]).to(device)
        return corrected(obs, tuple(y.cpu().numpy() for y in net(x)))

    return refine
