"""Pose-aligned feature fusion inside the network, before the final two heads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..model import Land
from .camera import projection as projection
from .model import SKY, JointPredictor


def reproject(depth, matrices, *, relative=False):
    """Sampling grid for each older image using the latest predicted optical z.

    depth [N,H,W], matrices [N,T,4,4], time ordered oldest to most recent.
    No labels or future frames enter the geometric transform.
    """
    n, h, w = depth.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=depth.dtype),
        torch.arange(w, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    uvz = torch.stack([x * depth, y * depth, depth, torch.ones_like(depth)], 1).flatten(2)
    target_to_sources = (
        matrices[:, :-1] if relative else matrices[:, :-1] @ torch.linalg.inv(matrices[:, -1:])
    )
    points = (target_to_sources @ uvz[:, None]).reshape(n, -1, 4, h, w)
    z = points[:, :, 2]
    u, v = points[:, :, 0] / z.clamp_min(1e-5), points[:, :, 1] / z.clamp_min(1e-5)
    uv = torch.stack((2 * (u + 0.5) / w - 1, 2 * (v + 0.5) / h - 1), dim=-1)
    valid = (z > 1e-3) & (uv.abs() <= 1.0).all(dim=-1)
    return uv, z, valid


class TemporalPredictor(nn.Module):
    """Share a visual encoder across times and views, warp, gate, then decode.

    The two cameras have different fields of view. Fuse time within each
    camera first, then fuse the views in world coordinates in projection.py.
    """

    def __init__(self, encoder: JointPredictor | None = None):
        super().__init__()
        self.encoder = encoder if encoder is not None else JointPredictor()
        self.memory = None
        self.gate = nn.Sequential(nn.Conv2d(65, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))
        nn.init.constant_(self.gate[-1].bias, -1.0)

    def forward(self, rgb, matrices, *, relative=False):
        """[B,T,V,3,H,W], [B,T,V,4,4] -> latest logits/depth per camera."""
        if rgb.ndim != 6 or rgb.shape[3] != 3 or rgb.shape[1] < 1:
            raise ValueError("expected [B,T,V,3,H,W] with T>=1")
        b, t, v, _, h, w = rgb.shape
        if matrices.shape != (b, t, v, 4, 4):
            raise ValueError("one projection matrix per time and view is required")
        n = b * v
        images = rgb.permute(0, 2, 1, 3, 4, 5).reshape(n * t, 3, h, w)
        dense = self.encoder.encode(images).reshape(n, t, 32, h, w)
        reference = dense[:, -1]
        if t > 1:
            mats = matrices.transpose(1, 2).reshape(n, t, 4, 4)
            initial_logits, initial_depth = self.encoder.heads(dense.flatten(0, 1))
            depth = initial_depth.reshape(n, t, h, w)
            reliability = (1 - initial_logits.softmax(1)[:, SKY]).reshape(n, t, h, w)
            # Geometry is a proposal. Detach the sampling grid to avoid training
            # the depth head to move correspondences just to simplify segmentation.
            uv, expected, valid = reproject(depth[:, -1].detach(), mats, relative=relative)
            past = torch.cat([dense[:, :-1], depth[:, :-1, None], reliability[:, :-1, None]], 2)
            aligned = F.grid_sample(past.flatten(0, 1), uv.flatten(0, 1), align_corners=False)
            aligned = aligned.reshape(n, t - 1, 34, h, w)
            history = aligned[:, :, :32]
            error = (aligned[:, :, 32] - expected).abs() / expected.clamp_min(1.0)
            conf = valid * aligned[:, :, 33] * torch.exp(-4.0 * error)
            if self.memory is not None:
                reference = self.memory(reference, history, conf)
            else:
                features = torch.cat(
                    [
                        reference[:, None].expand_as(history),
                        history,
                        error.clamp_max(1.0)[:, :, None],
                    ],
                    2,
                )
                gate = self.gate(features.flatten(0, 1)).sigmoid().reshape(n, t - 1, h, w)
                weight = (conf * gate)[:, :, None]
                reference = (reference + (weight * history).sum(1)) / (1.0 + weight.sum(1))
        logits, depth = self.encoder.heads(reference)
        return logits.reshape(b, v, -1, h, w), depth.reshape(b, v, h, w)


def load_temporal(path: str | Path, device: str = "cpu", frames: int = 3):
    """A stateless adapter. Pass a fresh calibrated clip each time."""
    from .experiment import load_network

    if frames < 1:
        raise ValueError("frames must be positive")
    model = load_network(path)
    model.to(device).eval()

    @torch.inference_mode()
    def predict(rgb: np.ndarray, matrices: np.ndarray):
        # Work out the tiny 4 by 4 transforms before transferring data. One
        # fixed shape keeps MPS from compiling separate cold-start graphs.
        if frames == 3 and rgb.shape[1:] == (2, 64, 96, 3) and device != "cpu":
            from .portable import inputs

            feed = inputs(rgb[-3:], matrices[-3:])
            images = torch.from_numpy(feed["rgb"]).to(device)
            poses = torch.from_numpy(feed["relative"]).to(device)
            logits, depth = model(images, poses, relative=True)
        else:
            images = torch.as_tensor(rgb[-frames:], device=device, dtype=torch.float32)
            poses = torch.as_tensor(matrices[-frames:], device=device, dtype=torch.float32)
            logits, depth = model(images.permute(0, 1, 4, 2, 3)[None], poses[None])
        label = logits[0].argmax(1)
        valid = label != SKY
        return (
            depth[0].masked_fill(~valid, 0).cpu().numpy(),
            label.masked_fill(~valid, Land.OTHER).cpu().numpy(),
        )

    return predict
