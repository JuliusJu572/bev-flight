"""Synchronous body-fixed RGB cameras, calibrated metric lifts and pose history.

World axes are east, north and up. Body axes are forward, right and down.
Pixel centres are at integral coordinates. The cameras are co-located in
this example. A translation is nevertheless included in the general lift.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from ..model import FlightState
from .camera import Camera, rig
from .urban import Estimate, History
from .urban_features import inputs, patch, probabilities

CROPS = ("front", "down")
SIDE = 480
STRIDE = 5


def basis(pose: FlightState):
    """Rows are the directions of the three body axes in world coordinates."""
    y, p, r = pose.yaw, pose.pitch, pose.roll
    forward = np.array([cos(y) * cos(p), sin(y) * cos(p), sin(p)])
    right = np.array([sin(y), -cos(y), 0.0])
    down = np.cross(forward, right)
    return np.array([forward, cos(r) * right + sin(r) * down, cos(r) * down - sin(r) * right])


def to_body(pose, world):
    return (np.asarray(world) - pose.position) @ basis(pose).T


def to_world(pose, body):
    return np.asarray(body) @ basis(pose) + pose.position


def body_lift(pose, camera: Camera, pixels, optical_z):
    """camera X right, Y down, Z optical axis -> aircraft forward/right/down."""
    p = np.asarray(pixels, float)
    z = np.asarray(optical_z, float)
    if (
        p.shape[-1:] != (2,)
        or not np.isfinite(p).all()
        or not np.isfinite(z).all()
        or (z <= 0).any()
    ):
        raise ValueError("expected finite pixels and positive optical depths")
    xy = (p - camera.centre) / camera.focal
    rays = np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1)
    rot = camera.rotation @ basis(pose).T
    return (rays * z[..., None]) @ rot + to_body(pose, camera.origin)


def full_rig(pose):
    """Same focal length per pixel as a 480×320 central crop, 22° vertical overlap."""
    return rig(pose, SIDE, SIDE)


@dataclass(frozen=True)
class Packet:
    """Only the two images, sparse depth anchors and noisy range returns."""

    rgb: np.ndarray
    anchors: np.ndarray
    x: np.ndarray
    y: np.ndarray
    returns: np.ndarray

    def __post_init__(self):
        if (
            self.rgb.dtype != np.uint8
            or self.rgb.shape != (2, SIDE, SIDE, 3)
            or self.anchors.shape != (2, 12, 12)
            or (self.anchors < 0).any()
            or not np.isfinite(self.anchors).all()
            or self.x.ndim != 1
            or self.x.shape != self.y.shape
            or self.x.shape != self.returns.shape
            or not np.isfinite(self.returns).all()
        ):
            raise ValueError("invalid paired observation")

    def pixels(self):
        return self.rgb[:, STRIDE // 2 :: STRIDE, STRIDE // 2 :: STRIDE]


@dataclass(frozen=True)
class Prediction:
    """Per-view [2,7,96,96] probabilities and optical depths plus world columns."""

    probability: np.ndarray
    depth: np.ndarray
    columns: Estimate
    enabled: tuple


@dataclass(frozen=True)
class Band:
    camera: Camera
    start: int

    def rays(self):
        return self.camera.rays()[self.start : self.start + 64]


def view_tensor(state, packet):
    """Three calibrated windows on a square image. Reuse the small view encoder."""
    cams = rig(state, 96, 96)
    rgb = packet.pixels()

    def window(y):
        return inputs(
            rgb[:, y : y + 64],
            packet.anchors[:, y // 8 : y // 8 + 8],
            state,
            [Band(c, y) for c in cams],
        )

    return np.concatenate([window(k) for k in (16, 0, 32)])


def predict_views(net, pose, packet, enabled=(0, 1)):
    """No recurrent state is shared between cameras. Drop unused images before inference."""
    if tuple(enabled) not in ((0,), (1,), (0, 1)):
        raise ValueError("choose front, down or pair")
    data = view_tensor(pose, packet)
    for i in set((0, 1)) - set(enabled):
        data[i::2] = 0
    logits, z = net.forward(0, data)

    def stitch(a):
        return np.concatenate([a[2:4, :, :16], a[:2], a[4:6, :, -16:]], axis=2)

    prob, depth = probabilities(stitch(logits)), stitch(z)
    for i in set((0, 1)) - set(enabled):
        prob[i] = 0
        prob[i, -1] = 1
        depth[i] = 0
    return prob, depth[:, 0]


class CausalRig:
    """Fuse a range footprint with one or both cameras. Never consult a chart."""

    def __init__(self, net, grid, enabled=(0, 1)):
        if net.surround or net.refine:
            raise ValueError("this ablation uses the compact two-stage export")
        self.net, self.grid = net, grid
        self.history = History(5)
        self.enabled = tuple(enabled)

    def update(self, pose, time, packet):
        from .urban import Sample

        p, d = predict_views(self.net, pose, packet, self.enabled)
        rgb = packet.pixels().astype(np.float32) / 127.5 - 1
        features = patch(
            self.grid,
            pose,
            packet.x,
            packet.y,
            packet.returns,
            p,
            d[:, None],
            None if self.net.basic else rgb,
            rig(pose, 96, 96),
        )
        logits, top, floor = self.net.forward(1, features.tensor[None])
        v, u = features.indices
        sample = Sample(
            packet.y.astype(int) * self.grid.width + packet.x,
            probabilities(logits)[0][:, v, u].T,
            top[0, 0, v, u],
            floor[0, 0, v, u],
            packet.returns,
            features.support,
        )
        return Prediction(p, d, self.history.add(time, sample), self.enabled)
