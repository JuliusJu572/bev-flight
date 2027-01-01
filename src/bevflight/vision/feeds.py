"""Display the actual camera inputs and predictions at each observation time."""

from __future__ import annotations

import base64
import struct
import zlib

import numpy as np

from .camera import PALETTE, render, rig


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def pack_png(rgb: np.ndarray) -> str:
    """Encode a small, true-colour PNG with horizontal differencing."""
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 RGB")
    rows = np.empty((h, 1 + w * c), dtype=np.uint8)
    rows[:, 0] = 1
    rows[:, 1:4] = rgb[:, 0]
    rows[:, 4:] = np.diff(rgb, axis=1).reshape(h, -1)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 5))
        + _chunk(b"IEND", b"")
    )
    return base64.b64encode(payload).decode("ascii")


def camera_strip(views: tuple[np.ndarray, np.ndarray, np.ndarray], max_range: float):
    """Pack two views × RGB/semantic/depth for display. Raw tensors stay separate."""
    rgb, depth, labels = views
    valid = depth > 0
    sem = PALETTE[labels].copy()
    sem[~valid] = [0.06, 0.12, 0.18]
    scale = np.clip(np.sqrt(depth / max_range) * 5, 0, 5)
    stops = np.array(
        [
            [1.0, 0.92, 0.6],
            [0.96, 0.53, 0.27],
            [0.87, 0.23, 0.36],
            [0.43, 0.23, 0.55],
            [0.15, 0.26, 0.55],
            [0.1, 0.64, 0.78],
        ]
    )
    heat = np.stack([np.interp(scale, np.arange(len(c)), c) for c in stops.T], axis=-1)
    heat[~valid] = [0.06, 0.12, 0.18]
    strip = np.concatenate((rgb, sem, heat), axis=2)
    return pack_png(np.rint(np.clip(np.vstack(strip), 0, 1) * 255).astype(np.uint8))


def feeds(run):
    """For a column sensor, render *diagnostic* images offline, after scoring."""
    dt = run.ticks[1].time if len(run.ticks) > 1 else 1.0
    frames = []
    for observation in run.maps:
        views = observation.views
        if views is None:
            state = run.ticks[round(observation.time / dt)].state
            pair = [render(run.scene, camera) for camera in rig(state)]
            views = tuple(
                np.stack([getattr(im, k) for im in pair]) for k in ("rgb", "depth", "semantic")
            )
        frames.append(camera_strip(views, run.scene.sensor_range))
    return frames
