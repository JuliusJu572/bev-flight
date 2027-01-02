"""Localise detector support in a moving, range-assisted camera rig.

Box centres are unreliable on a building edge. Instead we keep a cloud of
individual rays. Intersect *predicted* BEV columns in front-to-back order.
Reject incompatible layers. By default preserve metric image depths.
An explicit control can pull pixels onto coarse column surfaces. All associations retain the source
camera and pixel. No point is manufactured by averaging two objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..model import Land
from ..zurich import INDEX
from .camera import intersect
from .rig_pair import CROPS, SIDE, STRIDE, body_lift, full_rig, to_world

RADIUS = 240.0


@dataclass(frozen=True)
class Box:
    word: str
    kind: Land
    score: float
    xyxy: tuple

    def __post_init__(self):
        x, y, r, b = self.xyxy
        if not (self.word and 0 <= self.score <= 1 and 0 <= x < r <= SIDE and 0 <= y < b <= SIDE):
            raise ValueError("expected a scored, in-frame box")


def paint(boxes, kind):
    """No additional vote for overlapping boxes or synonyms."""
    side = SIDE // STRIDE
    strength = np.zeros((side, side), np.float32)
    link = np.full((side, side), -1, np.int32)
    tick = np.arange(side) * STRIDE + STRIDE // 2
    for k, box in enumerate(boxes):
        if box.kind != kind:
            continue
        a, b, c, d = box.xyxy
        i, right = np.searchsorted(tick, [a, c])
        j, h = np.searchsorted(tick, [b, d])
        if i >= right or j >= h:
            continue
        u = np.abs(2 * tick[i:right] - a - c) / (c - a)
        v = np.abs(2 * tick[j:h] - b - d) / (d - b)
        gain = box.score * (1 - 0.25 * (u[None] ** 2 + v[:, None] ** 2))
        window = strength[j:h, i:right]
        # Compare at the same precision as the accumulator. An identical box
        # must preserve the first source index even after score rounding.
        gain = gain.astype(np.float32)
        take = gain > window
        link[j:h, i:right][take] = k
        np.maximum(window, gain, out=window)
    return strength, link


@dataclass(frozen=True)
class Rays:
    camera: int
    pixel: np.ndarray
    cell: np.ndarray
    image_prob: np.ndarray
    raw_z: np.ndarray
    surface_z: np.ndarray
    mixed_z: np.ndarray
    body: np.ndarray
    world: np.ndarray
    quality: np.ndarray
    wall: np.ndarray
    box: np.ndarray
    box_id: np.ndarray

    def record(self, i):
        return dict(
            camera=CROPS[self.camera],
            pixel=self.pixel[i].tolist(),
            cell=int(self.cell[i]),
            image=float(self.image_prob[i]),
            predicted_z=float(self.raw_z[i]),
            column_z=float(self.surface_z[i]),
            fused_z=float(self.mixed_z[i]),
            body=self.body[i].tolist(),
            world=self.world[i].tolist(),
            weight=float(self.quality[i]),
            side=bool(self.wall[i]),
            box_index=int(self.box_id[i]),
            box_weight=float(self.box[i]),
        )


def clip_to_bin(grid, origin, rays, cells, z):
    """Limit a correction to the interval of the original ray inside the return."""
    cy, cx = np.divmod(cells, grid.width)
    mid = np.stack([grid.x0 + cx * grid.cell, grid.y0 + cy * grid.cell], axis=1)
    xy = rays[:, :2]
    delta = mid - origin[:2]
    valid = np.abs(xy) > 1e-10
    axis = np.where(valid, xy, 1.0)
    centre = delta / axis
    width = (grid.cell * 0.5) / np.abs(axis)
    lo = np.max(np.where(valid, centre - width, -np.inf), axis=1)
    hi = np.min(np.where(valid, centre + width, np.inf), axis=1)
    # A ray may graze just the corner. Keep a small inward margin otherwise.
    margin = np.minimum(1.0e-5, np.maximum(0, hi - lo) * 0.25)
    return np.clip(z, lo + margin, hi - margin)


def project(grid, state, prediction, boxes, kind, *, pull=False, scan=None, uncertainty=None):
    """Per-pixel dual camera grounding. The receiving API has no scene or map prior."""
    if len(boxes) != 2:
        raise ValueError("provide independently tagged front and nadir detections")
    cols = prediction.columns
    top = np.full(grid.shape, -1.0e6, np.float64)
    top.flat[cols.cells] = cols.mean
    sigma = np.zeros(grid.shape, np.float32)
    sigma.flat[cols.cells] = cols.sigma
    cams = full_rig(state)
    output = []
    for c in prediction.enabled:
        cam = cams[c]
        p, z = prediction.probability[c], prediction.depth[c]
        if z.shape != (96, 96) or p.shape != (7, 96, 96) or not np.isfinite(z).all():
            raise ValueError("missing image predictions")
        score, idx = paint(boxes[c], kind)
        v, u = np.nonzero((z > 1) & (z < RADIUS) & (p[-1] < 0.72))
        pixel = np.column_stack([u, v]) * STRIDE + STRIDE // 2
        # First, lift the raw predicted pixel using the actual body attitude.
        raw = z[v, u].astype(float)
        initial = body_lift(state, cam, pixel, raw)
        rays = (to_world(state, initial) - cam.origin) / raw[:, None]
        if scan is None or pull:
            distance, ids, side = intersect(grid, cam.origin, rays, top, RADIUS)
        else:
            distance = scan[c, v, u]
            ids = np.where(distance > 0, 0, -1)
            side = np.zeros(len(ids), bool)
        # Doubt either estimate near silhouettes or at grazing incidence.
        view_std = 1.45 + 0.085 * raw
        if uncertainty is not None:
            view_std = np.clip(2.0 * uncertainty[c, v, u], 0.75, view_std * 1.5)
        depth_std = np.hypot(0.65, sigma.flat[ids.clip(0)])
        slope = np.maximum(0.16, np.abs(rays[:, 2]))
        surface_std = np.where(side, 2.6, np.clip(depth_std / slope, 0.70, 4.0))
        mismatch = np.abs(distance - raw) / np.hypot(view_std, surface_std)
        valid = (ids >= 0) & (distance > 1) & (mismatch < 2.8)
        if pull:
            keep = valid.nonzero()[0]
            cells = ids[keep]
            gain = view_std**2 / (view_std**2 + surface_std**2)
            depth = raw + gain * (distance - raw)
            d = clip_to_bin(grid, cam.origin, rays[keep], cells, depth[keep])
        else:
            # A valid facade can be metres below the highest roof. Confirm
            # the pixel in its own measured cell. Do not snap to a roof.
            point = to_world(state, initial)
            x = np.floor((point[:, 0] - grid.x0) / grid.cell + 0.5).astype(int)
            y = np.floor((point[:, 1] - grid.y0) / grid.cell + 0.5).astype(int)
            inside = (x >= 0) & (y >= 0) & (x < grid.width) & (y < grid.height)
            ids = np.where(inside, y * grid.width + x, 0)
            roof = top.flat[ids]
            side = point[:, 2] < roof - 1.5
            observed = inside & (roof > -1.0e5)
            miss = np.maximum(0, point[:, 2] - roof)
            # Use robust uncertainty on the *envelope*. It includes tree
            # crowns and overhangs, unlike the raw range noise model.
            tolerance = 2.5 + 0.08 * raw
            mismatch = np.where(distance > 0, np.abs(raw - distance) / tolerance, 1.8)
            valid = observed & (miss < 2.2 * tolerance) & (mismatch < 3.5)
            keep = valid.nonzero()[0]
            cells = ids[keep]
            d = raw[keep]
            mismatch = np.minimum(mismatch * 0.55, 1.9)
            if uncertainty is not None:
                mismatch = np.hypot(mismatch, uncertainty[c, v, u] / tolerance)
        pixels = pixel[keep]
        body = body_lift(state, cam, pixels, d)
        world = to_world(state, body)
        weight = (1 - p[-1, v, u]) * np.exp(-0.5 * mismatch**2)
        a, b = v[keep], u[keep]
        output.append(
            Rays(
                c,
                pixels,
                cells,
                p[INDEX[kind], a, b],
                raw[keep],
                distance[keep],
                d,
                body,
                world,
                weight[keep],
                side[keep],
                score[a, b],
                idx[a, b],
            )
        )
    return output
