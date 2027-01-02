"""Build a colour mosaic from an independent simulated mapping flight.

The input is a calibrated nadir RGB image, the pose, and this tick's
world-aligned 5 m range returns. No class map, ground surface, reference
depth image or route under evaluation is accepted by the accumulator.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .camera import Camera, rig

SIDE = 896
FOV = 100.0
PITCH = 0.5
GAP = 36.0


def nadir(state):
    """World-stabilised gimbal. Columns face east and rows face south."""
    stable = replace(state, yaw=np.pi / 2, pitch=0.0, roll=0.0)
    return rig(stable, SIDE, SIDE, FOV)[1]


class Mosaic:
    """Weighted orthorectification on small planar patches.

    Only cells with returns are eligible. Project the 10 × 10 samples of
    a cell to the camera plane in one batch. A near-vertical ray is less
    sensitive to subcell relief and has a higher weight. A separate count
    mask preserves uncovered pixels even in the presence of black roofs.
    """

    def __init__(self, grid):
        if grid.cell != 5 or max(grid.shape) > 200:
            raise ValueError("use 5 m cells on a tile up to 1 km wide")
        self.grid = grid
        self.n = round(grid.cell / PITCH)
        n = self.n
        count = grid.width * grid.height
        self.hits = np.zeros(count, np.uint16)
        self.weight = np.zeros(count, np.float32)
        self.colour = np.zeros((count, n, n, 3), np.float32)
        self.height = np.zeros(count, np.float64)
        self.samples = 0
        d = (np.arange(n) + 0.5 - n / 2) * PITCH
        self.e, self.north = np.meshgrid(d, -d)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in vars(self).values() if isinstance(a, np.ndarray))

    def add(self, cam: Camera, rgb, cells, returns):
        import cv2

        g, n = self.grid, self.n
        ids, z = np.asarray(cells), np.asarray(returns)
        if (
            rgb.shape != (cam.height, cam.width, 3)
            or rgb.dtype != np.uint8
            or ids.dtype.kind not in "iu"
            or ids.ndim != 1
            or ids.shape != z.shape
            or not np.isfinite(z).all()
            or (ids < 0).any()
            or (ids >= len(self.weight)).any()
            or (ids[1:] <= ids[:-1]).any()
            or not np.allclose(cam.rotation, np.diag([1.0, -1.0, -1.0]), atol=1e-8)
            or not np.isfinite(cam.origin).all()
            or not 0 < cam.focal < np.inf
        ):
            raise ValueError("expected north-up RGB and unique row-major range returns")
        j, i = np.divmod(ids, g.width)
        x = g.x0 + g.cell * i - cam.origin[0]
        y = g.y0 + g.cell * j - cam.origin[1]
        depth = cam.origin[2] - z
        scale = cam.focal / np.maximum(0.01, depth)
        cx, cy = cam.centre
        ok = (
            (depth > 0.5)
            & ((abs(x) + 0.5 * (g.cell - PITCH)) * scale <= cx)
            & ((abs(y) + 0.5 * (g.cell - PITCH)) * scale <= cy)
        )
        ids = ids[ok]
        if not len(ids):
            return 0
        x, y, scale, depth, z = [v[ok] for v in (x, y, scale, depth, z)]
        if self.hits[ids].max() == np.iinfo(self.hits.dtype).max:
            raise OverflowError("too many pictures for one map")
        # Reduce the effect of parallax at the edges without counting
        # overlapping camera frames as independent semantic labels.
        weight = (1 + (x * x + y * y) / (0.45 * depth) ** 2) ** -2
        weight = weight.astype(np.float32)
        for start in range(0, len(ids), 512):
            k = slice(start, start + 512)
            u = cx + (x[k, None, None] + self.e) * scale[k, None, None]
            v = cy - (y[k, None, None] + self.north) * scale[k, None, None]
            ij = np.stack((u, v), axis=-1).astype(np.float32).reshape(-1, n, 2)
            cut = cv2.remap(rgb, ij, None, interpolation=cv2.INTER_LINEAR)
            self.colour[ids[k]] += cut.reshape(-1, n, n, 3) * weight[k, None, None, None]
        self.hits[ids] += 1
        self.height[ids] += z * weight
        self.weight[ids] += weight
        self.samples += 1
        return len(ids)

    def finish(self):
        g, n = self.grid, self.n
        # Unknown cells are neutral grey for the RGB decoder. The caller
        # must mask their scores before publishing the routing probabilities.
        colour = np.full_like(self.colour, 112, dtype=np.uint8)
        seen = self.hits > 0
        for ix in np.array_split(np.flatnonzero(seen), 16):
            mean = self.colour[ix] / self.weight[ix, None, None, None]
            colour[ix] = np.rint(mean).clip(0, 255).astype(np.uint8)
        image = colour.reshape((*g.shape, n, n, 3))[::-1].transpose(0, 2, 1, 3, 4)
        image = image.reshape(g.height * n, g.width * n, 3)
        top = np.full_like(self.weight, np.nan)
        top[seen] = self.height[seen] / self.weight[seen]
        return image, self.hits.reshape(g.shape).copy(), top.reshape(g.shape)


class Recorder:
    """A passive third camera. It cannot change the navigation observations."""

    def __init__(self, grid):
        self.mosaic = Mosaic(grid)
        self.last = None
        self.rows = []

    def __call__(self, scene, state, time, sensor):
        import hashlib

        from .camera import render

        position = np.array(state.position, float)
        if self.last is not None and np.linalg.norm(position - self.last) < GAP:
            return
        cam = nadir(state)
        view = np.rint(render(scene, cam).rgb * 255).astype(np.uint8)
        frame = sensor.single
        used = self.mosaic.add(cam, view, frame.cells, frame.returns)
        sha = hashlib.sha256(view.tobytes())
        sha.update(frame.cells.astype("<i4").tobytes())
        sha.update(frame.returns.astype("<f4").tobytes())
        self.rows.append(
            dict(
                t=round(time, 4),
                position=position.tolist(),
                cells=len(frame.cells),
                accepted=used,
                sha256=sha.hexdigest(),
            )
        )
        self.last = position
