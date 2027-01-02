"""Inverse multi-height sampling of posed cameras into world-aligned columns."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..mapping import Observation
from ..model import FlightState, Grid, Land
from ..world import Scene
from .camera import Camera, render, rig


@dataclass
class Evidence:
    cell: np.ndarray
    height: np.ndarray
    label: np.ndarray
    free: np.ndarray


def inverse_sample(
    camera: Camera,
    depth: np.ndarray,
    semantic: np.ndarray,
    grid: Grid,
    heights: np.ndarray,
    max_range: float,
    missing_is_clear: bool = False,
) -> Evidence:
    """Project world columns at candidate heights *into* the image.

    Nearest-pixel sampling avoids averaging across depth discontinuities.
    Validate that the observed surface at this pixel belongs to the queried
    column, and that the projected depth agrees with the measured depth.
    """
    if depth.shape != semantic.shape or depth.shape != (camera.height, camera.width):
        raise ValueError("depth and class maps must match camera resolution")
    if heights.ndim != 1 or len(heights) < 2 or not np.all(np.diff(heights) > 0):
        raise ValueError("heights must be a strictly increasing array")
    xx, yy = np.meshgrid(*grid.axes())
    radius = np.hypot(xx - camera.origin[0], yy - camera.origin[1])
    cells = np.flatnonzero(radius <= max_range + grid.cell)
    coords = np.column_stack((xx.ravel()[cells], yy.ravel()[cells]))
    query = np.empty((len(heights), len(cells), 3))
    query[:, :, :2] = coords
    query[:, :, 2] = heights[:, None]
    uv, z = camera.project(query)
    valid = (
        (z > 0)
        & (uv[..., 0] >= 0)
        & (uv[..., 0] <= camera.width - 1)
        & (uv[..., 1] >= 0)
        & (uv[..., 1] <= camera.height - 1)
    )
    layer, column = np.nonzero(valid)
    pixels = np.rint(uv[valid]).astype(int)
    u, v = pixels.T
    observed = depth[v, u]
    # A valid surface *beyond* a world query certifies that the ray segment
    # to the query is free. In the column model this bounds the top, even
    # when the terrain itself is occluded. A synthetic no-return certifies
    # range only when the renderer explicitly guarantees that convention.
    sample = camera.unproject(pixels, z[valid])
    inside = np.all(np.abs(sample[:, :2] - coords[column]) < grid.cell / 2 - 1e-4, axis=1)
    in_range = np.linalg.norm(sample - camera.origin, axis=1) < max_range - 0.01
    clear = (
        inside & in_range & ((observed > z[valid] + 0.01) | ((observed == 0) & missing_is_clear))
    )
    free = np.full(grid.width * grid.height, np.inf)
    np.minimum.at(free, cells[column[clear]], sample[clear, 2])
    # Advance a millimetre into the surface to disambiguate shared walls.
    hit = camera.unproject(pixels, observed + 1e-3)
    offset = hit[:, :2] - coords[column]
    good = (observed > 0) & np.isfinite(observed) & (np.abs(z[valid] - observed) <= grid.cell)
    good &= np.all(np.abs(offset) <= grid.cell / 2 + 1e-6, axis=1)
    good &= np.abs(hit[:, 2] - heights[layer]) <= max(grid.cell, np.diff(heights).max())
    good &= np.linalg.norm(hit - camera.origin, axis=1) <= max_range + 0.01
    # The same pixel can support several samples. Count it only once.
    ids = cells[column[good]]
    key = ids * camera.height * camera.width + v[good] * camera.width + u[good]
    take = np.flatnonzero(good)[np.unique(key, return_index=True)[1]]
    uu, vv = u[take], v[take]
    labels = semantic[vv, uu]
    return Evidence(cells[column[take]], hit[take, 2], labels, free)


def aggregate(grid: Grid, history: list[Evidence], ceiling: float) -> Observation:
    """Pool visible surfaces. Estimate covered ground from nearby ground hits.

    Highest *visible* surface is a lower bound on a partly visible building.
    Treat a structural face cut off at the top of an image conservatively.
    """
    size = grid.height * grid.width
    ids = np.concatenate([e.cell for e in history])
    z = np.concatenate([e.height for e in history])
    cls = np.concatenate([e.label for e in history])
    bound = np.minimum.reduce([e.free for e in history])
    if not np.issubdtype(cls.dtype, np.integer) or np.any((cls < 0) | (cls >= len(Land))):
        raise ValueError("invalid class id")
    top = np.full(size, -np.inf)
    np.maximum.at(top, ids, z)
    structural = np.isin(
        cls, [Land.TREE, Land.BUILDING, Land.TOWER, Land.BRIDGE, Land.WALL, Land.SHRUB]
    )
    # The measured vertical face alone is not proof of the rooftop height.
    # Require a free ray above it or withhold that column from overflight.
    solids = np.unique(ids[structural])
    top[solids] = np.maximum(top[solids], np.minimum(bound[solids], ceiling))
    probs = np.zeros((size, len(Land)), dtype=np.float32)
    np.add.at(probs, (ids, cls), 1.0)
    counts = probs.sum(axis=1)
    seen = counts > 0
    probs /= np.maximum(counts[:, None], 1)
    top[~seen] = np.nan
    ground = top.copy()
    covered = seen & np.isin(
        probs.argmax(1), [Land.TREE, Land.BUILDING, Land.TOWER, Land.BRIDGE, Land.WALL, Land.SHRUB]
    )
    plain = np.flatnonzero(seen & ~covered)
    if covered.any():
        if not len(plain):
            ground[covered] = np.minimum(0.0, top[covered])
        else:
            a = np.column_stack(np.divmod(np.flatnonzero(covered), grid.width))
            b = np.column_stack(np.divmod(plain, grid.width))
            distances = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
            estimate = top[plain[np.argmin(distances, axis=1)]]
            ground[covered] = np.minimum(estimate, top[covered])
    # Do not pass the synthetic first-hit cell IDs or DSM to the planner.
    return Observation(
        seen.reshape(grid.shape),
        ground.reshape(grid.shape),
        top.reshape(grid.shape),
        probs.reshape(*grid.shape, len(Land)),
        free_above=bound.reshape(grid.shape),
    )


Predictor = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class CameraSensor:
    """Two calibrated views per tick. Defaults to exact synthetic pixel labels."""

    def __init__(
        self,
        scene: Scene,
        predict: Predictor | None = None,
        frames: int = 3,
        width: int = 96,
        height: int = 64,
        heights: np.ndarray | None = None,
        temporal: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        refine: Callable[[Observation], Observation] | None = None,
    ):
        if frames < 1:
            raise ValueError("history must contain a frame")
        self.scene = scene
        if predict is not None and temporal is not None:
            raise ValueError("supply either a single-frame or a temporal predictor")
        self.last_frame: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.predict = predict
        self.refine = refine
        self.temporal = temporal
        self.clip: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=frames)
        self.width, self.height = width, height
        self.heights = (
            heights if heights is not None else np.arange(-10.0, scene.limits.z_max + 15.0, 2.5)
        )
        self.history: deque[list[Evidence]] = deque(maxlen=frames)

    def __call__(self, state: FlightState, time: float) -> Observation:
        s = self.scene
        cameras = rig(state, self.width, self.height)
        images = [render(s, c) for c in cameras]
        if self.temporal is not None:
            from .camera import projection

            self.clip.append(
                (np.stack([im.rgb for im in images]), np.stack([projection(c) for c in cameras]))
            )
            depth, labels = self.temporal(
                np.stack([r for r, _ in self.clip]), np.stack([p for _, p in self.clip])
            )
        elif self.predict is None:
            depth, labels = ([im.depth for im in images], [im.semantic for im in images])
        else:
            depth, labels = self.predict(np.stack([im.rgb for im in images]))
        self.last_frame = (
            np.stack([im.rgb for im in images]),
            np.asarray(depth),
            np.asarray(labels),
        )
        evidence = [
            inverse_sample(
                c,
                d,
                labels_i,
                s.grid,
                self.heights,
                s.sensor_range,
                self.predict is None and self.temporal is None,
            )
            for c, d, labels_i in zip(cameras, depth, labels, strict=True)
        ]
        if s.footprint is not None:
            crop = s.footprint.mask(s.grid, state).ravel()
            for e in evidence:
                selected = crop[e.cell]
                e.cell, e.height, e.label = e.cell[selected], e.height[selected], e.label[selected]
                e.free[~crop] = np.inf
        self.history.append(evidence)
        fused = aggregate(s.grid, [e for frame in self.history for e in frame], s.limits.z_max)
        if self.refine is not None:
            from .consensus import check_surface

            fused = check_surface(
                s.grid, s.limits, fused, cameras[1], depth[1], labels[1], evidence[1].free
            )
            fused = self.refine(fused)
        # Stale observations should not count as new measurements of cells that
        # have already left this frame's footprint.
        visible = np.zeros(s.grid.shape, dtype=bool)
        for e in evidence:
            visible.flat[e.cell] = True
        if s.footprint is not None:
            fused.free_above[~crop.reshape(s.grid.shape)] = np.inf
        # Model-derived depths can understate a facade extending out of view.
        # This explicit stop is counted as an incomplete flight, not a success.
        hold = ""
        if self.predict is not None or self.temporal is not None:
            facade = np.isin(
                labels[0], [Land.BUILDING, Land.TOWER, Land.WALL, Land.ROCK, Land.TREE]
            )
            facade &= depth[0] > 0
            if (
                facade.mean() > 0.60
                and facade[:8].mean() > 0.70
                and np.median(depth[0][facade]) < 4 * s.grid.cell
            ):
                hold = "nearby facade fills the upper field of view"
        return Observation(
            visible,
            fused.ground,
            fused.top,
            fused.semantic,
            hold_reason=hold,
            recheck=self.refine is not None,
            refresh=None if fused.refresh is None else fused.refresh & visible,
            free_above=fused.free_above,
        )
