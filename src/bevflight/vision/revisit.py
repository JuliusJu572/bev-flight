"""Remember what the aircraft saw on a previous traversal of the same tile.

No class labels, height field, free-space rays, rewards or reference paths are
accepted here. A revisit can change a soft preference only. Every admission
decision belongs to a new instance of the local navigator and sensor.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..model import Grid
from ..zurich import IDS
from .chart import CorridorGuide, LinkCost


@dataclass(frozen=True)
class Strip:
    tile: str
    grid: Grid
    counts: np.ndarray
    posterior: np.ndarray

    def __post_init__(self):
        if self.counts.shape != self.grid.shape or self.counts.dtype != np.uint8:
            raise ValueError("incorrect observation count grid")
        if (
            self.posterior.shape != (*self.grid.shape, len(IDS))
            or self.posterior.dtype != np.uint8
        ):
            raise ValueError("incorrect posterior dimensions")
        mass = self.posterior.sum(-1, dtype=np.int32)
        if (mass[self.counts == 0] != 0).any() or (abs(mass[self.counts > 0] - 255) > 3).any():
            raise ValueError("missing observations must carry no evidence")

    @property
    def nbytes(self):
        return self.posterior.nbytes + self.counts.nbytes

    @property
    def digest(self):
        h = hashlib.sha256(f"{self.tile}|{self.grid}".encode())
        for array in (IDS, self.counts, self.posterior):
            h.update(array.tobytes())
        return h.hexdigest()

    def guide(self, tile, grid, rule, *, gap=19.0, turn=0.0):
        if tile != self.tile or grid != self.grid:
            raise ValueError("cannot use a strip on a different grid or tile")
        if int(rule.kind) not in IDS or rule.effect != "follow" or rule.weight <= 0:
            raise ValueError("need a supported follow rule")
        index = list(IDS).index(int(rule.kind))
        mass = self.posterior.sum(-1, dtype=np.float32)
        prob = self.posterior[..., index] / np.maximum(1, mass)
        # Temper a singleton. A missing area receives a neutral routing score,
        # not a synthetic visible measurement. This array never enters WorldMap.
        trust = np.minimum(1.0, self.counts.astype(np.float32) / 3)
        support = trust * prob + (1.0 - trust) * (1.0 / len(IDS))
        return CorridorGuide(grid, rule, support, cost=LinkCost(gap=gap, turn_m=turn))


class Accumulator:
    """Pool overlapping five-frame posteriors, without multiplying confidence."""

    def __init__(self, tile, grid):
        self.tile = tile
        self.grid = grid
        self._last = -np.inf
        size = grid.width * grid.height
        self._mass = np.zeros(size, np.uint32)
        self._sum = np.zeros((size, len(IDS)), np.float32)

    def add(self, time, indices, probabilities):
        i = np.asarray(indices)
        p = np.asarray(probabilities, np.float32)
        if not isfinite(time) or time <= self._last:
            raise ValueError("timestamps must increase")
        if (
            i.ndim != 1
            or i.dtype.kind not in "iu"
            or np.any(i[1:] <= i[:-1])
            or (i < 0).any()
            or (i >= len(self._mass)).any()
        ):
            raise ValueError("one sample per visible cell in row-major order")
        if (
            p.shape != (len(i), len(IDS))
            or not np.isfinite(p).all()
            or (p < 0).any()
            or (p > 1).any()
        ):
            raise ValueError("expected six nonnegative class probabilities")
        total = p.sum(1, keepdims=True)
        if (abs(total - 1) > 3.1 / 255).any():
            raise ValueError("posterior mass does not sum to one")
        self._sum[i] += p / total
        self._mass[i] += 1
        self._last = time

    def finish(self):
        counts = np.minimum(self._mass, 255).astype(np.uint8).reshape(self.grid.shape)
        p = self._sum / np.maximum(1, self._mass[:, None])
        quant = np.rint(255 * p).astype(np.uint8)
        return Strip(self.tile, self.grid, counts, quant.reshape(*self.grid.shape, len(IDS)))


def from_records(tile, grid, records):
    """Read only timestamps, runs of visible cells and six predicted probability bytes.

    The other five bytes of a replay record contain height/confidence and cost.
    They are intentionally discarded, even when both passes use the same task.
    """
    acc = Accumulator(tile, grid)
    for record in records:
        runs = np.asarray(record["visible"])
        if runs.size:
            if runs.ndim != 1 or runs.dtype.kind not in "iu" or len(runs) % 2:
                raise ValueError("invalid visible intervals")
            if (
                (runs < 0).any()
                or (runs >= grid.width * grid.height).any()
                or (runs[::2] > runs[1::2]).any()
                or (runs[2::2] <= runs[1:-1:2]).any()
            ):
                raise ValueError("invalid visible intervals")
            ids = np.concatenate([np.arange(a, b + 1) for a, b in runs.reshape(-1, 2)])
        else:
            ids = np.empty(0, np.int64)
        data = base64.b64decode(record["evidence"] or "", validate=True)
        if len(data) != 11 * len(ids):
            raise ValueError("missing or misaligned evidence")
        p = np.frombuffer(data, np.uint8).reshape(-1, 11)[:, : len(IDS)].astype(np.float32) / 255
        acc.add(record["time"], ids, p)
    return acc.finish()


def repeat_flight(
    root,
    models,
    name,
    inspector,
    route,
    launch,
    seed,
    perturb,
    strip,
    *,
    gap=5.0,
    turn=0.0,
    keep=False,
    continuation=None,
    ceiling=None,
):
    """Fresh oblique flight with the previous visit's semantic strip as a soft guide.

    The simulator resets all height estimates, dynamics, ray history, and map
    memory. A matching repeat without a strip is a check on the camera adapter.
    """
    from dataclasses import replace

    from ..rays import RayMemory
    from ..simulation import simulate
    from ..zurich_flights import scenario, urban_policy
    from .camera import render
    from .inspection import InspectionHistory, inspection_camera
    from .urban import UrbanSensor

    follow = [r for r in route.rules if r.effect == "follow" and r.weight > 0]
    if len(follow) != 1 or route.search or route.via:
        raise ValueError("a repeat needs one corridor and one destination")
    scene = scenario(root, name, keep, route=route)
    if ceiling is not None:
        from ..governor import governed

        scene = replace(scene, limits=governed(scene.limits, ceiling, launch[1]))
    g = scene.grid
    yaw = scene.initial.yaw + np.deg2rad(launch[0])
    velocity = (launch[1] * np.cos(yaw), launch[1] * np.sin(yaw), 0.0)
    scene = replace(
        scene,
        initial=replace(scene.initial, velocity=velocity, yaw=yaw, pitch=np.deg2rad(launch[2])),
    )
    eye = UrbanSensor(scene, models, frames=5, seed=seed, perturb=perturb)
    optical = InspectionHistory(inspector)
    policy = urban_policy(route, scene.limits)
    rays = RayMemory(g, policy.detail_radius)
    if continuation is not None:
        from .continuation import ContinuationGuide

        if strip is not None or set(continuation) - {"extrapolate", "inertia"}:
            raise ValueError("continuation requires an uncharted corridor")
        guide = ContinuationGuide(g, follow[0], **continuation)
    elif strip is None:
        guide = CorridorGuide(g, follow[0], cost=LinkCost(oblique=True))
    else:
        guide = strip.guide(route.tile, g, follow[0], gap=gap, turn=turn)

    def observe(state, t):
        frame = eye(state, t)
        rng = np.random.default_rng(seed + round(t * 1000) + 99) if perturb else None
        if hasattr(inspector, "capture"):
            camera, rgb = inspector.capture(scene, state, rng)
        else:
            camera = inspection_camera(state)
            rgb = render(scene, camera).rgb
            if perturb:
                rgb = np.clip(
                    rgb * rng.uniform(0.75, 1.25) + rng.normal(0, 6 / 255, rgb.shape), 0, 1
                ).astype(np.float32)
        frame = optical.mix(g, state, t, camera, rgb, frame)
        observe.last_frame = eye.last_frame
        observe.history_bytes = (
            eye.history.nbytes
            + rays.nbytes
            + sum(i.nbytes + v.nbytes for _, i, v in optical.history)
            + optical.in_view.nbytes
        )
        if not policy.event_horizon:
            return frame
        return replace(
            rays.intersect(frame), free_above=rays.update(state.position, frame.visible, frame.top)
        )

    return simulate(
        scene,
        "urban-five",
        policy=policy,
        seed=seed,
        sensor=observe,
        corridor_guide=guide,
        keep_maps=keep,
    )
