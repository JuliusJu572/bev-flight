"""Synthetic height fields, scenarios and an occlusion-aware sensor for tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import cos, isfinite, radians, sin
from pathlib import Path

import numpy as np

from .mapping import Observation
from .mission import Mission
from .model import EPS, XYZ, FlightState, Grid, Land, Limits
from .rays import visible_tops

SCENES = Path(__file__).with_name("scenes")


@dataclass(frozen=True)
class Footprint:
    """Heading-aligned BEV crop in metres, distinct from camera visibility."""

    front: float = 200.0
    rear: float = 100.0
    side: float = 100.0

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in (self.front, self.rear, self.side)):
            raise ValueError("crop sizes must be positive and finite")

    def mask(self, grid: Grid, state: FlightState) -> np.ndarray:
        x, y = grid.axes()
        dx = x[None, :] - state.position[0]
        dy = y[:, None] - state.position[1]
        along = dx * cos(state.yaw) + dy * sin(state.yaw)
        across = -dx * sin(state.yaw) + dy * cos(state.yaw)
        # Half-open intervals retain exactly 60 by 40 centres on aligned 5 m grids.
        return (
            (along >= -self.rear - EPS)
            & (along < self.front - EPS)
            & (across >= -self.side - EPS)
            & (across < self.side - EPS)
        )


@dataclass(frozen=True)
class Scene:
    name: str
    grid: Grid
    ground: np.ndarray
    top: np.ndarray
    semantic: np.ndarray
    initial: FlightState
    goal: XYZ
    limits: Limits
    sensor_range: float = 60.0
    timeout: float = 120.0
    mission: Mission = Mission()
    footprint: Footprint | None = None
    ortho: np.ndarray | None = None  # north-up uint8 RGB, covering the full grid
    photo: bytes | None = None  # same coverage as ortho, encoded JPEG for the viewer
    display_surface: np.ndarray | None = None  # viewer-only, 0.5 m units, y up

    renderer: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if any(a.shape != self.grid.shape for a in (self.ground, self.top, self.semantic)):
            raise ValueError("scene layer size mismatch")
        if not np.all(
            np.isfinite(self.top) & np.isfinite(self.ground) & (self.top >= self.ground)
        ):
            raise ValueError("scene needs finite top >= ground")
        if not np.issubdtype(self.semantic.dtype, np.integer) or not np.all(
            (self.semantic >= 0) & (self.semantic < len(Land))
        ):
            raise ValueError("invalid scene labels")
        if len(self.goal) != 3 or not all(map(isfinite, self.goal)):
            raise ValueError("goal must be finite xyz")
        for pos in (self.initial.position, self.goal):
            if not self.grid.contains(*self.grid.index(*pos[:2])):
                raise ValueError("start or goal outside map")
            if not self.limits.z_min <= pos[2] <= self.limits.z_max:
                raise ValueError("start or goal outside altitude band")
        if not all(isfinite(v) and v > 0 for v in (self.sensor_range, self.timeout)):
            raise ValueError("range and timeout must be positive")


def names() -> list[str]:
    return sorted(p.stem for p in SCENES.glob("*.json"))


def load_scene(name: str | Path) -> Scene:
    """Load a bundled scene or an editable JSON scenario. Shapes use metres."""
    path = SCENES / f"{name}.json" if str(name) in names() else Path(name)
    data = json.loads(path.read_text(encoding="utf8"))
    grid = Grid(**data["grid"])
    xx, yy = np.meshgrid(*grid.axes())
    ground = np.full(grid.shape, float(data.get("base", 0.0)))
    for cx, cy, sigma, peak in data.get("hills", []):
        if sigma <= 0:
            raise ValueError("hill sigma must be positive")
        ground += peak * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    top = ground.copy()
    labels = np.full(grid.shape, int(Land.GRASS), dtype=np.uint8)
    for item in data.get("features", []):
        if "box" in item:
            x0, y0, x1, y1 = item["box"]
            mask = (x0 <= xx) & (xx <= x1) & (y0 <= yy) & (yy <= y1)
        elif "disk" in item:
            x, y, r = item["disk"]
            mask = (xx - x) ** 2 + (yy - y) ** 2 <= r**2
        elif "line" in item:
            path = np.asarray(item["line"], dtype=float)
            if len(path) < 2 or item["width"] <= 0:
                raise ValueError("line needs two points and positive width")
            mask = np.zeros(grid.shape, bool)
            for a, b in zip(path, path[1:], strict=False):
                dx, dy = b - a
                t = np.clip(
                    ((xx - a[0]) * dx + (yy - a[1]) * dy) / max(EPS, dx * dx + dy * dy), 0.0, 1.0
                )
                mask |= np.hypot(xx - a[0] - t * dx, yy - a[1] - t * dy) <= item["width"] / 2
        else:
            raise ValueError("feature needs box, disk or line")
        labels[mask] = Land[item["kind"].upper()]
        top[mask] = ground[mask] + float(item.get("height", 0))
    start = data["initial"]
    state = FlightState(
        tuple(start["position"]),
        tuple(start.get("velocity", (0.0, 0.0, 0.0))),
        *(radians(start.get(k, 0)) for k in ("yaw_deg", "pitch_deg", "roll_deg")),
    )
    return Scene(
        data["name"],
        grid,
        ground,
        top,
        labels,
        state,
        tuple(data["goal"]),
        # v0.1 regression fixtures retain their original vertical restriction.
        Limits(**{"clearance": 5.0, **data.get("limits", {})}),
        data.get("sensor_range", 245.0 if "footprint" in data else 60.0),
        data.get("timeout", 120.0),
        Mission.parse(data.get("mission", {})),
        Footprint(**data["footprint"]) if "footprint" in data else None,
    )


def visibility(
    scene: Scene, state: FlightState, fov_deg: float = 360.0, down_range: float = 12.0
) -> np.ndarray:
    """Cast rays to cell tops. A higher intervening column occludes the target.

    A circular footprint is the simplest sensor. A narrower forward field can
    be combined with a down-facing neighbourhood via fov_deg and down_range.
    """
    if not 0 < fov_deg <= 360 or down_range < 0:
        raise ValueError("invalid sensor field of view")
    g = scene.grid
    a = state.position
    xs, ys = g.axes()
    dx, dy = xs[None, :] - a[0], ys[:, None] - a[1]
    d = np.hypot(dx, dy)
    candidates = d <= scene.sensor_range
    if scene.footprint:
        candidates &= scene.footprint.mask(g, state)
    if fov_deg < 360:
        forward = cos(state.yaw) * dx + sin(state.yaw) * dy
        candidates &= (d <= down_range) | (forward >= d * cos(radians(fov_deg / 2)))
    return visible_tops(g, scene.top, a, candidates)


def observe(
    scene: Scene,
    state: FlightState,
    mode: str = "visible",
    rng: np.random.Generator | None = None,
    fov_deg: float = 360.0,
) -> Observation:
    """Noisy mode is a controlled perturbation, not the output of a trained model."""
    if mode not in {"global", "visible", "noisy"}:
        raise ValueError(f"unknown sensor mode: {mode}")
    m = (
        np.ones(scene.grid.shape, dtype=bool)
        if mode == "global"
        else visibility(scene, state, fov_deg)
    )
    ground = np.where(m, scene.ground, np.nan)
    top = np.where(m, scene.top, np.nan)
    labels = np.where(m, scene.semantic, int(Land.OTHER)).astype(np.uint8)
    if mode == "noisy":
        if rng is None:
            raise ValueError("noisy mode requires an explicit random generator")
        n = int(m.sum())
        ground[m] += rng.normal(0.0, 0.3, n)
        top[m] = np.maximum(ground[m], top[m] + rng.normal(0.0, 0.65, n))
        labels[m] = np.where(rng.random(n) < 0.04, Land.OTHER, labels[m])
    return Observation(m, ground, top, labels)
