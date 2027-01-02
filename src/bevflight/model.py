"""Public types and units. Positions are (east, north, up) in metres."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from math import atan2, cos, floor, isfinite, pi, sin

import numpy as np

XYZ = tuple[float, float, float]
Cell = tuple[int, int]
EPS = 1e-8


class Land(IntEnum):
    """Illustrative open vocabulary. Unknown *space* is represented by a mask."""

    OTHER = 0
    ROAD = 1
    WATER = 2
    TREE = 3
    BUILDING = 4
    GRASS = 5
    SOIL = 6
    ROCK = 7
    FIELD = 8
    BRIDGE = 9
    RAIL = 10
    PAVEMENT = 11
    PARKING = 12
    SHRUB = 13
    WALL = 14
    TOWER = 15
    SAND = 16
    PLATFORM = 17


def wrap(angle: float) -> float:
    """Signed principal angle in radians."""
    return atan2(sin(angle), cos(angle))


def limit(v: np.ndarray, maximum: float) -> np.ndarray:
    """Clamp a vector without changing its direction."""
    norm = float(np.linalg.norm(v))
    return v if norm <= maximum else v * (maximum / norm)


@dataclass(frozen=True)
class Grid:
    """Raster [y, x]. (x0, y0) is the centre of cell (0, 0)."""

    width: int
    height: int
    cell: float = 5.0
    x0: float = 0.0
    y0: float = 0.0

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.width, self.height)):
            raise ValueError("grid dimensions must be positive integers")
        if not all(map(isfinite, (self.cell, self.x0, self.y0))) or self.cell <= 0:
            raise ValueError("invalid grid spacing or origin")

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def index(self, x: float, y: float) -> Cell:
        return floor((x - self.x0) / self.cell + 0.5), floor((y - self.y0) / self.cell + 0.5)

    def contains(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def centre(self, x: int, y: int) -> tuple[float, float]:
        return self.x0 + self.cell * x, self.y0 + self.cell * y

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        return self.x0 + np.arange(self.width) * self.cell, self.y0 + np.arange(
            self.height
        ) * self.cell


@dataclass(frozen=True)
class FlightState:
    """Angles in radians. Zero yaw faces east, positive yaw turns north."""

    position: XYZ
    velocity: XYZ = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

    def __post_init__(self):
        if len(self.position) != 3 or len(self.velocity) != 3:
            raise ValueError("position and velocity require three coordinates")
        if not all(
            map(isfinite, (*self.position, *self.velocity, self.yaw, self.pitch, self.roll))
        ):
            raise ValueError("state must be finite")
        if abs(self.pitch) > pi / 2:
            raise ValueError("pitch outside [-pi/2, pi/2]")


@dataclass(frozen=True)
class Limits:
    """Reproducible example parameters, not an aircraft specification."""

    z_min: float = 5.0
    z_max: float = 65.0
    dz: float = 5.0
    clearance: float = 0.0  # historical benchmark override only, metres
    radius: float = 1.0
    cruise: float = 9.0
    climb: float = 3.5
    descend: float = 2.5
    accel: float = 3.0
    jerk: float = 4.0
    turn_accel: float = 2.5
    yaw_rate: float = 1.3
    nominal: float = 0.0  # 0 selects a cruise target below the horizontal speed limit

    yaw_accel: float = 2.6
    tilt: float = pi / 2
    body_model: bool = False

    def __post_init__(self):
        if not all(map(isfinite, vars(self).values())) or self.z_min > self.z_max:
            raise ValueError("expected finite limits and z_min <= z_max")
        if not 0 <= self.nominal <= self.cruise:
            raise ValueError("nominal speed must be between zero and cruise limit")
        if self.radius < 0 or self.clearance < 0:
            raise ValueError("negative radius or clearance")
        for name in (
            "dz",
            "cruise",
            "climb",
            "descend",
            "accel",
            "jerk",
            "turn_accel",
            "yaw_rate",
            "yaw_accel",
            "tilt",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def target(self) -> float:
        return self.nominal or min(7.0, 0.8 * self.cruise)

    @property
    def levels(self) -> np.ndarray:
        return self.z_min + self.dz * np.arange(
            1 + floor((self.z_max - self.z_min) / self.dz + EPS)
        )
