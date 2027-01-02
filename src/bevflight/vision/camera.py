"""Small pinhole rig and vectorised grid traversal for synthetic supervision."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin, tan

import numpy as np

from ..model import EPS, FlightState, Land
from ..world import Scene


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    focal: float
    origin: np.ndarray
    rotation: np.ndarray  # rows: world directions of camera right, down and forward

    @property
    def centre(self) -> np.ndarray:
        return np.array([(self.width - 1) / 2, (self.height - 1) / 2])

    def project(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cam = (np.asarray(xyz) - self.origin) @ self.rotation.T
        uv = self.centre + self.focal * cam[..., :2] / np.maximum(cam[..., 2:], EPS)
        return uv, cam[..., 2]

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Depth is optical-axis z, not distance along a unit ray."""
        xy = (np.asarray(uv) - self.centre) / self.focal
        rays = np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1)
        return self.origin + (rays @ self.rotation) * np.asarray(depth)[..., None]

    def rays(self) -> np.ndarray:
        v, u = np.indices((self.height, self.width))
        return self.unproject(np.stack((u, v), axis=-1), 1.0) - self.origin


def rig(
    state: FlightState, width: int = 96, height: int = 64, hfov: float = 100.0
) -> tuple[Camera, Camera]:
    """Front camera pitched 12 degrees down and a nadir camera, rigid to the body."""
    if not (0 < hfov < 180 and min(width, height) > 1):
        raise ValueError("invalid camera dimensions or field of view")
    yaw, pitch, roll = state.yaw, state.pitch, state.roll
    forward = np.array([cos(yaw) * cos(pitch), sin(yaw) * cos(pitch), sin(pitch)])
    right = np.array([sin(yaw), -cos(yaw), 0.0])
    down = np.cross(forward, right)
    right, down = cos(roll) * right + sin(roll) * down, cos(roll) * down - sin(roll) * right
    focal = width / (2 * tan(radians(hfov / 2)))

    def camera(tilt: float) -> Camera:
        z = cos(tilt) * forward + sin(tilt) * down
        rotation = np.stack((right, np.cross(z, right), z))
        return Camera(width, height, focal, np.array(state.position), rotation)

    return camera(radians(12)), camera(radians(90))


@dataclass
class Image:
    rgb: np.ndarray  # [H,W,3], float32, [0,1]
    depth: np.ndarray  # [H,W], positive metres, 0 = no hit
    semantic: np.ndarray  # [H,W], class id
    cell: np.ndarray  # flat first-hit id or -1; supervision only


# Deliberately stylised colours for a small, reproducible learning problem.
PALETTE = (
    np.array(
        [
            [156, 154, 150],
            [83, 90, 102],
            [31, 133, 201],
            [32, 105, 65],
            [200, 133, 78],
            [131, 175, 91],
            [144, 95, 63],
            [131, 120, 147],
            [201, 186, 103],
            [167, 186, 198],
            [70, 67, 66],
            [175, 161, 135],
            [113, 129, 135],
            [93, 144, 86],
            [206, 191, 179],
            [192, 80, 62],
            [222, 213, 172],
            [104, 135, 178],
        ],
        dtype=np.float32,
    )
    / 255
)


try:
    import _bevflight_rays as _native
except ImportError:
    _native = None


def intersect(g, origin, rays, top, span, *, native=True):
    """The optional C kernel implements the same DDA as the NumPy fallback."""
    n = len(rays)
    if native and _native is not None:
        depth, ids, side = _native.cast(
            np.asarray(rays, np.float64).tobytes(),
            np.asarray(top, np.float64).tobytes(),
            g.width,
            g.height,
            *g.index(*origin[:2]),
            g.x0,
            g.y0,
            g.cell,
            *origin,
            span,
            EPS,
        )
        return (
            np.frombuffer(depth, np.float32),
            np.frombuffer(ids, np.int32),
            np.frombuffer(side, bool),
        )
    dx, dy, dz = rays.T
    ix, iy = g.index(*origin[:2])
    x = np.full(n, ix, dtype=int)
    y = np.full(n, iy, dtype=int)
    tx, ty = [], []
    for comp, index, offset, coord in ((dx, ix, g.x0, origin[0]), (dy, iy, g.y0, origin[1])):
        boundary = offset + (index + np.sign(comp) * 0.5) * g.cell
        next_t = np.divide(boundary - coord, comp, out=np.full(n, np.inf), where=abs(comp) > EPS)
        delta = g.cell / np.maximum(abs(comp), EPS)
        tx.append(next_t)
        ty.append(delta)
    t_x, t_y = tx
    step_x, step_y = ty
    sx, sy = np.sign(dx).astype(int), np.sign(dy).astype(int)
    max_t = span / np.linalg.norm(rays, axis=1)
    entry = np.zeros(n)
    depth = np.zeros(n, dtype=np.float32)
    ids = np.full(n, -1, dtype=int)
    side = np.zeros(n, dtype=bool)
    for _ in range(g.width + g.height + 1):
        active = (ids < 0) & (entry < max_t) & (x >= 0) & (x < g.width) & (y >= 0) & (y < g.height)
        i = active.nonzero()[0]
        if len(i) == 0:
            break
        z = top[y[i], x[i]]
        exit_t = np.minimum(np.minimum(t_x[i], t_y[i]), max_t[i])
        wall = origin[2] + entry[i] * dz[i] <= z + EPS
        roof = np.divide(z - origin[2], dz[i], out=np.full(len(i), np.inf), where=dz[i] < -EPS)
        hit_t = np.where(wall, entry[i], roof)
        hit = (hit_t <= exit_t + EPS) & (hit_t >= entry[i] - EPS)
        j = i[hit]
        depth[j] = np.maximum(hit_t[hit], 1e-4)
        ids[j] = y[j] * g.width + x[j]
        side[j] = wall[hit]
        rest = i[~hit]
        across_x = t_x[rest] <= t_y[rest] + EPS
        across_y = t_y[rest] <= t_x[rest] + EPS
        entry[rest] = np.minimum(t_x[rest], t_y[rest])
        u = rest[across_x]
        v = rest[across_y]
        x[u] += sx[u]
        y[v] += sy[v]
        t_x[u] += step_x[u]
        t_y[v] += step_y[v]
    return depth, ids, side


def render(scene: Scene, camera: Camera) -> Image:
    """First intersections with column tops AND side walls, without marching gaps."""
    if (renderer := getattr(scene, "renderer", None)) is not None:
        return renderer(scene, camera)
    g = scene.grid
    origin = camera.origin
    rays = camera.rays().reshape(-1, 3)
    n = len(rays)
    depth, ids, side = intersect(g, origin, rays, scene.top, scene.sensor_range)
    h, w = camera.height, camera.width
    labels = np.full(n, int(Land.OTHER), dtype=np.int64)
    labels[ids >= 0] = scene.semantic.ravel()[ids[ids >= 0]]
    colour = PALETTE[labels] * np.where(side[:, None], 0.76, 1.0)
    sky = np.array([0.74, 0.87, 0.98])
    # Visibility range clips rays. It must not silently change the material
    # model or scale metric depth with a different sensor setting.
    haze = 0.58 * np.clip(depth[:, None] / 65.0, 0, 1)
    if scene.footprint is not None:
        # Continue the same curve past 65 m on long-range missions. The
        # rendering remains highly stylised, with no injected depth channel.
        haze += 0.36 * (1 - np.exp(-np.maximum(depth[:, None] - 65.0, 0.0) / 90.0))
    rgb = (1 - haze) * colour + haze * sky
    if scene.ortho is not None:
        # Texture at the first 3D ray hit. Orthophotos contain no facade
        # information, so darken the nearest boundary texel on vertical faces.
        p = origin[:2] + rays[:, :2] * depth[:, None]
        texture = scene.ortho
        uu = (p[:, 0] - g.x0 + g.cell / 2) / (g.width * g.cell)
        vv = 1 - (p[:, 1] - g.y0 + g.cell / 2) / (g.height * g.cell)
        a = np.clip((uu * texture.shape[1]).astype(int), 0, texture.shape[1] - 1)
        b = np.clip((vv * texture.shape[0]).astype(int), 0, texture.shape[0] - 1)
        rgb = texture[b, a] / 255.0 * np.where(side[:, None], 0.78, 1.0)
    rgb[ids < 0] = sky
    return Image(
        rgb.reshape(h, w, 3).astype(np.float32),
        depth.reshape(h, w),
        labels.reshape(h, w),
        ids.reshape(h, w),
    )


def projection(camera: Camera) -> np.ndarray:
    """World [x,y,z,1] -> homogeneous pixel [u*d,v*d,d,1]."""
    f = camera.focal
    u, v = camera.centre
    k = np.array([[f, 0, u], [0, f, v], [0, 0, 1]])
    mat = np.eye(4)
    mat[:3, :3] = k @ camera.rotation
    mat[:3, 3] = -mat[:3, :3] @ camera.origin
    return mat.astype(np.float32)
