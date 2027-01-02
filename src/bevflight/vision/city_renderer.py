"""Small offline OpenGL camera for the surveyed Zürich mesh.

One context and one resident tile per thread. The observation interface is the
same as the grid simulator. Face IDs, map labels and exact depth stay on the
supervision side of the sensor boundary.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image as Picture

from ..model import Land
from ..zurich import TARGET, load_tile
from .camera import Camera, Image

VERT = """#version 330
in uvec3 coord;
in ivec3 normal;
in uint material;
in uint extra;
uniform vec3 eye, rightAxis, downAxis, frontAxis;
uniform vec2 scale, clip;
out vec3 pos;
out vec3 n;
flat out float kind;
flat out float aux;
out float forwardZ;
void main(){
    pos = vec3(coord)/32.-vec3(512.,512.,128.);
    vec3 ray = pos-eye;
    n=vec3(normal)/127.;
    kind=float(material);
    aux=float(extra);
    forwardZ=dot(frontAxis,ray);
    gl_Position=vec4(scale*vec2(dot(rightAxis,ray),-dot(downAxis,ray)),
                     clip.x*forwardZ+clip.y,forwardZ);
}
"""
FRAG = (
    """#version 330
#define texture2D texture
in vec3 pos;
in vec3 n;
flat in float kind;
flat in float aux;
in float forwardZ;
uniform vec3 eye;
uniform vec4 bounds;
layout(location=0) out vec4 rgba;
layout(location=1) out float z;
"""
    + (Path(__file__).parents[1] / "city_material.glsl").read_text()
    + """
void main(){
    if(any(lessThan(pos.xy,bounds.xy)) || any(greaterThanEqual(pos.xy,bounds.zw))) discard;
    rgba=vec4(shadeCity(pos,n,kind,aux,eye,length(pos-eye)),(kind+.25)/255.);
    z=forwardZ;
}
"""
)
_LOCAL = threading.local()


def visible_patches(patches, camera, far):
    """Reject an AABB only when it lies completely outside a frustum plane."""
    r, d, f = camera.rotation
    sx, sy = np.array([camera.width, camera.height]) / (2 * camera.focal)
    axes = np.array([r + sx * f, -r + sx * f, d + sy * f, -d + sy * f, f, -f])
    centre = (patches[:, 2:5] + patches[:, 5:8]) * 0.5
    half = (patches[:, 5:8] - patches[:, 2:5]) * 0.5
    dist = (centre - camera.origin) @ axes.T + half @ np.abs(axes.T)
    mask = (dist >= [0, 0, 0, 0, 0.2, -far]).all(1)
    return patches[mask, :2].astype(np.int32)


def _sky(rgb, valid, rays):
    d = rays[~valid]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    sun = np.array([-1.0, -1.0, 1.57])
    sun /= np.linalg.norm(sun)
    light = np.maximum(d @ sun, 0.0) ** 10
    h = ((d[:, 2] + 0.13) / 0.81).clip(0, 1)
    h = (h * h * (3 - 2 * h))[:, None]
    rgb[~valid] = (
        (1 - h) * [0.80, 0.873, 0.919]
        + h * [0.276, 0.57, 0.815]
        + light[:, None] * [0.15, 0.125, 0.09]
    ).clip(0, 1)


class _Renderer:
    def __init__(self, fragment=FRAG):
        import moderngl as gl

        backend = os.getenv(
            "BEVFLIGHT_GL_BACKEND", "egl" if sys.platform.startswith("linux") else ""
        )
        self.ctx = gl.create_standalone_context(
            require=330, **({"backend": backend} if backend else {})
        )
        self.program = self.ctx.program(vertex_shader=VERT, fragment_shader=fragment)
        self.program["cityOrtho"].value = 0
        self.program["cityShadow"].value = 1
        self.context_name = self.ctx.info["GL_RENDERER"]
        self.tile = None
        self._target = None
        self._resources = []
        self._buffers = []
        self.ctx.enable_only(gl.DEPTH_TEST)

    def load(self, folder, colour):
        import moderngl as gl

        if self.tile == folder:
            return
        self.tile = None
        for res in reversed(self._resources):
            res.release()
        self._resources.clear()
        info = json.loads((folder / "geometry.json").read_text())
        if info["format"] != 1 or not 0 < info["triangles"] < 2_000_000:
            raise ValueError("unsupported geometry")
        self.patches = np.array(info["patches"], np.float64)
        size = info["triangles"] * 36
        path = folder / "geometry.gz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("damaged geometry")
        with gzip.open(path, "rb") as source:
            vertices = source.read(size + 1)
        if len(vertices) != size or self.patches[:, 1].sum() * 12 != size:
            raise ValueError("inconsistent geometry")
        self.vbo = self.ctx.buffer(vertices)
        del vertices
        self._resources.append(self.vbo)
        self.vao = self.ctx.vertex_array(
            self.program, [(self.vbo, "3u2 3i1 1u1 1u2", "coord", "normal", "material", "extra")]
        )
        self._resources.append(self.vao)
        with Picture.open(colour) as photo:
            tex = self.ctx.texture(photo.size, 3, photo.convert("RGB").tobytes())
        tex.build_mipmaps()
        tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        tex.use(0)
        self._resources.append(tex)
        with Picture.open(folder / "shadow.png") as sh:
            tex = self.ctx.texture(sh.size, 1, sh.convert("L").tobytes())
        tex.repeat_x = tex.repeat_y = False
        tex.filter = (gl.LINEAR, gl.LINEAR)
        tex.use(1)
        self._resources.append(tex)
        self.tile = folder

    def begin(self, cam):
        w, h = cam.width, cam.height
        if (w, h) != self._target:
            for resource in reversed(self._buffers):
                resource.release()
            rgb = self.ctx.texture((w, h), 4)
            z = self.ctx.texture((w, h), 1, dtype="f4")
            dep = self.ctx.depth_renderbuffer((w, h))
            self.buffer = self.ctx.framebuffer([rgb, z], dep)
            self._buffers = [rgb, z, dep, self.buffer]
            self._target = (w, h)
        self.buffer.use()
        self.buffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

    @staticmethod
    def camera(u, cam, bounds, far):
        near = 0.2
        w, h = cam.width, cam.height
        u["eye"].value = tuple(cam.origin)
        if "bounds" in u:
            u["bounds"].value = bounds
        u["scale"].value = (2 * cam.focal / w, 2 * cam.focal / h)
        u["clip"].value = ((far + near) / (far - near), -2 * far * near / (far - near))
        for name, axis in zip(("rightAxis", "downAxis", "frontAxis"), cam.rotation, strict=True):
            u[name].value = tuple(axis)

    def draw(self, cam, bounds, far):
        self.begin(cam)
        self.camera(self.program, cam, bounds, far)
        for first, count in visible_patches(self.patches, cam, far):
            self.vao.render(vertices=int(count), first=int(first))
        return self.readback()

    def readback(self):
        w, h = self._target
        rgba = self.buffer.read(components=4, attachment=0, alignment=1)
        depth = self.buffer.read(components=1, attachment=1, dtype="f4")
        return (
            np.frombuffer(rgba, np.uint8).reshape(h, w, 4)[::-1],
            np.frombuffer(depth, np.float32).reshape(h, w)[::-1].copy(),
        )

    def release(self):
        for res in reversed(self._buffers + self._resources):
            res.release()
        self.program.release()
        self.ctx.release()


def release_city():
    renderer = getattr(_LOCAL, "renderer", None)
    if renderer is not None:
        renderer.release()
        del _LOCAL.renderer


def _renderer():
    if not hasattr(_LOCAL, "renderer"):
        _LOCAL.renderer = _Renderer()
    return _LOCAL.renderer


class MeshCamera:
    def __init__(self, root, tile, far):
        self.folder = (root / tile).resolve()
        self.colour = (
            (root / "ortho.jpg")
            if tile == TARGET and (root / "ortho.jpg").exists()
            else self.folder / "ortho.jpg"
        )
        self.far = far

    def __call__(self, scene, cam: Camera) -> Image:
        renderer = _renderer()
        renderer.load(self.folder, self.colour)
        grid = scene.grid
        a, b = grid.x0 - grid.cell / 2, grid.y0 - grid.cell / 2
        bounds = (a, b, a + grid.cell * grid.width, b + grid.cell * grid.height)
        rgba, z = renderer.draw(cam, bounds, self.far or scene.sensor_range)
        return decode_image(scene, cam, rgba, z)


def decode_image(scene, cam, rgba, z):
    """Decode a shared depth buffer in the active grid frame."""
    grid = scene.grid
    a, b = grid.x0 - grid.cell / 2, grid.y0 - grid.cell / 2
    rays = cam.rays()
    hit = z > 0
    rgb = rgba[:, :, :3].astype(np.float32) / 255
    if not hit.all():
        _sky(rgb, hit, rays)
    x = (
        np.floor((cam.origin[0] - a + rays[..., 0] * z) / grid.cell)
        .astype(int)
        .clip(0, grid.width - 1)
    )
    y = (
        np.floor((cam.origin[1] - b + rays[..., 1] * z) / grid.cell)
        .astype(int)
        .clip(0, grid.height - 1)
    )
    ids = np.where(hit, y * grid.width + x, -1).astype(np.int32)
    label = scene.semantic[y, x].astype(np.int64)
    kind = rgba[:, :, 3]
    label[(kind > 0) & (kind < 70)] = Land.BUILDING
    label[kind >= 70] = Land.TREE
    label[~hit] = Land.OTHER
    return Image(rgb, z, label, ids)


def load_mesh_tile(root: Path, tile: str, *, crop=None, viewer=False, render=True, far=None):
    """Use the same measured occupancy envelope for flight, training and audit."""
    if tile.endswith("+2"):
        from .mosaic import load_mosaic

        return load_mosaic(root, tile, crop=crop, render=render, far=far)
    scene = load_tile(root, tile, crop=crop, viewer=viewer)
    x, y, x1, y1 = crop or (0, 0, 1000, 1000)
    pick = np.s_[y // 5 : y1 // 5, x // 5 : x1 // 5]
    with np.load(root / tile / "collision.npz", allow_pickle=False) as data:
        upper = data["upper_dm"][pick].astype(float) / 10
        roofs = data["roofs"][pick]
    if (upper + 1e-6 < scene.top).any():
        raise ValueError("collision envelope fell below survey")
    semantic = scene.semantic.copy()
    semantic[roofs] = Land.BUILDING
    return replace(
        scene,
        top=upper,
        semantic=semantic,
        renderer=MeshCamera(root, tile, far) if render else None,
    )
