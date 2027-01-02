"""Cinematic camera for the desktop viewer. No training dependency.

Keep only one full resolution 500 m ortho window. The rest of the city is
drawn from individually streamed meshes. All tiles are transformed into a
common vertical datum before depth testing. Simulator inputs stay separate.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image as Picture

from ..zurich import TARGET
from .camera import Camera
from .city_renderer import FRAG, _Renderer, visible_patches

HERE = Path(__file__).parents[1]
HIGH = (HERE / "city_high.glsl").read_text()
SHADER = FRAG.replace(
    "void main(){",
    HIGH
    + """
uniform bool fineGround, treeCloud;
void main(){
    if ((kind<0.5 && fineGround) || (kind>75. && treeCloud)) discard;
""",
).replace("shadeCity(pos,", "shadeDetailed(pos,")
SKY_VERT = """#version 330
out vec2 ndc;
void main() {
  ndc=vec2(gl_VertexID==1 ? 3. : -1.,gl_VertexID==2 ? 3. : -1.);
  gl_Position=vec4(ndc,1.,1.);
}
"""
SKY_FRAG = (
    """#version 330
#define texture2D texture
in vec2 ndc;
uniform vec3 rightAxis, downAxis, frontAxis;
layout(location=0) out vec4 rgba;
layout(location=1) out float z;
"""
    + (HERE / "city_material.glsl").read_text()
    + HIGH
    + """
void main() {
    vec3 ray=normalize(frontAxis+ndc.x*rightAxis-ndc.y*downAxis);
    rgba=vec4(cityAtmosphere(ray),0.);
    z=0.;
}
"""
)
GROUND_VERT = """#version 330
in vec2 vertex;
uniform vec3 eye, rightAxis, downAxis, frontAxis;
uniform vec2 scale, clip;
uniform sampler2D DTM;
uniform vec2 patchOrigin;
out vec3 pos;
out vec3 n;
flat out float kind;
flat out float aux;
out float forwardZ;
void main(){
    vec2 uv=patchOrigin+vertex;
    float h=textureLod(DTM,uv/1000.,0.).r;
    pos=vec3(uv,h);
    vec3 ray=pos-eye;
    n=vec3(0.,0.,1.);
    kind=0.;
    aux=0.;
    forwardZ=dot(frontAxis,ray);
    gl_Position=vec4(scale*vec2(dot(rightAxis,ray),-dot(downAxis,ray)),
                     clip.x*forwardZ+clip.y,forwardZ);
}
"""


def metadata(root, tile):
    return json.loads((root / tile / "geometry.json").read_text())


def near_tile(base, other):
    a, b = map(int, base["tile"].split("-"))
    x, y = map(int, other["tile"].split("-"))
    return np.array([(x - a) * 1000, (y - b) * 1000, other["datum_m"] - base["datum_m"]])


def raw_ortho(raw, tile):
    return raw / f"swissimage-dop10_2025_{tile}_0.1_2056.tif"


def window_origin(camera):
    # Move the detail window only in 125 m increments during a shot.
    view = camera.rotation[2]
    point = camera.origin[:2] + np.clip(96.0 / max(0.28, -view[2]), 65.0, 172.0) * view[:2]
    return tuple(np.clip(np.round((point - 250.0) / 125.0) * 125, 0, 500).astype(int))


def gallery_window(raw, tile, x, y):
    """Read 25 Mpx of a 100 Mpx TIFF without decoding a whole city."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.Env(GDAL_CACHEMAX=20 * 1024 * 1024), rasterio.open(raw_ortho(raw, tile)) as src:
        if src.shape != (10000, 10000):
            raise ValueError("expected the native 10 cm, 1 km Swiss image")
        for row in range(0, 5000, 500):
            values = src.read([1, 2, 3], window=Window(x * 10, 5000 - y * 10 + row, 5000, 500))
            yield row, values.transpose(1, 2, 0).copy()


TREE_VERTEX = (
    "#version 330\n#define ATTR in\n#define VARY out\n"
    + (HERE / "city_tree.vert.glsl").read_text()
)
TREE_FRAGMENT = (
    "#version 330\n#define VARY in\nlayout(location=0) out vec4 rgba;\nlayout(location=1) out float z;\n"
    + (HERE / "city_tree.frag.glsl")
    .read_text()
    .replace("TREEOUT", "rgba=vec4(c,80./255.); z=axial;")
)


class CityDisplay(_Renderer):
    """Stream tiles into a shared depth buffer, one mesh resident at a time."""

    def __init__(self, root, raw=None):
        import moderngl as gl

        super().__init__(SHADER)
        self.root = root
        self.raw = raw
        self.sky = self.ctx.program(vertex_shader=SKY_VERT, fragment_shader=SKY_FRAG)
        self.sky_vao = self.ctx.vertex_array(self.sky, [])
        self.ground = self.ctx.program(vertex_shader=GROUND_VERT, fragment_shader=SHADER)
        self.ground["DTM"].value = 3
        for prog in [self.program, self.ground]:
            prog["cityOrtho"].value = 0
            prog["cityShadow"].value = 1
            prog["cityDetail"].value = 2
        # A reusable indexed patch with 0.5 m posts. The vertex shader looks
        # up geodetic heights directly from the 2,000 x 2,000 measured raster.
        y, x = np.mgrid[0:251, 0:251]
        coords = np.stack([x, y], axis=2).astype("f4") * 0.5
        corner = np.arange(251 * 251, dtype=np.uint32).reshape(251, 251)[:-1, :-1].reshape(-1, 1)
        indices = (corner + np.array([0, 1, 252, 0, 252, 251], np.uint32)).astype("u2")
        vbo = self.ctx.buffer(coords.tobytes())
        ebo = self.ctx.buffer(indices.tobytes())
        self.ground_vao = self.ctx.vertex_array(
            self.ground, [(vbo, "2f", "vertex")], ebo, index_element_size=2
        )
        self.detail = self.ctx.texture((5000, 5000) if raw else (1, 1), 3)
        self.detail.repeat_x = self.detail.repeat_y = False
        self.detail.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        self.detail.anisotropy = min(8.0, self.ctx.max_anisotropy)
        self.detail.use(2)
        self.dtm = self.ctx.texture((2000, 2000), 1, dtype="f4")
        self.dtm.repeat_x = self.dtm.repeat_y = False
        self.dtm.use(3)
        self.detail_at = None
        self.dtm_at = None
        self.tree = self.ctx.program(vertex_shader=TREE_VERTEX, fragment_shader=TREE_FRAGMENT)
        self.extras = [
            self.tree,
            self.sky,
            self.sky_vao,
            self.ground,
            vbo,
            ebo,
            self.ground_vao,
            self.detail,
            self.dtm,
        ]

    def _update(self, tile, main, cam, datum):
        x, y = window_origin(cam)
        detail = bool(main and self.raw and raw_ortho(self.raw, tile).exists())
        if detail and self.detail_at != (tile, x, y):
            for row, values in gallery_window(self.raw, tile, x, y):
                self.detail.write(values, viewport=(0, row, 5000, 500))
            self.detail.build_mipmaps()
            self.detail_at = tile, x, y
        fine = bool(
            main
            and self.raw
            and (self.raw / f"swissalti3d_2026_{tile}_0.5_2056_5728.tif").exists()
        )
        if fine and self.dtm_at != tile:
            import rasterio

            with (
                rasterio.Env(GDAL_CACHEMAX=20 * 1024 * 1024),
                rasterio.open(self.raw / f"swissalti3d_2026_{tile}_0.5_2056_5728.tif") as src,
            ):
                self.dtm.write((src.read(1)[::-1].astype("f4") - np.float32(datum)).copy())
            self.dtm_at = tile
        self.detail.use(2)
        self.dtm.use(3)
        for prog in [self.program, self.ground]:
            prog["detailPixels"].value = 5000.0 if detail else 0.0
            prog["detailArea"].value = (float(x), float(y), 0.002, 0.002)
        self.program["fineGround"].value = fine
        self.ground["fineGround"].value = False
        return fine

    def _foliage(self, folder, cam, far, density):
        import moderngl as gl

        data = np.fromfile(folder / "trees.bin", "<u2").reshape(-1, 6)
        if not len(data):
            return
        centres = data[:, :3].astype(float) / 32 - np.array([0, 0, 128])
        visible = ((centres - cam.origin) @ cam.rotation[2]) > -36
        data = data[visible]
        if not len(data):
            return
        count = len(data) * density
        points = np.empty((count, 8), dtype="<f4")
        points[:, :6] = np.repeat(data, density, axis=0)
        points[:, 6] = np.tile(np.arange(density), len(data))
        points[:, 7] = density
        self.tree["focal"].value = cam.focal
        self.camera(self.tree, cam, (0.0, 0.0, 1000.0, 1000.0), far)
        buf = self.ctx.buffer(points.tobytes())
        vao = self.ctx.vertex_array(self.tree, [(buf, "3f 3f 2f", "trunk", "crown", "element")])
        vao.render(mode=gl.POINTS)
        vao.release()
        buf.release()

    def capture(self, base, cam: Camera, neighbors=(), far=3000.0):
        import moderngl as gl

        self.begin(cam)
        self.ctx.disable(gl.DEPTH_TEST)
        for name, axis in zip(
            ("rightAxis", "downAxis", "frontAxis"),
            cam.rotation
            * np.array([cam.width / (2 * cam.focal), cam.height / (2 * cam.focal), 1])[:, None],
            strict=True,
        ):
            self.sky[name].value = tuple(axis)
        self.sky_vao.render(vertices=3)
        self.ctx.enable(gl.DEPTH_TEST | gl.PROGRAM_POINT_SIZE)
        origin = metadata(self.root, base)
        visited = []
        for tile in dict.fromkeys([base, *neighbors]):
            data = metadata(self.root, tile)
            camera = replace(cam, origin=cam.origin - near_tile(origin, data))
            patches = visible_patches(np.array(data["patches"]), camera, far)
            if not len(patches):
                continue
            folder = self.root / tile
            photo = (
                self.root / "ortho.jpg"
                if tile == TARGET and (self.root / "ortho.jpg").exists()
                else folder / "ortho.jpg"
            )
            self.load(folder, photo)
            visited.append(tile)
            self._resources[2].anisotropy = min(8.0, self.ctx.max_anisotropy)
            for tex, i in zip(self._resources[2:4], [0, 1], strict=True):
                tex.use(i)
            fine = self._update(tile, tile == base, camera, data["datum_m"])
            self.camera(self.program, camera, (0.0, 0.0, 1000.0, 1000.0), far)
            trees = (folder / "trees.bin").exists()
            self.program["treeCloud"].value = trees
            self.ground["treeCloud"].value = False
            for start, count in patches:
                self.vao.render(vertices=int(count), first=int(start))
            if fine:
                self.camera(self.ground, camera, (0.0, 0.0, 1000.0, 1000.0), far)
                p = np.array(
                    [
                        [i, j, i * 125, j * 125, -128, (i + 1) * 125, (j + 1) * 125, 300]
                        for i in range(8)
                        for j in range(8)
                    ],
                    float,
                )
                for i, j in visible_patches(p, camera, far):
                    self.ground["patchOrigin"].value = (float(i * 125), float(j * 125))
                    self.ground_vao.render()
            if trees:
                self._foliage(folder, camera, far, 54 if tile == base else 18)
        rgba, z = self.readback()
        return rgba, z, visited

    def release(self):
        for r in reversed(self.extras):
            r.release()
        super().release()


def make_camera(xyz, yaw, pitch, roll, width, height, hfov):
    from ..model import FlightState
    from .camera import rig

    return (
        rig(
            FlightState(tuple(xyz), yaw=np.deg2rad(yaw), pitch=np.deg2rad(pitch + 12), roll=0),
            width,
            height,
            hfov,
        )[0]
        if not roll
        else _rolled(xyz, yaw, pitch, roll, width, height, hfov)
    )


def _rolled(xyz, yaw, pitch, roll, width, height, hfov):
    cam = make_camera(xyz, yaw, pitch, 0, width, height, hfov)
    a = np.deg2rad(roll)
    r, d, f = cam.rotation
    return replace(
        cam, rotation=np.array([np.cos(a) * r + np.sin(a) * d, np.cos(a) * d - np.sin(a) * r, f])
    )


def antialias(rgba, width, height):
    """Downsample in RGB, without blending material IDs into the image."""
    return Picture.fromarray(rgba[:, :, :3]).resize((width, height), Picture.Resampling.LANCZOS)
