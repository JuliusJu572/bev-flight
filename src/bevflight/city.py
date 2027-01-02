"""Zürich demonstration with © swisstopo data. No reference target map at runtime."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np

from .model import FlightState, Grid, Land, Limits
from .world import Footprint, Scene


def zurich(folder: Path, start=(412.5, 302.5, 90.0), waypoint=(912.5, 302.5, 90.0)):
    from PIL import Image

    g = Grid(200, 200, 5, 2.5, 2.5)
    jpg = (folder / "ortho.jpg").read_bytes()
    with Image.open(BytesIO(jpg)) as img:
        texture = np.asarray(img.convert("RGB"))
    with np.load(folder / "surface.npz", allow_pickle=False) as data:
        ground = data["ground_dm"].astype(float) / 10
        top = np.maximum(ground, data["top_dm"].astype(float) / 10)
        mesh = data.get("display")
    # No field or school labels. The simulator contains terrain and an RGB texture.
    categories = np.where(top - ground > 4, Land.BUILDING, Land.OTHER).astype(np.uint8)
    return Scene(
        "zurich",
        g,
        ground,
        top,
        categories,
        FlightState(start, (3.0, 0.0, 0.0)),
        waypoint,
        Limits(z_min=start[2], z_max=start[2], nominal=7.0),
        250.0,
        175.0,
        footprint=Footprint(),
        ortho=texture,
        photo=jpg,
        display_surface=mesh,
    )


class MapVision:
    """One small model for a 192 × 128 RGB nadir image."""

    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, image):
        x = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        classes, centers = self.session.run(None, {"rgb": x})
        raw = classes[0]
        probs = np.exp(raw - raw.max(axis=0, keepdims=True))
        probs /= probs.sum(axis=0, keepdims=True)
        heat = 1 / (1 + np.exp(-centers[0].clip(-30, 30)))
        return probs, heat


def markings(c, im, p, h):
    """Check for a centre circle in a level nadir shot with measured metric depth."""
    import cv2

    from .exploration import Detection

    z = im.depth
    rgb = im.rgb
    # highlight thin white markings
    fg = p[5] > 0.7
    if fg.mean() < 0.09:
        return
    fg = cv2.resize(fg.astype(np.float32), z.shape[::-1])
    dist = np.median(z[fg > 0.75])
    if not np.isfinite(dist) or dist < 1:
        return None
    # IFAB Law 1. Also test small deviations for raster and calibration errors.
    radius = 9.15 * c.focal / dist
    if radius > 42 or not np.isfinite(radius):
        return
    n = int(radius * 1.35)
    y, x = np.ogrid[-n : n + 1, -n : n + 1]
    r = np.hypot(x, y)
    g = rgb.mean(2)
    glow = (g - cv2.GaussianBlur(g, (11, 11), 2)).clip(-0.028, 0.048)
    acc = []
    for scale in [0.93, 0.965, 1, 1.035, 1.07]:
        ring = np.exp(-0.5 * ((r - radius * scale) / 0.85) ** 2)
        ring = ring / ring.sum()
        resp = cv2.filter2D(glow, -1, ring)
        acc.append(resp)
    res = np.max(acc, axis=0)
    support = cv2.boxFilter(fg, -1, (2 * n + 1, 2 * n + 1))
    heat = cv2.resize(h, z.shape[::-1])
    score = res * (support > 0.83) * (fg > 0.75) * (heat > 0.13)
    score[:n] = score[-n:] = 0
    score[:, :n] = score[:, -n:] = 0
    v, u = np.unravel_index(score.argmax(), score.shape)
    if score[v, u] < 0.011 or z[v, u] <= 0:
        return None
    pt = c.unproject(np.array([u, v]), z[v, u])
    return Detection(
        (int(u), int(v)),
        tuple(map(float, pt)),
        float(heat[v, u]),
        "city+circle",
        float(radius),
        float(score[v, u]),
    )


def prompt_words(prompt):
    normalized = prompt.strip().lower()
    if not normalized:
        raise ValueError("supply a visual search term")
    for keys, phrases in [
        (
            ("足球场", "football pitch", "soccer field", "football field"),
            ("soccer field", "football pitch"),
        ),
        (("红土网球", "网球场", "tennis court"), ("clay tennis courts", "tennis court")),
        (("学校", "school"), ("school", "school building")),
        (("树林", "林地", "森林", "woodland", "forest"), ("woodland", "forest")),
    ]:
        if any(w in normalized for w in keys):
            return phrases
    return (normalized,)


def box_target(cam, image, boxes):
    """Ground a detector box using valid inner-patch depths, never the map."""
    from .exploration import Detection

    for score, x0, y0, x1, y1 in sorted(boxes, reverse=True):
        if not np.isfinite([score, x0, y0, x1, y1]).all() or not (
            0 <= x0 < x1 <= cam.width and 0 <= y0 < y1 <= cam.height
        ):
            continue
        u, v = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        du, dv = max(1, (x1 - x0) * 0.15), max(1, (y1 - y0) * 0.15)
        patch = image.depth[
            max(0, int(v - dv)) : int(v + dv + 1), max(0, int(u - du)) : int(u + du + 1)
        ]
        keep = patch[np.isfinite(patch) & (patch > 0)]
        if keep.size < 3:
            continue
        pt = cam.unproject(np.array([u, v]), np.median(keep))
        return Detection(
            (u, v), tuple(map(float, pt)), score, "world", min(x1 - x0, y1 - y0) * 0.5
        )
    return None


class CitySensor:
    """Simulated height observations plus live nadir semantic classification.

    Depth here comes from the simulated range sensor. No sport polygon, vector
    map or reference target coordinate is loaded. A box detector may be injected.
    """

    def __init__(self, scene, model, prompt, boxes=None, hybrid=False):
        from .model import Land

        self.scene = scene
        self.vision = MapVision(model)
        self.words = prompt_words(prompt)
        self.boxes = boxes
        self.hybrid = hybrid
        self.detection = None
        self.last_frame = None
        self.table = np.asarray(
            [Land.OTHER, Land.BUILDING, Land.TREE, Land.WATER, Land.ROAD, Land.FIELD], np.uint8
        )
        if boxes is None and self.words[0] not in (
            "soccer field",
            "woodland",
            "clay tennis courts",
        ):
            raise ValueError(
                "Local cues cover clay tennis courts, soccer fields and woodland. For other terms use --detector world."
            )

    def __call__(self, state, time):
        from dataclasses import replace

        import cv2

        from .exploration import Detection
        from .vision.camera import render, rig
        from .world import observe

        s = self.scene
        frame = observe(s, state, "visible")
        cam = rig(state, 384, 256)[1]
        image = render(s, cam)
        small = cv2.resize(image.rgb, (192, 128), interpolation=cv2.INTER_AREA)
        p, h = self.vision(small)
        self.detection = None
        if self.boxes is not None:
            self.detection = box_target(cam, image, self.boxes(image.rgb))
        if self.detection is None and (self.boxes is None or self.hybrid):
            if self.words[0] == "clay tennis courts":
                from .vision.courts import clay_courts

                self.detection = clay_courts(cam, image)
            elif self.words[0] == "soccer field":
                self.detection = markings(cam, image, p, h)
            elif self.words[0] == "woodland":
                # A patch of woodland is a valid region target. Use its interior.
                mask = (p[2] > 0.55).astype(np.float32)
                mass = cv2.boxFilter(mask, -1, (47, 47), borderType=cv2.BORDER_CONSTANT)
                if mass.max() > 0.68:
                    yy, xx = np.nonzero(mass >= mass.max() * 0.96)
                    j = np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2)
                    u, v = int(xx[j]) * 2, int(yy[j]) * 2
                    if image.depth[v, u] > 0:
                        xyz = cam.unproject(np.array([u, v]), image.depth[v, u])
                        self.detection = Detection(
                            (u, v), tuple(map(float, xyz)), float(mass.max()), "city+wood", 25.0
                        )
        # Transfer class probabilities from the nadir camera only. Cells outside
        # its optical footprint can carry height without a class prediction.
        y, x = np.where(frame.visible)
        xx, yy = s.grid.axes()
        pts = np.column_stack((xx[x], yy[y], frame.top[y, x]))
        uv, z = cam.project(pts)
        u, v = np.rint(uv).astype(int).T
        ok = (u >= 0) & (v >= 0) & (u < cam.width) & (v < cam.height) & (z > 0)
        a, b = u[ok], v[ok]
        hits = np.abs(image.depth[b, a] - z[ok]) < 3.0
        classes = self.table[p.argmax(0)]
        labels = np.zeros(s.grid.shape, dtype=np.uint8)
        labels[y[ok][hits], x[ok][hits]] = classes[b[hits] // 2, a[hits] // 2]
        fcam = rig(state)[0]
        front = render(s, fcam)
        down = small[1::2, 1::2]
        # No semantic model is applied to the front view in this demo.
        self.last_frame = (
            np.stack([front.rgb, down]),
            np.stack([front.depth, image.depth[2::4, 2::4]]),
            np.stack([np.zeros_like(front.semantic), classes[1::2, 1::2]]),
        )
        return replace(frame, semantic=labels)
