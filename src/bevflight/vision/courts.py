"""A deliberately narrow visual cue for parallel banks of clay tennis courts."""

import numpy as np

from ..exploration import Detection


def clay_courts(camera, image):
    """Require two adjacent, parallel red-clay strips of plausible metric size.

    Colour and shape are measured on the nadir view. Sparse range determines
    scale and the world-space point. This is neither a text encoder nor a
    general tennis court detector.
    """
    import cv2

    r, g, b = image.rgb.transpose(2, 0, 1)
    clay = ((r - g > 20 / 255) & (g - b > 12 / 255) & (r > 102 / 255)).astype(np.uint8)
    smooth = cv2.morphologyEx(clay, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    shapes = cv2.findContours(smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    strips = []
    for shape in shapes:
        if cv2.contourArea(shape) < 90:
            continue
        (u, v), (w, h), angle = cv2.minAreaRect(shape)
        if min(w, h) < 3 or cv2.contourArea(shape) < 0.65 * w * h:
            continue
        x, y = shape[:, 0].T
        if (
            x.min() < 2
            or y.min() < 2
            or x.max() >= camera.width - 2
            or y.max() >= camera.height - 2
        ):
            continue
        # A cropped group may look plausible. Only use a complete component.
        mask = np.zeros_like(smooth)
        cv2.drawContours(mask, [shape], -1, 1, -1)
        selected = mask[4::8, 4::8] > 0
        z = image.depth[4::8, 4::8][selected]
        z = z[np.isfinite(z) & (z > 0)]
        if len(z) < 8:
            continue
        depth = float(np.median(z))
        width, length = sorted((w * depth / camera.focal, h * depth / camera.focal))
        if not (12 < width < 23 and 52 < length < 120):
            continue
        theta = np.deg2rad(angle + (90 if h > w else 0))
        axis = np.array([np.cos(theta), np.sin(theta)])
        fill = float(clay[mask > 0].mean())
        if fill > 0.58:
            strips.append((length, width, np.array([u, v]), axis, depth, fill))
    for length, width, uv, axis, depth, fill in sorted(strips, key=lambda s: -s[0]):
        if length < 85:
            continue
        for length2, width2, uv2, axis2, depth2, fill2 in strips:
            if not (1.25 < length / length2 < 1.85 and 0.75 < width2 / width < 1.33):
                continue
            alignment = abs(axis @ axis2)
            delta = (uv - uv2) * depth / camera.focal
            separation = abs(delta @ np.array([-axis[1], axis[0]]))
            if (
                alignment < 0.97
                or abs(depth2 - depth) > 6
                or not 15 < separation < 32
                or abs(delta @ axis) > 35
            ):
                continue
            pt = camera.unproject(uv, depth)
            return Detection(
                tuple(uv),
                tuple(pt),
                float(min(fill, fill2) * alignment),
                "clay-pair",
                width * camera.focal / (2 * depth),
                float(alignment),
            )
    return None


def track_stadium(camera, image):
    """Ground the green infield only if a broad red track surrounds it."""
    import cv2

    r, g, b = image.rgb.transpose(2, 0, 1)
    field = ((g > 1.05 * r) & (g > 1.06 * b) & (g > 0.12)).astype(np.uint8)
    field = cv2.morphologyEx(field, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    red = (r > 1.18 * g) & (r > 1.16 * b) & (r > 0.06)
    for poly in cv2.findContours(field, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(poly) < 1000:
            continue
        (u, v), (w, h), _ = cv2.minAreaRect(poly)
        if cv2.contourArea(poly) < 0.78 * w * h:
            continue
        x, y = poly[:, 0].T
        if (
            x.min() < 6
            or y.min() < 6
            or x.max() >= camera.width - 6
            or y.max() >= camera.height - 6
        ):
            continue
        component = np.zeros_like(field)
        cv2.drawContours(component, [poly], -1, 1, -1)
        samples = image.depth[4::8, 4::8][component[4::8, 4::8] > 0]
        keep = samples[np.isfinite(samples) & (samples > 0)]
        if len(keep) < 25:
            continue
        z = float(np.median(keep))
        width, length = sorted([w * z / camera.focal, h * z / camera.focal])
        if not (56 < width < 85 and 95 < length < 125):
            continue
        distance = cv2.distanceTransform(1 - component, cv2.DIST_L2, 5) * z / camera.focal
        collar = (distance >= 7) & (distance < 21)
        confidence = float(red[collar].mean())
        if confidence < 0.38:
            continue
        hit = camera.unproject(np.array([u, v]), z)
        return Detection((u, v), tuple(hit), confidence, "oval", min(w, h) / 2, confidence)
    return None
