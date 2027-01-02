"""Small 3-D consensus problems solved only for candidate 5 m columns."""

from __future__ import annotations

import numpy as np

RADIUS = 2.5  # metres, distance to a current ray, not a flight margin


def select(points, strength, boxed, epochs, cameras, latest, mode):
    """Pick a ball around an actual current pixel. Count once per pose.

    A tree and a distant roof can line up in plan view. Even if all rays
    hit the same 5 m cell, do not accept unrelated vertical layers. The
    final set has diameter <= 5 m and contains a ray from the current pose.
    """
    latest_points = np.flatnonzero(epochs == latest)
    if not len(latest_points):
        return None
    # The bank is already reduced by a 1.5 m voxel grid. Cap the last
    # frame at 48 seed rays per cell for large walls at extremely close range.
    seeds = latest_points[np.argsort(-strength[latest_points], kind="stable")[:48]]
    dist2 = np.sum((points[seeds, None] - points[None]) ** 2, axis=-1)
    cost = dist2 / (RADIUS * RADIUS)
    score = strength[None] - 0.4 * cost
    allowed = cost <= 1
    if mode == "repeat":
        allowed &= boxed[None]
    # Every row is one current 3D proposal. Vote at most once per camera and
    # count the two cameras as a single time step for the acceptance test.
    candidate = np.where(allowed, score, -np.inf)
    ids, by = np.unique(2 * epochs + cameras, return_inverse=True)
    best = np.empty((len(seeds), len(ids)), dtype=int)
    for j in range(len(ids)):
        members = np.flatnonzero(by == j)
        best[:, j] = members[candidate[:, members].argmax(1)]
    row = np.arange(len(seeds))[:, None]
    valid = allowed[row, best]
    quality = np.where(valid, candidate[row, best], 0.0)
    counts = np.zeros((len(seeds), latest + 1), np.int8)
    for j, key in enumerate(ids):
        counts[:, key // 2] += valid[:, j]
    votes = (counts > 0).sum(1)
    compatible = (votes >= 3) & (counts[:, latest] > 0)
    if mode in ("front", "down", "pair", "repeat"):
        compatible &= np.any(valid & boxed[best], axis=1)
    if not compatible.any():
        return None
    value = (
        0.95 * votes + 0.12 * np.sum(counts == 2, axis=1) + quality.sum(1) / valid.sum(1).clip(1)
    )
    chosen = int(np.argmax(np.where(compatible, value, -np.inf)))
    return best[chosen][valid[chosen]]


def associate(window, cell, mode, threshold):
    """Return only supporting pixels, retaining the original pixel and box ID."""
    records = []
    for n, tick in enumerate(window):
        if not tick.eligible.flat[cell]:
            continue
        for view in tick.bank:
            low = np.searchsorted(view.cell, cell)
            high = np.searchsorted(view.cell, cell, side="right")
            records.extend((n, view, k) for k in range(low, high))
    if not records:
        return []
    xyz = np.array([r.world[i] for _, r, i in records])
    strength = np.array([(0.1 + 0.9 * r.probability[i]) * r.quality[i] for _, r, i in records])
    boxes = np.array([r.box[i] for _, r, i in records])
    epochs = np.array([j for j, _, _ in records])
    cams = np.array([r.camera for _, r, _ in records])
    strength += 0.44 * (boxes >= threshold) + 0.22 * np.minimum(1, boxes / 0.10)
    result = select(xyz, strength, boxes >= threshold, epochs, cams, len(window) - 1, mode)
    if result is None:
        return []
    groups = {}
    for j in result:
        n, r, i = records[j]
        tick = window[n]
        groups.setdefault(n, []).append(r.proof(cell, tick.boxes, i))
    answer = []
    for n, observations in sorted(groups.items()):
        record = window[n].proof(cell)
        record["observations"] = observations
        record["box"] = max(v["box_weight"] for v in observations)
        answer.append(record)
    return answer
