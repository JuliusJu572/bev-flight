"""Post-flight opportunities and blind spots in a synchronized image pair.

This *diagnostic* projects simulated first hits, never detector output.
A matching reference cell is evidence of an opportunity under perfect depth,
not a promise that the current aircraft could have recognized it. No controller
imports the audit, and no coordinates are saved as future task destinations.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from air_io import decode
from air_pairs import OUT, Request, digest, order_path, plans, read, unpack
from transfer_paired import draw, write
from water_shutters import PANELS, plan

from bevflight.model import Grid
from bevflight.vision.ground_pair import RADIUS, paint
from bevflight.vision.paired_cues import THRESHOLD
from bevflight.vision.rig_pair import full_rig
from bevflight.water import TYPES, WaterOrder

STUDIES = ("pilot", "review", "transfer", *("water-" + s for s in PANELS))


def accumulate(ledger, t, pos):
    """Three actual positions within five seconds. Do not count both views twice."""
    current = ledger[-1]
    for k in ("direct", "visible", "broad", "range", "extended", "boxed", "repeated", "either"):
        current.setdefault(k, False)
    for u, v in combinations(ledger[:-1], 2):
        xyz = np.asarray([u["pos"], v["pos"], pos])
        if np.linalg.norm(xyz[np.array([0, 0, 1])] - xyz[np.array([1, 2, 2])], axis=1).min() < 3.0:
            continue
        for name, key in (
            ("ray", "visible"),
            ("primary", "broad"),
            ("observed", "range"),
            ("relaxed", "extended"),
        ):
            a = u[name] & v[name] & current[name]
            if not a:
                continue
            current[key] = True
            if name == "observed":
                current["boxed"] |= bool(a & (u["box"] | v["box"] | current["box"]))
                current["repeated"] |= bool(a & u["box"] & v["box"] & current["box"])
                current["either"] |= bool(a & (u["anchor"] | v["anchor"] | current["anchor"]))
        if u["ray"] and v["ray"] and current["ray"]:
            current["direct"] = True
    return {
        k: bool(current[k])
        for k in ("direct", "visible", "broad", "range", "extended", "boxed", "repeated", "either")
    }


def one(folder, key, req, typed=None):
    card = read(folder / "index" / (key + ".json"))
    box_table = read(folder / "boxes-mps" / (key + ".json"))
    if req != Request.from_json(card["spec"]) or len(box_table) != len(card["frames"]):
        raise ValueError("unmatched launch")
    grid = Grid(**card["grid"])
    rows = []
    windows = []
    counts = Counter()
    x, y = grid.axes()
    for j, (frame, results) in enumerate(zip(card["frames"], box_table, strict=True)):
        if frame["rgb"] != results["rgb"] or frame["t"] != j:
            raise ValueError("unmatched exposure")
        state = unpack(frame["pose"])
        pos = state.position[:2]
        d = np.hypot(pos[0] - req.start[0], pos[1] - req.start[1])
        boxes = decode(results)
        fx = folder / "reference" / key / frame["shutter"]
        if digest(fx) != frame["audit"]:
            raise ValueError("incorrect geometry")
        with np.load(fx, allow_pickle=False) as ref:
            z, kind = ref["z"], ref["kind"]
        with np.load(folder / "input" / key / frame["shutter"], allow_pickle=False) as raw:
            # Only use the coordinates of returns to audit the eligible footprint.
            footprint = np.zeros(grid.shape, bool)
            footprint[raw["y"], raw["x"]] = True
        candidates = {k: set() for k in ("ray", "primary", "observed", "relaxed", "box", "anchor")}
        each = []
        for c, cam in enumerate(full_rig(state)):
            score, _ = paint(boxes[c], req.order.cue)
            offered = sum(b.kind == req.order.cue and b.score >= THRESHOLD for b in boxes[c])
            v, u = np.nonzero((kind[c] == req.order.cue) & (z[c] > 1) & (z[c] < RADIUS))
            points = cam.unproject(np.column_stack([u, v]) * 5 + 2, z[c, v, u])
            ix = np.floor((points[:, 0] - grid.x0) / 5 + 0.5).astype(int)
            iy = np.floor((points[:, 1] - grid.y0) / 5 + 0.5).astype(int)
            valid = (ix >= 0) & (ix < grid.width) & (iy >= 0) & (iy < grid.height)
            if typed is not None:
                subtype, labels = typed
                a = np.floor(points[:, 0] / 5).astype(int)
                b = np.floor(points[:, 1] / 5).astype(int)
                valid &= labels[b.clip(0, 199), a.clip(0, 199)] == subtype
            ix, iy, u, v = [q[valid] for q in (ix, iy, u, v)]
            ids = iy * grid.width + ix
            dx, dy = x[ix] - pos[0], y[iy] - pos[1]
            ca, sa = np.cos(state.yaw), np.sin(state.yaw)
            ahead, side = ca * dx + sa * dy, abs(dx * sa - dy * ca)
            primary = (ahead >= 0) & (ahead <= 175) & (side <= np.minimum(85, 0.8 * ahead + 20))
            seen = primary & footprint[iy, ix]
            relaxed = (ahead >= -25) & (ahead <= 185) & (side <= 95) & footprint[iy, ix]
            box = seen & (score[v, u] >= THRESHOLD)
            anchored = seen & (u % 8 == 4) & (v % 8 == 4)
            candidates["ray"].update(ids.tolist())
            for group, f in (
                ("primary", primary),
                ("observed", seen),
                ("relaxed", relaxed),
                ("box", box),
                ("anchor", anchored),
            ):
                candidates[group].update(ids[f].tolist())
            each.append([len(ids), int(seen.sum()), offered, int(box.sum())])
        while windows and j - windows[0]["time"] > 5:
            windows.pop(0)
        windows.append(dict(time=j, pos=pos, **candidates))
        flags = accumulate(windows, j, pos)
        if d >= max(22.0, 2 * req.speed):
            counts.update(k for k, v in flags.items() if v)
        rows.append(each)
    s = np.asarray(rows)
    return dict(
        frames=len(rows),
        tile=req.tile,
        cue=req.order.cue.name.lower(),
        pixels=s[:, :, 0].sum(0).tolist(),
        in_search=s[:, :, 1].sum(0).tolist(),
        boxes=s[:, :, 2].sum(0).tolist(),
        supported=s[:, :, 3].sum(0).tolist(),
        views_with_pixels=(s[:, :, 1] > 0).sum(0).tolist(),
        views_with_boxes=(s[:, :, 2] > 0).sum(0).tolist(),
        windows=dict(counts),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--split", choices=STUDIES, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    s = a.split
    split = s.removeprefix("water-")
    if split == "transfer":
        from transfer_lock import frozen

        frozen()
    typed = s != split
    if typed:
        if split == "transfer":
            from transfer_reference import grids
        else:
            from hydrography import grids
        masks = grids()
        cases = plan(split)
        raw = read(PANELS[split])
    else:
        cases = draw() if s == "transfer" else plans(s)
    folder = order_path(a.storage, s)
    rows, groups = {}, {}
    for i, (k, spec) in enumerate(cases.items(), 1):
        req = Request.from_json(spec)
        if typed:
            name = WaterOrder.from_json(raw[k]["asked"]).kind
            ref = (1 + TYPES.index(name), masks[req.tile])
        else:
            name = k.split("_", 1)[1].rsplit("-", 1)[0]
            ref = None
        row = one(folder, k, req, ref)
        rows[k] = row
        agg = groups.setdefault(name, Counter())
        agg.update(
            ["n"]
            + list(row["windows"])
            + (["any_box"] if sum(row["boxes"]) else [])
            + (["any_in_search"] if sum(row["in_search"]) else [])
            + (["any_supported"] if sum(row["supported"]) else [])
        )
        if i % 10 == 0 or i == len(cases):
            print(s, i, k, flush=True)
    for k, v in groups.items():
        print(k, dict(v))
    write(
        OUT / (s + "-visibility.json"),
        dict(
            split=s,
            meaning={
                "pixels": "Visible first-surface pixels in reference images, front then down",
                "boxes": "Whole-frame detections for the broad requested class. Includes boxes on unrelated objects.",
                "in_search": "Reference pixel projects inside the forward region with a simulated range observation",
                "windows": "Eligible shutter times with three positions 3 m apart within five seconds and sufficient initial travel",
                "direct": "Some target pixel in every pose, possibly different targets",
                "visible": "Same true 5 m cell, ignoring registration error and the required agreement in Z",
                "broad": "Same cell in the normal search sector",
                "range": "Same cell in the search sector with a current return in each of three poses",
                "extended": "Same cell with returns under a wider angular gate",
                "boxed": "Like range, also inside a broad cue box in one or more poses",
                "repeated": "Like range, inside a broad cue box at all three poses",
                "either": "Like range, including at least one sparse depth sample",
            },
            groups=groups,
            rows=rows,
        ),
        a.check,
    )


if __name__ == "__main__":
    main()
