"""Regrade released 10 Hz flight logs independently of search and rendering.

The locked rule assigns a sample to its nearest 5 m class cell. In addition,
bound the fraction close to the actual union of reference squares, without
snapping the aircraft. Segment subdivision refines only ambiguous pieces.
Neither result goes back into the simulated navigator.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from district_study import passed
from extended_tasks import FOLLOW, area, roots
from extended_trial import (
    ARMS,
    LOCK,
    ROOT,
    SURVEY,
    audit,
    ceiling,
    digest,
    panel,
    read,
    verify_lock,
)

from bevflight.airframe import vehicle_limits
from bevflight.comfort import measured
from bevflight.mission import Mission
from bevflight.model import Grid, Land
from bevflight.report import dumps
from bevflight.route_io import parse_route
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.mosaic import read_roofs


def swept(g, top, fence, xyz, radius):
    """Independent vectorised slab intersections for linear inter-tick motion."""
    a = np.vstack([xyz[:1], xyz[:-1]])
    b = xyz
    delta = b - a
    size = 0.5 * g.cell + radius
    origin = np.array([g.x0, g.y0])
    # Include all neighbours reached from the midpoint, including on edges.
    extent = size + np.max(abs(delta[:, :2])) * 0.5
    n = int(np.floor(extent / g.cell + 0.50000001))
    ix = np.floor(((a[:, :2] + b[:, :2]) * 0.5 - origin) / g.cell + 0.5).astype(int)
    gap = np.full(len(xyz), np.inf)
    violation = np.zeros(len(xyz), bool)
    count = 0
    for off in product(range(-n, n + 1), repeat=2):
        sel = ix + off
        sep = origin + sel * g.cell - a[:, :2]
        moving = abs(delta[:, :2]) > 1e-9
        t = np.divide(sep, delta[:, :2], where=moving, out=np.zeros_like(sep))
        half = np.divide(size, abs(delta[:, :2]), where=moving, out=np.full_like(sep, np.inf))
        lo = np.maximum(0, np.max(t - half, axis=1))
        hi = np.minimum(1, np.min(t + half, axis=1))
        hits = (hi >= lo - 1e-9) & (moving | (np.abs(sep) <= size + 5e-9)).all(1)
        j = np.flatnonzero(hits)
        x, y = sel[j].T
        if np.any((x < 0) | (y < 0) | (x >= g.width) | (y >= g.height)):
            raise ValueError("swept footprint left the available mesh")
        z = a[j, 2] + delta[j, 2] * np.where(delta[j, 2] >= 0, lo[j], hi[j])
        gap[j] = np.minimum(gap[j], z - top[y, x])
        violation[j] |= fence[y, x]
        count += len(j)
    if not np.isfinite(gap).all():
        raise ValueError("uncovered time interval")
    return gap, violation, int(count)


def proximity(g: Grid, mask, xy, reach=20.0):
    """Exact distance to axis-aligned feature cells out to reach metres."""
    origin = np.array([g.x0, g.y0])
    c = np.floor((xy - origin) / g.cell + 0.5).astype(np.int64)
    radius = int(np.ceil(reach / g.cell)) + 1
    neighbourhood = np.array(list(product(range(-radius, radius + 1), repeat=2)))
    result = []
    for start in range(0, len(xy), 512):
        keys = c[start : start + 512, None, :] + neighbourhood
        x, y = keys.transpose(2, 0, 1)
        hit = (
            (x >= 0)
            & (x < g.width)
            & (y >= 0)
            & (y < g.height)
            & mask[y.clip(0, g.height - 1), x.clip(0, g.width - 1)]
        )
        gap = np.maximum(
            0, np.abs(xy[start : start + 512, None, :] - (origin + g.cell * keys)) - g.cell * 0.5
        )
        d2 = gap[..., 0] ** 2 + gap[..., 1] ** 2
        result.append(np.sqrt(np.where(hit, d2, np.inf).min(axis=1)))
    return np.concatenate(result) if result else np.empty(0)


def continuous(g, mask, xyz, reach=20.0, *, precision=0.00005, rounds=12):
    """Certified length bounds for linear interpolation at a lateral radius.

    Distance to a fixed set is 1-Lipschitz. For each segment the true
    minimum and maximum lie between midpoint distance plus or minus half
    its horizontal length. The numerator weights the full 3-D length.
    """
    a, b = xyz[:-1, :2], xyz[1:, :2]
    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    total = lengths.sum()
    if total == 0:
        return 0.0, 0.0
    certain = 0.0
    unknown = total
    for i in range(rounds):
        mid = (a + b) * 0.5
        span = np.linalg.norm(a - b, axis=1) * 0.5
        d = proximity(g, mask, mid, reach + float(span.max(initial=0)))
        inside = d + span <= reach
        uncertain = ~inside & (d - span <= reach)
        certain += lengths[inside].sum()
        unknown = lengths[uncertain].sum()
        if unknown <= total * precision or i + 1 == rounds:
            break
        # A segment running exactly along a contour can stay undecided.
        # Stop refining and keep this length in the uncertainty interval.
        if np.count_nonzero(uncertain) > 40000:
            break
        # Child pairs are [a,mid] and [mid,b]. Both halves keep half of
        # the parent 3-D length, including on climbing segments.
        centre = mid[uncertain]
        a, b = np.vstack((a[uncertain], centre)), np.vstack((centre, b[uncertain]))
        lengths = np.tile(lengths[uncertain] * 0.5, 2)
    return max(0.0, float(certain / total)), min(1.0, float((certain + unknown) / total))


def dwell(route, state):
    speed = np.linalg.norm(state[:, 4:7], axis=1)
    cursor = 0
    times = []
    for p in (*route.via, route.end):
        d = np.linalg.norm(state[cursor:, 1:4] - p, axis=1)
        close = (d <= 1.75 + 1e-8) & (speed[cursor:] <= 0.65 + 1e-8)
        if len(close) < 11:
            break
        done = np.flatnonzero(np.convolve(close.astype(int), np.ones(11, int), mode="valid") == 11)
        if not len(done):
            break
        cursor += int(done[0]) + 10
        times.append(round(float(state[cursor, 0]), 2))
    return times


def envelope(state, target, limit):
    """Derive rates and jerk from the actual pose / velocity record."""
    t = state[:, 0]
    dt = np.diff(t)
    displacement = np.diff(state[:, 1:4], axis=0)
    u = state[:, 4:7]
    acceleration = np.diff(u, axis=0) / dt[:, None]
    accel = np.vstack((np.zeros(3), acceleration))
    jerk = np.diff(accel, axis=0) / dt[:, None]
    if not np.allclose(
        displacement, (u[1:] + u[:-1]) * dt[:, None] * 0.5, rtol=0, atol=1e-8
    ) or not np.allclose(state[:, 10:13], accel, rtol=0, atol=1e-8):
        raise ValueError("position, velocity and acceleration disagree")
    dyaw = np.diff(np.unwrap(state[:, 7])) / dt
    slew = np.diff(dyaw, prepend=0.0) / dt
    tilt = np.arccos(np.clip(np.cos(state[:, 8]) * np.cos(state[:, 9]), -1, 1))
    lim = vehicle_limits((5, 180), target)
    maxima = np.array(
        [
            np.linalg.norm(u[:, :2], axis=1).max(),
            u[:, 2].max(),
            -u[:, 2].min(),
            np.linalg.norm(accel, axis=1).max(),
            np.linalg.norm(jerk, axis=1).max(),
            abs(dyaw).max(),
            abs(slew).max(),
            tilt.max(),
        ]
    )
    maxima = np.maximum(0, maxima)
    if not np.isfinite(maxima).all():
        raise ValueError("non-finite dynamics")
    if np.any(
        maxima
        > np.array(
            [
                limit,
                lim.climb,
                lim.descend,
                lim.accel,
                lim.jerk,
                lim.yaw_rate,
                lim.yaw_accel,
                lim.tilt,
            ]
        )
        + 1e-6
    ):
        raise ValueError("vehicle limit exceeded")
    common = measured(t, u, accel, state[:, 7], target)
    return {k: round(float(v), 7) for k, v in common.items() if v is not None}


def recompute(root, spec, row, path):
    route, _ = parse_route(spec["task"])
    scene = load_mesh_tile(root, route.tile, crop=route.crop, render=False)
    fence = Mission(no_fly_boxes=route.boxes).geofences(scene.grid)
    if route.roofs:
        fence |= read_roofs(root, route.tile, route.crop) | (scene.semantic == Land.BUILDING)
    with np.load(path, allow_pickle=False) as log:
        state = log["state"]
        plans = log["plans"]
    if not np.isfinite(state).all() or not np.isfinite(plans).all():
        raise ValueError("nonfinite state")
    xyz = state[:, 1:4]
    gap, ban, n = swept(
        scene.grid, scene.top, fence, xyz, vehicle_limits(route.band, route.speed).radius
    )
    if not np.allclose(state[:, -1], gap, rtol=0, atol=1e-6):
        raise ValueError("measured gap and independently swept flight disagree")
    checks = envelope(state, route.speed, ceiling(route))
    stops = dwell(route, state)
    settled = len(stops) == 1 + len(route.via)
    if row["status"] == "arrived" and not settled:
        raise ValueError("insufficient consecutive hover samples")
    inside = xyz[:, 2].min() >= route.band[0] - 0.1 and xyz[:, 2].max() <= route.band[1] + 0.1
    ok = (
        gap.min() > 0
        and not ban.any()
        and inside
        and row["status"] == "arrived"
        and settled
        and abs(plans[:, 2:]).max(initial=0) <= 1e-4
    )
    result = dict(
        ticks=len(xyz),
        columns=n,
        settled=stops,
        min_gap=round(float(gap.min()), 6),
        geofence_touches=int(ban.sum()),
        common_scales=checks,
    )
    if spec["group"] in FOLLOW:
        road = spec["criterion"] == "road"
        mask = scene.semantic == (Land.ROAD if road else Land.WATER)
        lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        nodes = np.array([scene.grid.centre(*scene.grid.index(*p)) for p in xyz[1:, :2]])
        d = proximity(scene.grid, mask, nodes)
        share = float(lengths[d <= 20].sum() / max(1e-8, lengths.sum()))
        if abs(share - row["within_20m_road" if road else "within_20m_water"]) > 1e-6:
            raise ValueError("corridor grade disagrees with direct distance")
        ok = ok and share >= 0.8
        low, high = continuous(scene.grid, mask, xyz)
        result.update(
            snapped=round(share, 7),
            lateral_interval=[float(np.floor(low * 1e7) / 1e7), float(np.ceil(high * 1e7) / 1e7)],
            unsnapped="inside" if low >= 0.8 else "outside" if high < 0.8 else "uncertain",
        )
    if passed(row) != ok:
        raise ValueError("grade mismatch")
    return result


def aggregate(data):
    return {
        arm: dict(
            n=len(rows),
            ticks=sum(v["ticks"] for v in rows.values()),
            columns=sum(v["columns"] for v in rows.values()),
            contact=sum(v["min_gap"] <= 0 for v in rows.values()),
            zone=sum(v["geofence_touches"] for v in rows.values()),
            unsnapped=Counter(v["unsnapped"] for v in rows.values() if "unsnapped" in v),
            changed=[
                key
                for key, v in rows.items()
                if "snapped" in v
                and (
                    (v["snapped"] >= 0.8 and v["unsnapped"] == "outside")
                    or (v["snapped"] < 0.8 and v["unsnapped"] == "inside")
                )
            ],
        )
        for arm, rows in data.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/extended/tracks")
    p.add_argument("--out", type=Path, default=SURVEY / "audit.json")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--partial", action="store_true", help="only a diagnostic, cannot write a report"
    )
    a = p.parse_args()
    tasks = verify_lock()
    data = {}
    archived = read(a.out) if a.check else None
    for arm in ARMS:
        rows = {}
        source = read(SURVEY / (arm + ".json"))["cases"] if not a.partial else {}
        folder = a.cache / arm
        for key, spec in panel(tasks, arm).items():
            if a.partial and not (folder / (key + ".json")).is_file():
                continue
            row = read(folder / (key + ".json")) if a.partial else source[key]
            audit(row, arm, key, spec, folder if not a.check or a.verify else None)
            try:
                value = (
                    archived["arms"][arm][key]
                    if a.check and not a.verify
                    else recompute(
                        getattr(a, area(spec["task"]["tile"])), spec, row, folder / (key + ".npz")
                    )
                )
                if (
                    value["ticks"] != round(10 * row["time_s"]) + 1
                    or value["min_gap"] != row["min_gap_m"]
                ):
                    raise ValueError("wrong time or physical outcome")
                rows[key] = value
            except Exception as e:
                raise ValueError(arm + " " + key + " audit failed") from e
        data[arm] = rows
        print(aggregate({arm: rows}), flush=True)
    result = dict(protocol=digest(LOCK), totals=aggregate(data), arms=data)
    if a.partial:
        return
    if a.check:
        if result != archived:
            raise ValueError("different telemetry audit")
    else:
        a.out.write_text(dumps(result) + "\n")


if __name__ == "__main__":
    main()
