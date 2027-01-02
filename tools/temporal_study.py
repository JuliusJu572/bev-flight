"""Paired, rendered flight strips for the transfer and deployment experiments.

Every profile receives the very same frames, anchors, poses, light changes
and range samples. Compare the same visible cells at t (including first
observations), then restrict both arms to cells with repeated evidence.
The two geographic panels do not train the heads. They have previously
appeared in flight benchmarks, so do not treat this as an external audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from evaluate_context import jitter
from evaluate_urban import Matched, class_iou

from bevflight.model import FlightState
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.urban import History
from bevflight.vision.urban_features import anchors
from bevflight.zurich import INDEX, capture
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_splits import FIELD, RESERVE

SEED = 873324
SPEEDS = (3, 8, 12, 20)
BANDS = ((18, 35), (40, 75), (85, 150))
DURATIONS = (5, 7, 9)
LIGHT = ("clean", "perturbed")
SEGMENTS = ((0, 50), (50, 100), (100, 150), (150, 225))
TILES = RESERVE + FIELD
POSES = len(TILES) * len(SPEEDS) * sum(DURATIONS)


def poses(scene, rng, speed, band, frames):
    """Pick a clear strip, without looking up a semantic category.

    Clip lengths are rotated independently of nominal altitude and speed.
    Report realised AGL separately. These camera poses are not control logs.
    """
    for _ in range(300):
        x, y = rng.uniform(180, 820, 2)
        i, j = scene.grid.index(x, y)
        z = float(scene.ground[j, i]) + rng.uniform(*band)
        yaw = rng.uniform(-np.pi, np.pi)
        dz = rng.uniform(-1.0, 1.0)
        rate = rng.uniform(-0.095, 0.095)
        path = []
        for _ in range(frames):
            i, j = scene.grid.index(x, y)
            if not (2 <= i < scene.grid.width - 2 and 2 <= j < scene.grid.height - 2):
                break
            if scene.top[j - 1 : j + 2, i - 1 : i + 2].max() + 4 >= z:
                break
            vel = (speed * np.cos(yaw), speed * np.sin(yaw), dz)
            path.append(
                FlightState((x, y, z), vel, yaw, np.arctan2(dz, speed), rng.uniform(-0.04, 0.04))
            )
            x, y, z = np.array((x, y, z)) + vel
            yaw += rate
        if len(path) == frames:
            return path
    raise ValueError("failed to find a complete clip")


class Bin:
    def __init__(self):
        self.cm = np.zeros((2, 6, 6), np.int64)
        self.height = np.zeros(2)
        self.brier = np.zeros(2)
        self.clips = 0

    def add(self, truth, actual, one, five, mask=slice(None)):
        target = truth[mask]
        gt = np.eye(6)[target]
        for n, out in enumerate((one, five)):
            p = out.probs[mask]
            self.cm[n] += np.bincount(target * 6 + p.argmax(-1), minlength=36).reshape(6, 6)
            self.height[n] += np.abs(out.mean[mask] - actual[mask]).sum(dtype=float)
            self.brier[n] += np.square(p - gt).sum()
        self.clips += int(len(target) > 0)

    def report(self):
        count = int(self.cm[0].sum())
        if not count or self.cm[1].sum() != count:
            raise ValueError("unmatched observations")
        stats = dict(cell_updates=count, frames=self.clips)
        for n, k in enumerate(("one", "five")):
            stats[k] = dict(
                miou=float(np.nanmean(class_iou(self.cm[n]))),
                mae_m=self.height[n] / count,
                brier=self.brier[n] / count,
                confusion=self.cm[n].tolist(),
            )
        return stats


def infer(model, scene, state, rgb, depth, x, y, returns, time, histories):
    n = 5 if model.surround else 2
    obs, p, d = model.infer(scene.grid, state, rgb[:n], anchors(depth[:n]), x, y, returns)
    one, five = (model.correct(scene.grid, state, h.add(time, obs), h) for h in histories)
    raw = y * scene.grid.width + x
    if not (np.array_equal(one.cells, raw) and np.array_equal(five.cells, raw)):
        raise ValueError("the model changed the set of scored positions")
    if np.any(five.count > 5) or np.any(one.count != 1) or not np.all(np.isfinite(d)):
        raise ValueError("invalid history or depth")
    return one, five, p[:2], d[:2]


def run(a, *, observer=None):
    """Reproduce the temporal panel and optionally score readouts on identical observations."""
    model = load_profile(a)
    totals = {k: Matched() for k in LIGHT}
    breakdown = {k: defaultdict(Bin) for k in LIGHT}
    inputs = hashlib.sha256()
    outputs = hashlib.sha256()
    locations = []
    layout = []
    counts = 0
    for j, tile in enumerate(TILES):
        scene = load_mesh_tile(a.reserve if tile in RESERVE else a.field, tile)
        grid = scene.grid
        for si, speed in enumerate(SPEEDS):
            for bi, band in enumerate(BANDS):
                frames = DURATIONS[(si + bi + j) % len(DURATIONS)]
                seed = SEED + 1000 * j + si * 100 + bi * 20
                rng, lights, side = (np.random.default_rng(seed + n) for n in (10, 11, 12))
                path = poses(scene, rng, speed, band, frames)
                layout.append(
                    dict(tile=tile, speed=speed, launch_agl=band, frames=frames, seed=seed)
                )
                histories = {k: (History(1), History(5)) for k in LIGHT}
                for t, s in enumerate(path):
                    i, h = grid.index(*s.position[:2])
                    agl = float(s.position[2] - scene.ground[h, i])
                    locations.append(agl)
                    rgb, depth, label, x, y, returns = capture(scene, s, seed + t, surround=True)
                    counts += 1
                    noisy = jitter(rgb, lights, side)
                    for b in (
                        np.array([*s.position, *s.velocity, s.yaw, s.pitch, s.roll]),
                        rgb,
                        noisy,
                        depth,
                        label,
                        x,
                        y,
                        returns,
                    ):
                        inputs.update(b.tobytes())
                    truth = INDEX[scene.semantic[y, x]]
                    actual = scene.top[y, x]
                    dist = np.hypot(
                        x * grid.cell + grid.x0 - s.position[0],
                        y * grid.cell + grid.y0 - s.position[1],
                    )
                    for key, images in zip(LIGHT, (rgb, noisy), strict=True):
                        one, five, p, d = infer(
                            model, scene, s, images, depth, x, y, returns, t, histories[key]
                        )
                        totals[key].add(scene, one, five, p, label[:2], d, depth[:2])
                        for b in (one.probs, five.probs, one.mean, five.mean, five.ceiling, p, d):
                            outputs.update(b.tobytes())
                        if observer is not None:
                            observer(
                                tile,
                                key,
                                grid,
                                s,
                                images[:2],
                                histories[key][1].frames[-1],
                                five,
                                truth,
                            )
                        bins = breakdown[key]
                        for name in (
                            tile,
                            "reserve" if tile in RESERVE else "field",
                            f"speed-{speed}",
                            f"length-{frames}",
                            f"launch-{band[0]}-{band[1]}",
                        ):
                            bins[name].add(truth, actual, one, five)
                        for lo, hi in SEGMENTS:
                            bins[f"range-{lo}-{hi}"].add(
                                truth, actual, one, five, (dist >= lo) & (dist < hi)
                            )
        print(tile, counts, "poses", flush=True)
        del scene
    result = dict(
        profile=a.profile,
        pack=a.deploy.name if a.deploy else None,
        device=model.device,
        half=a.half,
        fusion_sha256=sha(a.fusion) if a.fusion else None,
        encoder_sha256=sha(a.encoder) if a.encoder else None,
        cameras=5 if model.surround else 2,
        seed=SEED,
        poses=counts,
        actual_agl_min_max_m=[min(locations), max(locations)],
        input_sha256=inputs.hexdigest(),
        output_sha256=outputs.hexdigest(),
        layout=layout,
        **{
            k: {**totals[k].report(), "strata": {n: v.report() for n, v in breakdown[k].items()}}
            for k in LIGHT
        },
    )
    validate(result)
    return result


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while block := f.read(1024 * 1024):
            h.update(block)
        return h.hexdigest()


def validate(d):
    if d["seed"] != SEED or d["poses"] != POSES:
        raise ValueError("incomplete pose panel")
    expected = [
        dict(
            tile=tile,
            speed=s,
            launch_agl=list(b),
            frames=DURATIONS[(j + si + bi) % 3],
            seed=SEED + 1000 * j + si * 100 + bi * 20,
        )
        for j, tile in enumerate(TILES)
        for si, s in enumerate(SPEEDS)
        for bi, b in enumerate(BANDS)
    ]
    if json.loads(json.dumps(d["layout"])) != expected:
        raise ValueError("unexpected clip layout")
    for k in LIGHT:
        q = d[k]
        if (
            not 0 < q["one_repeated"]["cell_updates"] < q["one"]["cell_updates"]
            or q["one_repeated"]["cell_updates"] != q["five_repeated"]["cell_updates"]
        ):
            raise ValueError("repeated-cell mismatch")
        for arm in ("one", "five"):
            cm = np.asarray(q[arm]["confusion"])
            if (
                cm.sum() != q[arm]["cell_updates"]
                or abs(np.nanmean(class_iou(cm)) - q[arm]["miou"]) > 1e-10
            ):
                raise ValueError("bad confusion matrix")
            for part in [
                TILES,
                ("reserve", "field"),
                *[
                    tuple(v for v in q["strata"] if v.startswith(p + "-"))
                    for p in ("speed", "length", "range", "launch")
                ],
            ]:
                total = sum(np.array(q["strata"][v][arm]["confusion"]) for v in part)
                if not np.array_equal(total, cm):
                    raise ValueError("missing cells in stratum")
        if q["one"]["cell_updates"] != q["five"]["cell_updates"]:
            raise ValueError("unpaired BEV")
        if q["five"]["ceiling_below_surface"] or q["one"]["ceiling_below_surface"]:
            raise ValueError("invalid upper height bound")


def interval(q, arm, other, control):
    """Paired resampling of 1 km tiles, stratified by geographic panel.

    Sampled grid updates have strong within-tile dependence. Variability
    here describes this finite panel only, not new cities or real flights.
    """
    rng = np.random.default_rng(SEED)
    n = len(RESERVE)
    weights = np.hstack([rng.multinomial(n, [1 / n] * n, size=4096) for _ in (RESERVE, FIELD)])

    def sample(d, name):
        cms = np.stack([d["strata"][t][name]["confusion"] for t in TILES])
        cm = (weights @ cms.reshape(len(TILES), 36)).reshape(-1, 6, 6)
        hits = cm.diagonal(axis1=1, axis2=2)
        den = cm.sum(1) + cm.sum(2) - hits
        return np.nanmean(
            np.divide(hits, den, out=np.full(den.shape, np.nan), where=den > 0), axis=1
        )

    deltas = 100 * (sample(q, arm) - sample(other, control))
    return dict(
        delta_pp=100 * (q[arm]["miou"] - other[control]["miou"]),
        tile_resampling_pp=np.quantile(deltas, [0.025, 0.975]).tolist(),
    )


def compare(folder):
    entries = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    ref = entries["portable-fp32"]
    large = entries["large"]
    table = {}
    for name, r in entries.items():
        validate(r)
        if r["input_sha256"] != ref["input_sha256"]:
            raise ValueError("observations are not paired: " + name)
        item = table[name] = {}
        for k in LIGHT:
            q = r[k]
            b = ref[k]
            item[k] = dict(
                image_miou=q["image_miou_excl_sky"],
                image_absrel=q["image_absrel"],
                miou=q["five"]["miou"],
                one=q["one"]["miou"],
                brier=q["five"]["brier"],
                mae_m=q["five"]["mae_m"],
                temporal=interval(q, "five", q, "one"),
                relative_to_large=interval(q, "five", large[k], "five"),
                relative_to_fp32=interval(q, "five", b, "five"),
            )
            if name.startswith("portable-fp"):
                item[k]["within_tolerance"] = bool(
                    q["five"]["miou"] >= b["five"]["miou"] - 0.01
                    and q["image_miou_excl_sky"] >= b["image_miou_excl_sky"] - 0.01
                    and q["five"]["mae_m"] <= b["five"]["mae_m"] + 0.02
                    and q["image_absrel"] <= b["image_absrel"] + 0.005
                )
    return dict(
        poses=POSES,
        clips=len(ref["layout"]),
        tiles=len(TILES),
        inputs_sha256=ref["input_sha256"],
        rows=table,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--reserve", type=Path, default=Path("runs/urban"))
    p.add_argument("--field", type=Path, default=Path("runs/field"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.compare:
        data = compare(a.compare)
    elif a.check:
        validate(json.loads(a.out.read_text()))
        return
    else:
        data = run(a)
        for k in LIGHT:
            r = data[k]
            print(k, *(round(r[arm]["miou"], 5) for arm in ("one", "five")), flush=True)
    if a.check:
        if json.loads(a.out.read_text()) != data:
            raise ValueError("stale paired comparison")
    else:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
