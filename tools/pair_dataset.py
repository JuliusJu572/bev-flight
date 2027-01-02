"""Render on-board sequences on the existing 16 fit + 3 development tiles.

Features and first-intersection supervision go to separate files. Nothing
from the command replays or the transfer rectangles is used to fit the head.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace

import numpy as np
from air_pairs import settings, tag
from fused_maps import CALIBRATION, FIT, digest, read
from fusion_data import FOCUS, trajectory
from hydrography import locations

from bevflight.paired import acquire
from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.zurich import INDEX

SEED = 5176193
TILES = (*FIT, *CALIBRATION)
CLIPS = 32


def generate(key, scene, out):
    rng = np.random.default_rng(SEED + TILES.index(key))
    folder = out / key
    folder.mkdir(exist_ok=True, parents=True)
    for channel in ("images", "targets"):
        (folder / channel).mkdir(exist_ok=True)
    rows = []
    for i in range(CLIPS):
        focus = FOCUS[i % len(FOCUS)]
        states = trajectory(scene, rng, focus)
        pivot = states[2]
        delta = 0.0
        if focus is not None:
            y, x = np.nonzero(scene.semantic == focus)
            dx = scene.grid.x0 + x * 5 - pivot.position[0]
            dy = scene.grid.y0 + y * 5 - pivot.position[1]
            at = np.flatnonzero((np.hypot(dx, dy) > 20) & (np.hypot(dx, dy) < 145))
            if len(at):
                j = rng.choice(at)
                delta = np.arctan2(dy[j], dx[j]) + rng.uniform(-0.6, 0.6) - pivot.yaw
        for t, s in enumerate(states):
            state = replace(s, yaw=s.yaw + delta)
            seed = int(rng.integers(2**31))
            name = f"{i:02d}-{t}.npz"
            target = folder / "targets" / name

            def labels(z, semantic, dest=target):
                k = INDEX[semantic]
                k[z <= 0] = 6
                np.savez(dest, z=z, kind=k)

            packet = acquire(scene, state, seed, i % 3 != 0, audit=labels)
            path = folder / "images" / name
            np.savez(path, **vars(packet))
            ix, iy = scene.grid.index(*state.position[:2])
            rows.append(
                dict(
                    clip=i,
                    t=t,
                    pose=asdict(state),
                    seed=seed,
                    agl=state.position[2] - scene.ground[iy, ix],
                    perturbed=i % 3 != 0,
                    name=name,
                    rgb=tag(packet),
                    sha256=digest(path),
                    supervision=digest(target),
                )
            )
    return dict(
        key=key, fit=key in FIT, grid=asdict(scene.grid), seed=SEED + TILES.index(key), rows=rows
    )


def verify(card, folder, full):
    key = card["key"]
    if key not in TILES or card["fit"] != (key in FIT) or len(card["rows"]) != CLIPS * 5:
        raise ValueError("invalid split")
    for i, item in enumerate(card["rows"]):
        if (item["clip"], item["t"]) != divmod(i, 5):
            raise ValueError("disordered sequence")
        if full:
            for part, field in (("images", "sha256"), ("targets", "supervision")):
                if digest(folder / key / part / item["name"]) != item[field]:
                    raise ValueError("changed camera file")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    folder = a.storage / "paired/training"
    for i, k in enumerate(TILES, 1):
        path = folder / k / "poses.json"
        if a.check or (a.resume and path.is_file()):
            card = read(path)
        else:
            root = getattr(a, locations()[k][0])
            card = generate(k, load_mesh_tile(root, k), folder)
            path.write_text(dumps(card) + "\n")
        verify(card, folder, a.verify)
        print(i, k, len(card["rows"]), digest(path), flush=True)


if __name__ == "__main__":
    main()
