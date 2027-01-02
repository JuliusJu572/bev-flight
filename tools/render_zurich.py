"""Render short clips automatically from geographically isolated training tiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bevflight.model import Land
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.zurich import MORE, TRAIN, capture, load_tile, pose
from bevflight.zurich_splits import EXPANSION


def generate(
    root,
    out,
    clips,
    seed,
    extra=(),
    surround=False,
    targeted=False,
    broad=False,
    mixed=False,
    mesh=False,
):
    if clips < 1:
        raise ValueError("need at least one clip per tile")
    if len(set((*TRAIN, *extra))) != len(TRAIN) + len(extra) or not set(extra) <= set(
        (*MORE, *EXPANSION)
    ):
        raise ValueError("need distinct training tiles only")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest = []
    for tile in (*TRAIN, *extra):
        scene = (load_mesh_tile if mesh else load_tile)(root, tile)
        for i in range(clips):
            length = int(rng.choice([3, 4, 5, 6, 7] if broad or mixed else [3, 4, 5]))
            heights = (18, 24, 33, 44, 55, 70, 82, 100, 125, 145, 165) if broad else None
            if mixed and i % 5 == 2:
                heights = (85, 95, 105, 125, 145, 165)
            # Stratify by land use on training tiles only. No pose is selected
            # from the target or blind partitions.
            focus = (
                (Land.FIELD, Land.ROAD, Land.WATER, None, None, None)[i % 6] if targeted else None
            )
            for t, state in enumerate(
                pose(scene, rng, frames=length, focus=focus, heights=heights)
            ):
                sample_id = len(manifest)
                rgb, depth, labels, x, y, heights = capture(
                    scene, state, seed + sample_id, surround=surround
                )
                fname = f"{sample_id:05d}.npz"
                np.savez(
                    out / fname,
                    rgb=rgb,
                    depth=depth,
                    label=labels,
                    x=x.astype(np.int16),
                    y=y.astype(np.int16),
                    height=heights,
                    pose=np.array([*state.position, state.yaw, state.pitch, state.roll]),
                )
                ix, iy = scene.grid.index(*state.position[:2])
                manifest.append(
                    dict(
                        file=fname,
                        tile=tile,
                        clip=i,
                        frame=t,
                        agl_m=round(float(state.position[2] - scene.ground[iy, ix]), 2),
                        returns=len(x),
                    )
                )
        print(f"{tile} → {len(manifest)} paired frames so far", flush=True)
    (out / "train.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                mesh=mesh,
                clips_per_tile=clips,
                surround=surround,
                targeted=targeted,
                broad=broad,
                mixed=mixed,
                frames=manifest,
            ),
            indent=2,
        )
        + "\n"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/urban"))
    cli.add_argument("--out", type=Path, default=Path("runs/clips"))
    cli.add_argument("--clips", type=int, default=56, help="3–5 frames per clip per training tile")
    cli.add_argument("--seed", type=int, default=173)
    cli.add_argument("--extra", choices=(*MORE, *EXPANSION), nargs="*", default=())
    cli.add_argument("--mesh", action="store_true", help="render surveyed CityGML meshes")
    cli.add_argument("--surround", action="store_true")
    cli.add_argument("--targeted", action="store_true")
    cli.add_argument(
        "--broad", action="store_true", help="3–7 frame clips up to 165 m nominal AGL"
    )
    cli.add_argument(
        "--mixed", action="store_true", help="3–7 frames, one upper-altitude clip in five"
    )
    args = cli.parse_args()
    if args.broad and args.mixed:
        cli.error("choose one altitude distribution")
    generate(
        args.root,
        args.out,
        args.clips,
        args.seed,
        args.extra,
        args.surround,
        args.targeted,
        args.broad,
        args.mixed,
        args.mesh,
    )


if __name__ == "__main__":
    main()
