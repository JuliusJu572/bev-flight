"""Second geographic study with independent image-only and reprojected readouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_urban import Matched, class_iou

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.context import ContextNetworks
from bevflight.vision.urban import History
from bevflight.vision.urban_features import anchors
from bevflight.zurich import HELD, capture, load_tile, pose
from bevflight.zurich_splits import RESERVE


class Readouts(Matched):
    def __init__(self):
        super().__init__()
        self.raw = np.zeros_like(self.pixel_cm)
        self.fraction = []

    def measure(self, scene, one, five, image, label, metric, depth, model):
        super().add(scene, one, five, image[:2], label[:2], metric[:2], depth[:2])
        np.add.at(self.raw, (label[:2].ravel(), model.last_image[:2].argmax(1).ravel()), 1)
        self.fraction.append(model.last_fraction)

    def report(self):
        return dict(
            **super().report(),
            before_feedback_miou_excl_sky=float(np.nanmean(class_iou(self.raw)[:6])),
            projection_fraction=float(np.mean(self.fraction)),
            raw_confusion=self.raw.tolist(),
            image_confusion=self.pixel_cm.tolist(),
        )


def jitter(image, lights, side):
    """Keep exposure and noise identical to the first matched experiment."""
    out = image.copy()
    for sl, rng in [(slice(0, 2), lights), (slice(2, None), side)]:
        x = image[sl]
        change = rng.uniform(0.75, 1.25, (len(x), 1, 1, 1))
        out[sl] = np.clip(x * change + rng.normal(0, 6, x.shape), 0, 255).astype(np.uint8)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--models", type=Path, default=Path("examples/zurich/large"))
    p.add_argument("--refine", type=Path, default=Path("examples/zurich/scan"))
    p.add_argument("--encoder", type=Path)
    p.add_argument("--mesh", action="store_true")
    p.add_argument("--reserve", action="store_true")
    p.add_argument("--no-rotate", action="store_true")
    p.add_argument("--seed", type=int, default=6842)
    p.add_argument("--clips", type=int, default=16)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda", "onnx"])
    p.add_argument("--memory-gib", type=float, default=3.0)
    p.add_argument("--out", type=Path, default=Path("runs/context.json"))
    args = p.parse_args()
    if args.reserve and (args.clips != 16 or args.seed != 6842):
        p.error("the reserve check uses the registered clip count and seed")
    device = args.device
    if device != "onnx":
        from bevflight.vision.runtime import setup, used_mib

        device = setup(device, memory_gib=args.memory_gib)
    net = ContextNetworks(
        args.models, device, args.encoder, args.refine, surround=True, rotate=not args.no_rotate
    )
    tiles = RESERVE if args.reserve else HELD
    rng, light, aux = (np.random.default_rng(args.seed + k) for k in range(3))
    totals = {k: Readouts() for k in ("clean", "perturbed")}
    by_tile = {}
    peak = 0
    for j, tile in enumerate(tiles):
        local = {k: Readouts() for k in totals}
        scene = (load_mesh_tile if args.mesh else load_tile)(args.root, tile)
        for i in range(args.clips):
            histories = {k: (History(1), History(5)) for k in totals}
            for t, state in enumerate(pose(scene, rng, frames=5)):
                seed = args.seed + 5 * (j * args.clips + i) + t
                rgb, depth, label, x, y, returns = capture(scene, state, seed, surround=True)
                for k, observation in (("clean", rgb), ("perturbed", jitter(rgb, light, aux))):
                    sample, image, metric = net.infer(
                        scene.grid, state, observation, anchors(depth), x, y, returns
                    )
                    a, b = (
                        net.correct(scene.grid, state, h.add(t, sample), h) for h in histories[k]
                    )
                    for table in (local, totals):
                        table[k].measure(scene, a, b, image, label, metric, depth, net)
                if device != "onnx":
                    peak = max(peak, used_mib(device))
        by_tile[tile] = {k: v.report() for k, v in local.items()}
        print(tile, "complete", peak, "MiB sampled", flush=True)
    out = dict(
        seed=args.seed,
        clips_per_tile=args.clips,
        pairs_per_condition=len(tiles) * args.clips * 5,
        cameras=5,
        mesh=args.mesh,
        device=device,
        rotate=net.rotate,
        temporal_residual=net.temporal,
        sampled_driver_mib=peak,
        by_tile=by_tile,
        **{k: v.report() for k, v in totals.items()},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")
    for k in totals:
        a = out[k]
        print(
            k,
            *(
                round(v, 5)
                for v in (
                    a["before_feedback_miou_excl_sky"],
                    a["image_miou_excl_sky"],
                    a["five"]["miou"],
                    a["image_absrel"],
                    a["five"]["mae_m"],
                )
            ),
        )


if __name__ == "__main__":
    main()
