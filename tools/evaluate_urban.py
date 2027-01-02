"""Matched-pose single vs multi-frame evaluation on held-out Zürich geodata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bevflight.model import Land
from bevflight.vision.urban import History, Networks
from bevflight.vision.urban_features import anchors
from bevflight.zurich import BLIND, HELD, IDS, INDEX, capture, load_tile, pose


class Score:
    def __init__(self):
        self.cm = np.zeros((6, 6), np.int64)
        self.brier = self.nll = self.short = self.margin = 0.0
        self.errors = []

    def add(self, scene, out, keep):
        ids = out.cells[keep]
        truth = INDEX[scene.semantic.flat[ids]]
        actual = scene.top.flat[ids]
        p = out.probs[keep]
        np.add.at(self.cm, (truth, p.argmax(1)), 1)
        self.brier += np.square(p - np.eye(6)[truth]).sum()
        self.nll -= float(
            np.log(p[np.arange(len(truth)), truth].clip(1e-8, 1)).sum(dtype=np.float64)
        )
        self.short += np.sum(out.ceiling[keep] + 1e-5 < actual)
        self.margin += np.sum(out.ceiling[keep] - actual)
        self.errors.append(abs(out.mean[keep] - actual))

    def report(self):
        total = int(self.cm.sum())
        err = np.concatenate(self.errors)
        iou = class_iou(self.cm)
        return dict(
            cell_updates=total,
            accuracy=np.trace(self.cm) / total,
            miou=float(np.nanmean(iou)),
            iou={
                Land(k).name: float(val) if np.isfinite(val) else None
                for k, val in zip(IDS, iou, strict=True)
            },
            brier=self.brier / total,
            nll=self.nll / total,
            mae_m=float(err.mean()),
            p95_m=float(np.quantile(err, 0.95)),
            ceiling_below_surface=int(self.short),
            mean_buffer_m=self.margin / total,
            confusion=self.cm.tolist(),
        )


def class_iou(cm):
    den = cm.sum(1) + cm.sum(0) - np.diag(cm)
    return np.divide(np.diag(cm), den, out=np.full(len(cm), np.nan), where=den > 0)


class Matched:
    def __init__(self):
        self.scores = {k: Score() for k in ["one", "five", "one_repeated", "five_repeated"]}
        self.pixel_cm = np.zeros((7, 7), np.int64)
        self.absrel = 0.0
        self.pixels = 0

    def add(self, scene, one, many, image_p, label, depth, truth):
        for key, out in (("one", one), ("five", many)):
            self.scores[key].add(scene, out, slice(None))
            self.scores[key + "_repeated"].add(scene, out, many.count > 1)
        np.add.at(self.pixel_cm, (label.ravel(), image_p.argmax(1).ravel()), 1)
        mask = truth > 0
        self.absrel += np.sum(abs(depth[mask] - truth[mask]) / truth[mask], dtype=float)
        self.pixels += int(mask.sum())

    def report(self):
        return {
            "image_miou_excl_sky": float(np.nanmean(class_iou(self.pixel_cm)[:6])),
            "image_absrel": self.absrel / self.pixels,
            **{k: s.report() for k, s in self.scores.items()},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("examples/zurich"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--refine", type=Path)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--high", action="store_true", help="separate upper-altitude stress test")
    parser.add_argument("--surround", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/urban-matched.json"))
    parser.add_argument("--seed", type=int, default=6842)
    parser.add_argument("--clips", type=int, default=16, help="five-view clips per tile")
    parser.add_argument("--device", choices=("onnx", "cpu", "mps", "cuda", "auto"), default="onnx")
    parser.add_argument("--memory-gib", type=float, default=3.0)
    args = parser.parse_args()
    device = args.device
    if device != "onnx":
        from bevflight.vision.runtime import setup, used_mib

        device = setup(device, memory_gib=args.memory_gib)
    net = Networks(
        args.models or args.root, device, args.encoder, args.refine, surround=args.surround
    )
    tiles = BLIND if args.blind else HELD
    rng = np.random.default_rng(args.seed)
    lighting = np.random.default_rng(args.seed + 1)
    auxiliary = np.random.default_rng(args.seed + 2)
    total = {"clean": Matched(), "perturbed": Matched()}
    details = {}
    peak = 0
    for j, tile in enumerate(tiles):
        scene = load_tile(args.root, tile)
        local = {k: Matched() for k in total}
        for i in range(args.clips):
            histories = {k: (History(1), History(5)) for k in total}
            for t, state in enumerate(
                pose(scene, rng, frames=5, heights=(100, 125, 145, 165) if args.high else None)
            ):
                seed = args.seed + 5 * (j * args.clips + i) + t
                rgb, d, y, xs, ys, returns = capture(scene, state, seed, surround=args.surround)
                for key, (one, many) in histories.items():
                    image = rgb
                    if key == "perturbed":
                        scale = lighting.uniform(0.75, 1.25, (2, 1, 1, 1))
                        image = rgb.copy()
                        image[:2] = np.clip(
                            rgb[:2] * scale + lighting.normal(0, 6, rgb[:2].shape), 0, 255
                        ).astype(np.uint8)
                        if args.surround:
                            image[2:] = np.clip(
                                rgb[2:] * auxiliary.uniform(0.75, 1.25, (3, 1, 1, 1))
                                + auxiliary.normal(0, 6, rgb[2:].shape),
                                0,
                                255,
                            ).astype(np.uint8)
                    sample, p, depth = net.infer(
                        scene.grid, state, image, anchors(d), xs, ys, returns
                    )
                    a = net.correct(scene.grid, state, one.add(t, sample), one)
                    b = net.correct(scene.grid, state, many.add(t, sample), many)
                    for group in (total, local):
                        group[key].add(scene, a, b, p[:2], y[:2], depth[:2], d[:2])
                if device != "onnx":
                    peak = max(peak, used_mib(device))
        details[tile] = {k: v.report() for k, v in local.items()}
        print(
            tile,
            [(k, round(details[tile]["clean"][k]["miou"], 4)) for k in ["one", "five"]],
            flush=True,
        )
    result = {
        "seed": args.seed,
        "high": args.high,
        "temporal_residual": net.temporal,
        "cameras": 5 if args.surround else 2,
        "clips_per_tile": args.clips,
        "pairs_per_condition": len(tiles) * args.clips * 5,
        "device": device,
        "sampled_driver_mib": peak,
        "by_tile": details,
        **{k: v.report() for k, v in total.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    for key in total:
        for name in ("one", "five"):
            print(
                key,
                name,
                {
                    k: round(v, 4)
                    for k, v in result[key][name].items()
                    if isinstance(v, (float, int))
                },
            )


if __name__ == "__main__":
    main()
