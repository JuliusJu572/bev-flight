"""Numerical portability test. Render the same RGB, ranges and labels on every run.

All five camera streams are rendered, even for Lite, to fix the two shared
streams and random number order. Each pose contributes one clean and one
perturbed observation. Reference labels are touched only by the evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate_context import jitter
from evaluate_urban import Matched

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.urban import History
from bevflight.vision.urban_features import anchors
from bevflight.zurich import HELD, capture, pose
from bevflight.zurich_cli import load_profile, options

CLIPS = 4
SEED = 17412
TASKS = ("clean", "perturbed")


def measure(a):
    model = load_profile(a)
    marker = hashlib.sha256()
    outputs = hashlib.sha256()
    poses = 0
    rng, light, aux = (np.random.default_rng(SEED + i) for i in range(3))
    groups = {k: Matched() for k in TASKS}
    by_tile = {}
    for tile in HELD:
        local = {k: Matched() for k in TASKS}
        scene = load_mesh_tile(a.root, tile)
        for _ in range(a.clips):
            histories = {k: (History(1), History(5)) for k in TASKS}
            for t, s in enumerate(pose(scene, rng, frames=5)):
                rgb, depth, label, x, y, returns = capture(scene, s, SEED + poses, surround=True)
                poses += 1
                noisy = jitter(rgb, light, aux)
                for b in (rgb, noisy, depth, label, x, y, returns):
                    marker.update(b.tobytes())
                for k, images in zip(TASKS, (rgb, noisy), strict=True):
                    n = 5 if model.surround else 2
                    obs, p, d = model.infer(
                        scene.grid, s, images[:n], anchors(depth[:n]), x, y, returns
                    )
                    one, five = (
                        model.correct(scene.grid, s, h.add(t, obs), h) for h in histories[k]
                    )
                    for subset in (groups, local):
                        subset[k].add(scene, one, five, p[:2], label[:2], d[:2], depth[:2])
                    for b in (p, d, five.probs, five.mean, five.ceiling):
                        outputs.update(b.tobytes())
        by_tile[tile] = {
            k: dict(
                image_iou=q["image_miou_excl_sky"],
                miou=q["five"]["miou"],
                mae_m=q["five"]["mae_m"],
                depth=q["image_absrel"],
            )
            for k, v in local.items()
            if (q := v.report())
        }
        print(tile, poses, "poses", flush=True)
    return dict(
        profile=a.profile,
        backend=model.device,
        pack=a.deploy.name if a.deploy else None,
        half=a.half,
        coreml=a.coreml,
        seed=SEED,
        clips_per_tile=a.clips,
        fusion_sha256=hashlib.sha256(a.fusion.read_bytes()).hexdigest() if a.fusion else None,
        poses=poses,
        cameras=5 if model.surround else 2,
        inputs_sha256=marker.hexdigest(),
        outputs_sha256=outputs.hexdigest(),
        tiles=by_tile,
        **{k: obj.report() for k, obj in groups.items()},
    )


def compare(root):
    cases = {p.stem: json.loads(p.read_text()) for p in sorted(root.glob("*.json"))}
    if not cases:
        raise ValueError("run accuracy experiments first")
    anchor = cases["lite-reference"]
    rows = {}
    for name, q in cases.items():
        if not (
            q["inputs_sha256"] == anchor["inputs_sha256"]
            and q["seed"] == SEED
            and q["poses"] == len(HELD) * CLIPS * 5
            and q["clips_per_tile"] == CLIPS
            and list(q["tiles"]) == list(HELD)
        ):
            raise ValueError(f"unpaired observations {name}")
        ref = cases[q["profile"] + "-reference"]
        row = {
            "profile": q["profile"],
            "equal_digest": ref["outputs_sha256"] == q["outputs_sha256"],
        }
        ok = True
        for group in TASKS:
            a, b = ref[group], q[group]
            dx = b["five"]["miou"] - a["five"]["miou"]
            di = b["image_miou_excl_sky"] - a["image_miou_excl_sky"]
            dm = b["five"]["mae_m"] - a["five"]["mae_m"]
            dd = b["image_absrel"] - a["image_absrel"]
            ok &= (
                dx >= -0.01
                and di >= -0.01
                and dm <= 0.02
                and dd <= 0.005
                and b["five"]["ceiling_below_surface"] == 0
            )
            row[group] = dict(
                bev=b["five"]["miou"],
                image=b["image_miou_excl_sky"],
                mae_m=b["five"]["mae_m"],
                depth_absrel=b["image_absrel"],
                ceiling_violations=b["five"]["ceiling_below_surface"],
                delta_bev_pp=100 * dx,
                delta_image_pp=100 * di,
                delta_mae_m=dm,
                delta_absrel=dd,
            )
        row["within_tolerance"] = bool(ok)
        rows[name] = row
    return dict(poses=anchor["poses"], inputs_sha256=anchor["inputs_sha256"], rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--compare", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips", type=int, default=CLIPS)
    a = p.parse_args()
    if a.clips < 1:
        p.error("need at least one clip")
    data = compare(a.compare) if a.compare else measure(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if a.compare:
        for name, r in data["rows"].items():
            print(
                name,
                r["within_tolerance"],
                round(r["clean"]["delta_bev_pp"], 3),
                round(r["perturbed"]["delta_bev_pp"], 3),
            )
    else:
        for k in TASKS:
            d = data[k]
            print(
                k,
                round(d["image_miou_excl_sky"], 5),
                round(d["five"]["miou"], 5),
                round(d["five"]["mae_m"], 4),
                round(d["image_absrel"], 5),
            )


if __name__ == "__main__":
    main()
