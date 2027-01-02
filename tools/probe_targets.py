"""Generate a matched, unlabelled RGB probe for CLIP and YOLO-World.

Twenty equally spaced poses per survey, before closed-loop decisions. Each
adapter can be run in its own environment. The viewer is built from the logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from bevflight.gallery import GALLERY
from bevflight.model import FlightState
from bevflight.vision.camera import render, rig
from bevflight.vision.grounding import CLIP_SHA, TAGS, TEMPLATES, ClipRanker, verify
from bevflight.zurich_flights import scenario

SURVEYS = ("zurich", "stadium", "negative", "missing", "empty")
YOLO_SHA = "b614d33aa35b8e61d988041ff6939dfb3ed627af88ccaf643e4cdb822eb41d71"
WORDS = (
    "tennis court",
    "clay tennis court",
    "tennis courts",
    "running track",
    "athletics stadium",
    "stadium",
    "oval running track",
    "soccer field",
    "football pitch",
    "trees",
    "river",
    "building",
)


def frames(root):
    for name in SURVEYS:
        route = GALLERY[name]
        world = scenario(root, name, viewer=False, route=route)
        for i, p in enumerate(np.linspace(route.start, route.end, 20)):
            state = FlightState(tuple(p), yaw=world.initial.yaw)
            camera = rig(state, 384, 256)[1]
            image = render(world, camera)
            rgb = np.rint(image.rgb * 255).astype(np.uint8)
            yield f"{name}-{i:02d}", rgb, p.round(5).tolist(), state.yaw


def world_predictor(path):
    verify(path, YOLO_SHA)
    from ultralytics import YOLOWorld

    model = YOLOWorld(str(path))
    model.set_classes(list(WORDS))

    def predict(rgb):
        obj = model.predict(
            Image.fromarray(rgb),
            conf=0.02,
            iou=0.5,
            device="cpu",
            imgsz=512,
            verbose=False,
            max_det=60,
        )[0].boxes
        return [
            [int(k), round(float(c), 5), *[round(float(v), 2) for v in box]]
            for k, c, box in zip(
                obj.cls.tolist(), obj.conf.tolist(), obj.xyxy.tolist(), strict=True
            )
        ]

    return predict


def measure(a):
    from bevflight.vision.runtime import setup

    setup("cpu", threads=1)
    clip = a.method == "clip"
    detect = ClipRanker(a.checkpoint) if clip else world_predictor(a.checkpoint)
    data = dict(
        method=a.method,
        checkpoint_sha256=CLIP_SHA if clip else YOLO_SHA,
        prompts=TAGS if clip else WORDS,
        templates=TEMPLATES if clip else None,
        size=[384, 256],
        minimum_box_score=None if clip else 0.02,
        frames={},
    )
    for name, rgb, pose, yaw in frames(a.root):
        obs = dict(position=pose, yaw=yaw, rgb_sha256=hashlib.sha256(rgb).hexdigest())
        if clip:
            p = detect(rgb.astype(np.float32) / 255)
            obs["prob"] = [round(float(x), 7) for x in p]
        else:
            obs["boxes"] = detect(rgb)
        data["frames"][name] = obs
    a.reports.mkdir(parents=True, exist_ok=True)
    (a.reports / f"probe-{a.method}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def package(a):
    clip, world = [
        json.loads((a.reports / f"probe-{m}.json").read_text()) for m in ("clip", "world")
    ]
    gallery = a.docs / "targets"
    gallery.mkdir(parents=True, exist_ok=True)
    pairs = {}
    summary = {}
    sheets = {}
    for name, rgb, pose, yaw in frames(a.root):
        c = clip["frames"][name]
        b = world["frames"][name]
        if (
            c["position"] != pose
            or b["position"] != pose
            or c["yaw"] != b["yaw"]
            or c["yaw"] != yaw
            or c["rgb_sha256"] != b["rgb_sha256"]
            or hashlib.sha256(rgb).hexdigest() != c["rgb_sha256"]
        ):
            raise ValueError("RGB or camera mismatch for " + name)
        key, num = name.rsplit("-", 1)
        n = int(num)
        if n == 0:
            sheets[key] = Image.new("RGB", (384 * 4, 256 * 5))
            summary[key] = dict(
                frames=0,
                clay_top=0,
                stadium_top=0,
                clay_gate=0,
                stadium_gate=0,
                court_track_boxes=0,
            )
        d = summary[key]
        sheets[key].paste(Image.fromarray(rgb), ((n % 4) * 384, (n // 4) * 256))
        d["frames"] += 1
        best = int(np.argmax(c["prob"]))
        for i, kind in enumerate(("clay", "stadium")):
            d[kind + "_top"] += int(best == i)
            d[kind + "_gate"] += int(best == i and c["prob"][i] >= 0.35)
        d["court_track_boxes"] += sum(r[0] < 7 for r in b["boxes"])
        pairs[name] = dict(xyz=pose, p=c["prob"], boxes=b["boxes"])
    if len(pairs) != 100 or len(clip["frames"]) != 100 or len(world["frames"]) != 100:
        raise ValueError("incomplete paired survey set")
    for key, sheet in sheets.items():
        sheet.save(gallery / (key + ".jpg"), quality=93, subsampling=0, optimize=True)
    data = dict(keys=SURVEYS, rows=pairs, tags=TAGS, words=WORDS, summary=summary)
    (gallery / "views.js").write_text(
        "window.targetProbe=" + json.dumps(data, separators=(",", ":")) + "\n"
    )
    (a.reports / "probe-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--method", choices=("clip", "world", "pack"), required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--reports", type=Path, default=Path("runs/probe"))
    p.add_argument("--docs", type=Path, default=Path("runs/probe"))
    a = p.parse_args()
    if a.method == "pack":
        package(a)
    elif not a.checkpoint:
        p.error("provide a local checkpoint")
    else:
        measure(a)


if __name__ == "__main__":
    main()
