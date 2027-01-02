"""One word changes a turn. Replay the same dual-camera input through two noun filters."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from air_io import Source
from air_pairs import KIT, order_path, read, unpack
from build_rig import DOC, packed, record_layers, validate
from pair_boxes import WORDS
from transfer_paired import pick
from water_shutters import PANELS, order

from bevflight.model import Grid, Land
from bevflight.report import dumps
from bevflight.vision.paired_cues import fuse
from bevflight.vision.rig_pair import CROPS, CausalRig, basis, full_rig
from bevflight.vision.square_head import load
from bevflight.vision.urban import Networks
from bevflight.water import TYPES, WaterOrder
from bevflight.zurich import INDEX

TITLE = "Zurich-One-Word.html"
CASE = "lake-02"
PANEL = "first"
SIDES = ("foil", "asked")


def extract(storage, probes=False):
    folder = order_path(storage, "water-" + PANEL)
    requests = read(PANELS[PANEL])[CASE]
    spec = order(requests)

    def trace(s):
        path = folder / "flights/word" / (CASE + "-" + s + ".gz")
        if probes:
            path = storage / ("word-probe-" + CASE + "-" + s + ".gz")
        return json.loads(gzip.decompress(path.read_bytes()))

    flights = {k: trace(k) for k in SIDES}
    tracks = [np.array(q["track"]) for q in flights.values()]
    if (
        not np.array_equal(tracks[0][:181], tracks[1][:181])
        or flights["asked"]["rgb"] != flights["foil"]["rgb"][:19]
    ):
        raise ValueError("changed approach")
    model = Networks(KIT / "compact")
    head = load(KIT / "paired" / pick()[1] / "head.onnx")
    source = Source(folder, CASE, spec)
    g = Grid(**source.index["grid"])
    tracker = CausalRig(model, g)
    frames = {s: [] for s in SIDES}
    keep = {s: [] for s in SIDES}
    for step in source.index["frames"]:
        t = step["t"]
        if t > 23:
            break
        pose = unpack(step["pose"])
        packet = source(pose, t)
        boxes = source.predict(packet.rgb)
        raw = tracker.update(pose, t, packet)
        if t < 13:
            continue
        image = head(g, pose, packet, raw).image
        cameras = full_rig(pose)
        with np.load(folder / "reference" / CASE / step["shutter"]) as ref:
            layers = record_layers(image, packet, ref)
            for side in SIDES:
                data = flights[side]
                event = next((q for q in data["evidence"] if q["time"] == t), None)
                if not event:
                    continue
                obs = event["observations"]
                keep[side].append(event)
                point, body = fuse(keep[side], pose)
                validate(pose, obs, image, raw, boxes, ref, Land.WATER)
                for o in obs:
                    audit = next(
                        q
                        for q in data["subtypes"]
                        if q["time"] == t
                        and q["camera"] == o["camera"]
                        and [q["u"], q["v"]] == o["pixel"]
                    )
                    o["subtype"] = TYPES[audit["subtype"] - 1] if audit["subtype"] > 0 else None
                    if o["subtype"] != "lake" or abs(o["error_m"] - audit["error_m"]) > 0.0001:
                        raise ValueError("unexpected first surface")
                frames[side].append(
                    dict(
                        t=t,
                        observations=obs,
                        pos=pose.position,
                        axes=basis(pose).tolist(),
                        optics=[c.rotation.tolist() for c in cameras],
                        focal=cameras[0].focal,
                        detections=[source.boxes[int(t)][c] for c in CROPS],
                        body=np.round(body, 5),
                        point=np.round(point, 5),
                        votes=len(keep[side]),
                        instant=pose.velocity,
                        sha=step["rgb"],
                        **layers,
                    )
                )
    out = {}
    for s in SIDES:
        req = WaterOrder.from_json(requests[s])
        group = frames[s]
        samples = [q for f in group for q in f["observations"]]
        boxes = [q for q in samples if q["box_weight"] >= 0.015]
        if (
            len(boxes) != 1
            or len(group) != 6
            or len(samples) != (9 if s == "foil" else 7)
            or boxes[0]["word"] != ("swimming pool" if s == "foil" else "lake")
        ):
            raise ValueError("changed noun proof")
        key = "ask-" + req.kind + "/word/" + CASE
        out[key] = packed(
            dict(
                key=key,
                target=int(INDEX[Land.WATER]),
                target_id=int(Land.WATER),
                noun=req.kind,
                grid=source.index["grid"],
                tile=spec["tile"],
                speed=spec["speed"],
                words=WORDS,
                photo="©swisstopo",
                noise=req.request.perturb,
                command=[
                    req.describe("zh"),
                    req.describe("en").replace("a pool", "a swimming pool"),
                ],
                samples=len(samples),
                mean_error=float(np.mean([q["error_m"] for q in samples])),
                evaluated=len(samples),
                cell=keep[s][-1]["cell"],
                frames=group,
            )
        )
        print(
            s,
            req.kind,
            req.describe("zh"),
            req.describe("en"),
            len(samples),
            boxes[0]["conf"],
            len(out[key]),
        )
    return out


def main(a):
    values = extract(a.storage, a.probes)
    web = "const SEQUENCES=" + dumps(values, compact=True) + ";\n"
    html = (
        (DOC / "rig.html")
        .read_text()
        .replace("rig-data.js", "lake-data.js")
        .replace("机载双视角定位", "改一个词，为什么会误转")
        .replace("02 / ONBOARD VISION　·　YOLO-WORLD", "03 / ONE WORD　·　YOLO-WORLD")
    )
    for f, raw in [("lake-data.js", web), ("lake.html", html)]:
        dest = DOC / f
        if a.check:
            if dest.read_text() != raw:
                raise ValueError("different release data")
        else:
            dest.write_text(raw)
    if a.standalone:
        for k in ("lab", "rig"):
            html = html.replace(
                f'<link rel="stylesheet" href="{k}.css">',
                "<style>" + (DOC / (k + ".css")).read_text() + "</style>",
            )
        for k, v in (("lake-data.js", web), ("rig.js", (DOC / "rig.js").read_text())):
            html = html.replace(f'<script src="{k}"></script>', "<script>" + v + "</script>")
        html = html.replace(
            'href="index.html"', 'href="https://juliusju572.github.io/bev-flight/index.html"'
        )
        path = a.standalone / TITLE
        if a.check:
            if html != path.read_text():
                raise ValueError("offline counterpart differs")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--standalone", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--probes",
        action="store_true",
        help="Read the exact-word pilot before the full panel finishes",
    )
    main(p.parse_args())
