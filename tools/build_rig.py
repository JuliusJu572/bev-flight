"""Publish synchronized on-board pixels, their body-frame lifts and 3-D evidence.

Reference depth appears only in a separately labelled audit layer. These
views explain individual associations. They do not estimate a success rate.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from air_io import Source
from air_pairs import KIT, ROOT, Request, order_path, plans, read, unpack
from pair_boxes import WORDS
from PIL import Image

from bevflight.model import Grid
from bevflight.report import dumps
from bevflight.vision.paired_cues import EYES, fuse
from bevflight.vision.rig_pair import CROPS, CausalRig, basis, body_lift, full_rig, to_world
from bevflight.vision.square_head import load
from bevflight.vision.urban import Networks
from bevflight.zurich import INDEX

DOC = ROOT / "docs"
TITLE = "Zurich-Onboard-Rig.html"
BASE = (
    "compact/pair/building-01",
    "ranked-range/hybrid/building-01",
    "compact/pair/building-06",
    "range/hybrid/building-06",
    "ranked-range/hybrid/building-06",
    "compact/hybrid/tree-08",
    "ranked-range/hybrid/tree-08",
    "ranked-range/hybrid/road-08",
    "ranked-range/hybrid/road-02",
    "ranked-range/hybrid/water-07",
    "compact/hybrid/absent-01",
)


def b64(b):
    return base64.b64encode(b).decode("ascii")


def pack16(a):
    return b64(np.asarray(a, dtype="<i2").tobytes())


def picture(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "WEBP", quality=90, method=4)
    return "data:image/webp;base64," + b64(buf.getvalue())


def record_layers(image, packet, ground):
    obs = image.columns
    if obs.cells.max(initial=0) >= 65536:
        raise ValueError("expected 5 m cells on a single tile")
    kind = obs.probs.argmax(1)
    confidence = obs.probs.max(1)
    cols = np.column_stack(
        [
            obs.cells,
            np.rint(obs.mean * 10),
            np.rint(obs.ground * 10),
            kind + 8 * obs.count + 64 * np.rint(confidence * 100),
        ]
    )
    seen = (image.probability.argmax(1) != 6) & (image.depth > 0)
    z = np.where(seen, image.depth, 0)
    codes = np.stack(
        [
            np.rint(z * 100),
            np.rint(ground["z"] * 100),
            image.probability.argmax(1),
            INDEX[ground["kind"]],
        ],
        axis=-1,
    )
    if codes.max() > 32767 or codes.min() < 0:
        raise ValueError("camera outside export range")
    return dict(
        columns=pack16(cols), rays=pack16(codes), photos=[picture(im) for im in packet.rgb]
    )


def validate(state, evidence, image, raw, boxes, reference, cue):
    cams = full_rig(state)
    for o in evidence:
        c = CROPS.index(o["camera"])
        x, y = o["pixel"]
        if x % 5 != 2 or y % 5 != 2:
            raise ValueError("wrong pixel centres")
        u, v = x // 5, y // 5
        d = image.depth[c, v, u]
        cam = cams[c]
        if abs(float(d) - o["optical_z"]) > 1.0e-4:
            raise ValueError("pixel depth changed")
        body = body_lift(state, cam, [x, y], d)
        world = to_world(state, body)
        if not np.allclose(o["body"], body, rtol=0, atol=1.0e-4) or not np.allclose(
            o["world"], world, rtol=0, atol=1.0e-4
        ):
            raise ValueError("body transform changed")
        if o["box_index"] >= 0:
            b = boxes[c][o["box_index"]]
            i, j, r, t = b.xyxy
            if not (
                b.word == o["word"]
                and b.kind == cue
                and b.score == o["conf"]
                and i <= x <= r
                and j <= y <= t
            ):
                raise ValueError("missing source box")
        gt = reference["z"][c, v, u]
        o["reference_depth"] = float(gt)
        o["reference_class"] = int(INDEX[reference["kind"][c, v, u]]) if gt > 0 else 6
        o["reference_point"] = cam.unproject([x, y], gt).tolist() if gt > 0 else None
        o["error_m"] = float(np.linalg.norm(o["reference_point"] - world)) if gt > 0 else None
        o["anchor"] = bool(u % 8 == 4 and v % 8 == 4)
        o["original_depth"] = float(raw.depth[c, v, u])


def extract(folder, case, net, specs, head=None):
    label, mode, name = case.split("/")
    key = "development_" + name
    spec = specs[key]
    req = Request.from_json(spec)
    file = folder / ("preview-" + label) / (key + "-" + mode + ".json")
    summary = read(file)
    proof = summary["proof"]
    result = summary["candidate"]
    if not proof or len(proof) < 3:
        raise ValueError("a confirmed cue is required")
    # The original pair/hybrid variants happened to pick the same points on
    # the two building clips. Verify this before using either for comparison.
    if label == "compact" and mode == "pair" and name in ("building-01", "building-06"):
        other = read(file.with_name(key + "-hybrid.json"))
        if other["proof"] != proof or other["candidate"] != result:
            raise ValueError("comparison changed")
    source = Source(folder, key, spec)
    g = Grid(**source.index["grid"])
    tracker = CausalRig(net, g, EYES.get(mode, (0, 1)))
    frames = []
    used = []
    for step in source.index["frames"]:
        s = unpack(step["pose"])
        t = step["t"]
        packet = source(s, t)
        boxes = source.predict(packet.rgb)
        raw = tracker.update(s, t, packet)
        image = head(g, s, packet, raw).image if head is not None else raw
        if t < proof[0]["time"]:
            continue
        if t > proof[-1]["time"]:
            break
        row = next((r for r in proof if r["time"] == t), None)
        obs = [] if row is None else row["observations"]
        if row is not None:
            used.append(row)
        point, body = fuse(used, s)
        with np.load(folder / "reference" / key / step["shutter"]) as ref:
            validate(s, obs, image, raw, boxes, ref, req.order.cue)
            layers = record_layers(image, packet, ref)
        cameras = full_rig(s)
        frames.append(
            dict(
                t=t,
                observations=obs,
                pos=s.position,
                axes=basis(s).tolist(),
                optics=[cam.rotation.tolist() for cam in cameras],
                focal=cameras[0].focal,
                detections=[source.boxes[int(t)][c] for c in CROPS],
                body=np.round(body, 5),
                point=np.round(point, 5),
                votes=len(used),
                instant=s.velocity,
                sha=step["rgb"],
                **layers,
            )
        )
    if max(abs(body - np.asarray(result["body"]))) > 1.0e-5:
        raise ValueError("changed last observation")
    samples = [o for r in frames for o in r["observations"]]
    errors = [o["error_m"] for o in samples if o["error_m"] is not None]
    launch = req.order.describe("zh")
    return dict(
        key=case,
        target=int(INDEX[req.order.cue]),
        target_id=int(req.order.cue),
        grid=source.index["grid"],
        tile=spec["tile"],
        speed=spec["speed"],
        words=WORDS,
        photo="©swisstopo",
        noise=req.perturb,
        command=[launch, req.order.describe("en")],
        samples=len(samples),
        mean_error=float(np.mean(errors)) if errors else None,
        evaluated=len(errors),
        cell=result["cell"],
        frames=frames,
    )


def packed(value):
    return b64(gzip.compress(dumps(value, compact=True).encode(), compresslevel=7, mtime=0))


def standalone(out, values):
    html = (DOC / "rig.html").read_text()
    for k in ("lab", "rig"):
        html = html.replace(
            f'<link rel="stylesheet" href="{k}.css">',
            "<style>" + (DOC / (k + ".css")).read_text() + "</style>",
        )
    data = "const SEQUENCES=" + dumps(values, compact=True)
    html = html.replace('<script src="rig-data.js"></script>', "<script>" + data + "</script>")
    html = html.replace(
        '<script src="rig.js"></script>', "<script>" + (DOC / "rig.js").read_text() + "</script>"
    )
    html = html.replace('href="index.html"', 'href="https://juliusju572.github.io/bev-flight/"')
    html = html.replace(
        'href="en.html"', 'href="https://juliusju572.github.io/bev-flight/en.html"'
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / TITLE).write_text(html)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--standalone", type=Path)
    p.add_argument("--cases", nargs="+", default=BASE)
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    folder = order_path(a.storage, "pilot")
    cache = folder / "replay"
    cache.mkdir(parents=True, exist_ok=True)
    specs = plans("pilot")
    net = Networks(KIT / "compact")
    values = {}
    for case in a.cases:
        label = case.split("/")[0]
        f = cache / (case.replace("/", "-") + ".gz.txt")
        if not a.reuse or not f.is_file():
            head = (
                None
                if label == "compact"
                else load(KIT / "paired" / label.removeprefix("ranked-") / "head.onnx")
            )
            value = packed(extract(folder, case, net, specs, head))
            if a.check:
                if value != f.read_text():
                    raise ValueError("changed report")
            else:
                f.write_text(value)
        values[case] = f.read_text()
        v = json.loads(gzip.decompress(base64.b64decode(values[case])))
        print(
            case,
            len(v["frames"]),
            v["samples"],
            v["mean_error"],
            len(values[case]),
            hashlib.sha256(values[case].encode()).hexdigest()[:12],
            flush=True,
        )
    if a.data_only:
        return
    if a.standalone and not a.check:
        standalone(a.standalone, values)
    web = "const SEQUENCES=" + dumps(values, compact=True) + ";\n"
    if a.check:
        if (DOC / "rig-data.js").read_text() != web:
            raise ValueError("different web data")
    else:
        (DOC / "rig-data.js").write_text(web)


if __name__ == "__main__":
    main()
