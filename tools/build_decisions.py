"""Inspect the camera prefix, decisions and complete controls for seven transfer commands.

This is an exhibit, not a sample for estimating prevalence. It compares every
registered or exploratory arm available for the selected launches. The replay
uses offline labels only to audit the evidence once the flight has ended.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from air_io import Source
from air_pairs import OUT, ROOT, read, unpack
from pair_boxes import VOCAB, WORDS
from pair_flights import verify
from PIL import Image

from bevflight.vision.rig_pair import CROPS, body_lift, full_rig, to_body, to_world

ASSETS = ROOT / "tools/decisions"
PRIMARY = "adaptive-hybrid"
ARMS = {
    "flights": [
        PRIMARY,
        "adaptive-pair",
        "adaptive-dense",
        "one-hybrid",
        "five-hybrid",
        "compact-pair",
        "range-pair",
        "range-hybrid",
        "square-pupil-pair",
        "square-pupil-hybrid",
        *["ranked-square-pupil-" + name for name in ("front", "down", "pair", "dense", "hybrid")],
    ],
    "optics": [
        "small-hybrid",
        "registered-small-hybrid",
        "registered-pupil-hybrid",
        "patrol-small-hybrid",
        "patrol-pupil-hybrid",
    ],
    "reobserve": ["reobserve-patrol", "reobserve-context"],
}
SHOW = {
    "new_absent-01": ("compact-pair", PRIMARY),
    "new_water-01": ("reobserve-context", PRIMARY),
    "new_sequence-02": (PRIMARY, "ranked-square-pupil-down"),
    "new_road-04": (PRIMARY, "ranked-square-pupil-front"),
    "new_four_turns-03": (PRIMARY, "adaptive-pair"),
    "new_building-04": (PRIMARY, "adaptive-dense"),
    "new_tree-04": (PRIMARY, "compact-pair"),
}


def picture(rgb):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "WEBP", quality=91, method=4)
    return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def simple(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )


def close(a, b):
    if not np.allclose(a, b, atol=1.0e-5, rtol=0):
        raise ValueError("inconsistent ray geometry")


def read_arm(src, folder, arm, key, spec, index, boxes, refs):
    path = src / folder / arm / key
    blob = read(path.with_suffix(".json"))
    row = blob.get("row", blob)
    trace = path.with_suffix(".gz")
    verify(row, key, spec, SimpleNamespace(mode=row["mode"], design=row["design"]), trace)
    data = json.loads(gzip.decompress(trace.read_bytes()))
    frames = index["frames"]
    n = row["frames"]
    if (
        not n
        or data["rgb"] != [step["rgb"] for step in frames[:n]]
        or [s["t"] for s in data["guard"]] != [s["t"] for s in frames[:n]]
    ):
        raise ValueError("detector prefix mismatch")
    legs = row["legs"]
    point = legs[0]["landmark"] if legs else None
    rays = []
    checks = iter(data["measurements"])
    for batch in data["evidence"]:
        t = int(batch["time"])
        state = unpack(frames[t]["pose"])
        if t >= n or point is None or batch["cell"] != point["cell"]:
            raise ValueError("votes do not match the decision")
        for pixel in batch["observations"]:
            m = next(checks)
            cam = pixel["camera"]
            i = CROPS.index(cam)
            u, v = pixel["pixel"]
            if [t, cam, u, v] != [m["time"], m["camera"], m["u"], m["v"]]:
                raise ValueError("reference audit out of order")
            ci = full_rig(state)[i]
            ray = body_lift(state, ci, [u, v], pixel["optical_z"])
            close(ray, pixel["body"])
            world = to_world(state, ray)
            close(world, pixel["world"])
            if t not in refs:
                with np.load(src / "reference" / key / frames[t]["shutter"]) as ref:
                    refs[t] = (ref["z"], ref["kind"])
            z, kind = (a[i, v // 5, u // 5] for a in refs[t])
            close(z, m["z"])
            if z:
                from bevflight.zurich import INDEX

                if int(INDEX[kind]) != m["reference_class"]:
                    raise ValueError("reference class mismatch")
                ref = ci.unproject([u, v], float(z))
                close(np.linalg.norm(ref - world), m["error_m"])
                close(np.linalg.norm(ref - point["point"]), m["estimate_error_m"])
            if pixel["box_index"] >= 0:
                w, q, x0, y0, x1, y1 = boxes[t][cam][pixel["box_index"]]
                if not (
                    x0 <= u <= x1
                    and y0 <= v <= y1
                    and q == pixel["conf"]
                    and WORDS[w] == pixel["word"]
                ):
                    raise ValueError("invalid box")
            rays.append(
                dict(
                    **m,
                    frd=pixel["body"],
                    xyz=pixel["world"],
                    z_hat=pixel["optical_z"],
                    image=pixel["image"],
                    bev=batch["bev"],
                    label=pixel.get("word"),
                    box=pixel["box_index"],
                    weight=pixel["box_weight"],
                    quality=pixel["weight"],
                )
            )
    if next(checks, None) is not None:
        raise ValueError("missing selected ray")
    if point:
        close(to_body(unpack(frames[n - 1]["pose"]), point["point"]), point["body"])
    track = data["track"]
    # Preserve the last sample and every second tick. Use 5 Hz for drawing only.
    along = track[::2] + ([] if len(track) % 2 else [track[-1]])
    return dict(
        reason=row["verdict"],
        final=row["status"],
        mode=row["mode"],
        sha=row["track"],
        rays=rays,
        n=n,
        guard=[[g["eligible"], g["matched"], g["count"]] for g in data["guard"]],
        steps=[[s["time"], s["turn"], s["metres"]] for s in legs],
        point={k: point[k] for k in ("body", "point", "cell")} if point else None,
        speed=row["flight"]["final_speed_mps"],
        distance=row["reference_distance_m"],
        safe=not (row["swept_contact"] or row["fence"]) and row["flight"]["safe"],
        track=[r[:5] for r in along],
    )


def extract(src, key, visibility):
    index = read(src / "index" / (key + ".json"))
    spec = index["spec"]
    shot = Source(src, key, spec)
    refs = {}
    arms = {
        name: read_arm(src, folder, name, key, spec, index, shot.boxes, refs)
        for folder, names in ARMS.items()
        for name in names
    }
    frames = []
    cue = visibility["cue"]
    if not all(len(q["guard"]) == q["n"] for q in arms.values()) or len(arms) != 22:
        raise ValueError("missing comparison")
    for i, step in enumerate(index["frames"]):
        if step["t"] != i:
            raise ValueError("camera timeline changed")
        packet = shot(unpack(step["pose"]), i)
        shot.predict(packet.rgb)
        boxes = [
            [
                [j, WORDS[b[0]], *b[1:]]
                for j, b in enumerate(shot.boxes[i][cam])
                if WORDS[b[0]] in VOCAB[cue]
            ]
            for cam in CROPS
        ]
        frames.append(
            dict(
                boxes=boxes,
                rgb=[picture(pic) for pic in packet.rgb]
                if i < max(a["n"] for a in arms.values())
                else [],
                sha=step["rgb"],
                pose=step["pose"],
            )
        )
    if (
        len(frames) != visibility["frames"]
        or [sum(len(f["boxes"][i]) for f in frames) for i in (0, 1)] != visibility["boxes"]
    ):
        raise ValueError("visibility counts changed")
    return dict(
        key=key,
        spec=spec,
        start=SHOW[key],
        grid=index["grid"],
        arms=arms,
        series=frames[: max(r["n"] for r in arms.values())],
        visibility=visibility,
    )


def write(path, value, check):
    if check:
        if path.read_bytes() != value:
            raise ValueError("stale: " + str(path))
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "docs/decisions")
    p.add_argument("--standalone", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--reuse", action="store_true", help="Rewrap existing data for presentation edits."
    )
    a = p.parse_args()
    if a.check and a.reuse:
        p.error("--check regenerates from the original logs")
    visibility = read(OUT / "transfer-visibility.json")["rows"]
    header = []
    pieces = []
    for k, names in SHOW.items():
        fname = k + ".js"
        path = a.out / fname
        prefix = "addTrace("
        if a.reuse:
            item = path.read_text()
            d = json.loads(item[len(prefix) : -3])
            if len(d["series"]) > max(r["n"] for r in d["arms"].values()):
                d["series"] = d["series"][: max(r["n"] for r in d["arms"].values())]
                item = prefix + simple(d) + ");\n"
                write(path, item.encode(), False)
        else:
            d = extract(a.storage / "paired/transfer", k, visibility[k])
            item = prefix + simple(d) + ");\n"
            write(path, item.encode(), a.check)
        counts = sum(r["reason"] == "pass" for r in d["arms"].values())
        print(k, counts, len(d["arms"]), len(item), flush=True)
        header.append(dict(k=k, tile=d["spec"]["tile"], passing=counts, defaults=names))
        pieces.append(item)
    labels = simple(dict(cases=header, arms=sum(ARMS.values(), [])))
    page = (
        (ASSETS / "index.html")
        .read_text()
        .replace("/*STYLE*/", (ASSETS / "style.css").read_text())
        .replace("/*SCRIPT*/", (ASSETS / "decisions.js").read_text())
        .replace("/*DATA*/", labels)
    )
    write(a.out / "index.html", page.replace("/*EMBED*/", "").encode(), a.check)
    if a.standalone:
        write(a.standalone, page.replace("/*EMBED*/", "".join(pieces)).encode(), a.check)


if __name__ == "__main__":
    main()
