"""Build a paired route sampler with recorded RGB and post-flight weak labels."""

from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from collect_tail import DEFAULT, FILENAME, review
from PIL import Image
from sortie_data import DEST, ROOT, digest, read

PAGE = ROOT / "docs"
TRACE = ROOT / "reports/sorties/transfer.json"
TITLE = "Zurich-Data-Loop.html"


def b64(buf):
    return base64.b64encode(buf).decode("ascii")


def photo(img, lossless=False):
    buf = BytesIO()
    img.save(buf, format="WEBP", quality=88, lossless=lossless, method=3)
    return "data:image/webp;base64," + b64(buf.getvalue())


def encode(x, y, label):
    # Each run is one row of regular 5 m cells. Re-read the packed values
    # and require exact equality with the measurement before publishing.
    split = np.flatnonzero((np.diff(x) != 1) | (np.diff(y) != 0) | (np.diff(label) != 0)) + 1
    a = np.r_[0, split]
    size = np.diff(np.r_[a, len(x)])
    records = np.column_stack((x[a], y[a], size, label[a])).astype(np.uint8)
    xx, yy, lengths, cls = records.astype(int).T
    rebuilt = np.column_stack(
        (
            np.repeat(xx, lengths) + np.arange(len(x)) - np.repeat(a, lengths),
            np.repeat(yy, lengths),
            np.repeat(cls, lengths),
        )
    )
    if not np.array_equal(rebuilt, np.column_stack((x, y, label))):
        raise ValueError("label compression changed a recorded return")
    return b64(records.tobytes())


def span(run):
    track = np.array(run["track"])
    width = 650
    cx, cy = (track[:, 1:3].min(0) + track[:, 1:3].max(0)) / 2
    return [int(np.clip(round(k - width / 2), 0, 1000 - width)) for k in (cx, cy)] + [width]


def render(archive, item):
    state, rgb, _, x, y, _ = read(archive, item)
    with np.load(BytesIO(archive.read("auto-clips/" + item["file"])), allow_pickle=False) as q:
        label = q["target"]
    strip = Image.fromarray(np.concatenate(rgb, axis=1))
    return dict(
        x=state.position[0],
        y=state.position[1],
        z=state.position[2],
        yaw=state.yaw,
        time=item["time_s"],
        clip=item["clip"],
        frame=item["frame"],
        rgb=photo(strip, lossless=True),
        mask=encode(x, y, label),
        counts=np.bincount(label, minlength=6).tolist(),
    )


def compact(src):
    full = json.loads(TRACE.read_text())
    results = full["summary"]["scores"]
    train = json.loads((DEST / "training.json").read_text())
    if train["supplement"]["sha256"] != src["sha"]:
        raise ValueError("different collection checksum")
    return dict(
        selected={k: v["selected"] for k, v in train["arms"].items()},
        fit={k: v["poses"] for k, v in train["arms"].items()},
        stats={
            k: {light: dict(miou=r["miou"], iou=r["iou"]) for light, r in by.items()}
            for k, by in results.items()
        },
        paired=full["summary"]["comparisons"],
    )


def collect(a):
    src = json.loads(DEFAULT.read_text())
    if review(src) != src["additional"] or src["sha256"] != digest(a.archive):
        raise ValueError("expected the published matched archive")
    pairs = {}
    with ZipFile(a.archive) as z:
        for k, pair in src["pairs"].items():
            with Image.open(a.maps / k / "ortho.jpg") as img:
                if img.size != (2000, 2000):
                    raise ValueError("use full training tiles for the backdrop")
                tile = photo(img.convert("RGB").resize((1160, 1160), Image.Resampling.LANCZOS))
            data = pairs[k] = {"photo": tile}
            for name, r in pair.items():
                frames = [render(z, it) for it in r["frames"]]
                if np.sum([q["counts"] for q in frames], axis=0).tolist() != r["counts"]:
                    raise ValueError("incorrect class total")
                data[name] = dict(
                    track=[[x, y] for _, x, y, _ in r["track"]],
                    speed=r["route"]["speed"],
                    crop=span(r),
                    agl=r["agl_m"],
                    goal=r["route"]["end"][:2],
                    frames=frames,
                    counts=r["counts"],
                    elapsed=r["elapsed_s"],
                )
    return dict(
        initial=src["initial"],
        extra=src["additional"],
        pairs=pairs,
        sha=src["sha256"],
        classes=src["class_order"],
    )


def write(path, body, check=False):
    if check:
        if path.read_text(encoding="utf8") != body:
            raise ValueError("stale " + path.name)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(body, encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=Path("runs/urban"))
    p.add_argument("--archive", type=Path, default=Path("runs") / FILENAME)
    p.add_argument("--site", type=Path, default=PAGE)
    p.add_argument("--standalone", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--capture-only", action="store_true")
    a = p.parse_args()
    file = a.site / "sorties-data.js"
    if a.reuse:
        data = json.loads(
            file.read_text().removeprefix("window.SORTIES=").strip().removesuffix(";")
        )
        if data["sha"] != json.loads(DEFAULT.read_text())["sha256"]:
            raise ValueError("sample archive changed")
    else:
        data = collect(a)
    data["eval"] = None if a.capture_only else compact(data)
    content = "window.SORTIES=" + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"
    write(file, content, a.check)
    print("sorties", len(data["pairs"]) * 2, "bytes", len(content))
    if a.standalone:
        html = (PAGE / "sorties.html").read_text()
        for css in ("lab.css", "sorties.css"):
            html = html.replace(
                f'<link rel="stylesheet" href="{css}">',
                "<style>" + (PAGE / css).read_text() + "</style>",
            )
        for key, payload in (
            ("sorties-data.js", content),
            ("sorties.js", (PAGE / "sorties.js").read_text()),
        ):
            html = html.replace(
                f'<script src="{key}"></script>', "<script>" + payload + "</script>"
            )
        html = html.replace('data-offline="no"', 'data-offline="yes"')
        if "<script src=" in html or 'rel="stylesheet"' in html:
            raise ValueError("incomplete standalone page")
        write(a.standalone / TITLE, html, a.check)


if __name__ == "__main__":
    main()
