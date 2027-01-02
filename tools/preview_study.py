"""Choose the smaller web image against each original 288 x 128 flight strip.

A control is the original WebP setting for its viewer. Switch only if the
decoded RGB camera pair, class colours and depth render each gain or match
PSNR, and the RGB luminance SSIM also matches. No inference data is touched.
The bank is keyed by input pixels as encoded in the lossless flight logs.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, features

from bevflight.report import dumps

VERSION = 1


def digest(strips, quality):
    sha = hashlib.sha256(f"strip-v{VERSION}-{quality}\n".encode("ascii"))
    for v in strips:
        sha.update(v.encode("ascii"))
        sha.update(b"\n")
    return sha.hexdigest()


def ssim(x, y):
    def grey(a):
        return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)

    def blur(a):
        return cv2.GaussianBlur(a, (11, 11), 1.5)

    u, v = grey(x), grey(y)
    a, b = blur(u), blur(v)
    value = (2 * a * b + 6.5025) / (a * a + b * b + 6.5025)
    value *= (2 * (blur(u * v) - a * b) + 58.5225) / (
        blur(u * u) - a * a + blur(v * v) - b * b + 58.5225
    )
    return float(value[5:-5, 5:-5].mean(dtype=np.float64))


def measure(raw, img):
    with Image.open(BytesIO(img)) as f:
        px = np.asarray(f.convert("RGB"))
    parts = [(raw[:, j : j + 96], px[:, j : j + 96]) for j in (0, 96, 192)]
    return np.array([*[cv2.PSNR(a, b) for a, b in parts], ssim(*parts[0])])


def choose(image, quality):
    with Image.open(BytesIO(base64.b64decode(image, validate=True))) as f:
        if f.format != "PNG" or f.size != (288, 128):
            raise ValueError("expected lossless input strip")
        src = f.convert("RGB")
    raw = np.asarray(src)
    buf = BytesIO()
    src.save(buf, "WEBP", quality=quality, method=2)
    control = buf.getvalue()
    old = measure(raw, control)
    # YUV 4:4:4 avoids neighbourhood colour bleed across semantic boundaries.
    for q in (69, 75) if quality <= 82 else (84, 89):
        buf = BytesIO()
        src.save(buf, "AVIF", quality=q, subsampling="4:4:4", speed=7, max_threads=1)
        encoded = buf.getvalue()
        if len(encoded) >= len(control):
            break
        after = measure(raw, encoded)
        if np.all(after >= old):
            return encoded, len(control), old, after, q
    return control, len(control), old, old, 0


def process(images, quality):
    before, after, which, frames, lengths = [], [], [], [], []
    for image in images:
        pic, old_bytes, metrics, new_metrics, q = choose(image, quality)
        frames.append(base64.b64encode(pic).decode("ascii"))
        before.append(metrics)
        after.append(new_metrics)
        which.append(q)
        lengths.append([old_bytes, len(pic)])
    x = np.array(before)
    y = np.array(after)
    return dict(
        frames=frames,
        profile=dict(
            controls=quality,
            frames=len(images),
            avif=sum(q > 0 for q in which),
            bytes=np.sum(lengths, axis=0).tolist(),
            min_change=(y - x).min(axis=0).tolist(),
            before=x.mean(axis=0).tolist(),
            after=y.mean(axis=0).tolist(),
        ),
    )


def cached(images, quality, bank):
    k = digest(images, quality)
    with gzip.open(bank / (k + ".gz"), "rt") as f:
        s = json.load(f)
    if s["sha256"] != k or len(s["frames"]) != len(images):
        raise ValueError("stale images")
    return s


def pack(files, quality, bank):
    bank.mkdir(exist_ok=True, parents=True)
    for path in files:
        with gzip.open(path, "rt") as f:
            images = json.load(f)["feeds"]
        k = digest(images, quality)
        out = bank / (k + ".gz")
        if out.is_file():
            continue
        q = process(images, quality)
        q["sha256"] = k
        tmp = out.with_suffix(".tmp")
        with gzip.open(tmp, "wt", compresslevel=1) as fp:
            fp.write(dumps(q, compact=True))
        tmp.replace(out)
        s = q["profile"]
        print(path.stem, s["frames"], s["avif"], *s["bytes"], flush=True)


def summarize(site):
    names = {}
    for path in sorted((site / "demos").glob("*.bev")):
        with gzip.open(path, "rt") as f:
            doc = json.load(f)
        for i, run in enumerate(doc["runs"]):
            if "preview_metrics" not in run:
                continue
            profile = run["preview_metrics"]
            encoded = [base64.b64decode(q, validate=True) for q in run["feeds"]]
            if (
                profile["frames"] != len(encoded)
                or sum(len(q) for q in encoded) != profile["bytes"][1]
                or profile["avif"] != sum(q[4:8] == b"ftyp" for q in encoded)
                or min(profile["min_change"]) < 0
                or profile["bytes"][1] > profile["bytes"][0]
            ):
                raise ValueError("preview metrics mismatch")
            names[path.stem + "/" + str(i)] = profile
    if not names:
        raise ValueError("no packed views")
    fields = ["PSNR camera dB", "PSNR classes dB", "PSNR depth colours dB", "camera SSIM Y"]
    counts = np.array([s["frames"] for s in names.values()])

    def avg(key):
        return np.average([s[key] for s in names.values()], axis=0, weights=counts).tolist()

    return dict(
        flights=len(names),
        observations=int(counts.sum()),
        avif=sum(s["avif"] for s in names.values()),
        bytes=np.sum([s["bytes"] for s in names.values()], axis=0).tolist(),
        metrics=fields,
        before=avg("before"),
        after=avg("after"),
        runs=names,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+")
    p.add_argument("--bank", type=Path, default=Path("runs/strip-bank"))
    p.add_argument("--quality", type=int, default=82, choices=(82, 92))
    p.add_argument("--site", type=Path, default=Path("docs"))
    p.add_argument("--report", type=Path, default=Path("reports/previews.json"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.input:
        cv2.setNumThreads(1)
        if not features.check("avif"):
            p.error("Pillow requires AVIF support")
        for directory in a.input:
            files = sorted(directory.glob("*.json.gz"))
            if not files:
                raise ValueError("no logs in " + str(directory))
            pack(files, a.quality, a.bank)
    else:
        result = summarize(a.site)
        if a.check:
            if result != json.loads(a.report.read_text()):
                p.error("preview report changed")
        else:
            a.report.write_text(dumps(result) + "\n", encoding="utf8")
        print({k: v for k, v in result.items() if k != "runs"})


if __name__ == "__main__":
    main()
