"""Encode display-only AVIF from the public GeoTIFF windows, never from JPEG.

Pillow with AVIF support is required. Install imagecodecs for lossless RGB
when even full-quality YUV misses the gate. Snapshot the JPEG version of the atlas
first. The encoded image must match or improve both RGB PSNR and luminance
SSIM against the same sampled raster. No training input or flight log is
modified. All encode decisions remain available per patch in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from io import BytesIO
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import rasterio
from PIL import Image, features
from rasterio.windows import Window

from bevflight.vision.city_display import raw_ortho


def sha(data):
    return hashlib.sha256(data).hexdigest()


def grey(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)


def blur(a):
    return cv2.GaussianBlur(a, (11, 11), 1.5)


def quality(reference, compressed):
    with Image.open(BytesIO(compressed)) as p:
        im = np.asarray(p.convert("RGB"))
    if im.shape != reference.shape or im.shape != (2000, 2000, 3):
        raise ValueError("unexpected display size")
    x = grey(reference)
    y = grey(im)
    u, v = blur(x), blur(y)
    similarity = (2 * u * v + 6.5025) / (u * u + v * v + 6.5025)
    similarity *= (2 * (blur(x * y) - u * v) + 58.5225) / (
        blur(x * x) - u * u + blur(y * y) - v * v + 58.5225
    )
    return dict(
        psnr_db=round(cv2.PSNR(reference, im), 6),
        ssim_y=round(float(similarity[5:-5, 5:-5].mean(dtype=np.float64)), 8),
        bytes=len(compressed),
        sha256=sha(compressed),
    )


def keys(index):
    for tile in index["tiles"]:
        yield tile, "ortho", None, 89
    for tile in index["detail"]:
        for x in range(5):
            for y in range(5):
                yield tile, f"photo-{x}-{y}", Window(x * 2000, (4 - y) * 2000, 2000, 2000), 68


def read_window(raw, tile, window):
    with rasterio.open(raw_ortho(raw, tile)) as f:
        x, y = map(int, tile.split("-"))
        if (
            f.shape != (10000, 10000)
            or f.crs.to_epsg() != 2056
            or tuple(f.bounds) != (x * 1000, y * 1000, x * 1000 + 1000, y * 1000 + 1000)
        ):
            raise ValueError("expected 1 km SwissIMAGE tile in LV95")
        image = f.read(
            [1, 2, 3],
            window=window,
            out_shape=(3, 2000, 2000),
            resampling=rasterio.enums.Resampling.average,
        )
    return np.ascontiguousarray(image.transpose(1, 2, 0))


def encode(raw, tile, window, old, path, start):
    ref = read_window(raw, tile, window)
    before = quality(ref, old.read_bytes())
    for q in dict.fromkeys(
        [start, min(100, start + 3), min(100, start + 7), max(94, start), 97, 100]
    ):
        buf = BytesIO()
        Image.fromarray(ref).save(
            buf,
            format="AVIF",
            quality=q,
            speed=6,
            max_threads=1,
            subsampling="4:2:0" if q < 94 else "4:4:4",
        )
        blob = buf.getvalue()
        metrics = quality(ref, blob)
        if metrics["psnr_db"] >= before["psnr_db"] and metrics["ssim_y"] >= before["ssim_y"]:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(blob)
            return dict(pixels_sha256=sha(ref.tobytes()), jpeg=before, avif=metrics, quality=q)
    # On low-contrast lake tiles even 4:4:4 at Q100 can lose more
    # information in the RGB -> YUV conversion than the original JPEG.
    # Use an identity colour matrix and verify the actual display decode.
    import imagecodecs

    blob = imagecodecs.avif_encode(ref, level=100, speed=6, numthreads=1)
    metrics = quality(ref, blob)
    with Image.open(BytesIO(blob)) as p:
        exact = np.array_equal(np.asarray(p.convert("RGB")), ref)
    if not exact or metrics["ssim_y"] < before["ssim_y"]:
        raise ValueError("lossless fallback failed: " + str(path))
    metrics.update(exact_rgb=True, psnr_db=None)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(blob)
    return dict(pixels_sha256=sha(ref.tobytes()), jpeg=before, avif=metrics, quality=100)


def aggregate(rows):
    result = {}
    for family, base in [("base", True), ("detail", False)]:
        group = [e for k, e in rows.items() if k.endswith("/ortho") == base]
        if not group:
            raise ValueError("missing imagery")
        s = dict(count=len(group))
        for fmt in ("jpeg", "avif"):
            frames = [e[fmt] for e in group]
            s[fmt] = dict(
                bytes=sum(x["bytes"] for x in frames),
                exact_rgb=sum(bool(x.get("exact_rgb")) for x in frames),
                global_psnr_db=round(
                    -10.0
                    * float(
                        np.log10(
                            mean(
                                0.0 if x.get("exact_rgb") else 10 ** (-x["psnr_db"] / 10.0)
                                for x in frames
                            )
                        )
                    ),
                    6,
                ),
                mean_ssim_y=mean(x["ssim_y"] for x in frames),
            )
        result[family] = s
    return result


def asset(folder, key):
    if folder.resolve() == Path(__file__).resolve().parents[1] / "docs/atlas" and "/photo-" in key:
        return folder.resolve().parents[1] / "textures" / (key + ".avif")
    return folder / (key + ".avif")


def verify(index, report, folder):
    rows = report["patches"]
    if set(rows) != {t + "/" + k for t, k, _, _ in keys(index)} or report["summary"] != aggregate(
        rows
    ):
        raise ValueError("image inventory mismatch")
    for key, entry in rows.items():
        after = entry["avif"]
        if after.get("exact_rgb"):
            with Image.open(asset(folder, key)) as f:
                if sha(f.convert("RGB").tobytes()) != entry["pixels_sha256"]:
                    raise ValueError("lossless decode mismatch: " + key)
        if (
            (not after.get("exact_rgb") and after["psnr_db"] < entry["jpeg"]["psnr_db"])
            or after["ssim_y"] < entry["jpeg"]["ssim_y"]
            or (after.get("exact_rgb") and after["ssim_y"] < 0.99999)
            or sha(asset(folder, key).read_bytes()) != after["sha256"]
        ):
            raise ValueError("image fidelity or checksum mismatch for " + key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("runs/swiss/raw"))
    p.add_argument("--site", type=Path, default=Path("docs/atlas"))
    p.add_argument("--stage", type=Path, default=Path("runs/photos"))
    p.add_argument("--report", type=Path, default=Path("reports/photos.json"))
    flags = p.add_mutually_exclusive_group()
    flags.add_argument(
        "--install", action="store_true", help="replace only the attested display JPEG copies"
    )
    flags.add_argument("--check", action="store_true")
    a = p.parse_args()
    index = json.loads((a.site / "index.json").read_text())
    if a.check:
        report = json.loads(a.report.read_text())
        verify(index, report, a.site)
        print(report["summary"])
        return
    if a.install:
        report = json.loads(a.report.read_text())
        verify(index, report, a.stage)
        for key, entry in report["patches"].items():
            path = a.site / (key + ".jpg")
            if path.exists() and sha(path.read_bytes()) != entry["jpeg"]["sha256"]:
                raise ValueError("changed original display asset: " + key)
        for key in report["patches"]:
            rel = key + ".avif"
            dest = asset(a.site, key)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(a.stage / rel, dest)
        verify(index, report, a.site)
        for key in report["patches"]:
            (a.site / (key + ".jpg")).unlink(missing_ok=True)
        return
    if not features.check("avif"):
        p.error("Pillow AVIF support required")
    cv2.setNumThreads(1)
    queue = a.stage / "progress.json"
    a.stage.mkdir(exist_ok=True, parents=True)
    complete = json.loads(queue.read_text()) if queue.exists() else {}
    rows = {}
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024 * 1024):
        for tile, k, area, q in keys(index):
            key = tile + "/" + k
            old = a.site / (key + ".jpg")
            path = a.stage / (key + ".avif")
            entry = complete.get(key)
            if not (
                entry
                and path.exists()
                and sha(path.read_bytes()) == entry["avif"]["sha256"]
                and sha(old.read_bytes()) == entry["jpeg"]["sha256"]
                and entry["pixels_sha256"] == sha(read_window(a.raw, tile, area).tobytes())
            ):
                entry = encode(a.raw, tile, area, old, path, q)
                complete[key] = entry
                queue.with_suffix(".tmp").write_text(json.dumps(complete, allow_nan=False))
                queue.with_suffix(".tmp").replace(queue)
            rows[key] = entry
            print(
                len(rows),
                key,
                entry["quality"],
                entry["jpeg"]["bytes"],
                entry["avif"]["bytes"],
                flush=True,
            )
    report = dict(credit="©swisstopo", pixels=[2000, 2000], summary=aggregate(rows), patches=rows)
    verify(index, report, a.stage)
    a.report.parent.mkdir(exist_ok=True, parents=True)
    a.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
