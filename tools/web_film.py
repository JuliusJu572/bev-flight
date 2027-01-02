"""Create the smaller page preview and verify every shot against the 1080p master."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from capture_film import SHOTS


def screen(src, web, *, city=False):
    if city:
        from capture_city import STOPS

        shots = [(key, 0.0, 4.5, 4.5, "city", "virtual camera") for key, *_ in STOPS]
        width, height = 1024, 576
    else:
        width, height = 1280, 720
        shots = SHOTS
    a, b = (
        cv2.VideoCapture(str(p), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]) for p in (src, web)
    )
    if not a.isOpened() or not b.isOpened():
        raise RuntimeError("cannot open videos")
    fps = a.get(cv2.CAP_PROP_FPS)
    if fps != b.get(cv2.CAP_PROP_FPS):
        raise ValueError("changed time base")
    stats = []
    for key, begin, end, seconds, layer, feed, *_ in shots:
        psnr = []
        changes = []
        before = None
        n = round(fps * seconds)
        for _ in range(n):
            ok, x = a.read()
            good, y = b.read()
            if not (ok and good and x.shape == (1080, 1920, 3) and y.shape == (height, width, 3)):
                raise ValueError("incorrect size or duration")
            psnr.append(cv2.PSNR(cv2.resize(x, (width, height), interpolation=cv2.INTER_AREA), y))
            # Inspect actual pixels inside the orbit, independent of the moving timer.
            m = cv2.cvtColor(y[152:570, 80:840], cv2.COLOR_BGR2GRAY)
            if before is not None:
                changes.append(cv2.absdiff(before, m).mean())
            before = m
        if np.median(changes) < 0.2 or min(psnr) < 21:
            raise ValueError("check freeze or quality in " + key)
        stats.append(
            dict(
                scene=key,
                layer=layer,
                feed=feed,
                begin_s=begin,
                end_s=end,
                frames=n,
                psnr_mean=round(float(np.mean(psnr)), 2),
                psnr_min=round(float(min(psnr)), 2),
                orbit_change_median=round(float(np.median(changes)), 4),
                static_frame_pairs=sum(int(x == 0) for x in changes),
            )
        )
    if a.read()[0] or b.read()[0]:
        raise ValueError("unlisted frames")
    a.release()
    b.release()
    return dict(
        fps=fps,
        seconds=sum(r["frames"] for r in stats) / fps,
        source=hashlib.sha256(src.read_bytes()).hexdigest(),
        web=hashlib.sha256(web.read_bytes()).hexdigest(),
        shots=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("docs/media"))
    p.add_argument("--report", type=Path, default=Path("reports/film.json"))
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--city", action="store_true", help="the six-shot map tour, with default shot duration"
    )
    a = p.parse_args()
    if a.city and a.report == Path("reports/film.json"):
        a.report = Path("reports/city-film.json")
    filename = "zurich.mp4" if a.city else "flight.mp4"
    inp = a.master / filename
    movie = a.out / filename
    if inp.resolve() == movie.resolve():
        p.error("use a different output directory")
    if not a.check:
        a.out.mkdir(exist_ok=True, parents=True)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-threads",
            "1",
            "-i",
            str(inp),
        ]
        subprocess.run(
            cmd
            + [
                "-filter_threads",
                "1",
                "-vf",
                "scale=1024:576:flags=lanczos" if a.city else "scale=1280:720:flags=lanczos",
                "-c:v",
                "libx264",
                "-an",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "2",
                "-preset",
                "slow",
                "-crf",
                "24" if a.city else "22",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            check=True,
        )
        if a.city:
            shutil.copyfile(a.master / "arena.jpg", a.out / "arena.jpg")
    if not a.check and not a.city:
        subprocess.run(
            cmd
            + [
                "-ss",
                "3",
                "-t",
                "8",
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                "[0:v]trim=start=3:end=11,fps=8,scale=696:-2:flags=lanczos,split=2[a][b];[a]palettegen=stats_mode=diff:max_colors=160[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                "-loop",
                "0",
                str(a.out / "preview.gif"),
            ],
            check=True,
        )
        shutil.copyfile(a.master / "poster.jpg", a.out / "poster.jpg")
    report = screen(inp, movie, city=a.city)
    if a.check:
        if report != json.loads(a.report.read_text()):
            raise ValueError("recheck film")
    else:
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(report["seconds"], movie.stat().st_size, report["web"])
