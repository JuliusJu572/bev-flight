"""Render a six-shot bilingual film from the evidence used by the public player.

We use the same archived 1 Hz camera frames, 3-D observations and surface
audit. The timeline pauses at the trigger. The 3D inspection camera orbits
the reconstructed scene while the two raw camera views remain at their
actual recorded cadence. No soundtrack or invented intermediate views.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path

from air_pairs import ROOT, digest
from playwright.sync_api import sync_playwright

from bevflight.report import dumps

DOC = ROOT / "docs"
WEB = DOC / "media"
MOVIE = WEB / "onboard.mp4"
POSTER = WEB / "onboard.jpg"
MANIFEST = ROOT / "reports/paired/movie.json"
FPS = 16


def shot(key, zh, en, cn, translation, end, error=False):
    return dict(key=key, zh=zh, en=en, noteZh=cn, noteEn=translation, end=end, error=error)


SHOTS = [
    shot(
        "compact/pair/building-01",
        "建筑从机头移到机腹",
        "From nose to nadir",
        "两台相机同一秒看到同一栋楼，合起来只算一个机位。",
        "Both cameras see the same building. The two rays count as one pose.",
        "双视角    Two views",
    ),
    shot(
        "ranked-range/hybrid/tree-08",
        "找到树冠",
        "Finding the canopy",
        "跟踪同一棵树。前、右、下三个方向的距离随飞机运动而变化。",
        "The crown stays still. Forward, right and down distances change as the aircraft moves.",
        "前视框    Front box",
    ),
    shot(
        "ranked-range/hybrid/road-08",
        "哪条射线落在路上？",
        "Which ray hits the road?",
        "下视相机给出街道框，再用语义和深度选择落点。",
        "The down camera finds a street. Semantics and depth select a point inside the box.",
        "下视框    Down box",
    ),
    shot(
        "ranked-range/hybrid/water-07",
        "没有检测框的水面",
        "A water cue without a box",
        "这次由两路语义和机载高度图确认水面，单独计入语义补充。",
        "Both semantic views and the local elevation map agree. This is a dense-only detection.",
        "无匹配框    No box",
    ),
    shot(
        "ask-lake/word/lake-02",
        "找一片湖",
        "Find a lake",
        "浅蓝斜边是切片边界。第 18 秒，前视相机给出湖泊框。",
        "The pale edge is a tile cutoff. The front camera detects a lake at 18 s.",
        "转向正确    Correct turn",
    ),
    shot(
        "ask-pool/word/lake-02",
        "把湖改成泳池",
        "Change lake to pool",
        "第 23 秒，一个极弱的泳池框触发误转。九条射线都落在湖面。",
        "At 23 s a weak pool box triggers a false turn. All nine rays hit the lake.",
        "误转    False turn",
        True,
    ),
]


def independent():
    files = [
        DOC / f
        for f in (
            "lake.html",
            "lake-data.js",
            "rig.html",
            "rig-data.js",
            "rig.js",
            "rig.css",
            "lab.css",
        )
    ]
    files.extend((Path(__file__).resolve(), Path(__file__).with_suffix(".js").resolve()))
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def stream(path):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "image2pipe",
            "-c:v",
            "mjpeg",
            "-framerate",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=in_range=full:out_range=limited:out_color_matrix=bt709",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def render(a):
    meta = {}
    files = {}
    with sync_playwright() as client:
        browser = client.chromium.launch(channel="chrome", headless=True)
        errors = []
        try:
            for name in ("rig", "lake"):
                p = browser.new_page(viewport={"width": 1600, "height": 990})
                p.on("pageerror", lambda err: errors.append(str(err)))
                p.goto((DOC / (name + ".html")).as_uri() + "?lang=en")
                p.wait_for_function('seq && $("error").textContent===""')
                p.add_script_tag(path=str(Path(__file__).with_suffix(".js")))
                counts = p.evaluate("""async()=>Object.fromEntries(await Promise.all(codes.map(async k=>{
                    const d=await new Response(new Blob([binary(SEQUENCES[k])]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
                    return [k,d.frames.length]
                })))""")
                files[name] = p
                meta.update(counts)
            duration = sum(meta[c["key"]] + 2 for c in SHOTS)
            movie = None if a.preview else stream(a.temp / "onboard.mp4")
            written = 0
            rows = []
            for i, c in enumerate(SHOTS):
                k = c["key"]
                p = files["lake" if k.startswith("ask") else "rig"]
                p.evaluate("async key=>await show(key)", k)
                n = meta[k]
                frames = (n + 2) * FPS
                if not p.evaluate("seq.frames.every((f,i)=>f.t===seq.frames[0].t+i)"):
                    raise ValueError("exposures not adjacent")
                rows.append(
                    dict(
                        **c,
                        seconds=written / FPS,
                        frames=frames,
                        source_s=p.evaluate("seq.frames.map(f=>f.t)"),
                    )
                )
                for j in [frames - 1] if a.preview else range(frames):
                    data = p.evaluate(
                        "v=>filmFrame(...v)",
                        [
                            c,
                            i,
                            j / (frames - 1),
                            (written + j + 1) / (duration * FPS),
                            min(n - 1, j // FPS),
                        ],
                    )
                    frame = base64.b64decode(data)
                    if j == frames - 1:
                        (a.temp / f"scene-{i}.jpg").write_bytes(frame)
                    if movie:
                        movie.stdin.write(frame)
                written += frames
                print(i, k, written, errors, flush=True)
            if errors:
                raise ValueError(errors)
            if movie:
                movie.stdin.close()
                if movie.wait():
                    raise ValueError("encoder failed")
        finally:
            browser.close()
    if a.preview:
        return
    source = a.temp / "onboard.mp4"
    MOVIE.write_bytes(source.read_bytes())
    POSTER.write_bytes((a.temp / "scene-0.jpg").read_bytes())
    payload = dict(
        inputs=independent(),
        clips=rows,
        frames=written,
        fps=FPS,
        seconds=duration,
        sha256=digest(MOVIE),
        poster=digest(POSTER),
    )
    MANIFEST.write_text(dumps(payload) + "\n")
    verify()


def verify():
    doc = json.loads(MANIFEST.read_text())
    if (
        doc["inputs"] != independent()
        or digest(MOVIE) != doc["sha256"]
        or digest(POSTER) != doc["poster"]
    ):
        raise ValueError("changed source")
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-loglevel", "error", "-show_streams", "-of", "json", str(MOVIE)]
        )
    )
    (v,) = info["streams"]
    if not (
        v["width"] == 1920
        and v["height"] == 1080
        and v["codec_name"] == "h264"
        and int(v["nb_frames"]) == doc["frames"]
        and float(v["duration"]) == doc["seconds"] == doc["frames"] / FPS
    ):
        raise ValueError("wrong stream")
    print(doc["seconds"], doc["frames"], digest(MOVIE))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--temp", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        verify()
    elif not a.temp:
        p.error("need --temp")
    else:
        a.temp.mkdir(exist_ok=True, parents=True)
        render(a)
