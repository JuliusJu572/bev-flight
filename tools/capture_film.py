"""Render a silent bilingual film from the actual, local Zürich replay files.

Optional dependencies include Playwright with Chrome or Chromium and ffmpeg.
The screen animation is the same time-indexed 3D renderer used by the article.
No external media, font downloads, soundtrack or screen recording is needed.
"""

from __future__ import annotations

import argparse
import subprocess
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

# Simulation clock, real seconds, map and paired cameras, orbit start/tilt/scale.
SHOTS = [
    (
        "zurich",
        13,
        29,
        4,
        "world",
        "pov",
        0.65,
        0.65,
        1.1,
        "在苏黎世上空寻找红土网球场",
        "Looking for clay courts over Zürich",
    ),
    (
        "zurich",
        29,
        39,
        4,
        "seen",
        "pov",
        0.45,
        0.71,
        1.0,
        "五次观测，逐格更新概率和顶高",
        "Five observations update class probabilities and height",
    ),
    (
        "zurich",
        39,
        47,
        6,
        "seen",
        "target",
        -0.65,
        0.83,
        0.93,
        "三次确认，重规划到场地上方",
        "Three sightings redirect the flight to the courts",
    ),
    (
        "stadium",
        30,
        40,
        5,
        "world",
        "target",
        0.15,
        0.95,
        1.07,
        "从椭圆跑道反投影到世界坐标",
        "Projecting an oval track back into world coordinates",
    ),
    (
        "grove",
        29,
        52,
        5,
        "seen",
        "pov",
        0.34,
        0.48,
        0.92,
        "锁定世界高度，在树木和楼宇间穿行",
        "Holding altitude through a gap in the city",
    ),
    (
        "grove",
        52,
        71,
        5,
        "risk",
        "pov",
        0.36,
        0.55,
        1.01,
        "障碍外扩 5 米，带内仍然可以通行",
        "The 5 m band costs more and remains open",
    ),
    (
        "bend",
        43,
        67,
        5,
        "cost",
        "sem",
        0.24,
        0.91,
        1.32,
        "沿着支流飞，水体概率改变路径代价",
        "Following a river using soft water probabilities",
    ),
    (
        "closures",
        29,
        49,
        5,
        "seen",
        "pov",
        0.28,
        0.83,
        1.15,
        "禁区是硬约束，航线必须绕行",
        "Keeping the entire flight outside restricted zones",
    ),
    (
        "crossing",
        42,
        66,
        5,
        "seen",
        "depth",
        -0.45,
        0.75,
        1.03,
        "重规划时保持位置、速度和加速度连续",
        "A continuous handoff in position, velocity and acceleration",
    ),
    (
        "stadium",
        39,
        45,
        4,
        "world",
        "pov",
        -0.49,
        0.88,
        1.02,
        "减速，到达目标后悬停",
        "Decelerating into a hover above the target",
    ),
]
STYLE = """
html,body{margin:0!important;width:1600px;height:900px;background:#081923!important;overflow:hidden}
.wrap{width:1540px!important;margin:0 30px!important;padding:0!important}
.head,.bar,.side,.traces,.note,#playwrap,#orbitTools,#angles,#layers,#language,#variants,#feedTabs{display:none!important}
.view,.cameras{border:0!important;border-radius:18px!important;box-shadow:none!important}
#board{gap:16px!important;margin:0!important;grid-template-columns:1082px 442px!important}
.cameras{padding:13px 13px 14px!important}.cameras .pair{gap:13px!important}
#orbit,#map{aspect-ratio:1.855!important}
#intro{height:118px;display:flex;align-items:center;justify-content:space-between;margin:0 35px;color:#f0fcf6}
#intro b{font:640 34px/1.4 -apple-system,'PingFang SC',system-ui,sans-serif;letter-spacing:-.6px}
#intro span{font:500 20px/1.55 system-ui,sans-serif;color:#b2cbd3;display:block}
#intro aside{text-align:right;font:680 23px/1.7 system-ui;letter-spacing:.05em}
#intro em{display:block;font:16px ui-monospace,Menlo,monospace;color:#67e9c7;letter-spacing:.06em}
#phase{font-size:16px}#phase:before{height:8px;width:8px}
#topright,#timer{font:16px ui-monospace,Menlo,monospace;color:#83ffdb}
.top{padding:13px 19px!important;height:48px;justify-content:space-between}.leg{font-size:15px!important;padding:10px 18px!important}
#cell,#cellLabel{font-size:14px!important}#cell{height:44px;padding:10px 18px!important}
#hud,#detection,#credit,#frontLabel,#downLabel,.feedsrc{font-size:15px!important}#credit:after{content:"   ·   SIMULATION"}
#feeds{display:flex;justify-content:space-between;color:#9de9da;align-items:center;font:650 16px system-ui;letter-spacing:.055em;padding:1px 3px 0}
#timeline{position:fixed;bottom:4px;left:30px;right:30px;height:50px;display:flex;gap:12px;align-items:center}
#timeline i{display:block;flex:1;height:4px;border-radius:8px;background:#203e4b;position:relative;overflow:hidden}
#timeline i:before{content:"";position:absolute;background:#63e8c2;top:0;left:0;bottom:0;width:var(--progress,0)}
#timeline strong{font:15px ui-monospace,Menlo,monospace;letter-spacing:.04em;color:#8db7c6;margin-left:15px}
"""
INIT = """([zh,en,k,total,feed])=>{
  const node=(tag,text)=>{const n=document.createElement(tag);n.textContent=text;return n};
  const intro=node("div","");intro.id="intro";
  const heading=node("div","");heading.append(node("b",zh),node("span",en));
  const brand=node("aside","BEV FLIGHT");
  brand.append(node("em","ZÜRICH   /   "+String(k).padStart(2,"0")+"   OF   "+String(total).padStart(2,"0")));
  intro.append(heading,brand);document.body.prepend(intro);
  const info=node("span","");info.id="topright";document.querySelector(".top").append(info);
  const feeds=node("div","");feeds.id="feeds";
  const timer=node("time","");timer.id="timer";
  feeds.append(node("span",feed),timer);
  document.querySelector(".cameras").prepend(feeds);
  const tl=node("div","");tl.id="timeline";
  for(let j=1;j<=total;j++){
    const bar=node("i","");
    if(j<k)bar.style.setProperty("--progress","100%");
    if(j===k)bar.id="progress";
    tl.append(bar);
  }
  tl.append(node("strong","©swisstopo   /   2.5D BEV   /   5 m"));
  document.body.append(tl);
  player.layout();
}"""
STEP = """async([t,yaw,tilt,z,f,layer,wait])=>{
  player.camera(yaw+.27*(f-.5),tilt+.04*Math.sin(f*Math.PI),z);
  player.seek(t,false);
  const $=id=>document.getElementById(id);
  $("topright").textContent=layer+"   /   PLAN  "+$("rev").textContent;
  $("timer").textContent=t.toFixed(1)+" s";
  $("progress").style.setProperty("--progress",100*f+"%");
  if(wait){
    const hd=await player.detail();
    if(layer.startsWith("ZÜRICH")&&!hd)throw Error("Missing 10 cm film texture");
    await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
  }
}"""
FEEDS = {
    "pov": "3D   /   FPV + NADIR",
    "sem": "SEMANTICS",
    "depth": "DEPTH",
    "target": "RGB   /   DETECTOR",
}
LAYERS = {
    "world": "ZÜRICH  ·  LoD2",
    "seen": "PREDICTED  ·  BEV",
    "cost": "MISSION COST",
    "risk": "5 m  ·  SOFT COST",
}


@contextmanager
def serve_site(docs: Path):
    """Serve the local site so the WebGL player can stream the photo patches."""

    class Static(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(Static, directory=str(docs.resolve()))
    ) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs"))
    p.add_argument("--out", type=Path, default=Path("docs/media"))
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--test", action="store_true")
    p.add_argument("--only", type=int, nargs="+")
    p.add_argument(
        "--chromium", action="store_true", help="use Playwright Chromium instead of Chrome"
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fps = a.fps
    out = a.out / "flight.mp4"
    ff = None
    if not a.test:
        ff = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "image2pipe",
                "-framerate",
                str(fps),
                "-i",
                "-",
                "-fps_mode",
                "cfr",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-threads",
                "2",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
                "-pix_fmt",
                "yuv420p",
                str(out),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        with serve_site(a.docs) as base, sync_playwright() as p:
            b = p.chromium.launch(**({} if a.chromium else {"channel": "chrome"}), headless=True)
            errors = []
            for k, shot in enumerate(SHOTS, 1):
                if a.only and k not in a.only:
                    continue
                name, start, end, length, view, feed, yaw, tilt, zoom, zh, en = shot
                pg = b.new_page(
                    viewport={"width": 1600, "height": 900},
                    device_scale_factor=1.2,
                    reduced_motion="reduce",
                )
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(
                    f"{base}/demos/{name}.html?paused&at={start}&view={view}&lang=zh&feed={feed}"
                )
                pg.wait_for_function(
                    "document.documentElement.dataset.ready==='true'", timeout=30000
                )
                pg.add_style_tag(content=STYLE)
                pg.evaluate(INIT, [zh, en, k, len(SHOTS), FEEDS[feed]])
                pg.wait_for_function("player.run.ticks.length>0")
                pg.wait_for_timeout(220)
                if pg.evaluate("player.run.ticks.at(-1)[0]") < end:
                    raise ValueError(f"{name} clip ends after flight")
                if pg.locator("#board").bounding_box()["height"] > 731:
                    raise ValueError("board overlaps timeline")
                n = round(length * fps)
                old = -1
                for i in [n // 2] if a.test else range(n):
                    frac = i / max(1, n - 1)
                    t = start + (end - start) * frac
                    pg.evaluate(STEP, [t, yaw, tilt, zoom, frac, LAYERS[view], int(t) != old])
                    old = int(t)
                    if errors:
                        raise RuntimeError(errors)
                    if a.test:
                        pg.screenshot(path=a.out / f"frame-{k}.png")
                    else:
                        if k == 1 and i == n // 2:
                            pg.screenshot(type="jpeg", quality=95, path=a.out / "poster.jpg")
                        ff.stdin.write(pg.screenshot(type="jpeg", quality=95))
                print(k, name, "ok", flush=True)
                pg.close()
            b.close()
    finally:
        if ff:
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("encoder failed")
    if not a.test:
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                "3",
                "-t",
                "10",
                "-i",
                str(out),
                "-filter_complex",
                "[0:v]fps=10,scale=784:-2:flags=lanczos,split=2[a][b];[a]palettegen=stats_mode=diff:max_colors=160[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                "-loop",
                "0",
                str(a.out / "preview.gif"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
