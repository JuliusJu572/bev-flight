"""A silent, deterministic camera tour of the WebGL scene at native HD.

Camera positions are unrelated to any navigation score. Use --test for a
still from each shot. Exactly one streaming city context is active at a time.
"""

from __future__ import annotations

import argparse
import subprocess
from contextlib import contextmanager
from pathlib import Path

from capture_film import serve_site
from playwright.sync_api import sync_playwright

# Tripod preset, sweep angle (radians), forward motion and vertical rise (metres).
STOPS = [
    ("arena", 0.15, 13, -7),
    ("oldtown", -0.13, 23, 8),
    ("street", 0.088, 26, -3),
    ("sihl", -0.16, 22, 6),
    ("courts", 0.175, 14, -4),
    ("river", -0.16, 26, 7),
]

STYLE = """
body>*:not(#view):not(#caption){display:none!important}
#caption{position:fixed;inset:0;color:white;pointer-events:none;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC',system-ui,sans-serif;background:linear-gradient(to top,rgba(5,20,30,.72),rgba(5,20,30,.23) 14%,transparent 32%,transparent 84%,rgba(8,23,32,.45));text-shadow:0 1px 6px #00112155}
#caption .r{display:flex;justify-content:space-between;align-items:center;position:absolute;left:3.8%;right:3.8%}
#caption .top{top:4.8%;font:600 1.02vw Menlo,monospace;letter-spacing:.14em}
#caption .lineup{bottom:6%;align-items:flex-end;line-height:1.25}
#caption strong{font-size:2.65vw;letter-spacing:-.045em;display:block;font-weight:660}
#caption span{color:#d7ebe9;font-size:1.37vw;display:block;margin-top:.35vw}
#caption i{background:#69f9cd;color:#09242a;font-style:normal;letter-spacing:.07em;border-radius:.3vw;padding:.35vw .65vw;margin-right:.77vw;text-shadow:none}
#caption .where{text-align:right;font:1.08vw/1.9 Menlo,monospace;letter-spacing:.02em}
#caption .where span{font:1vw Menlo,monospace;opacity:.87}
#caption .time{position:absolute;bottom:2.8%;height:3px;left:3.8%;width:92.4%;background:#e7f9fc36}
#elapsed{background:#7ff6cf;height:100%;width:0}
"""

INIT = """async ([n,total])=>{
   const info=document.createElement('div');
   info.id="caption";
   info.innerHTML='<div class="r top"><div><i>BEV FLIGHT</i> ZÜRICH &nbsp; / &nbsp; 3D CITY</div><div>模拟镜头 &nbsp; / &nbsp; SIMULATION &nbsp; 0'+n+' / 0'+total+'</div></div>'+
     '<div class="r lineup"><div><strong>'+current[1]+'</strong><span>'+current[2]+'</span></div>'+
     '<div class="where"><div id="coordinates"></div><span>©swisstopo &nbsp; / &nbsp; SWISSIMAGE + swissBUILDINGS3D</span></div></div>'+
     '<div class="time"><div id="elapsed"></div></div>';
   document.body.append(info);
   await document.fonts.ready;
   await world.ready();
   nextRefresh=Infinity;
   if(!world.hasDetail(activeKey))throw Error('missing foreground aerial');
   return [activeKey,canvas.width,canvas.height,$("status").innerText]
}"""

STEP = """async([sweep,advance,rise,f,progress,wait])=>{
 const [x,y,z,yaw,pitch,cx,cy]=current.slice(3);
 const shift=f-.5,a=sweep*shift;
 const c=Math.cos(a),s=Math.sin(a),rot=yaw*rad+a;
 pose=[cx+(x-cx)*c-(y-cy)*s+Math.cos(rot)*advance*shift,
       cy+(y-cy)*c+(x-cx)*s+Math.sin(rot)*advance*shift,
       z+rise*shift,yaw+a/rad,pitch+.6*Math.sin(f*Math.PI)];
 if(tileAt(...pose)!==activeKey)throw Error("shot crosses streaming boundary");
 draw(performance.now());
 if(wait){await world.ready();draw(performance.now())}
 document.getElementById("coordinates").textContent=
   "LV95  "+pose[0].toFixed(1)+"  "+pose[1].toFixed(1)+"  "+pose[2].toFixed(1)+" m";
 document.getElementById("elapsed").style.width=(progress*100)+"%";
 if(gl.getError())throw Error('OpenGL drawing error');
}"""


@contextmanager
def video(path, fps, test):
    if test:
        yield None
        return
    args = [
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
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=Zürich in 3D · BEV Flight",
        "-metadata",
        "comment=Simulated views of Swiss geodata ©swisstopo",
        str(path),
    ]
    encoder = subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        yield encoder.stdin
    finally:
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--docs", default=Path("docs"), type=Path)
    cli.add_argument("--out", default=Path("docs/media"), type=Path)
    cli.add_argument("--test", action="store_true")
    cli.add_argument("--chromium", action="store_true")
    cli.add_argument("--fps", type=int, default=24)
    cli.add_argument("--seconds", type=float, default=4.5)
    a = cli.parse_args()
    n = round(a.fps * a.seconds)
    if n < 2:
        cli.error("choose at least two frames per shot")
    a.out.mkdir(parents=True, exist_ok=True)
    with (
        serve_site(a.docs) as url,
        sync_playwright() as driver,
        video(a.out / "zurich.mp4", a.fps, a.test) as out,
    ):
        browser = driver.chromium.launch(
            **({} if a.chromium else {"channel": "chrome"}), headless=True
        )
        errors = []
        for i, (site, turn, advance, rise) in enumerate(STOPS):
            page = browser.new_page(
                viewport=dict(width=1920, height=1080), reduced_motion="reduce"
            )
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"{url}/city.html?site={site}&lang=zh")
            page.wait_for_function(
                "document.documentElement.dataset.ready==='true' && !outstanding && !loading && desired.every(q=>resident.get(q.tile))"
            )
            page.add_style_tag(content=STYLE)
            info = page.evaluate(INIT, [i + 1, len(STOPS)])
            if info[1:3] != [1920, 1080]:
                raise ValueError(info)
            for j in [n // 2] if a.test else range(n):
                f = j / (n - 1)
                page.evaluate(
                    STEP, [turn, advance, rise, f, (i + f) / len(STOPS), a.test or j % a.fps == 0]
                )
                if errors:
                    raise RuntimeError(errors)
                poster = j == n // 2 and (a.test or i == 0)
                path = a.out / f"{site}.jpg" if poster else None
                frame = page.screenshot(type="jpeg", quality=96, path=path)
                if out:
                    out.write(frame)
            page.close()
            print(i + 1, site, info, flush=True)
        browser.close()


if __name__ == "__main__":
    main()
