"""Make a small runnable source bundle and a separate offline web gallery.

Read only the release commit. Inference data, creator tools and evidence are
included in the local bundle. The gallery fetches its tiles from localhost.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

BASE = Path(__file__).resolve().parents[1]
NAME = "bev-flight"
VERSION = "0.2.0"
COMMON = {"LICENSE", "DATA.md", "DECLAUDE.md", "THIRD_PARTY.md"}
BINARY = {".jpg", ".png", ".gif", ".mp4", ".gz", ".zip", ".webp", ".npz", ".avif", ".bev"}
SERVE = '''"""Serve the bundled site on loopback only. No installation required."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

if __name__=="__main__":
    root=Path(__file__).resolve().parent/"docs"
    handler=partial(SimpleHTTPRequestHandler,directory=str(root))
    with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
        url="http://127.0.0.1:"+str(server.server_port)+"/"
        print(url,flush=True)
        print("Press Ctrl+C to stop. 关闭时按 Ctrl+C。",flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
'''
NOTE = """BEV Flight v0.2.0 · Zürich · Offline gallery · 离线图集
Maps and imagery ©swisstopo
Cantonal land cover from GIS-ZH, Kanton Zürich, Amtliche Vermessung (OGD).

From this directory run python3 serve.py with Python 3.10 or newer. Keep the
terminal open while using the gallery. The server binds only to the local
loopback address and chooses an available port. If a browser does not open,
paste the address printed in the terminal into a WebGL 2 browser.
Use Ctrl+C to shut down. All visual assets are included. Links to GitHub
source files, downloads and references require a network connection.

在解压后的目录用 Python 3.10 或更高版本运行 python3 serve.py。
如果没有自动打开浏览器，请复制终端输出的网址。服务器只监听本机。
播放是离线的，跳转到 GitHub、下载和参考文献需要联网。按 Ctrl+C 退出。

Simulation only. Do not use these routes for real flight.
仅供仿真研究，不能将演示航线用于实飞。
Source and notices · 源码和许可
https://github.com/JuliusJu572/bev-flight/tree/v0.2.0
This build follows the custom terms in LICENSE. See DATA.md and THIRD_PARTY.md.
"""


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def inventory(root=BASE):
    """Inventory public camera assets independently of compiled site bundles."""
    paths = []
    for base in ["examples", "src/bevflight/assets"]:
        paths.extend(
            p
            for p in (root / base).rglob("*")
            if p.is_file()
            and p.suffix
            in {".onnx", ".safetensors", ".npz", ".json", ".gz", ".bin", ".jpg", ".png"}
        )
    if not paths:
        raise ValueError("missing release inputs")
    return "".join(f"{digest(p)}  {p.relative_to(root).as_posix()}\n" for p in sorted(paths))


def include(name, site):
    path = Path(name)
    if name in COMMON or name.startswith("LICENSES/"):
        return True
    if name.startswith(("textures/", "recordings/")):
        return site
    if site:
        return name.startswith("docs/")
    if name.startswith("docs/"):
        # The standalone pixel audit reads the original camera bytes and the
        # seven paired decisions from the very same records as the viewer.
        return name.startswith(("docs/decisions/", "docs/onboard/rgb-")) or name in {
            "docs/robots.txt",
            "docs/media/preview.gif",
            "docs/media/poster.jpg",
        }
    return not name.startswith(".github/") and path.name != ".gitignore"


def write(z, path, content):
    info = ZipInfo(path, date_time=(2027, 1, 1, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    info.compress_type = ZIP_STORED if Path(path).suffix in BINARY else ZIP_DEFLATED
    with z.open(info, "w") as target:
        if isinstance(content, bytes):
            target.write(content)
        else:
            with content.open("rb") as src:
                shutil.copyfileobj(src, target, 1024 * 1024)


def check_site(z, prefix):
    """Use the actual packaged indexes. Detect stale or orphaned web flights."""

    def index(name, variable):
        text = z.read(prefix + "docs/" + name + "-data.js").decode("utf-8")
        return json.loads(text.split("window." + variable + "=", 1)[1].strip().removesuffix(";"))

    trials = index("trials", "FLIGHTS")["items"]
    if len(trials) != 96 or any(len(item["runs"]) != 2 for item in trials.values()):
        raise ValueError("incomplete paired trial archive")
    gallery = index("gallery", "GALLERY")["items"]
    speeds = index("speed", "SPEEDS")["items"]
    changes = index("change", "CHANGES")
    district = index("district", "DISTRICTS")["items"]
    if (len(gallery), len(speeds), len(changes), len(district)) != (69, 12, 6, 408):
        raise ValueError("incomplete release indexes")
    individual = set(gallery) | {"speed-" + k for k in speeds} | {"pair-" + k for k in changes}
    library = {"trial-" + k for k in district}
    base = prefix + "docs/demos/"
    html = {f[len(base) : -5] for f in z.namelist() if f.startswith(base) and f.endswith(".html")}
    logs = {f[len(base) : -4] for f in z.namelist() if f.startswith(base) and f.endswith(".bev")}
    if html != individual | {"district"} or logs != individual | library:
        raise ValueError("missing or obsolete players or traces")
    for name in individual:
        if (name + ".bev").encode() not in z.read(base + name + ".html"):
            raise ValueError("player missing recording " + name)
    for key, entry in district.items():
        trace = z.read(base + "trial-" + key + ".bev")
        if hashlib.sha256(trace).hexdigest() != entry["digest"]:
            raise ValueError("broken archived replay " + key)
        for image in entry.get("proof", []):
            z.getinfo(prefix + "docs/" + image["asset"])
    photos = json.loads(z.read(prefix + "docs/atlas/index.json"))
    if len(photos["detail"]) != 5:
        raise ValueError("missing detailed neighbourhoods")
    for key in photos["detail"]:
        for i in range(5):
            for j in range(5):
                z.getinfo(prefix + f"docs/atlas/{key}/photo-{i}-{j}.avif")
    for extra in (
        "demos/player.js",
        "demos/player.css",
        "missions/index.html",
        "onboard/adaptive.html",
        "onboard/adaptive.bev",
        "onboard/lake.html",
        "onboard/lake.bev",
        "onboard/rgb-pond.html",
        "onboard/rgb-building.html",
        "decisions/index.html",
        "courses/arrival.html",
        "courses/road.html",
        "forecast/index.html",
        "runtime.html",
        "city.html",
        "runtime-data.js",
        "atlas/index.json",
        "media/flight.mp4",
        "media/zurich.mp4",
        "media/preview.gif",
        "trials.html",
        "cues.html",
        "landmarks.html",
        "districts.html",
        "changes.html",
        "plan.html",
        "routes.html",
        "speeds.html",
        "index.html",
        "en.html",
    ):
        z.getinfo(prefix + "docs/" + extra)


def archive(snapshot, out, site):
    label = "viewer" if site else "local"
    name = f"{NAME}-{VERSION}-{label}"
    path = out / (name + ".zip")
    prefix = f"{NAME}-{VERSION}" + ("-viewer" if site else "") + "/"
    with ZipFile(snapshot) as src, ZipFile(path, "w") as target:
        for item in src.infolist():
            file = item.filename
            if item.is_dir() or not include(file, site):
                continue
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"unexpected link {file}")
            if site and file.startswith("textures/"):
                file = "docs/atlas/" + file.removeprefix("textures/")
            if site and file.startswith("recordings/"):
                file = "docs/demos/" + file.removeprefix("recordings/")
            with src.open(item) as stream:
                info = ZipInfo(prefix + file, date_time=(2027, 1, 1, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                info.compress_type = ZIP_STORED if Path(file).suffix in BINARY else ZIP_DEFLATED
                with target.open(info, "w") as dst:
                    shutil.copyfileobj(stream, dst, 1024 * 1024)
        if site:
            write(target, prefix + "serve.py", SERVE.encode())
            write(target, prefix + "START.txt", NOTE.encode())
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("archive integrity check failed")
        if site:
            check_site(z, prefix)
        else:
            checked = z.read(prefix + "reports/SHA256SUMS").decode()
            for line in checked.splitlines():
                expected, key = line.split("  ", 1)
                if hashlib.sha256(z.read(prefix + key)).hexdigest() != expected:
                    raise ValueError(f"source bundle missing input {key}")
            if len(json.loads(z.read(prefix + "reports/gallery.json"))) != 69:
                raise ValueError("missing replay measurements")
    print(path.name, path.stat().st_size, digest(path), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/release"))
    p.add_argument("--rev", default="HEAD")
    p.add_argument("--inventory", action="store_true")
    p.add_argument("--part", choices=("both", "local", "viewer"), default="both")
    args = p.parse_args()
    if args.inventory:
        (BASE / "reports/SHA256SUMS").write_text(inventory(), encoding="utf8")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        snap = Path(tmp).resolve() / "tracked.zip"
        subprocess.run(
            ["git", "archive", "--format=zip", "-0", f"--output={snap}", args.rev],
            cwd=BASE,
            check=True,
        )
        if args.part in {"both", "local"}:
            archive(snap, args.out, False)
        if args.part in {"both", "viewer"}:
            archive(snap, args.out, True)


if __name__ == "__main__":
    main()
