"""Verify the actual browser decoder against each mesh before deployment."""

from __future__ import annotations

import argparse
import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from bevflight.report import city_js


class Local(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


CHECK = """async key=>{
  const a=await City3D.fetchTile('./',key);
  const digest=await crypto.subtle.digest("SHA-256",a.vbo);
  return {tile:a.tile,sha256:Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join(""),
    triangles:a.triangles,canopy:a.canopy.length,meters:a.datum_m,photo:a.ortho.naturalWidth};
}"""


def check(root, report, channel):
    catalog = json.loads((root / "index.json").read_text())
    rows = json.loads(report.read_text())["tiles"]
    assert set(catalog["tiles"]) == set(rows)
    details = []
    handler = functools.partial(Local, directory=str(root.resolve()))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as p:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            browser = p.chromium.launch(channel=channel, headless=True)
            page = browser.new_page()
            page.goto("http://127.0.0.1:" + str(server.server_port) + "/")
            page.add_script_tag(content=city_js())
            for k, expected in rows.items():
                result = page.evaluate(CHECK, k)
                if (
                    result["tile"] != k
                    or result["sha256"] != expected["vertices_sha256"]
                    or result["triangles"] != expected["triangles"]
                    or result["photo"] < 1000
                ):
                    raise ValueError("browser decode mismatch in " + k)
                details.append(result)
                print(k, result["triangles"], "verified", flush=True)
            name = browser.version
            browser.close()
        finally:
            server.shutdown()
    return dict(chromium=name, count=len(details), verified=details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/atlas"))
    p.add_argument("--report", type=Path, default=Path("reports/atlas-codec.json"))
    p.add_argument("--channel", help="e.g. chrome")
    p.add_argument("--out", type=Path, default=Path("reports/atlas-browser.json"))
    a = p.parse_args()
    a.out.write_text(json.dumps(check(a.root, a.report, a.channel), indent=2) + "\n")
