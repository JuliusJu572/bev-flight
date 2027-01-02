"""Collect the actual Zürich WebGL and sensor views for the printable report."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from capture_film import STYLE, serve_site
from playwright.sync_api import sync_playwright


def city(browser, url, out):
    for site in ("oldtown", "river", "street", "arena"):
        page = browser.new_page(viewport=dict(width=1800, height=960), reduced_motion="reduce")
        page.goto(f"{url}/city.html?site={site}&lang=en")
        page.wait_for_function(
            "document.documentElement.dataset.ready==='true' && !outstanding && !loading && desired.every(q=>resident.get(q.tile))"
        )
        page.add_style_tag(content="body>*:not(#view){display:none!important}")
        page.evaluate("""async()=>{
            await world.ready();
            if (!world.hasDetail(activeKey)) throw Error('Missing fine aerial layer');
            nextRefresh=Infinity;
            draw(performance.now());
            if (gl.getError()) throw Error('WebGL');
        }""")
        page.screenshot(path=out / (site + ".jpg"), type="jpeg", quality=95)
        page.close()
        print("City", site, flush=True)


def samples(browser, url, out):
    page = browser.new_page(viewport=dict(width=1400, height=1000), reduced_motion="reduce")
    page.goto(f"{url}/collect.html?tile=2677-1250&frame=4&lang=en")
    page.wait_for_function(
        "!document.getElementById('play').disabled && document.querySelector('#meta').innerText.includes('AGL')"
    )
    meta = {}
    for k in range(5):
        page.select_option("#cam", str(k))
        meta[k] = {
            item: page.locator("#" + item).inner_text()
            for item in ("meta", "dist", "cell", "tag", "projection", "pixel", "status")
        }
        for kind in ("rgb", "depth", "label", "map"):
            data = page.locator("#" + kind).evaluate("el=>el.toDataURL().split(',')[1]")
            (out / f"{kind}-{k}.png").write_bytes(base64.b64decode(data))
    (out / "sample.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    page.close()
    print("Five cameras", meta[0], flush=True)


def flight(browser, url, out, name, at, pose, layers):
    errors = []
    page = browser.new_page(viewport=dict(width=1600, height=1000), reduced_motion="reduce")
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{url}/demos/{name}.html?paused&at={at}&view=seen&lang=en&feed=pov")
    page.wait_for_function("document.documentElement.dataset.ready==='true'", timeout=30000)
    page.add_style_tag(
        content=STYLE + "#hud,#orbitTools,#detection,#credit,.feed b,#tip{display:none!important}"
    )
    page.evaluate("player.layout()")
    if name in ("stadium", "zurich"):
        at = page.evaluate("player.run.search.find(e=>e.locked).time")
    inputs = page.evaluate("""()=>({
       scene:player.run.scene,
       variant:player.run.id,
       metrics:player.run.metrics,
       firstLock:player.run.search.find(e=>e.locked)?.time,
       events:player.run.events.map(({time,reason,method,seam})=>({time,reason,method,seam})),
       motions:player.data.runs.map(r=>({id:r.id, clock:r.ticks.map(row=>row[0]),dynamics:r.dynamics}))
    })""")
    if at > inputs["metrics"]["time_s"]:
        raise ValueError("capture after flight")
    inputs["at"] = at
    (out / (name + "-data.json")).write_text(json.dumps(inputs, separators=(",", ":")) + "\n")
    for layer in layers:
        loaded = page.evaluate(
            """async ([at,layer,pose])=>{
            player.camera(...pose);
            player.layer(layer);
            player.seek(at,false);
            const hd=await player.detail();
            player.draw();
            await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
            return hd;
        }""",
            [at, layer, pose],
        )
        if layer == "world" and not loaded:
            raise ValueError("missing foreground texture")
        for k in ("orbit", "front", "down") if layer == layers[0] else ("orbit",):
            tag = layer if k == "orbit" else k
            page.locator("#" + k).screenshot(
                path=out / f"{name}-{tag}.jpg", type="jpeg", quality=95
            )
        if errors:
            raise RuntimeError(errors)
    if name in ("stadium", "zurich"):
        page.evaluate("player.feed('target')")
        page.wait_for_timeout(200)
        page.locator("#down").screenshot(path=out / f"{name}-target.png")
    page.close()
    print("Replay", name, at, layers, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs"))
    p.add_argument("--out", type=Path, default=Path("runs/figures"))
    p.add_argument(
        "--only",
        nargs="+",
        choices=(
            "city",
            "samples",
            "grove",
            "bend",
            "crossing",
            "comfort",
            "zurich",
            "stadium",
            "river",
        ),
    )
    p.add_argument("--chromium", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with serve_site(a.docs) as url, sync_playwright() as p:
        browser = p.chromium.launch(**({} if a.chromium else {"channel": "chrome"}), headless=True)
        if not a.only or "city" in a.only:
            city(browser, url, a.out)
        if not a.only or "samples" in a.only:
            samples(browser, url, a.out)
        shots = [
            ("grove", 78, (0.30, 0.57, 1.04), ("world", "seen", "risk")),
            ("bend", 56, (0.22, 0.74, 1.26), ("world", "cost", "seen")),
            ("crossing", 68, (-0.35, 0.68, 0.94), ("seen",)),
            ("comfort", 42, (0.3, 0.70, 1.02), ("seen",)),
            ("zurich", 50, (0.35, 0.85, 1.08), ("world",)),
            ("stadium", 45, (0.25, 0.79, 1.05), ("world",)),
            ("river", 55, (0.35, 0.60, 1.1), ("world", "seen")),
        ]
        for shot in shots:
            if not a.only or shot[0] in a.only:
                flight(browser, url, a.out, *shot)
        browser.close()


if __name__ == "__main__":
    main()
