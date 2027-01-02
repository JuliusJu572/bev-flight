"""Package the recorded fork failure and fix for offline inspection."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from article.evidence import recovery
from article.layout import ROOT, Article
from build_records import recovery_pair


def write(out, zh):
    a = Article(zh)
    recovery(a)
    docs = ROOT / "docs"
    pair = recovery_pair(ROOT / "reports")
    encoded = base64.b64encode((docs / "atlas/2679-1250/ortho.avif").read_bytes()).decode("ascii")
    script = (
        (docs / "bend.js")
        .read_text(encoding="utf8")
        .replace("atlas/2679-1250/ortho.avif", "data:image/avif;base64," + encoded)
    )
    title = a.t("沿着河飞，为什么到不了终点？", "Why did the flight miss its destination?")
    caption = a.t("苏黎世 · 真实重规划日志 · 仿真", "Zürich · Recorded replans · Simulation")
    html = f"""<!doctype html>
<html lang="{a.t("zh-CN", "en")}">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · BEV Flight</title>
<style>{(docs / "site.css").read_text(encoding="utf8")}
body{{padding:clamp(15px,4vw,44px) 8px}}
h1{{font-size:clamp(27px,4vw,41px);margin-bottom:20px}}
article{{font-size:16px}}.footnote{{margin-top:22px}}</style>
</head>
<body><article><span class="tag">{caption}</span><h1>{title}</h1>
{"".join(a.html[1:-1])}
<p class="footnote">BEV Flight · v0.2.0 · Large · Apple MPS · ©swisstopo</p></article>
<script>const zh={json.dumps(zh)},say=(cn,en)=>zh?cn:en,el=id=>document.getElementById(id);
window.RECORDS={{recovery:{json.dumps(pair, separators=(",", ":"), allow_nan=False)}}};</script>
<script>{script}</script></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--out", type=Path, default=Path("runs/bend.html"))
    args = p.parse_args()
    write(args.out, args.lang == "zh")
