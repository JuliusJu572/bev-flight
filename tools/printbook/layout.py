"""Static typesetting for the self-contained Zürich study. No live network calls."""

from __future__ import annotations

import base64
import json
from html import escape
from pathlib import Path

from article.layout import MARK, REPO, REV, SITE


def uri(path):
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        "data:image/"
        + {"png": "png", "jpg": "jpeg", "avif": "avif", "webp": "webp"}[path.suffix[1:]]
        + ";base64,"
        + data
    )


def p(s, css=""):
    return f'<p class="{css}">{s}</p>'


def h(s):
    return f"<h3>{s}</h3>"


def note(label, body, warning=False):
    return f'<aside class="{"highlight" if warning else "aside"}">{h(label)}{p(body)}</aside>'


def fig(art, caption="", css=""):
    below = f"<figcaption>{caption}</figcaption>" if caption else ""
    return f'<figure class="{css}">{art}{below}</figure>'


def cols(*items, css=""):
    return f'<div class="cols {css}">' + "".join(f"<div>{x}</div>" for x in items) + "</div>"


def metrics(*entries):
    spans = "".join(f"<div><b>{value}</b><span>{label}</span></div>" for value, label in entries)
    return f'<div class="data" style="--n:{len(entries)}">{spans}</div>'


def table(label, columns, rows, css="", focus=None):
    head = "".join(f'<th scope="col">{x}</th>' for x in columns)
    lines = []
    for i, r in enumerate(rows):
        if len(r) != len(columns):
            raise ValueError(f"table {label} column mismatch")
        tag = ' class="focus"' if i == focus else ""
        lines.append(f"<tr{tag}>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>")
    title = f"<caption>{label}</caption>" if label else ""
    return f'<table class="{css}">{title}<thead><tr>{head}</tr></thead><tbody>{"".join(lines)}</tbody></table>'


def key(*items):
    return (
        '<div class="mapkey">'
        + "".join(
            f'<span><i class="chip" style="color:{color}"></i>{name}</span>'
            for color, name in items
        )
        + "</div>"
    )


def source(path):
    return f"{REPO}/blob/{REV}/{path}"


def link(text, url):
    return f'<a href="{escape(url, quote=True)}">{text}</a>'


def read(*items):
    return '<div class="read">' + "".join(link(*x) for x in items) + "</div>"


class Book:
    def __init__(self, lang: str, folder: Path):
        self.lang = lang
        self.folder = folder
        self.sections = []
        self.title = self.t("让飞机沿着河飞", "Following a river over Zürich")
        self.web = SITE + self.t("index.html", "en.html")

    def t(self, zh, en):
        return zh if self.lang == "zh" else en

    def page(self, title, kicker, lead, *sections, css=""):
        tag = "h1" if css == "cover" else "h2"
        content = (
            f'<div class="eyebrow">{kicker}</div><{tag}>{title}</{tag}>'
            + p(lead, "lead")
            + "".join(sections)
        )
        self.sections.append((css, content))

    def photo(self, name, caption="", *, css="", alt=None):
        if alt is None:
            alt = caption
        pic = f'<img src="{uri(self.folder / name)}" alt="{escape(alt, quote=True)}">'
        return fig(pic, caption, css)

    def data(self, filename):
        return json.loads((self.folder / (filename + ".json")).read_text(encoding="utf8"))

    def site(self, name):
        return SITE + name + ("&" if "?" in name else "?") + "lang=" + self.lang

    def replay(self, name, view="seen", at=0):
        return self.site(f"demos/{name}.html?view={view}&at={at}&paused")

    def html(self):
        css = (Path(__file__).parent / "print.css").read_text()
        title = self.title + " · BEV Flight"
        href = link(self.t("交互版与飞行回放", "Interactive article and flights"), self.web)
        header = self.t("苏黎世  /  仿真研究", "ZÜRICH  /  SIMULATION STUDY")
        pages = []
        for k, (style, main) in enumerate(self.sections, 1):
            pages.append(
                f'<article class="sheet {style}" id="page-{k}">'
                f'<header><a href="{REPO}"><b>{MARK} BEV Flight</b></a><span class="folio">{header}</span><span>{REV}</span></header>'
                f"<main>{main}</main>"
                f"<footer>{href}<span>© swisstopo</span><strong>{k:02d} / {len(self.sections):02d}</strong></footer></article>"
            )
        return (
            f'<!DOCTYPE html><html lang="{self.lang}"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=820"><title>{escape(title)}</title>'
            f'<meta name="author" content="JuliusJu572"><style>{css}</style></head>'
            f"<body>{''.join(pages)}</body></html>\n"
        )
