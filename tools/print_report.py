"""Build self-contained bilingual HTML and A4 PDFs from measured Zürich runs."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from playwright.sync_api import sync_playwright
from printbook.layout import Book

CHAPTERS = (
    ("origin", "cover"),
    ("evidence", "missions"),
    ("origin", "city"),
    ("origin", "collect"),
    ("control", "collection"),
    ("vision", "vision"),
    ("vision", "fusion"),
    ("routes", "risk"),
    ("routes", "river"),
    ("motion", "stitch"),
    ("motion", "pace"),
    ("control", "governor"),
    ("evidence", "search"),
    ("onboard", "witness"),
    ("onboard", "temporal"),
    ("commands", "instructions"),
    ("commands", "cues"),
    ("commands", "geography"),
    ("commands", "hydro"),
    ("districts", "districts"),
    ("districts", "twins"),
    ("geography", "new_area"),
    ("evidence", "limits"),
    ("deployment", "temporal"),
    ("deployment", "versions"),
    ("deployment", "run"),
)


def compose(figures: Path, lang: str, only):
    book = Book(lang, figures)
    for module, name in CHAPTERS:
        if only and name not in only:
            continue
        getattr(importlib.import_module(f"printbook.{module}"), name)(book)
    return book


def render(browser, folder, book, draft):
    root = folder / ("BEV-Flight-" + book.lang)
    html, pdf = root.with_suffix(".html"), root.with_suffix(".pdf")
    html.write_text(book.html(), encoding="utf8")
    page = browser.new_page(viewport=dict(width=920, height=1200))
    page.emulate_media(media="print")
    page.goto(html.absolute().as_uri())
    stats = page.evaluate("""async()=>{
        await document.fonts.ready;
        if ([...document.images].some(i=>!i.complete||!i.naturalWidth)) throw Error('missing photo');
        return Array.from(document.querySelectorAll('article.sheet'),a=>{
           const q=k=>a.querySelector(k).getBoundingClientRect();
           const gap=q('footer').top-q('main').bottom;
           const table=Math.max(0,...[...a.querySelectorAll('table,pre,svg,figure,p')].map(k=>k.getBoundingClientRect().right-q('main').right));
           return [a.querySelector('h1,h2').innerText,Math.round(gap),Math.round(table)];
        })
    }""")
    problems = []
    for title, gap, overflow in stats:
        print(f"{book.lang}  {gap:4d}px  {title}")
        if gap < 9 or overflow > 2:
            problems.append([title, gap, overflow])
    if problems and not draft:
        raise ValueError(f"print margin violation {problems}")
    page.pdf(
        path=pdf,
        print_background=True,
        prefer_css_page_size=True,
        outline=True,
        tagged=True,
    )
    page.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figures", type=Path, default=Path("runs/figures"))
    p.add_argument("--out", type=Path, default=Path("runs/print"))
    p.add_argument("--draft", action="store_true")
    p.add_argument("--only", nargs="+", choices=[name for _, name in CHAPTERS])
    p.add_argument("--chromium", action="store_true")
    p.add_argument("--lang", choices=["zh", "en", "both"], default="both")
    a = p.parse_args()
    if a.only and not a.draft:
        p.error("partial render requires --draft")
    a.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            **({} if a.chromium else {"channel": "chrome"}), args=["--disable-gpu"], headless=True
        )
        for lang in ["zh", "en"] if a.lang == "both" else [a.lang]:
            render(browser, a.out, compose(a.figures, lang, a.only), a.draft)
        browser.close()


if __name__ == "__main__":
    main()
