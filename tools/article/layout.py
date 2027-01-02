"""Minimal bilingual renderer. All non-interactive content is readable without JavaScript."""

from __future__ import annotations

from html import escape as esc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/JuliusJu572/bev-flight"
SITE = "https://juliusju572.github.io/bev-flight/"
REV = "v0.2.0"
ASSETS = f"{REPO}/releases/download/{REV}"
MARK = """<svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="8" fill="#0d2831"/><path d="M6 22L14 14L18 18L26 10M17 10L26 10L26 19" stroke="#5dffce" stroke-width="2.5" fill="none" stroke-linejoin="round"/></svg>"""


class Article:
    def __init__(self, zh):
        self.zh = zh
        self.lang = "zh" if zh else "en"
        self.html = []
        self.md = []
        self.toc = []
        self.section = None
        self.block = None
        self.anchors = set()
        self.page = self.t("index.html", "en.html")
        self.report = self.t("REPORT.zh-CN.md", "REPORT.md")
        self.title = self.t(
            "让飞机沿河飞，用 2.5D BEV 边看边规划",
            "Following a river with a 2.5D map",
        )
        self.subtitle = self.t(
            "从一张不断更新的地图出发，看一架飞机怎样在苏黎世绕开楼群、找到河道，又在重规划时平稳接上新航线。",
            "A personal reconstruction of aerial navigation in Zürich. Watch the aircraft discover the river, pass between buildings and join a new route without a jump in velocity.",
        )
        self.md.extend(
            [
                "# " + self.title,
                self.subtitle,
                f"[{self.t('交互博客', 'Interactive article')}]({SITE}{self.page}) · "
                f"[{self.t('图文 PDF', 'Illustrated PDF')}]({ASSETS}/BEV-Flight-{self.lang}.pdf) · "
                f"[{self.t('航线图集', 'Route atlas')}]({SITE}routes.html?lang={self.lang}) · "
                f"[{self.t('English', '中文')}]({self.t('REPORT.md', 'REPORT.zh-CN.md')})",
            ]
        )

    def t(self, cn, en):
        return cn if self.zh else en

    def p(self, s, css=""):
        cls = f' class="{css}"' if css else ""
        self.html.append(f"<p{cls}>{esc(s)}</p>")
        self.md.append(("> " if css == "note" else "") + s)

    def h2(self, s):
        short = self.t(
            ["出发点", "三维城市", "多帧感知", "代价", "规控", "实测", "复现"],
            ["Idea", "City", "Perception", "Costs", "Control", "Results", "Run"],
        )
        if self.section:
            self.html.append("</section>")
        ix = len(self.toc)
        tag = ("idea", "city", "perception", "cost", "control", "results", "run")[ix]
        self.section = tag
        self.toc.append(f'<a href="#{tag}"><span>{ix + 1:02d}</span>{short[ix]}</a>')
        self.html.append(
            f'<section id="{tag}"><span class="counter">{ix + 1:02d} / 07</span><h2>{esc(s)}</h2>'
        )
        self.md.append("## " + s)

    def h3(self, s):
        name = "read-" + (self.block or self.section)
        key, i = name, 1
        while key in self.anchors:
            i += 1
            key = name + "-" + str(i)
        self.anchors.add(key)
        self.html.append(f'<h3 id="{key}" tabindex="-1">{esc(s)}</h3>')
        self.md.append("### " + s)

    def code(self, s):
        self.html.append(f'<pre tabindex="0"><code>{esc(s)}</code></pre>')
        self.md.append("~~~sh\n" + s + "\n~~~")

    def table(self, title, headers, rows):
        self.html.append(
            '<div class="matrix" tabindex="0" role="region" aria-label="'
            + esc(title)
            + '"><table><caption>'
            + esc(title)
            + "</caption><thead><tr>"
            + "".join(f'<th scope="col">{esc(k)}</th>' for k in headers)
            + "</tr></thead><tbody>"
        )
        md = ["| " + " | ".join(headers) + " |", "| --- |" + " ---: |" * (len(headers) - 1)]
        for row in rows:
            if len(row) != len(headers):
                raise ValueError(f"wrong number of columns in {row}")
            cells = [str(k) for k in row]
            self.html.append("<tr>" + "".join(f"<td>{esc(k)}</td>" for k in cells) + "</tr>")
            md.append("| " + " | ".join(cells) + " |")
        self.html.append("</tbody></table></div>")
        self.md.extend(["**" + title + "**", "\n".join(md)])

    def links(self, *names):
        web = []
        source = []
        for title, ref in names:
            attrs = ""
            if ref.startswith("case/"):
                key = ref.removeprefix("case/")
                href = f"{self.page}?demo={key}#lab"
                link = SITE + href
                attrs = f' data-case="{key}"'
            elif ref.startswith("web/"):
                href = ref.removeprefix("web/")
                link = SITE + href
            elif ref.startswith("https:"):
                link = href = ref
            else:
                link = ref
                href = f"{REPO}/blob/{REV}/{ref}"
            web.append(f'<a class="btn"{attrs} href="{esc(href)}">{esc(title)} ↗</a>')
            source.append(f"[{title}]({link})")
        self.html.append('<div class="links-list">' + "".join(web) + "</div>")
        self.md.append(" · ".join(source))

    def movie(self, name, poster, caption):
        self.html.append(
            f'<figure class="cinema"><video controls muted playsinline preload="none" '
            f'poster="media/{poster}" aria-label="{esc(caption)}" src="media/{name}.mp4"></video>'
            f"<figcaption>{esc(caption)} · ©swisstopo</figcaption></figure>"
        )
        self.md.append(f"[{caption}]({SITE}media/{name}.mp4) · ©swisstopo")

    def render(self, dest, docs):
        t = self.t
        switch = t("en.html", "index.html")
        alternate = t("en", "zh-CN")
        lang = t("zh-CN", "en")
        url = SITE + self.page
        description = esc(self.subtitle)
        script = '<script src="records.js"></script>' if (docs / "records.js").is_file() else ""
        page = f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="{description}">
<meta name="author" content="JuliusJu572">
<title>{esc(self.title)} · BEV Flight</title>
<meta property="og:title" content="{esc(self.title)}">
<meta property="og:description" content="{description}">
<meta property="og:image" content="{SITE}media/poster.jpg">
<meta property="og:type" content="article"><meta property="og:url" content="{url}">
<meta name="twitter:card" content="summary_large_image">
<link rel="canonical" href="{url}"><link rel="alternate" hreflang="{alternate}" href="{SITE}{switch}">
<link rel="icon" href="mark.svg" type="image/svg+xml">
<link rel="stylesheet" href="site.css">
</head>
<body>
<div class="page" id="top">
<header>
<a class="brand" href="{self.page}">{MARK}BEV Flight</a>
<nav aria-label="{t("导航", "Navigation")}"><a class="minor" href="routes.html?lang={self.lang}">{t("航线图集", "Route atlas")}</a>
<a class="minor" href="city.html?lang={self.lang}">{t("三维漫游", "Explore")}</a><a class="minor" href="#results">{t("实测", "Results")}</a>
<a class="minor" href="#run">{t("复现", "Run")}</a>
<a hreflang="{alternate}" data-translation="{switch}" href="{switch}">{t("English", "中文")}</a>
<a class="repo" href="{REPO}">GitHub ↗</a></nav>
</header>
<main>
<div class="hero">
<div class="kicker"><span class="tag">Zürich &nbsp; / &nbsp; {t("个人回忆复刻 · 仿真", "Reconstructed from memory · Simulation")}</span><span class="stamp">{REV} &nbsp; / &nbsp; ©swisstopo</span></div>
<h1>{esc(self.title)}</h1><p class="deck">{description}</p>
</div>
<figure id="lab">
<div id="groups" role="group" class="switch" aria-label="{t("任务类型", "Mission families")}"></div>
<div class="subnav"><div class="switch" role="group" id="choices" aria-label="{t("航线", "Routes")}"></div>
<a id="routes" href="routes.html?lang={self.lang}">{t("全部 69 条", "All 69 routes")} ↗</a></div>
<div class="visor"><div id="loading" role="status" hidden><span id="pending"></span>
<a href="media/flight.mp4">{t("先看视频", "Watch the film")} ↗</a></div>
<iframe title="{t("飞行回放", "Flight replay")}" id="replay" allowfullscreen></iframe></div>
<figcaption><div id="brief"><span id="notes"></span><span id="readout" aria-live="polite"></span></div>
<div class="links"><a id="full" href="demos/bend.html">{t("完整回放", "Full replay")} ↗</a>
<a id="plan" href="plan.html?lang={self.lang}">{t("编辑任务", "Edit mission")}</a>
<a id="mission" href="missions/bend.json" download>{t("下载 JSON", "Get JSON")}</a>
<a href="media/flight.mp4">{t("看短片", "Film")}</a></div></figcaption>
</figure>
<noscript><a href="media/flight.mp4">{t("查看实测回放视频", "Watch the recorded flights")}</a></noscript>
<nav class="jump" aria-label="{t("文章目录", "Article contents")}">{"".join(self.toc)}</nav>
<div class="readerBar" id="readerBar" hidden>
<button id="openReader" type="button" aria-haspopup="dialog" aria-controls="topicsDialog">
<svg viewBox="0 0 18 18" width="17" height="17" fill="none" aria-hidden="true"><path d="M1 3h2m3 0h11M1 9h2m3 0h11M1 15h2m3 0h11" stroke="currentColor" stroke-width="1.8"/></svg>
{t("目录", "Index")}</button>
<div class="readingNow"><span id="readingNo"></span><span id="readingTitle"></span></div>
<a href="{switch}" hreflang="{alternate}" data-translation="{switch}">{t("EN", "中文")}</a>
<a href="#lab" class="backToLab" aria-label="{t("回到飞行回放", "Return to replay")}">{t("回放", "Replay")} ↑</a>
<span aria-hidden="true" class="readingTrack"><i id="readingDone"></i></span>
</div>
<dialog id="topicsDialog" aria-labelledby="topicsTitle">
<div class="topicsTop"><h2 id="topicsTitle">{t("飞行笔记", "Flight notes")}</h2>
<button id="closeReader" type="button" aria-label="{t("关闭目录", "Close index")}">×</button></div>
<div class="topicQuery"><input id="topicSearch" type="search" autocomplete="off"
placeholder="{t("查找标题或正文，例如「重规划」", "Find headings or text, e.g. replan")}"
aria-label="{t("搜索本页", "Search this article")}" autofocus>
<small id="matchTotal" role="status"></small></div>
<div id="topicLinks"></div>
</dialog>
<article>
<div class="byline"><span>JuliusJu572 &nbsp; / &nbsp; {t("飞行笔记", "Flight notes")}</span><div class="bylinks"><a href="{ASSETS}/BEV-Flight-{self.lang}.pdf">{t("图文 PDF", "Illustrated PDF")} ↗</a><a href="{REPO}/blob/{REV}/{self.report}">{t("文字报告", "Text report")} ↗</a></div></div>
{chr(10).join(self.html)}
</section>
</article>
</main>
<footer><span>BEV Flight · {REV} · ©swisstopo</span>
<a href="{REPO}/blob/{REV}/THIRD_PARTY.md">{t("数据和模型署名", "Credits")}</a>
<a href="{REPO}/blob/{REV}/LICENSE">{t("许可", "License")}</a>
<a href="#top">{t("回到回放", "Back to replay")} ↑</a></footer>
</div>
<script src="gallery-data.js"></script>{script}<script src="site.js"></script><script src="bend.js"></script><script src="reader.js"></script>
</body>
</html>"""
        docs.mkdir(exist_ok=True, parents=True)
        (docs / self.page).write_text(page + "\n", encoding="utf8")
        svg = MARK.replace('aria-hidden="true"', 'xmlns="http://www.w3.org/2000/svg"')
        (docs / "mark.svg").write_text(svg + "\n", encoding="utf8")
        (dest / self.report).write_text("\n\n".join(self.md) + "\n", encoding="utf8")
        print(self.page, len(page), self.report)
