"""Bundle the shared GL renderer in the bilingual, georeferenced city camera."""

from pathlib import Path

from bevflight.report import city_js

if __name__ == "__main__":
    src = Path(__file__).resolve().parents[1]
    folder = src / "src/bevflight"
    html = (folder / "explorer.html").read_text(encoding="utf8")
    html = html.replace("__CITY_JS__", city_js()).replace(
        "__WALK_JS__", (folder / "explorer.js").read_text("utf8")
    )
    (src / "docs/city.html").write_text(html, encoding="utf8")
