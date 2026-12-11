"""Compose one contact sheet PNG per game from the rendered screens.

Each sheet tiles the s0 screen of every locale x theme x viewport combo the
brief asks for (en and ja, light and dark, mobile and desktop), so the visual
state of a game can be reviewed in one image. Sheets are written to
out/sheets/<game>.png. Composition happens in headless Chromium, so no image
library is needed.
"""

from __future__ import annotations

import argparse
import base64
import html
import sys
from collections.abc import Sequence
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))

GAMES = ("fourrow", "sticks", "three", "mines")
LOCALES = ("en", "ja")
THEMES = ("light", "dark")
VIEWPORTS = ("desktop", "mobile")
TILE_HEIGHT = 380

PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background: #d7dae0; font-family: system-ui, sans-serif; padding: 18px; }}
h1 {{ font-size: 20px; color: #1c1e21; margin-bottom: 12px; }}
.row {{ display: flex; gap: 12px; margin-bottom: 12px; }}
.tile {{ background: #ffffff; border: 1px solid #b9bec7; border-radius: 8px; padding: 6px; }}
.tile img {{ display: block; height: {tile}px; border-radius: 4px; }}
.tile .cap {{ font-size: 12px; color: #4b5563; padding-top: 4px; text-align: center; }}
</style></head><body>
<h1>{title}</h1>
{rows}
</body></html>"""


def build_sheet(browser, game: str, out_dir: Path, sheets_dir: Path) -> Path | None:
    rows_html = []
    missing = []
    for viewport in VIEWPORTS:
        tiles = []
        for locale in LOCALES:
            for theme in THEMES:
                png = out_dir / "screens" / f"{game}__{locale}__{viewport}__{theme}__s0.png"
                if not png.exists():
                    missing.append(png.name)
                    continue
                caption = f"{locale} {theme} {viewport}"
                data = base64.b64encode(png.read_bytes()).decode("ascii")
                tiles.append(
                    f'<div class="tile"><img src="data:image/png;base64,{data}"><div class="cap">{html.escape(caption)}</div></div>'
                )
        rows_html.append(f'<div class="row">{"".join(tiles)}</div>')
    if missing:
        print(f"{game}: missing screens: {', '.join(missing)}")
        return None
    page_html = PAGE.format(tile=TILE_HEIGHT, title=html.escape(game), rows="\n".join(rows_html))
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.set_content(page_html)
    page.wait_for_timeout(300)
    target = sheets_dir / f"{game}.png"
    page.screenshot(path=str(target), full_page=True)
    page.close()
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE_DIR / "out")
    parser.add_argument("--games", nargs="*", choices=GAMES, default=list(GAMES))
    args = parser.parse_args(argv)

    sheets_dir = args.out / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    import render
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = render.launch_browser(playwright)
        try:
            for game in args.games:
                target = build_sheet(browser, game, args.out, sheets_dir)
                if target is not None:
                    print(f"wrote {target}")
        finally:
            browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
