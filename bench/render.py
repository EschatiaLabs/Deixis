"""Render the Deixis in-page apps in headless Chromium and dump exact element boxes.

For every app x locale x viewport x theme combination this writes one PNG
screenshot and one JSONL record with each interactive element's id, role,
visible text, and bounding box in screenshot pixels (device scale applied).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
APPS_DIR = BASE_DIR / "apps"

APPS = ("email", "shop", "settings", "calendar", "editor", "sheet")
LOCALES = ("en", "tr", "de", "ja", "ko", "zh", "ru")
VIEWPORTS = (
    {"name": "desktop", "width": 1280, "height": 800, "dpr": 1},
    {"name": "fullhd", "width": 1920, "height": 1080, "dpr": 1},
    {"name": "mobile", "width": 390, "height": 844, "dpr": 2},
)
VIEWPORTS_BY_NAME = {viewport["name"]: viewport for viewport in VIEWPORTS}
THEMES = ("light", "dark")
LOCALE_TAGS = {"en": "en-US", "tr": "tr-TR", "de": "de-DE", "ja": "ja-JP", "ko": "ko-KR", "zh": "zh-CN", "ru": "ru-RU"}

DUMP_SCRIPT = r"""
() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const TOL = 0.5;
  const out = [];
  document.querySelectorAll("[data-deixis-id]").forEach((el) => {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden") return;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    // Visible rect: the element rect cut by the viewport and by every
    // ancestor that clips its overflow (scroll areas, hidden panels).
    let l = Math.max(0, r.left);
    let t = Math.max(0, r.top);
    let rt = Math.min(vw, r.right);
    let b = Math.min(vh, r.bottom);
    for (let p = el.parentElement; p && p !== document.documentElement; p = p.parentElement) {
      if (/(hidden|clip|auto|scroll)/.test(getComputedStyle(p).overflow)) {
        const pr = p.getBoundingClientRect();
        l = Math.max(l, pr.left);
        t = Math.max(t, pr.top);
        rt = Math.min(rt, pr.right);
        b = Math.min(b, pr.bottom);
      }
    }
    if (rt - l <= TOL || b - t <= TOL) return;
    const clipped = l > r.left + TOL || t > r.top + TOL || rt < r.right - TOL || b < r.bottom - TOL;
    const text = (el.tagName === "SELECT"
      ? (el.options[el.selectedIndex] ? el.options[el.selectedIndex].text : "")
      : (el.innerText || "")
    ).replace(/\s+/g, " ").trim();
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    const record = {
      id: el.getAttribute("data-deixis-id"),
      role: el.getAttribute("data-role") || "",
      text,
      aria_label: el.getAttribute("aria-label") || "",
      icon_only: !text && !!el.querySelector("svg"),
      covered: !(hit && (hit === el || el.contains(hit))),
      clipped,
      rect: { x: r.x, y: r.y, width: r.width, height: r.height },
    };
    if (el.type === "range") {
      // Thumb box: the thumb is --thumb wide and travels inside the content
      // box, half a thumb in from each end (see .range in common.css).
      const style = getComputedStyle(el);
      const thumb = parseFloat(style.getPropertyValue("--thumb")) || 0;
      const inner = el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
      record.handle = {
        x: r.left + el.clientLeft + parseFloat(style.paddingLeft) + (inner - thumb) * (el.value - el.min) / (el.max - el.min),
        y: r.top + (r.height - thumb) / 2,
        width: thumb,
        height: thumb,
      };
    }
    out.push(record);
  });
  return out;
}
"""

HIDE_SCRIPT = """
(el, mode) => {
  if (mode === "removed") {
    el.style.setProperty("display", "none");
  } else {
    el.style.setProperty("visibility", "hidden");
  }
}
"""


def load_strings(locale: str, apps_dir: Path = APPS_DIR) -> dict[str, Any]:
    with (apps_dir / "locales" / f"{locale}.json").open(encoding="utf-8") as source:
        return json.load(source)


def launch_browser(playwright: Any) -> Any:
    try:
        return playwright.chromium.launch(headless=True)
    except Exception:  # noqa: BLE001
        # Containers without user namespaces (for example HF Jobs) need this.
        return playwright.chromium.launch(headless=True, args=["--no-sandbox"])


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as source:
        header = source.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Not a PNG file: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def rect_to_bbox(
    rect: dict[str, float], dpr: int, image_width: int, image_height: int
) -> list[int] | None:
    """Convert a CSS-pixel getBoundingClientRect to screenshot pixels, clipped.

    Returns None for a box that is not finite (a slider thumb without a value
    range reports Infinity) or that vanishes once clipped.
    """
    if not all(math.isfinite(rect[key]) for key in ("x", "y", "width", "height")):
        return None
    x1 = max(0, round(rect["x"] * dpr))
    y1 = max(0, round(rect["y"] * dpr))
    x2 = min(image_width, round((rect["x"] + rect["width"]) * dpr))
    y2 = min(image_height, round((rect["y"] + rect["height"]) * dpr))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return [x1, y1, x2, y2]


def render_screen(
    browser: Any,
    *,
    app: str,
    locale: str,
    viewport: dict[str, Any],
    theme: str,
    out_dir: Path,
    app_strings: dict[str, Any],
    screen_id: str | None = None,
    hide: tuple[str, str] | None = None,
    page_script: str | None = None,
) -> dict[str, Any]:
    """Render one screen and return its record. hide is (target_id, mode).

    page_script is a JavaScript function expression evaluated after the app
    reports ready and before the element dump and screenshot, so a caller can
    apply seed-driven interactions (selections, scroll offsets).
    """
    if screen_id is None:
        screen_id = f"{app}__{locale}__{viewport['name']}__{theme}"
    screens_dir = out_dir / "screens"
    screens_dir.mkdir(parents=True, exist_ok=True)
    png_path = screens_dir / f"{screen_id}.png"

    init_script = f"window.DEIXIS_LOCALE={json.dumps(LOCALE_TAGS[locale])};window.DEIXIS_STRINGS={json.dumps(app_strings)};"
    context = browser.new_context(
        viewport={"width": viewport["width"], "height": viewport["height"]},
        device_scale_factor=viewport["dpr"],
        color_scheme=theme,
        locale=LOCALE_TAGS[locale],
    )
    try:
        context.add_init_script(init_script)
        page = context.new_page()
        page.set_default_timeout(15000)
        page.goto((APPS_DIR / f"{app}.html").as_uri())
        page.wait_for_selector("body[data-deixis-ready='1']")
        if page_script:
            page.evaluate(page_script)
        if hide is not None:
            target_id, mode = hide
            page.eval_on_selector(
                f'[data-deixis-id="{target_id}"]', HIDE_SCRIPT, mode
            )
        raw_elements = page.evaluate(DUMP_SCRIPT)
        page.screenshot(path=str(png_path), full_page=False)
    finally:
        context.close()

    image_width, image_height = png_size(png_path)
    elements = []
    for raw in raw_elements:
        bbox = rect_to_bbox(raw["rect"], viewport["dpr"], image_width, image_height)
        if bbox is None:
            continue
        element = {
            "id": raw["id"],
            "role": raw["role"],
            "text": raw["text"],
            "aria_label": raw["aria_label"],
            "bbox": bbox,
        }
        if "handle" in raw:
            # Rendered thumb box of a slider, for drag starts and ends. A thumb
            # whose box is not finite gets no key, and no drag is built from it.
            handle = rect_to_bbox(
                raw["handle"], viewport["dpr"], image_width, image_height
            )
            if handle is not None:
                element["handle"] = handle
        # Flags are written only when set, so clean screens stay compact.
        for flag in ("icon_only", "clipped", "covered"):
            if raw[flag]:
                element[flag] = True
        elements.append(element)

    return {
        "screen_id": screen_id,
        "app": app,
        "locale": locale,
        "viewport": viewport["name"],
        "theme": theme,
        "device_scale_factor": viewport["dpr"],
        "image": str(png_path.relative_to(out_dir)),
        "image_size": [image_width, image_height],
        "elements": elements,
    }


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                records.append(json.loads(line))
    return records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE_DIR / "out")
    parser.add_argument("--apps", nargs="*", choices=APPS, default=list(APPS))
    parser.add_argument("--locales", nargs="*", choices=LOCALES, default=list(LOCALES))
    parser.add_argument(
        "--viewports",
        nargs="*",
        choices=list(VIEWPORTS_BY_NAME),
        default=list(VIEWPORTS_BY_NAME),
    )
    parser.add_argument("--themes", nargs="*", choices=THEMES, default=list(THEMES))
    args = parser.parse_args(argv)

    from playwright.sync_api import sync_playwright

    records = []
    with sync_playwright() as playwright:
        browser = launch_browser(playwright)
        try:
            for app in args.apps:
                for locale in args.locales:
                    app_strings = load_strings(locale)[app]
                    for viewport_name in args.viewports:
                        for theme in args.themes:
                            record = render_screen(
                                browser,
                                app=app,
                                locale=locale,
                                viewport=VIEWPORTS_BY_NAME[viewport_name],
                                theme=theme,
                                out_dir=args.out,
                                app_strings=app_strings,
                            )
                            flagged = sum(
                                1
                                for element in record["elements"]
                                if element.get("clipped") or element.get("covered")
                            )
                            records.append(record)
                            print(
                                f"rendered {record['screen_id']} "
                                f"elements={len(record['elements'])} "
                                f"icons={sum('icon_only' in e for e in record['elements'])} "
                                f"flagged={flagged}",
                                flush=True,
                            )
        finally:
            browser.close()

    jsonl_path = args.out / "screens.jsonl"
    write_jsonl(jsonl_path, records)
    print(f"wrote {len(records)} screens to {jsonl_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
