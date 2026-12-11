"""Take Playwright screenshots of the built demo against the Space app.

Starts the Space app with FAKE_MODEL=1 (recorded answers, CPU), drives every
game in both modes plus Minefield and the Live page at two viewports in
English, Turkish and German, in Chromium and in WebKit (the phone pass in
WebKit uses the iPhone 14 device profile), and writes a full-page PNG of
every page into --out (default demo/shots/). Fails when a page logs a console
error, when a button or link label wraps onto more than one line, when
anything overflows its box or the viewport, when a text of a Turkish or
German page is still the English string, or when a button or a navigation
link is smaller than 44 x 44 px on the phone.

Two more states per language: the waiting state (an answer held back in the
browser, "Deixis is thinking" must show) and the failure state (a second
server with FAKE_FAIL=1: the game goes on with the engine's move and says the
request failed; guidance and Live say Deixis could not answer).

Run: python3 demo/scripts/take_shots.py [--browser both] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright
from space_server import start

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "shots"

VIEWPORTS = [(390, 844), (1440, 900)]
LANGS = ["en", "tr", "de"]
GAMES = ["fourrow", "sticks", "three"]
MODES = ["against", "guide"]
ASK_LABEL = {"en": "Ask Deixis", "tr": "Deixis'e sor", "de": "Deixis fragen"}
GUIDE_LABEL = {"en": "Guide", "tr": "İpucu", "de": "Tipp"}
TAP_MIN = 44  # px, the smallest side of a button or navigation link on the phone
CLICK_TARGET = {
    "fourrow": "fourrow_col_4",
    "sticks": "sticks_stick_4_3",
    "three": "three_cell_2_2",
}

READY_JS = """(sel) => {
  const frame = document.querySelector('iframe');
  const doc = frame && frame.contentDocument;
  return Boolean(doc && doc.body && doc.querySelector(sel));
}"""

CLICK_JS = """(id) => {
  const doc = document.querySelector('iframe').contentDocument;
  const el = doc.querySelector(`[data-deixis-id="${id}"]`);
  if (!el) throw new Error(`no element ${id}`);
  el.click();
}"""


FONTS_JS = """() => {
  const frame = document.querySelector('iframe');
  return Promise.all([
    document.fonts.ready,
    frame && frame.contentDocument ? frame.contentDocument.fonts.ready : null,
  ]);
}"""

LAYOUT_JS = """() => {
  const problems = [];
  const spilled = [];
  const describe = (el) => {
    const cls = typeof el.className === "string" ? el.className.trim().split(/\\s+/).slice(0, 3).join(".") : "";
    const text = (el.textContent || "").trim().slice(0, 40);
    return `<${el.tagName.toLowerCase()}${cls ? `.${cls}` : ""}>${text ? ` "${text}"` : ""}`;
  };
  const scan = (doc, where) => {
    const width = doc.documentElement.clientWidth;
    if (doc.documentElement.scrollWidth > width) {
      problems.push(`${where}: scrolls sideways (${doc.documentElement.scrollWidth} px in ${width} px)`);
    }
    for (const el of doc.querySelectorAll("body *")) {
      const box = el.getBoundingClientRect();
      if (box.width <= 1 || box.height <= 1) continue;
      if (box.right > width + 0.5 || box.left < -0.5) {
        problems.push(
          `${where}: ${describe(el)} outside the viewport (${Math.round(box.left)} to ${Math.round(box.right)} px)`,
        );
      }
      if (doc.defaultView.getComputedStyle(el).overflowX === "visible" && el.scrollWidth > el.clientWidth + 1) {
        spilled.push({ el, text: `${where}: ${describe(el)} overflows its box (${el.scrollWidth} px in ${el.clientWidth} px)` });
      }
    }
    for (const el of doc.querySelectorAll("button, a")) {
      const name = `${where}: ${describe(el)}`;
      const walker = doc.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (!node.nodeValue.trim()) continue;
        const range = doc.createRange();
        range.selectNodeContents(node);
        const tops = new Set(
          Array.from(range.getClientRects())
            .filter((rect) => rect.width > 0)
            .map((rect) => Math.round(rect.top)),
        );
        if (tops.size > 1) {
          problems.push(`${name} wraps onto ${tops.size} lines`);
          break;
        }
      }
    }
    for (const item of spilled) {
      if (!spilled.some((other) => other !== item && item.el.contains(other.el))) problems.push(item.text);
    }
  };
  scan(document, "page");
  const frame = document.querySelector("iframe");
  if (frame && frame.contentDocument) scan(frame.contentDocument, "board");
  return problems;
}"""


def check_layout(page, name: str) -> list[str]:
    page.evaluate(FONTS_JS)
    return [f"{name}: {problem}" for problem in page.evaluate(LAYOUT_JS)]


def wait_ready(page, ready_sel: str) -> None:
    deadline = time.time() + 30
    while True:
        try:
            if page.evaluate(READY_JS, ready_sel):
                return
        except Exception:  # noqa: BLE001, S110  # a failed check means not rendered yet; keep polling
            pass
        if time.time() > deadline:
            raise RuntimeError("the board never rendered")
        time.sleep(0.3)


def click_in_board(page, ready_sel: str, target: str) -> None:
    # The bench page runs in a same-origin iframe; drive it through
    # contentDocument because Playwright's frame tracking is flaky here.
    wait_ready(page, ready_sel)
    page.evaluate(CLICK_JS, target)


def ui_strings() -> dict[str, dict[str, str]]:
    """The app's strings per language, read from src/app/i18n.tsx."""
    strings: dict[str, dict[str, str]] = {}
    lang = None
    for line in (ROOT / "src" / "app" / "i18n.tsx").read_text(encoding="utf-8").splitlines():
        block = re.match(r"^  (en|tr|de): \{$", line)
        if block:
            lang = block.group(1)
            strings[lang] = {}
            continue
        entry = re.match(r'^    "([\w.]+)": (".*"),$', line)
        if lang and entry:
            strings[lang][entry.group(1)] = json.loads(entry.group(2))
    return strings


def english_only(lang: str, strings: dict[str, dict[str, str]]) -> list[str]:
    """English texts that have a different text in `lang`: the app's own and the board's."""
    texts = {value for key, value in strings["en"].items() if strings[lang].get(key, value) != value}
    locales = ROOT / "public" / "bench" / "locales"
    english = json.loads((locales / "en.json").read_text(encoding="utf-8"))
    local = json.loads((locales / f"{lang}.json").read_text(encoding="utf-8"))
    for game, entries in english.items():
        for key, value in entries.items():
            if "{" not in value and local.get(game, {}).get(key, value) != value:
                texts.add(value)
    return sorted(texts)


TEXTS_JS = """(english) => {
  const found = [];
  const scan = (doc, where) => {
    const walker = doc.createTreeWalker(doc.body, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const text = node.nodeValue.trim();
      if (!text) continue;
      const box = node.parentElement.getBoundingClientRect();
      if (box.width <= 1 || box.height <= 1) continue;
      if (english.includes(text) || /^[a-z]+(\\.[a-zA-Z]+)+$/.test(text)) found.push(`${where}: "${text}" is not translated`);
    }
  };
  scan(document, "page");
  const frame = document.querySelector("iframe");
  if (frame && frame.contentDocument && frame.contentDocument.body) scan(frame.contentDocument, "board");
  return found;
}"""

TAP_JS = """(min) => {
  const small = [];
  for (const el of document.querySelectorAll("button, header a, main a.flex")) {
    const box = el.getBoundingClientRect();
    if (box.width <= 1 || box.height <= 1) continue;
    if (box.width < min - 0.5 || box.height < min - 0.5) {
      small.push(`"${(el.textContent || "").trim().slice(0, 30)}" is ${Math.round(box.width)} x ${Math.round(box.height)} px`);
    }
  }
  return small;
}"""

BOARD_COUNT_JS = """(sel) => document.querySelector('iframe').contentDocument.querySelectorAll(sel).length"""
COUNT_SEL = {"fourrow": ".disc", "sticks": ".stick", "three": "#tgrid svg"}


def is_answer(url: str) -> bool:
    return "/call/answer" in url


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", choices=["chromium", "webkit", "both"], default="both")
    parser.add_argument("--out", type=Path, default=SHOTS)
    args = parser.parse_args()
    if not (ROOT / "dist").is_dir():
        print("dist/ missing: run pnpm build first", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    strings = ui_strings()
    errors: list[str] = []
    layout: list[str] = []
    states: list[str] = []
    counts: dict[str, int] = {}
    browsers = ["chromium", "webkit"] if args.browser == "both" else [args.browser]

    def goto(page, url: str) -> None:
        # Full reload so every shot starts from a fresh app state.
        page.goto("about:blank")
        page.goto(url)

    def open_page(p, browser, name: str, width: int, height: int, tag: str):
        """A page of the viewport; the phone in WebKit is the iPhone 14 profile."""
        if name == "webkit" and width < 500:
            context = browser.new_context(**p.devices["iPhone 14"])
        else:
            context = browser.new_context(viewport={"width": width, "height": height})
        page = context.new_page()
        page.on("console",
                lambda msg: errors.append(f"{tag}: {msg.text} {msg.location.get('url', '')}") if msg.type == "error" else None)
        page.on("pageerror", lambda exc: errors.append(f"{tag}: {exc}"))
        return page

    def snap(page, name: str, lang: str, phone: bool) -> None:
        layout.extend(check_layout(page, name))
        if lang != "en":
            layout.extend(f"{name}: {line}" for line in page.evaluate(TEXTS_JS, english_only(lang, strings)))
        if phone:
            layout.extend(f"{name}: {line}" for line in page.evaluate(TAP_JS, TAP_MIN))
        page.screenshot(path=args.out / f"{name}.png", full_page=True)
        group = name.split("_")[0] + " " + " ".join(name.split("_")[-3:-1])
        counts[group] = counts.get(group, 0) + 1

    def expect_text(page, text: str, name: str, what: str) -> bool:
        try:
            page.get_by_text(text, exact=False).first.wait_for(timeout=15000)
            return True
        except Exception:  # noqa: BLE001  # a missing text is recorded as a failed state
            states.append(f"{name}: {what}: \"{text}\" was not shown")
            return False

    def pages(p, browser, name: str, base: str) -> None:
        for width, height in VIEWPORTS:
            phone = width < 500
            for lang in LANGS:
                tag = f"{name}_{width}x{height}_{lang}"
                page = open_page(p, browser, name, width, height, tag)

                goto(page, f"{base}/#/?lang={lang}")
                page.wait_for_selector("text=Fourfall")
                snap(page, f"home_{tag}", lang, phone)

                goto(page, f"{base}/#/credits?lang={lang}")
                page.wait_for_selector("text=connect-four-ai-wasm")
                snap(page, f"credits_{tag}", lang, phone)

                live_upload = args.out / f"home_{tag}.png"
                for game in GAMES:
                    for mode in MODES:
                        goto(page, f"{base}/#/game/{game}?lang={lang}&mode={mode}")
                        click_in_board(page, ".board .cell, .stick, .tcell", CLICK_TARGET[game])
                        if mode == "guide":
                            page.wait_for_timeout(500)
                            page.get_by_role("button", name=GUIDE_LABEL[lang]).click()
                        page.wait_for_selector("aside figure canvas", timeout=30000)
                        page.wait_for_timeout(300)
                        snap(page, f"{game}_{mode}_{tag}", lang, phone)

                goto(page, f"{base}/#/game/mines?lang={lang}")
                click_in_board(page, ".mcell.cov", "mines_cell_5_5")
                page.wait_for_timeout(300)
                page.get_by_role("button", name=ASK_LABEL[lang]).click()
                page.wait_for_selector("aside figure canvas", timeout=30000)
                page.wait_for_timeout(300)
                snap(page, f"mines_guide_{tag}", lang, phone)

                goto(page, f"{base}/#/game/mines?lang={lang}&mode=auto")
                page.wait_for_selector("aside figure canvas", timeout=60000)
                page.wait_for_timeout(500)
                snap(page, f"mines_auto_{tag}", lang, phone)

                goto(page, f"{base}/#/live?lang={lang}")
                page.set_input_files('input[type="file"]', live_upload)
                page.wait_for_selector("section figure canvas")
                page.fill("#live-request", "the save button")
                page.get_by_role("button", name=ASK_LABEL[lang]).click()
                page.wait_for_selector("section figcaption", timeout=30000)
                page.wait_for_timeout(300)
                snap(page, f"live_{tag}", lang, phone)

                # The waiting state: the answer is held back until the page was looked at.
                held: list = []
                page.route(is_answer, lambda route, held=held: held.append(route))
                thinking = strings[lang]["status.thinking"]
                goto(page, f"{base}/#/game/three?lang={lang}&mode=against")
                click_in_board(page, ".tcell", CLICK_TARGET["three"])
                expect_text(page, thinking, f"waiting_three_{tag}", "the waiting state")
                snap(page, f"waiting_three_{tag}", lang, phone)
                goto(page, f"{base}/#/live?lang={lang}")
                page.set_input_files('input[type="file"]', live_upload)
                page.wait_for_selector("section figure canvas")
                page.fill("#live-request", "the save button")
                page.get_by_role("button", name=ASK_LABEL[lang]).click()
                expect_text(page, thinking, f"waiting_live_{tag}", "the waiting state")
                snap(page, f"waiting_live_{tag}", lang, phone)
                page.unroute(is_answer)
                for route in held:
                    try:
                        route.abort()
                    except Exception:  # noqa: BLE001, S110  # aborting an already-gone route is fine
                        pass
                page.context.close()

    def failing(p, browser, name: str, base: str) -> None:
        """Every Deixis call fails: the pages say so and the games go on."""
        for width, height in VIEWPORTS:
            phone = width < 500
            for lang in LANGS:
                tag = f"{name}_{width}x{height}_{lang}"
                # The failing calls log console errors by design; they are not collected here.
                if name == "webkit" and phone:
                    context = browser.new_context(**p.devices["iPhone 14"])
                else:
                    context = browser.new_context(viewport={"width": width, "height": height})
                page = context.new_page()
                failed = strings[lang]["turn.failed"]
                no_answer = strings[lang]["status.error"]

                for game in GAMES:
                    shot = f"failed_{game}_against_{tag}"
                    goto(page, f"{base}/#/game/{game}?lang={lang}&mode=against")
                    wait_ready(page, ".board .cell, .stick, .tcell")
                    before = page.evaluate(BOARD_COUNT_JS, COUNT_SEL[game])
                    click_in_board(page, ".board .cell, .stick, .tcell", CLICK_TARGET[game])
                    if expect_text(page, failed, shot, "the failed turn"):
                        after = page.evaluate(BOARD_COUNT_JS, COUNT_SEL[game])
                        moved = before - after if game == "sticks" else after - before
                        if moved < 2:
                            states.append(f"{shot}: the engine's move was not played after the failed call")
                    snap(page, shot, lang, phone)

                shot = f"failed_three_guide_{tag}"
                goto(page, f"{base}/#/game/three?lang={lang}&mode=guide")
                click_in_board(page, ".tcell", CLICK_TARGET["three"])
                page.wait_for_timeout(500)
                page.get_by_role("button", name=GUIDE_LABEL[lang]).click()
                expect_text(page, no_answer, shot, "the failed guidance")
                snap(page, shot, lang, phone)

                shot = f"failed_mines_guide_{tag}"
                goto(page, f"{base}/#/game/mines?lang={lang}")
                click_in_board(page, ".mcell.cov", "mines_cell_5_5")
                page.wait_for_timeout(300)
                page.get_by_role("button", name=ASK_LABEL[lang]).click()
                expect_text(page, no_answer, shot, "the failed guidance")
                snap(page, shot, lang, phone)

                shot = f"failed_live_{tag}"
                goto(page, f"{base}/#/live?lang={lang}")
                page.set_input_files('input[type="file"]', args.out / f"home_{tag}.png")
                page.wait_for_selector("section figure canvas")
                page.fill("#live-request", "the save button")
                page.get_by_role("button", name=ASK_LABEL[lang]).click()
                expect_text(page, no_answer, shot, "the failed Live request")
                snap(page, shot, lang, phone)
                context.close()

    for extra_env, run in ((None, pages), ({"FAKE_FAIL": "1"}, failing)):
        server, base = start(extra_env)
        try:
            with sync_playwright() as p:
                for name in browsers:
                    # WEBKIT_PATH: a WebKit launcher for hosts that lack its system libraries.
                    path = os.environ.get("WEBKIT_PATH") if name == "webkit" else None
                    # This host's network changes break page loads at random (net::ERR_NETWORK_CHANGED in
                    # Chromium), so a pass that fails is run again from a clean slate, up to five times.
                    for attempt in range(5):
                        kept = (list(errors), list(layout), list(states), dict(counts))
                        browser = getattr(p, name).launch(executable_path=path)
                        try:
                            run(p, browser, name, base)
                            break
                        except Exception:
                            if attempt == 4:
                                raise
                            errors[:], layout[:], states[:] = kept[0], kept[1], kept[2]
                            counts.clear()
                            counts.update(kept[3])
                        finally:
                            browser.close()
        except Exception:
            print("console errors before the failure:", file=sys.stderr)
            for line in dict.fromkeys(errors):
                print(f"  {line}", file=sys.stderr)
            raise
        finally:
            server.terminate()
            server.wait(timeout=10)

    shots = sum(counts.values())
    print(f"{shots} screenshots written to {args.out}")
    # A load the host network broke is not a page defect.
    console = [line for line in sorted(set(errors)) if "favicon" not in line and "ERR_NETWORK_CHANGED" not in line]
    problems = {"console errors": console, "layout, text and tap target problems": layout, "state problems": states}
    lines = ["| browser | viewport | pages shot | console errors | layout, text, tap problems | state problems |",
             "|---|---|---|---|---|---|"]
    for name in browsers:
        for width, height in VIEWPORTS:
            key = f"{name}_{width}x{height}"
            pages_shot = sum(count for group, count in counts.items() if f"{name} {width}x{height}" in group)
            lines.append(f"| {name} | {width}x{height} | {pages_shot} | {sum(key in line for line in console)} | "
                         f"{sum(key in line for line in layout)} | {sum(key in line for line in states)} |")
    table = "\n".join(lines)
    for title, found in problems.items():
        if found:
            table += f"\n\n{title}:\n" + "\n".join(f"- {line}" for line in found)
    (args.out / "ui-table.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    if any(problems.values()):
        return 1
    print(f"no console error, wrapped label, overflow, English text or small tap target on {shots} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
