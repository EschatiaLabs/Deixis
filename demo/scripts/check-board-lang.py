"""Check live board language changes against a running demo, without a model.

Run: python demo/scripts/check-board-lang.py [http://localhost:5173]
Requires Playwright from bench/requirements.txt and its Chromium browser.
Set PLAYWRIGHT_CHANNEL=msedge to use an installed Microsoft Edge instead.
"""

import json
import os
import sys
from functools import partial
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from playwright.sync_api import expect, sync_playwright

SNAPSHOT = """() => {
  const doc = document.querySelector('iframe').contentDocument;
  return Array.from(doc.querySelectorAll('[data-role=cell], [data-role=stick]'), el => {
    const copy = el.cloneNode(true);
    copy.removeAttribute('aria-label');
    return copy.outerHTML;
  });
}"""
LOCALES = Path(__file__).parent.parent / "public" / "bench" / "locales"


def check(base_url: str) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=os.environ.get("PLAYWRIGHT_CHANNEL"))
        try:
            for game, target in (
                ("fourrow", "fourrow_col_1"),
                ("sticks", "sticks_stick_4_7"),
                ("three", "three_cell_1_1"),
                ("mines", "mines_cell_1_1"),
            ):
                context = browser.new_context()
                try:
                    page = context.new_page()
                    mode = "guide" if game == "mines" else "against"
                    page.goto(f"{base_url}/#/game/{game}?lang=en&mode={mode}")
                    board = page.frame_locator("iframe")
                    cell = board.locator(f'[data-deixis-id="{target}"]')
                    expect(cell).to_be_visible()
                    before = page.evaluate(SNAPSHOT)
                    cell.click(button="right" if game == "mines" else "left")
                    page.wait_for_function(
                        f"before => JSON.stringify(({SNAPSHOT})()) !== JSON.stringify(before)", arg=before
                    )
                    assert page.evaluate(SNAPSHOT) != before, f"{game}: move was not applied"
                    position = page.evaluate(SNAPSHOT)
                    first_cell = board.locator("[data-role=cell], [data-role=stick]").first
                    english_label = first_cell.get_attribute("aria-label")
                    assert english_label
                    score = page.locator("main dl dd").all_text_contents()
                    original_url = urlsplit(page.url)
                    original_route, _, original_query = original_url.fragment.partition("?")
                    original_params = parse_qsl(original_query, keep_blank_values=True)
                    page.evaluate(
                        "window.originalBoardDocument = document.querySelector('iframe').contentDocument"
                    )
                    for lang in ("tr", "de", "ja", "ko", "zh", "en"):
                        page.locator("header [role=group]").get_by_role("button", name=lang, exact=True).click()
                        expect(board.locator("html")).to_have_attribute("lang", lang)
                        strings = json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8"))[game]
                        expect(board.locator("[data-i18n=rules]")).to_have_text(strings["rules"])
                        if lang == "en":
                            expect(first_cell).to_have_attribute("aria-label", english_label)
                        else:
                            expect(first_cell).not_to_have_attribute("aria-label", english_label)
                        assert page.evaluate(
                            "document.querySelector('iframe').contentDocument === window.originalBoardDocument"
                        )
                        assert page.evaluate(SNAPSHOT) == position, f"{game}: position changed in {lang}"
                        assert page.locator("main dl dd").all_text_contents() == score
                        current_url = urlsplit(page.url)
                        current_route, _, current_query = current_url.fragment.partition("?")
                        current_params = parse_qsl(current_query, keep_blank_values=True)
                        assert current_url._replace(fragment="") == original_url._replace(fragment="")
                        assert current_route == original_route, f"{game}: route changed"
                        assert [(key, value) for key, value in current_params if key != "lang"] == [
                            (key, value) for key, value in original_params if key != "lang"
                        ], f"{game}: mode or another parameter changed"
                        assert [value for key, value in current_params if key == "lang"] == [lang]
                    # An older locale request must not overwrite a later selection.
                    delayed = []
                    page.route("**/bench/locales/tr.json", partial(list.append, delayed))
                    switcher = page.locator("header [role=group]")
                    with page.expect_request("**/bench/locales/tr.json"):
                        switcher.get_by_role("button", name="tr", exact=True).click()
                    switcher.get_by_role("button", name="de", exact=True).click()
                    expect(board.locator("html")).to_have_attribute("lang", "de")
                    assert len(delayed) == 1
                    delayed[0].fulfill(
                        content_type="application/json",
                        body=(LOCALES / "tr.json").read_text(encoding="utf-8"),
                    )
                    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                    expect(board.locator("html")).to_have_attribute("lang", "de")
                    assert page.evaluate(SNAPSHOT) == position
                    print(f"{game}: live labels, position, score and mode passed")
                finally:
                    context.close()
        finally:
            browser.close()


if __name__ == "__main__":
    check((sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5173").rstrip("/"))
