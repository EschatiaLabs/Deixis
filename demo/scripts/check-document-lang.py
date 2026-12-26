"""Check the document language against a running demo, without a model server.

Run: python demo/scripts/check-document-lang.py [http://localhost:5173]
Requires Playwright from bench/requirements.txt and its Chromium browser.
"""

import os
import sys

from playwright.sync_api import expect, sync_playwright


def check(base_url: str) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=os.environ.get("PLAYWRIGHT_CHANNEL"))
        try:
            for initial in ("en", "tr", "de", "ja", "ko", "zh"):
                context = browser.new_context()
                try:
                    page = context.new_page()
                    page.goto(f"{base_url}/#/?lang={initial}")
                    expect(page.locator("html")).to_have_attribute("lang", initial)
                    for lang in ("de", "tr", "ja", "ko", "zh", "en"):
                        page.locator("header [role=group]").get_by_role(
                            "button", name=lang, exact=True
                        ).click()
                        expect(page.locator("html")).to_have_attribute("lang", lang)
                finally:
                    context.close()
        finally:
            browser.close()
    print("Document language: initial locales and live switches passed")


if __name__ == "__main__":
    check((sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5173").rstrip("/"))
