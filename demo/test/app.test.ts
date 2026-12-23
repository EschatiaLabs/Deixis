import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, expect, test, vi } from "vitest";
import { App } from "../src/app/App";

afterEach(() => vi.unstubAllGlobals());

test.each([
  ["en", "Language", "Main", "Footer", "Skip to content"],
  ["tr", "Dil", "Ana gezinme", "Alt bilgi gezinmesi", "İçeriğe atla"],
  ["de", "Sprache", "Hauptnavigation", "Fußzeilennavigation", "Zum Inhalt springen"],
])("renders assistive navigation labels in %s", (lang, language, main, footer, skip) => {
  vi.stubGlobal("location", { hash: `#/?lang=${lang}` });
  vi.stubGlobal("localStorage", { getItem: () => null });

  const markup = renderToStaticMarkup(createElement(App));

  expect(markup).toContain(`role="group" aria-label="${language}"`);
  expect(markup).toContain(`aria-label="${main}"`);
  expect(markup).toContain(`aria-label="${footer}"`);
  expect(markup).toContain(`>${skip}</a>`);
});
