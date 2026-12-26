import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, expect, test, vi } from "vitest";
import { I18nProvider } from "../src/app/i18n";
import { DownloadBar } from "../src/components/Settings";

vi.mock("../src/model/provider", () => ({
  useModel: () => ({ browser: { status: "loading", loaded: 1, total: 4, cached: false } }),
}));

afterEach(() => vi.unstubAllGlobals());

test.each([
  ["en", "Downloading the browser model"],
  ["tr", "Tarayıcı modeli indiriliyor"],
  ["de", "Browser-Modell wird geladen"],
])("names the download progress bar in %s", (lang, name) => {
  vi.stubGlobal("location", { hash: `#/?lang=${lang}` });
  vi.stubGlobal("localStorage", { getItem: () => null });

  const markup = renderToStaticMarkup(createElement(I18nProvider, null, createElement(DownloadBar)));

  expect(markup).toContain(`role="progressbar" aria-label="${name}" aria-valuenow="25"`);
});
