import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { I18nProvider, LANGS, STRINGS, useI18n } from "../src/app/i18n";
import { parseHash } from "../src/app/router";
import { FrozenFrame } from "../src/components/FrozenFrame";

afterEach(() => vi.unstubAllGlobals());

/** Render the provider afresh to test its initialization on reload. */
function readI18n(): ReturnType<typeof useI18n> {
  let result: ReturnType<typeof useI18n> | undefined;
  function Consumer() {
    result = useI18n();
    return null;
  }
  renderToStaticMarkup(createElement(I18nProvider, { children: createElement(Consumer) }));
  if (!result) throw new Error("I18n provider did not render");
  return result;
}

function mockBrowser(hash: string, saved: string) {
  const url = new URL("https://example.test/demo?preview=1" + hash);
  const location = Object.assign(url, {
    replace: vi.fn((hash: string) => { url.hash = hash; }),
  });
  const storage = new Map<string, string>([["deixis-lang", saved]]);
  vi.stubGlobal("location", location);
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
  });
  return { location, storage };
}

describe("i18n error strings", () => {
  it("defines a distinct image-loading error in every language", () => {
    for (const lang of LANGS) {
      expect(STRINGS[lang]["live.imageError"]).toBeTruthy();
      expect(STRINGS[lang]["live.imageError"]).not.toBe(STRINGS[lang]["status.error"]);
    }
  });
});

describe("UI translation coverage", () => {
  it("offers all six languages with non-empty strings and matching placeholders", () => {
    expect(LANGS).toEqual(["en", "tr", "de", "ja", "ko", "zh"]);
    expect(Object.keys(STRINGS).sort()).toEqual([...LANGS].sort());
    const keys = Object.keys(STRINGS.en) as (keyof typeof STRINGS.en)[];
    const placeholders = (text: string) => (text.match(/\{\w+\}/g) ?? []).sort();
    for (const lang of LANGS) {
      expect(Object.keys(STRINGS[lang]).sort()).toEqual([...keys].sort());
      for (const key of keys) {
        expect(STRINGS[lang][key].trim(), `${lang}: ${key}`).not.toBe("");
        expect(placeholders(STRINGS[lang][key]), `${lang}: ${key}`).toEqual(placeholders(STRINGS.en[key]));
      }
    }
  });
});

describe("frozen frame accessible names", () => {
  it.each([
    ["en", "Frame"],
    ["tr", "Kare"],
    ["de", "Bild"],
    ["ja", "画像"],
    ["ko", "프레임"],
    ["zh", "画面"],
  ] as const)("uses the localized fallback for %s and preserves instructions", (lang, label) => {
    mockBrowser(`#/live?lang=${lang}`, "en");
    const image = { width: 1, height: 1 } as HTMLCanvasElement;
    const render = (instruction: string) => renderToStaticMarkup(createElement(I18nProvider, {
      children: createElement(FrozenFrame, { result: { image, instruction, raw: "", answer: null, hit: null } }),
    }));
    expect(render("")).toContain(`role="img" aria-label="${label}"`);
    expect(render("the save button")).toContain('role="img" aria-label="the save button"');
  });
});

describe("language selection in the hash URL", () => {
  it.each(["ja", "ko", "zh"] as const)("recognizes %s in the URL, preferences and after reload", (lang) => {
    const { location, storage } = mockBrowser(`#/game/sticks?mode=guide&lang=${lang}&hint=1`, "en");
    expect(readI18n().lang).toBe(lang);
    expect(readI18n().t("result.try", { n: 7 })).toBe(STRINGS[lang]["result.try"].replace("{n}", "7"));
    location.hash = "#/game/sticks?mode=guide&hint=1";
    storage.set("deixis-lang", lang);
    expect(readI18n().lang).toBe(lang);
    location.hash = "#/game/sticks?mode=guide&lang=invalid&hint=1";
    expect(readI18n().lang).toBe(lang);
    storage.set("deixis-lang", "invalid");
    expect(readI18n().lang).toBe("en");

    readI18n().setLang(lang);
    expect(location.hash).toBe(`#/game/sticks?mode=guide&lang=${lang}&hint=1`);
    expect(storage.get("deixis-lang")).toBe(lang);
    expect(readI18n().lang).toBe(lang);
  });

  it.each([
    { hash: "#/game/fourrow?mode=guide&lang=de&filter=a%20b&filter=%2B&empty=", from: "de", next: "en", saved: "tr" },
    { hash: "#/game/mines?mode=auto&lang=en&flag&lang=de&return=x%3Fy%3Dz", from: "en", next: "tr", saved: "de" },
    { hash: "#/credits?lang=tr&source=home", from: "tr", next: "de", saved: "en" },
  ] as const)("keeps $next selected after reload from $hash", ({ hash, from, next, saved }) => {
    const { location, storage } = mockBrowser(hash, saved);
    const before = parseHash();
    const current = readI18n();
    expect(current.lang).toBe(from); // URL wins over storage on first load.

    current.setLang(next);

    const after = parseHash();
    expect(after.path).toBe(before.path);
    expect(after.params.getAll("lang")).toEqual([next]);
    expect([...after.params].filter(([key]) => key !== "lang")).toEqual(
      [...before.params].filter(([key]) => key !== "lang"),
    );
    expect(location.search).toBe("?preview=1");
    expect(location.replace).toHaveBeenCalledOnce();
    expect(storage.get("deixis-lang")).toBe(next);
    expect(readI18n().lang).toBe(next); // Remounting prioritizes the updated URL.
  });

  it("uses the current route even if the provider mounted before navigation", () => {
    const { location } = mockBrowser("#/?lang=en", "de");
    const current = readI18n();
    location.hash = "#/game/sticks?mode=against&hint=1";

    current.setLang("tr");

    expect(location.hash).toBe("#/game/sticks?mode=against&hint=1&lang=tr");
    expect(readI18n().lang).toBe("tr");
  });

  it("writes an explicit language parameter on the default home route", () => {
    const { location } = mockBrowser("", "en");
    readI18n().setLang("de");
    expect(location.hash).toBe("#/?lang=de");
    expect(readI18n().lang).toBe("de");
  });

  it("does not navigate when the URL already has the selected language", () => {
    const { location } = mockBrowser("#/?lang=en", "tr");
    readI18n().setLang("en");
    expect(location.replace).not.toHaveBeenCalled();
    expect(readI18n().lang).toBe("en");
  });

  it("reads the language after a literal question mark in another parameter", () => {
    mockBrowser("#/live?return=x?y=z&lang=de", "en");
    expect(readI18n().lang).toBe("de");
  });
});
