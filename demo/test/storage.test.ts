import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

const denied = () => {
  throw new DOMException("Storage is blocked", "SecurityError");
};

// Unsaved preferences live in the module, so every test loads a fresh copy.
beforeEach(() => vi.resetModules());
afterEach(() => vi.unstubAllGlobals());

async function render(hash: string): Promise<string> {
  vi.stubGlobal("location", { hash });
  const { App } = await import("../src/app/App");
  return renderToStaticMarkup(createElement(App));
}

test.each(["#/", "#/game/sticks", "#/game/three", "#/game/mines", "#/live"])(
  "renders %s when storage is blocked",
  async (hash) => {
    vi.stubGlobal("localStorage", { getItem: denied, setItem: denied });

    expect(await render(hash)).toContain('<main id="main"');
  },
);

test("keeps changed preferences for the session when storage is blocked", async () => {
  vi.stubGlobal("localStorage", { getItem: denied, setItem: denied });
  const { writePref } = await import("../src/app/storage");

  writePref("deixis-lang", "de");
  writePref("deixis-level", "hard");
  const markup = await render("#/game/sticks?mode=guide");

  expect(markup).toContain('aria-label="Sprache"');
  expect(markup).toMatch(/aria-pressed="true"[^>]*>Schwer</);
});

test("a change wins over the old saved value when only saving fails", async () => {
  vi.stubGlobal("localStorage", { getItem: () => "easy", setItem: denied });
  const { readPref, writePref } = await import("../src/app/storage");

  expect(readPref("deixis-level")).toBe("easy");
  writePref("deixis-level", "hard");
  expect(readPref("deixis-level")).toBe("hard");
});

test("loads and saves preferences when storage works", async () => {
  const saved = new Map([["deixis-lang", "tr"]]);
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => saved.get(key) ?? null,
    setItem: (key: string, value: string) => saved.set(key, value),
  });
  const { writePref } = await import("../src/app/storage");

  expect(await render("#/")).toContain('aria-label="Dil"');
  writePref("deixis-lang", "de");
  expect(saved.get("deixis-lang")).toBe("de");
  expect(await render("#/")).toContain('aria-label="Sprache"');
});
