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

test.each([
  {
    lang: "en",
    against: "Play against Deixis",
    guide: "Play a bot, Deixis guides",
    person: "I play",
    auto: "Deixis plays",
  },
  {
    lang: "tr",
    against: "Deixis'e karşı",
    guide: "Bota karşı, Deixis yol gösterir",
    person: "Ben oynarım",
    auto: "Deixis oynasın",
  },
  {
    lang: "de",
    against: "Gegen Deixis",
    guide: "Gegen den Bot, Deixis hilft",
    person: "Ich spiele",
    auto: "Deixis spielt",
  },
])("names all eight game-mode links in $lang without changing their visible labels", ({ lang, against, guide, person, auto }) => {
  vi.stubGlobal("location", { hash: `#/?lang=${lang}` });
  vi.stubGlobal("localStorage", { getItem: () => null });

  const markup = renderToStaticMarkup(createElement(App));
  const links = [...markup.matchAll(/<a\b([^>]*)>([\s\S]*?)<\/a>/g)].filter(
    ([, attributes]) => attributes.includes('href="#/game/'),
  );
  expect(links).toHaveLength(8);

  const games = [
    { path: "fourrow", name: "Fourfall", modes: [["against", against], ["guide", guide]] },
    { path: "sticks", name: "Stickrows", modes: [["against", against], ["guide", guide]] },
    { path: "three", name: "Threefold", modes: [["against", against], ["guide", guide]] },
    { path: "mines", name: "Minefield", modes: [["guide", person], ["auto", auto]] },
  ];
  for (const { path, name, modes } of games) {
    for (const [mode, label] of modes) {
      const link = links.find(([, attributes]) => attributes.includes(`href="#/game/${path}?mode=${mode}"`));
      expect(link, `${path}/${mode}`).toBeDefined();
      // React escapes apostrophes when rendering the Turkish visible label and aria-label.
      const escapedLabel = label.replaceAll("'", "&#x27;");
      expect(link?.[1]).toContain(`aria-label="${escapedLabel} – ${name}"`);
      expect(link?.[2].split("<svg")[0]).toBe(escapedLabel);
    }
  }
});
