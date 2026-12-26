import { useI18n, type StringKey } from "../app/i18n";
import { href } from "../app/router";
import { Arrow, Reticle } from "../components/controls";
import { ModelControl } from "../components/ModelControl";
import { GAME_NAMES } from "./GamePage";

interface Tile {
  path: string;
  name: string;
  desc: StringKey;
  modes: { mode: string; label: StringKey }[];
}

/** Every game with both of its modes, so each one is a click away from the title screen. */
const TILES: Tile[] = [
  {
    path: "/game/fourrow",
    name: GAME_NAMES.fourrow,
    desc: "home.fourrow",
    modes: [
      { mode: "against", label: "mode.against" },
      { mode: "guide", label: "mode.guide" },
    ],
  },
  {
    path: "/game/sticks",
    name: GAME_NAMES.sticks,
    desc: "home.sticks",
    modes: [
      { mode: "against", label: "mode.against" },
      { mode: "guide", label: "mode.guide" },
    ],
  },
  {
    path: "/game/three",
    name: GAME_NAMES.three,
    desc: "home.three",
    modes: [
      { mode: "against", label: "mode.against" },
      { mode: "guide", label: "mode.guide" },
    ],
  },
  {
    path: "/game/mines",
    name: GAME_NAMES.mines,
    desc: "home.mines",
    modes: [
      { mode: "guide", label: "mines.mode.person" },
      { mode: "auto", label: "mines.mode.deixis" },
    ],
  },
];

export function HomePage() {
  const { t } = useI18n();
  return (
    <div className="mx-auto max-w-5xl">
      <section className="pb-12 pt-4 sm:pb-16 sm:pt-10">
        <p className="flex items-center gap-2.5 font-mono text-xs uppercase tracking-[0.12em] text-muted">
          <Reticle className="size-5 text-accent" />
          {t("beta.tag")}
        </p>
        <h1 className="mt-6 font-display text-5xl font-semibold leading-[0.95] tracking-[-0.025em] text-ink [font-stretch:125%] sm:text-7xl">
          {t("home.title")}
        </h1>
        <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted text-pretty">{t("home.lede")}</p>
        <div className="mt-8 flex flex-wrap items-center gap-3">
          <span className="font-mono text-[11px] uppercase tracking-[0.08em] text-muted">{t("model.label")}</span>
          <ModelControl />
        </div>
      </section>

      <h2 className="font-mono text-xs uppercase tracking-[0.12em] text-muted">{t("nav.games")}</h2>
      <ul className="mt-4 grid gap-4 sm:grid-cols-2">
        {TILES.map((tile, index) => (
          <li key={tile.path} className="flex flex-col rounded-2xl border border-line bg-wash p-6 transition-colors hover:border-[#2a2e38] sm:p-7">
            <span className="font-mono text-xs text-muted tabular-nums">0{index + 1}</span>
            <h3 className="mt-3 font-display text-3xl font-semibold tracking-[-0.015em] text-ink [font-stretch:118%]">{tile.name}</h3>
            <p className="mt-2 text-sm leading-relaxed text-muted text-pretty">{t(tile.desc)}</p>
            <div className="mt-auto pt-6">
              <div className="divide-y divide-line border-t border-line">
                {tile.modes.map((item) => (
                  <a
                    key={item.mode}
                    href={href(tile.path, { mode: item.mode })}
                    aria-label={`${t(item.label)} – ${tile.name}`}
                    className="group flex items-center justify-between gap-4 py-3.5 text-sm font-medium text-ink transition-colors hover:text-white"
                  >
                    {t(item.label)}
                    <Arrow className="text-muted transition-[transform,color] duration-200 ease-out group-hover:translate-x-0.5 group-hover:text-accent" />
                  </a>
                ))}
              </div>
            </div>
          </li>
        ))}
        <li className="sm:col-span-2">
          <div className="flex flex-col gap-6 rounded-2xl border border-line bg-wash p-6 sm:flex-row sm:items-end sm:justify-between sm:p-7">
            <div>
              <span className="font-mono text-xs text-muted tabular-nums">05</span>
              <h3 className="mt-3 font-display text-3xl font-semibold tracking-[-0.015em] text-ink [font-stretch:118%]">{t("nav.live")}</h3>
              <p className="mt-2 max-w-lg text-sm leading-relaxed text-muted text-pretty">{t("home.live")}</p>
            </div>
            <a
              href={href("/live")}
              className="inline-flex h-11 shrink-0 items-center gap-2 self-start rounded-full bg-ink px-5 text-sm font-semibold text-paper transition-colors hover:bg-white sm:self-auto"
            >
              {t("home.openLive")}
              <Arrow />
            </a>
          </div>
        </li>
      </ul>
    </div>
  );
}
