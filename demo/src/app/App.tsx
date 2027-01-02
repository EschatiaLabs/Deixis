import { I18nProvider, LANGS, useI18n } from "./i18n";
import { href, useRoute } from "./router";
import { ModelProvider } from "../model/provider";
import { ModelControl } from "../components/ModelControl";
import { DownloadBar, SettingsMenu } from "../components/Settings";
import { HomePage } from "../pages/HomePage";
import { GamePage } from "../pages/GamePage";
import { MinesPage } from "../pages/MinesPage";
import { LivePage } from "../pages/LivePage";
import { CreditsPage } from "../pages/CreditsPage";

function LangSwitcher() {
  const { lang, setLang, t } = useI18n();
  return (
    <div className="flex items-center rounded-full border border-line p-0.5 max-sm:grid max-sm:grid-cols-3 max-sm:rounded-2xl max-[360px]:order-last max-[360px]:w-full max-[360px]:grid-cols-6" role="group" aria-label={t("nav.language")}>
      {LANGS.map((code) => (
        <button
          key={code}
          type="button"
          aria-pressed={code === lang}
          onClick={() => setLang(code)}
          className={`h-7 rounded-full px-2.5 font-mono text-[11px] font-medium uppercase transition-colors max-sm:h-11 max-sm:min-w-11 ${
            code === lang ? "bg-raised text-ink shadow-[inset_0_0_0_1px_var(--color-line)]" : "text-muted hover:text-ink"
          }`}
        >
          {code}
        </button>
      ))}
    </div>
  );
}

function Header() {
  const { t } = useI18n();
  const route = useRoute();
  const gamesActive = route.path === "/" || route.path.startsWith("/game");
  const nav = [
    { path: "/", label: t("nav.games"), active: gamesActive },
    { path: "/live", label: t("nav.live"), active: route.path === "/live" },
    { path: "/credits", label: t("nav.credits"), active: route.path === "/credits" },
  ];
  return (
    <header className="z-30 border-b border-line bg-paper/85 backdrop-blur-md sm:sticky sm:top-0">
      <div className="mx-auto flex min-h-16 max-w-6xl flex-wrap items-center gap-x-5 gap-y-2 px-4 py-2.5 sm:px-6">
        <div className="flex items-center gap-2.5">
          <Wordmark />
          <span className="rounded-full border border-line px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.1em] text-muted">
            {t("beta.tag")}
          </span>
        </div>
        <nav className="flex items-center gap-1 max-sm:order-last max-sm:w-full max-sm:-mx-3" aria-label={t("nav.main")}>
          {nav.map((item) => (
            <a
              key={item.path}
              href={href(item.path)}
              aria-current={item.active ? "page" : undefined}
              className={`rounded-full px-3 py-1.5 text-sm font-medium transition-colors max-sm:py-3 ${
                item.active ? "bg-raised text-ink" : "text-muted hover:text-ink"
              }`}
            >
              {item.label}
            </a>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2 max-[360px]:w-full max-[360px]:flex-wrap max-[360px]:justify-end">
          <ModelControl compact />
          <LangSwitcher />
          <SettingsMenu />
        </div>
      </div>
      <DownloadBar />
    </header>
  );
}

/** The Deixis wordmark, linking to the launch site. */
function Wordmark({ className = "" }: { className?: string }) {
  return (
    <a
      href="https://deixisai.com"
      className={`font-display text-xl font-semibold tracking-[-0.01em] text-ink [font-stretch:125%] max-sm:py-1.5 ${className}`}
    >
      Deixis
    </a>
  );
}

function Footer() {
  const { t } = useI18n();
  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-3 px-4 py-8 text-sm text-muted sm:px-6">
        <div className="flex items-center gap-2.5">
          <Wordmark className="text-base" />
          <span className="font-mono text-[11px] uppercase tracking-[0.1em]">{t("beta.tag")}</span>
        </div>
        <nav className="flex flex-wrap items-center gap-x-5 gap-y-2 sm:ml-auto" aria-label={t("nav.footer")}>
          <a href="https://deixisai.com" className="transition-colors hover:text-ink max-sm:py-2">
            deixisai.com
          </a>
          <a href={href("/credits")} className="transition-colors hover:text-ink max-sm:py-2">
            {t("nav.credits")}
          </a>
        </nav>
      </div>
    </footer>
  );
}

function Routed() {
  const route = useRoute();
  let page = <HomePage />;
  if (route.path === "/live") page = <LivePage />;
  else if (route.path === "/credits") page = <CreditsPage />;
  else if (route.path === "/game/mines") page = <MinesPage />;
  else if (route.path === "/game/fourrow" || route.path === "/game/sticks" || route.path === "/game/three") {
    page = <GamePage game={route.path.slice("/game/".length) as "fourrow" | "sticks" | "three"} />;
  }
  // Keyed by path: every page mounts fresh (as before) and settles in.
  return (
    <div key={route.path} className="page-in">
      {page}
    </div>
  );
}

function SkipLink() {
  const { t } = useI18n();
  return (
    <a
      href="#main"
      onClick={(event) => {
        event.preventDefault();
        document.getElementById("main")?.focus();
      }}
      className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded-full focus:bg-ink focus:px-3 focus:py-2 focus:text-sm focus:text-paper"
    >
      {t("nav.skip")}
    </a>
  );
}

export function App() {
  return (
    <I18nProvider>
      <ModelProvider>
        <div className="flex min-h-[100dvh] flex-col">
          <SkipLink />
          <Header />
          <main id="main" tabIndex={-1} className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 outline-none sm:px-6 sm:py-12">
            <Routed />
          </main>
          <Footer />
        </div>
      </ModelProvider>
    </I18nProvider>
  );
}
