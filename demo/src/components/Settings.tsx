import { useEffect, useRef, useState } from "react";
import { useI18n } from "../app/i18n";
import type { EngineChoice } from "../model/engine";
import { useModel } from "../model/provider";
import { SegmentedControl } from "./controls";

function megabytes(bytes: number): string {
  return `${Math.round(bytes / 2 ** 20)} MB`;
}

/** The browser engine's state in a few words, with the download share while it loads. */
export function EngineStatus() {
  const { t } = useI18n();
  const { browser, webgpu, model, engine, loadBrowser } = useModel();
  if (engine === "server") return null;
  if (model === "deixis-4b") return <p className="text-xs text-muted">{t("engine.only08")}</p>;
  if (!webgpu) return <p className="text-xs text-muted">{t("engine.noWebgpu")}</p>;
  if (browser.status === "failed") return <p className="text-xs text-muted">{t("engine.failed")}</p>;
  if (browser.status === "ready") return <p className="text-xs text-ink">{t("engine.ready")}</p>;
  if (browser.status === "loading") {
    const share = browser.total ? Math.floor((browser.loaded / browser.total) * 100) : 0;
    return (
      <p className="text-xs text-muted tabular-nums">
        {t("engine.loading")} {share}%{browser.total ? ` · ${megabytes(browser.loaded)} / ${megabytes(browser.total)}` : ""}
      </p>
    );
  }
  return (
    <button type="button" onClick={loadBrowser} className="text-xs font-medium text-ink underline decoration-muted underline-offset-2 hover:decoration-ink">
      {t("engine.loadNow")}
    </button>
  );
}

/** A slim bar under the header while the browser model downloads (first visit only; a cached load shows none). */
export function DownloadBar() {
  const { t } = useI18n();
  const { browser } = useModel();
  if (browser.status !== "loading" || !browser.total || browser.cached) return null;
  const share = Math.min(100, (browser.loaded / browser.total) * 100);
  return (
    <div className="h-0.5 w-full bg-line" role="progressbar" aria-label={t("engine.loading")} aria-valuenow={Math.floor(share)} aria-valuemin={0} aria-valuemax={100}>
      <div className="h-full bg-accent transition-[width] duration-200" style={{ width: `${share}%` }} />
    </div>
  );
}

export function SettingsMenu() {
  const { t } = useI18n();
  const { engine, setEngine } = useModel();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (event: PointerEvent) => {
      if (!ref.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => event.key === "Escape" && setOpen(false);
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        aria-expanded={open}
        aria-label={t("settings.label")}
        onClick={() => setOpen((value) => !value)}
        className="flex size-8 items-center justify-center rounded-full border border-line text-muted transition-colors hover:border-muted hover:text-ink aria-expanded:border-muted aria-expanded:text-ink max-sm:size-11"
      >
        <svg viewBox="0 0 20 20" className="size-4" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
          <path d="M3 6h9m4 0h1M3 14h1m4 0h9" strokeLinecap="round" />
          <circle cx="14" cy="6" r="2" />
          <circle cx="6" cy="14" r="2" />
        </svg>
      </button>
      {open ? (
        <div className="absolute right-0 top-full z-40 mt-2 w-72 rounded-2xl border border-line bg-wash p-4 shadow-card">
          <p className="mb-2.5 font-mono text-[11px] uppercase tracking-[0.08em] text-muted">{t("engine.label")}</p>
          <SegmentedControl
            label={t("engine.label")}
            value={engine}
            onChange={(next: EngineChoice) => setEngine(next)}
            options={[
              { value: "auto" as EngineChoice, label: t("engine.auto") },
              { value: "browser" as EngineChoice, label: t("engine.browser") },
              { value: "server" as EngineChoice, label: t("engine.server") },
            ]}
          />
          <div className="mt-3">
            <EngineStatus />
          </div>
        </div>
      ) : null}
    </div>
  );
}

/** "in your browser (WebGPU) · 0.4 s" or "server · 1.3 s". */
export function useEngineNote(): (engine: "browser" | "server", ms: number) => string {
  const { t } = useI18n();
  return (engine, ms) => `${t(engine === "browser" ? "engine.ranBrowser" : "engine.ranServer")} · ${(ms / 1000).toFixed(1)} s`;
}
