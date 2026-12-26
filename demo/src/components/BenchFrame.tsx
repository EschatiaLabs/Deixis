import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import type { BoardMark } from "../model/turn";
import { toCanvas } from "html-to-image";
import type { GameId, Locale } from "../instructions";
import type { BoxPx } from "../model/hit";
import { loadBenchStrings, type BenchStrings } from "../model/benchStrings";
import { stageFor } from "../model/stage";

export const STAGE_WIDTH = 1280;
export const STAGE_HEIGHT = 800;

export interface BenchFrameHandle {
  /** Push a new position into the rendered page. */
  sync(position: unknown): void;
  /** Capture the stage at its bench render size (stageFor), the frame the model sees. */
  capture(): Promise<HTMLCanvasElement>;
  /** Element boxes in stage pixels, in the order of the given ids. */
  boxes(ids: string[]): (BoxPx | null)[];
  /** The deixis-id at a stage point, without clicking (guidance hit test). */
  idAt(x: number, y: number): string | null;
  /** Dispatch a real click at a stage point through the page's own handler; returns the clicked deixis-id. */
  clickAt(x: number, y: number): string | null;
}

interface Props {
  /** Deixis's answers on the board (guidance and retries). */
  marks?: BoardMark[];
  /** A box on the board in stage CSS pixels: the solver's move after three misses. */
  markBox?: BoxPx | null;
  /** Tries that answered not_found (no point to draw), by try number. */
  notFound?: number[];
  game: GameId;
  lang: Locale;
  initialPosition: unknown;
  /** Lock board input (the engine's turn); the Deixis click path stays usable. */
  locked?: boolean;
  onAction(id: string, kind: "click" | "flag"): void;
  /** The bench page has loaded and drawn its position: capture and clicks work from here on. */
  onReady?(): void;
}

declare global {
  interface Window {
    deixisRender?: (position: unknown) => void;
    deixisSetLocale?: (lang: Locale, strings: BenchStrings) => void;
    /** Page strings by "<game>:<lang>", read by the bench page's play.js while it loads. */
    DEIXIS_BENCH_STRINGS?: Record<string, BenchStrings>;
  }
}

/** Paint of SVG shapes as attributes. The capture clones an SVG with its children but keeps the computed style of the svg root only, so a shape painted by a stylesheet (the Threefold marks, the Minefield flags) would render unpainted; attributes travel with the clone. */
const SVG_PAINT = ["fill", "stroke", "stroke-linecap", "stroke-linejoin", "stroke-dasharray", "opacity"];

function inlineSvgPaint(doc: Document): void {
  const win = doc.defaultView;
  if (!win) return;
  doc.querySelectorAll("svg *").forEach((shape) => {
    const style = win.getComputedStyle(shape);
    for (const property of SVG_PAINT) shape.setAttribute(property, style.getPropertyValue(property));
    shape.setAttribute("stroke-width", String(parseFloat(style.strokeWidth)));
  });
}

export const BenchFrame = forwardRef<BenchFrameHandle, Props>(function BenchFrame(
  { game, lang, initialPosition, locked = false, onAction, onReady, marks = [], markBox = null, notFound = [] },
  ref,
) {
  const stage = stageFor(game);
  const wrapRef = useRef<HTMLDivElement>(null);
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const [scale, setScale] = useState(0);
  const [src] = useState(
    () =>
      `/bench/games/${game}.html?play=1&theme=light&lang=${lang}&highlight=1#${encodeURIComponent(
        JSON.stringify(initialPosition),
      )}`,
  );

  // The page is mounted once its strings are in hand, so it never renders a label without them.
  const [ready, setReady] = useState(false);
  const localeRef = useRef<{ lang: Locale; strings: BenchStrings } | null>(null);
  const applyLocale = () => {
    const locale = localeRef.current;
    if (locale) iframeRef.current?.contentWindow?.deixisSetLocale?.(locale.lang, locale.strings);
  };
  useEffect(() => {
    let live = true;
    void loadBenchStrings(game, lang).then((strings) => {
      if (!live) return;
      window.DEIXIS_BENCH_STRINGS = { ...window.DEIXIS_BENCH_STRINGS, [`${game}:${lang}`]: strings };
      localeRef.current = { lang, strings };
      applyLocale();
      setReady(true);
    });
    return () => {
      live = false;
    };
  }, [game, lang]);

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const observer = new ResizeObserver(() => {
      setScale(wrap.clientWidth / stage.width);
    });
    observer.observe(wrap);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (event.origin !== location.origin) return;
      const data = event.data as { type?: string; id?: string };
      if (!data || typeof data.id !== "string") return;
      if (data.type === "deixis-click") onAction(data.id, "click");
      if (data.type === "deixis-flag") onAction(data.id, "flag");
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, [onAction]);

  useImperativeHandle(ref, () => ({
    sync(position) {
      const win = iframeRef.current?.contentWindow;
      win?.deixisRender?.(position);
    },
    async capture() {
      const body = iframeRef.current?.contentDocument?.body;
      if (!body) throw new Error("bench page not loaded");
      inlineSvgPaint(body.ownerDocument);
      // WebKit with corner-shape support (Safari) drops border-radius from an inline style once the
      // corner-*-shape properties are set on it, so a clone that copies every computed property comes out
      // with square corners (Fourfall holes, sticks, pills). The capture leaves those properties out.
      const properties = Array.from(getComputedStyle(document.documentElement)).filter(
        (name) => !name.startsWith("corner-"),
      );
      return toCanvas(body, {
        includeStyleProperties: properties,
        // The 2x frame is drawn as a page enlarged with CSS zoom, at one frame pixel per canvas pixel.
        // With pixelRatio or a scale transform WebKit paints the sticks' shadows as hard grey slabs.
        width: stage.width * stage.ratio,
        height: stage.height * stage.ratio,
        pixelRatio: 1,
        style: {
          width: `${stage.width}px`,
          height: `${stage.height}px`,
          zoom: String(stage.ratio),
        },
        skipFonts: true,
        backgroundColor: "#f4f5f7",
      });
    },
    boxes(ids) {
      const doc = iframeRef.current?.contentDocument;
      if (!doc) return ids.map(() => null);
      return ids.map((id) => {
        const el = doc.querySelector(`[data-deixis-id="${id}"]`);
        if (!el) return null;
        const rect = el.getBoundingClientRect();
        return [rect.left, rect.top, rect.right, rect.bottom] as BoxPx;
      });
    },
    idAt(x, y) {
      const doc = iframeRef.current?.contentDocument;
      if (!doc) return null;
      const el = doc.elementFromPoint(x, y)?.closest("[data-deixis-id]");
      return el?.getAttribute("data-deixis-id") ?? null;
    },
    clickAt(x, y) {
      const doc = iframeRef.current?.contentDocument;
      if (!doc) return null;
      const el = doc.elementFromPoint(x, y)?.closest("[data-deixis-id]");
      if (!el) return null;
      // A real click: it bubbles to the page's own listener, which forwards it
      // to onAction exactly like a person's click.
      (el as HTMLElement).click();
      return el.getAttribute("data-deixis-id");
    },
  }));

  return (
    <div
      ref={wrapRef}
      className="relative mx-auto w-full overflow-hidden rounded-xl border border-line bg-wash shadow-card"
      style={{
        // A portrait stage is shown at most at its own size; a landscape one fills the column.
        maxWidth: stage.height > stage.width ? stage.width : undefined,
        height: scale ? stage.height * scale : undefined,
        aspectRatio: scale ? undefined : `${stage.width} / ${stage.height}`,
        pointerEvents: locked ? "none" : undefined,
      }}
    >
      {ready ? (
        <iframe
          ref={iframeRef}
          src={src}
          title={game}
          onLoad={() => {
            applyLocale();
            onReady?.();
          }}
          width={stage.width}
          height={stage.height}
          className="block border-0"
          style={{ transform: `scale(${scale || 1})`, transformOrigin: "0 0" }}
        />
      ) : null}
      {marks.length || markBox ? (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute left-0 top-0"
          style={{ width: stage.width, height: stage.height, transform: `scale(${scale || 1})`, transformOrigin: "0 0" }}
        >
          {markBox ? (
            <div
              className="absolute rounded-md border-[3px] border-dashed border-muted"
              style={{ left: markBox[0] - 4, top: markBox[1] - 4, width: markBox[2] - markBox[0] + 8, height: markBox[3] - markBox[1] + 8 }}
            />
          ) : null}
          {marks.map((mark, index) => (
            <span
              key={index}
              className={`deixis-mark absolute flex size-10 items-center justify-center rounded-full border-[3px] border-white font-mono text-base font-bold text-white ${
                mark.hit === false
                  ? "bg-[#4b505a]/95 shadow-[0_4px_12px_rgba(0,0,0,0.35)]"
                  : "bg-accent/95 shadow-[0_0_0_6px_rgba(77,124,255,0.22),0_4px_12px_rgba(0,0,0,0.35)]"
              }`}
              style={{ left: mark.x - 20, top: mark.y - 20 }}
            >
              {mark.n ?? <span className="size-1.5 rounded-full bg-white" />}
            </span>
          ))}
        </div>
      ) : null}
      {notFound.length ? (
        <div aria-hidden="true" className="pointer-events-none absolute inset-x-2 bottom-1.5 flex flex-wrap justify-center gap-1 sm:inset-x-3 sm:bottom-3 sm:gap-1.5">
          {notFound.map((n) => (
            <span key={n} className="deixis-mark rounded-full bg-amber px-2 py-0.5 font-mono text-[10px] font-medium text-paper shadow-lg sm:px-2.5 sm:py-1 sm:text-xs">
              {notFound.length > 1 || marks.length ? `${n} · ` : ""}not_found
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
});
