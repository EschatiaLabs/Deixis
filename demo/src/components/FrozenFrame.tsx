import { useEffect, useRef } from "react";
import { useI18n } from "../app/i18n";
import type { Answer } from "../model/parser";
import type { BoxPx } from "../model/hit";
import { Reticle } from "./controls";

export interface FrameTry {
  answer: Answer;
  hit: boolean | null;
}

export interface FrameResult {
  image: HTMLCanvasElement;
  instruction: string;
  raw: string;
  answer: Answer;
  /** null when there is no right answer to check against (Live page). */
  hit: boolean | null;
  targetBox?: BoxPx | null;
  note?: string;
  /** Every try of a turn in order; drawn with its number. Without it only `answer` is drawn. */
  tries?: FrameTry[];
  /** Which engine answered and how long it took. */
  engineNote?: string;
}

/** Deixis's answers in the pointer blue; a missed try and the target box in grey. */
const ACCENT = "#4d7cff";
const MISS = "#4b505a";
const TARGET = "#8b9099";

function drawNumber(ctx: CanvasRenderingContext2D, x: number, y: number, n: number) {
  ctx.save();
  ctx.font = "bold 13px 'Geist Mono Variable', ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#ffffff";
  ctx.fillText(String(n), x, y + 0.5);
  ctx.restore();
}

function drawPoint(ctx: CanvasRenderingContext2D, x: number, y: number, color: string, dot = true) {
  ctx.beginPath();
  ctx.arc(x, y, 12, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.9;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#ffffff";
  ctx.stroke();
  if (!dot) return;
  ctx.beginPath();
  ctx.arc(x, y, 3, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
}

function drawBox(ctx: CanvasRenderingContext2D, box: BoxPx, color: string, dashed: boolean) {
  ctx.save();
  ctx.lineWidth = 3;
  ctx.strokeStyle = color;
  if (dashed) ctx.setLineDash([10, 8]);
  ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
  ctx.restore();
}

export function FrozenFrame({ result, caption }: { result: FrameResult; caption?: string }) {
  const { t } = useI18n();
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const { image, answer, hit, targetBox, tries } = result;
    canvas.width = image.width;
    canvas.height = image.height;
    ctx.drawImage(image, 0, 0);
    if (targetBox) drawBox(ctx, targetBox, TARGET, true);
    if (tries && tries.length > 1) {
      tries.forEach((tried, index) => drawAnswer(ctx, image, tried.answer, tried.hit, index + 1));
      return;
    }
    drawAnswer(ctx, image, answer, hit, null);
  }, [result]);

  const hasCaption = Boolean(result.instruction || result.raw || result.note || result.engineNote);
  const notFound = result.answer === "not_found" || Boolean(result.tries?.some((tried) => tried.answer === "not_found"));
  return (
    <figure className="overflow-hidden rounded-xl border border-line bg-wash shadow-card">
      <canvas ref={canvasRef} className="block h-auto w-full" role="img" aria-label={result.instruction || t("live.frame")} />
      {hasCaption ? (
        <figcaption className="border-t border-line px-3.5 py-2.5">
          <div className="flex items-baseline justify-between gap-3">
            <span className="truncate text-sm text-ink" title={result.instruction}>
              {result.instruction}
            </span>
            <span className="flex shrink-0 items-center gap-1.5">
              {notFound ? (
                <span className="rounded-full bg-amber/12 px-2 py-0.5 font-mono text-xs font-medium text-amber">not_found</span>
              ) : null}
              {result.note ? (
                <span
                  className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
                    result.hit ? "bg-accent/15 text-accent" : "bg-raised text-muted"
                  }`}
                >
                  {result.note}
                </span>
              ) : null}
            </span>
          </div>
          <div className="mt-0.5 flex items-baseline justify-between gap-3">
            <span className="truncate font-mono text-xs text-muted" title={result.raw}>
              {caption ?? result.raw}
            </span>
            {result.engineNote ? <span className="shrink-0 text-xs text-muted">{result.engineNote}</span> : null}
          </div>
        </figcaption>
      ) : null}
    </figure>
  );
}

/** The aside before Deixis has answered: a quiet placeholder with the reticle. */
export function EmptyFrame({ label }: { label: string }) {
  return (
    <div className="flex aspect-[8/5] flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-line bg-wash">
      <Reticle className="size-6 text-muted/40" />
      <span className="text-sm text-muted">{label}</span>
    </div>
  );
}

/** One answer on the frame; `n` numbers a try of a retried turn. */
function drawAnswer(ctx: CanvasRenderingContext2D, image: HTMLCanvasElement, answer: Answer, hit: boolean | null, n: number | null) {
  if (answer === null || answer === "not_found") return;
  if ("start" in answer && "end" in answer) {
    const [sx, sy] = [(answer.start[0] / 1000) * image.width, (answer.start[1] / 1000) * image.height];
    const [ex, ey] = [(answer.end[0] / 1000) * image.width, (answer.end[1] / 1000) * image.height];
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.lineWidth = 4;
    ctx.strokeStyle = ACCENT;
    ctx.stroke();
    drawPoint(ctx, sx, sy, ACCENT, n === null);
    drawPoint(ctx, ex, ey, ACCENT);
    if (n !== null) drawNumber(ctx, sx, sy, n);
    return;
  }
  if (Array.isArray(answer) && answer.length === 4) {
    const [x1, y1, x2, y2] = answer.map((edge, index) => (edge / 1000) * (index % 2 === 0 ? image.width : image.height));
    drawBox(ctx, [x1, y1, x2, y2] as BoxPx, hit === false ? MISS : ACCENT, false);
    if (n !== null) {
      drawPoint(ctx, x1, y1, hit === false ? MISS : ACCENT, false);
      drawNumber(ctx, x1, y1, n);
    }
    return;
  }
  if (Array.isArray(answer) && answer.length === 2) {
    const x = (answer[0] / 1000) * image.width;
    const y = (answer[1] / 1000) * image.height;
    drawPoint(ctx, x, y, hit === false ? MISS : ACCENT, n === null);
    if (n !== null) drawNumber(ctx, x, y, n);
  }
}
