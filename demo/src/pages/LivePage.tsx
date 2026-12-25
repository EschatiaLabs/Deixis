import { useCallback, useEffect, useRef, useState } from "react";
import { useSlow } from "../app/useSlow";
import { useI18n } from "../app/i18n";
import { EmptyFrame, FrozenFrame, type FrameResult, type FrameTry } from "../components/FrozenFrame";
import { useEngineNote } from "../components/Settings";
import { hitOn, runTries, samplingFor, type Sampling } from "../model/attempts";
import { createFreeRetryHistory } from "../model/free-retries";
import { SAMPLES, scoreChip, type Sample, type SampleChip } from "../model/samples";
import { createScreenshotLoader, fetchGalleryBlob, supportsDisplayCapture } from "../model/screenshot";
import { GhostButton, PrimaryButton, SegmentedControl } from "../components/controls";
import { RunControl } from "../components/RunControl";
import { useModel } from "../model/provider";
import { CancelledError } from "../model/space";
import { recordTurn } from "../model/turnlog";
import type { Answer, Task } from "../model/parser";

/** The frame goes to the Space at its own size; the harness image size rule applies there. */
function toCanvas(source: CanvasImageSource, width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("no 2d context");
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

export function LivePage() {
  const { t } = useI18n();
  const model = useModel();
  const [frame, setFrame] = useState<HTMLCanvasElement | null>(null);
  const [request, setRequest] = useState("");
  const [task, setTask] = useState<Task>("click");
  const [busy, setBusy] = useState(false);
  const waiting = useSlow(busy);
  const [error, setError] = useState<"model" | "image" | null>(null);
  const [result, setResult] = useState<FrameResult | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const engineNote = useEngineNote();
  // The gallery sample on screen, null for an uploaded or captured screenshot.
  const [sample, setSample] = useState<Sample | null>(null);
  // Tries of the free request so far: "Try again" adds a sampled one.
  const [freeTries, setFreeTries] = useState<FrameTry[]>([]);
  const retryHistory = useRef(createFreeRetryHistory<HTMLCanvasElement>());
  const resetFreeTries = useCallback(() => {
    retryHistory.current.reset();
    setFreeTries([]);
  }, []);

  const canCapture = supportsDisplayCapture();
  const loaderRef = useRef<ReturnType<typeof createScreenshotLoader<HTMLCanvasElement>> | null>(null);
  if (!loaderRef.current) {
    loaderRef.current = createScreenshotLoader<HTMLCanvasElement>({
      onSuccess: (canvas, from) => {
        setFrame(canvas);
        setSample(from);
        setResult(null);
        resetFreeTries();
        setError(null);
      },
      onError: () => {
        setError("image");
      },
    });
  }

  const decodeBlobToCanvas = useCallback(async (blob: Blob): Promise<HTMLCanvasElement> => {
    const bitmap = await createImageBitmap(blob);
    try {
      return toCanvas(bitmap, bitmap.width, bitmap.height);
    } finally {
      bitmap.close?.();
    }
  }, []);

  const loadBlob = useCallback(
    (blob: Blob, from: Sample | null = null) => {
      void loaderRef.current!.load(() => decodeBlobToCanvas(blob), from);
    },
    [decodeBlobToCanvas],
  );

  const pickSample = useCallback(
    (next: Sample) => {
      model.cancel();
      setBusy(false);
      void loaderRef.current!.load(async () => {
        const blob = await fetchGalleryBlob(next.image);
        return decodeBlobToCanvas(blob);
      }, next);
    },
    [decodeBlobToCanvas, model],
  );

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const file = Array.from(event.clipboardData?.files ?? []).find((item) => item.type.startsWith("image/"));
      if (file) loadBlob(file);
    };
    document.addEventListener("paste", onPaste);
    return () => document.removeEventListener("paste", onPaste);
  }, [loadBlob]);

  const captureScreen = useCallback(() => {
    if (!canCapture) return;
    void loaderRef.current!.load(
      async () => {
        const stream = await navigator.mediaDevices.getDisplayMedia({ video: true });
        try {
          const video = document.createElement("video");
          video.srcObject = stream;
          video.muted = true;
          await video.play();
          await new Promise((resolve) => requestAnimationFrame(resolve));
          return toCanvas(video, video.videoWidth, video.videoHeight);
        } finally {
          for (const track of stream.getTracks()) track.stop();
        }
      },
      null,
      { ignoreCancellation: true },
    );
  }, [canCapture]);

  /** A gallery chip: up to three tries scored against the known target, each drawn with its number. */
  const runChip = useCallback(
    async (chip: SampleChip) => {
      if (!frame || !sample || busy || !model.active) return;
      resetFreeTries();
      setRequest(chip.instruction);
      setTask(chip.task);
      setBusy(true);
      setError(null);
      const started = performance.now();
      let last = { engine: "server" as "browser" | "server", ms: 0, raw: "" };
      const draw = (tries: (FrameTry & { answer: Answer })[], done: boolean) => {
        const won = hitOn(tries as { hit: boolean }[]);
        setResult({
          image: frame,
          instruction: chip.instruction,
          raw: last.raw,
          answer: tries[tries.length - 1]?.answer ?? null,
          hit: tries[tries.length - 1]?.hit ?? null,
          tries,
          targetBox: done && won === null ? (chip.target ?? chip.dragEnd ?? null) : null,
          note: done ? (won ? `${t("result.hit")} · ${t("result.try", { n: won })}` : t("result.miss")) : undefined,
          engineNote: engineNote(last.engine, last.ms),
        });
      };
      try {
        const tries = await runTries(
          async (_n, sampling) => {
            try {
              const res = await model.ask(frame, chip.instruction, chip.task, { screen: true, sampling });
              last = { engine: res.engine, ms: res.ms, raw: res.raw };
              return { answer: res.answer as Answer, hit: scoreChip(chip, res.answer as Answer, sample.size) };
            } catch (err) {
              // A failed request is a failed try: Deixis tries again. Stop ends the run.
              if (err instanceof CancelledError) throw err;
              return { answer: null as Answer, hit: false };
            }
          },
          { onTry: (sofar) => draw(sofar, false) },
        );
        draw(tries, true);
        recordTurn({
          page: "live",
          mode: chip.task,
          model: `${model.model}-screen`,
          instruction: chip.instruction,
          raw: last.raw,
          answer: tries[tries.length - 1].answer,
          hit: tries[tries.length - 1].hit,
          hitOn: hitOn(tries),
          tries: tries.length,
          latencyMs: performance.now() - started,
        });
      } catch (err) {
        if (!(err instanceof CancelledError)) setError("model");
      } finally {
        setBusy(false);
      }
    },
    [busy, engineNote, frame, model, resetFreeTries, sample, t],
  );

  const run = useCallback(async (sampling?: Sampling) => {
    const text = request.trim();
    if (!frame || !text || busy || !model.active) return;
    const finish = retryHistory.current.begin({ frame, instruction: text, task }, !!sampling);
    if (!finish) return;
    setBusy(true);
    setError(null);
    const started = performance.now();
    try {
      const res = await model.ask(frame, text, task, { screen: true, sampling });
      recordTurn({
        page: "live",
        mode: task,
        model: `${model.model}-screen`,
        instruction: text,
        raw: res.raw,
        answer: res.answer,
        hit: null,
        latencyMs: performance.now() - started,
      });
      // A new request starts over; "Try again" (sampling) adds to the tries of the same one.
      const tries = finish({ answer: res.answer as Answer, hit: null });
      if (!tries) return;
      setFreeTries(tries);
      setResult({
        image: frame,
        instruction: text,
        raw: res.raw,
        answer: res.answer,
        hit: null,
        tries,
        engineNote: engineNote(res.engine, res.ms),
      });
    } catch (err) {
      if (err instanceof CancelledError) return;
      recordTurn({
        page: "live",
        mode: task,
        model: `${model.model}-screen`,
        instruction: text,
        raw: "",
        answer: null,
        hit: null,
        latencyMs: performance.now() - started,
        error: err instanceof Error ? err.message : String(err),
      });
      setError("model");
    } finally {
      setBusy(false);
    }
  }, [busy, engineNote, frame, model, request, task]);

  useEffect(() => () => model.cancel(), [model.cancel]);

  const shown: FrameResult | null =
    result ?? (frame ? { image: frame, instruction: "", raw: "", answer: null, hit: null } : null);

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1fr)_330px]">
      <section className="min-w-0">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-3xl font-semibold tracking-[-0.015em] text-ink [font-stretch:118%]">{t("live.title")}</h1>
            <RunControl />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <GhostButton onClick={() => fileRef.current?.click()}>{t("live.upload")}</GhostButton>
            {canCapture ? <GhostButton onClick={captureScreen}>{t("live.capture")}</GhostButton> : null}
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) loadBlob(file);
                event.target.value = "";
              }}
            />
          </div>
        </div>
        <ul className="mb-4 flex gap-2 overflow-x-auto pb-1" aria-label={t("live.samples")}>
          {SAMPLES.map((item) => (
            <li key={item.id} className="shrink-0">
              <button
                type="button"
                onClick={() => void pickSample(item)}
                aria-pressed={sample?.id === item.id}
                title={`${item.app} · ${item.lang.toUpperCase()} · ${item.theme}`}
                className={`block overflow-hidden rounded-lg border transition-colors ${
                  sample?.id === item.id ? "border-accent shadow-[0_0_0_1px_var(--color-accent)]" : "border-line hover:border-muted"
                }`}
              >
                <img src={item.image} alt="" loading="lazy" className="h-14 w-auto object-cover object-top" style={{ aspectRatio: item.viewport === "mobile" ? "780 / 1688" : "16 / 10" }} />
                <span className="block border-t border-line bg-wash px-2 py-1 text-left font-mono text-[10px] text-muted">
                  {item.app} · {item.lang.toUpperCase()}
                </span>
              </button>
            </li>
          ))}
        </ul>
        <div
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => {
            event.preventDefault();
            const file = Array.from(event.dataTransfer.files).find((item) => item.type.startsWith("image/"));
            if (file) loadBlob(file);
          }}
        >
          {shown ? (
            <FrozenFrame result={shown} />
          ) : (
            <EmptyFrame label={t("live.noFrame")} />
          )}
        </div>
      </section>
      <aside className="space-y-4">
        {sample ? (
          <div className="flex flex-wrap gap-2">
            {sample.chips.map((chip, index) => (
              <button
                key={index}
                type="button"
                disabled={busy || !model.active}
                onClick={() => void runChip(chip)}
                className="rounded-full border border-line bg-wash px-3.5 py-1.5 text-left text-sm text-ink transition-colors hover:border-muted disabled:opacity-40 max-sm:py-2.5"
              >
                <span className="mr-1.5 font-mono text-[10px] uppercase tracking-[0.08em] text-accent">
                  {t(chip.task === "click" ? "live.task.point" : chip.task === "box" ? "live.task.box" : "live.task.drag")}
                </span>
                {chip.instruction}
              </button>
            ))}
          </div>
        ) : null}
        <div>
          <label htmlFor="live-request" className="mb-2 block font-mono text-[11px] uppercase tracking-[0.08em] text-muted">
            {t("live.request")}
          </label>
          <textarea
            id="live-request"
            value={request}
            onChange={(event) => {
              if (event.target.value !== request) resetFreeTries();
              setRequest(event.target.value);
            }}
            placeholder={t("live.requestExample")}
            rows={3}
            className="w-full rounded-xl border border-line bg-wash px-3.5 py-2.5 text-base text-ink outline-none transition-colors placeholder:text-muted/70 focus:border-accent sm:text-sm"
          />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <SegmentedControl
            label={t("live.request")}
            value={task}
            onChange={(next) => {
              if (next !== task) resetFreeTries();
              setTask(next);
            }}
            options={[
              { value: "click" as Task, label: t("live.task.point") },
              { value: "box" as Task, label: t("live.task.box") },
              { value: "drag" as Task, label: t("live.task.drag") },
            ]}
          />
          <PrimaryButton arrow onClick={() => void run()} disabled={!frame || !request.trim() || busy || !model.active}>
            {t("action.ask")}
          </PrimaryButton>
          {freeTries.length > 0 && freeTries.length < 8 ? (
            <GhostButton onClick={() => void run(samplingFor(2))} disabled={busy || !model.active}>
              {t("live.tryAgain")}
            </GhostButton>
          ) : null}
        </div>
        {error || busy ? (
          <p className={`text-sm ${error ? "text-ink" : "text-accent"}`}>
            {error ? t(error === "image" ? "live.imageError" : "status.error") : t(waiting ? "status.waiting" : "status.thinking")}
          </p>
        ) : null}
      </aside>
    </div>
  );
}
