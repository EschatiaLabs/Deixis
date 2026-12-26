import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { useRoute } from "../app/router";
import { readPref, writePref } from "../app/storage";
import type { Sampling } from "./attempts";
import { BrowserEngine, detectDevice } from "./browser";
import { pickEngine, readChoice, wantsBrowser, type BrowserState, type Device, type EngineChoice, type EngineName } from "./engine";
import { parseTaskAnswer, type Task } from "./parser";
import { buildPrompt } from "./prompt";
import { askSpace, CancelledError, warmSpace, type AnswerFor, type ModelId, type SpaceModelId } from "./space";

export type { ModelId };

export interface AskResult<A> {
  answer: A;
  raw: string;
  engine: EngineName;
  /** Wall time of the ask in milliseconds. */
  ms: number;
}

export interface AskOptions {
  /** Ask the picked size's screen model (any screenshot) in place of its games model. */
  screen?: boolean;
  /** Greedy when left out. */
  sampling?: Sampling;
}

/** With no click or key for this long, Start/Stop stops by itself so no GPU time is spent on an idle tab. */
export const IDLE_STOP_MS = 120_000;

interface ModelContextValue {
  /** Nothing calls a model (server or browser) until the visitor presses Start. */
  active: boolean;
  start(): void;
  stop(): void;
  /** True after an automatic stop for lack of input, until the next Start. */
  idleStopped: boolean;
  /** Count a visitor action (board clicks happen inside the bench iframe, out of the page's own listeners). */
  touch(): void;
  /** Start the browser model download without starting play (settings). */
  loadBrowser(): void;
  model: ModelId;
  setModel(model: ModelId): void;
  engine: EngineChoice;
  setEngine(engine: EngineChoice): void;
  browser: BrowserState;
  webgpu: boolean;
  /** One request in flight per tab: a new ask cancels the previous one. */
  ask<T extends Task>(image: HTMLCanvasElement, instruction: string, task: T, options?: AskOptions): Promise<AskResult<AnswerFor<T>>>;
  /** Cancel the in-flight request (restart, game/mode switch, page leave). */
  cancel(): void;
}

const ModelContext = createContext<ModelContextValue | null>(null);

function initialModel(): ModelId {
  return readPref("deixis-model") === "deixis-4b" ? "deixis-4b" : "deixis-0.8b";
}

export function ModelProvider({ children }: { children: ReactNode }) {
  const route = useRoute();
  const [model, setModelState] = useState<ModelId>(initialModel);
  const [engine, setEngineState] = useState<EngineChoice>(() => readChoice(readPref("deixis-engine")));
  const [device, setDevice] = useState<Device | null>(null);
  const browserRef = useRef<BrowserEngine | null>(null);
  if (!browserRef.current) browserRef.current = new BrowserEngine();
  const [browser, setBrowser] = useState<BrowserState>(browserRef.current.state);
  const controllerRef = useRef<AbortController | null>(null);
  const [active, setActive] = useState(false);
  const activeRef = useRef(false);
  const [idleStopped, setIdleStopped] = useState(false);
  const lastInputRef = useRef(Date.now());
  // Set by "Load in browser": the download may start before Start.
  const [browserWanted, setBrowserWanted] = useState(false);

  useEffect(() => {
    void detectDevice().then(setDevice);
    return browserRef.current?.subscribe(setBrowser);
  }, []);

  const wanted: SpaceModelId = route.path === "/live" ? `${model}-screen` : model;
  // The browser model downloads only after Start or "Load in browser", never on page open.
  useEffect(() => {
    if ((active || browserWanted) && device && wantsBrowser(engine, wanted, device)) browserRef.current?.load(wanted);
  }, [active, browserWanted, device, engine, wanted]);

  const cancel = useCallback(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;
  }, []);

  const touch = useCallback(() => {
    lastInputRef.current = Date.now();
  }, []);

  const start = useCallback(() => {
    lastInputRef.current = Date.now();
    activeRef.current = true;
    setActive(true);
    setIdleStopped(false);
    // Wake the Space and warm the model this page asks, unless a loaded browser model answers everything.
    if (pickEngine(engine, wanted, browserRef.current!.state) !== "browser") void warmSpace(wanted);
  }, [engine, wanted]);

  const stop = useCallback(() => {
    activeRef.current = false;
    setActive(false);
    controllerRef.current?.abort();
    controllerRef.current = null;
  }, []);

  useEffect(() => {
    const onInput = () => (lastInputRef.current = Date.now());
    window.addEventListener("pointerdown", onInput);
    window.addEventListener("keydown", onInput);
    const timer = window.setInterval(() => {
      if (activeRef.current && Date.now() - lastInputRef.current > IDLE_STOP_MS) {
        stop();
        setIdleStopped(true);
      }
    }, 5000);
    return () => {
      window.removeEventListener("pointerdown", onInput);
      window.removeEventListener("keydown", onInput);
      window.clearInterval(timer);
    };
  }, [stop]);

  const setModel = (next: ModelId) => {
    cancel();
    writePref("deixis-model", next);
    setModelState(next);
  };

  const setEngine = (next: EngineChoice) => {
    writePref("deixis-engine", next);
    // Picking the browser again after a failure tries loading once more.
    if (next !== "server" && browserRef.current?.state.status === "failed") browserRef.current.reset();
    setEngineState(next);
  };

  const ask = useCallback(
    async <T extends Task>(image: HTMLCanvasElement, instruction: string, task: T, options: AskOptions = {}): Promise<AskResult<AnswerFor<T>>> => {
      if (!activeRef.current) throw new CancelledError();
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      const id: SpaceModelId = options.screen ? `${model}-screen` : model;
      const { temperature, seed } = options.sampling ?? { temperature: 0, seed: null };
      const started = performance.now();
      const engineNow = browserRef.current!;
      try {
        if (pickEngine(engine, id, engineNow.state) === "browser") {
          try {
            const raw = await engineNow.ask(image, buildPrompt(instruction, task), task, temperature, seed);
            if (controller.signal.aborted) throw new CancelledError();
            return { answer: parseTaskAnswer(raw, task) as AnswerFor<T>, raw, engine: "browser", ms: performance.now() - started };
          } catch (error) {
            if (error instanceof CancelledError) throw error;
            // Any browser failure: answer from the server at once, and keep later asks there.
            engineNow.markFailed(error instanceof Error ? error.message : String(error));
          }
        }
        const res = await askSpace(
          { model: id, image: image.toDataURL("image/png"), instruction, task, temperature, seed },
          { signal: controller.signal },
        );
        return { answer: res.answer, raw: res.raw, engine: "server", ms: performance.now() - started };
      } finally {
        if (controllerRef.current === controller) controllerRef.current = null;
      }
    },
    [model, engine],
  );

  return (
    <ModelContext.Provider
      value={{
        active,
        start,
        stop,
        idleStopped,
        touch,
        loadBrowser: () => setBrowserWanted(true),
        model,
        setModel,
        engine,
        setEngine,
        browser,
        webgpu: device?.webgpu ?? false,
        ask,
        cancel,
      }}
    >
      {children}
    </ModelContext.Provider>
  );
}

export function useModel(): ModelContextValue {
  const ctx = useContext(ModelContext);
  if (!ctx) throw new Error("useModel outside ModelProvider");
  return ctx;
}
