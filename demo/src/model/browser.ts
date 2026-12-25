/** Main-thread side of the browser engine: one worker, its load state, and asks with their own timeout. */

import { BROWSER_MODELS, IDLE_BROWSER, type BrowserState, type Device } from "./engine";
import type { WorkerReply, WorkerRequest } from "./browser.worker";
import type { Task } from "./parser";
import type { SpaceModelId } from "./space";

/** A browser answer slower than this goes to the server instead. */
const ASK_TIMEOUT_MS = 30_000;

export async function detectDevice(): Promise<Device> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  let webgpu = false;
  try {
    webgpu = Boolean(await gpu?.requestAdapter());
  } catch {
    webgpu = false;
  }
  const ua = navigator.userAgent;
  const safari = /Safari\//.test(ua) && !/Chrome\/|Chromium\/|Edg\//.test(ua);
  const phone = matchMedia("(pointer: coarse)").matches && Math.min(screen.width, screen.height) < 820;
  return { webgpu, cautious: safari || phone };
}

export class BrowserEngine {
  state: BrowserState = IDLE_BROWSER;
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, { resolve(raw: string): void; reject(error: Error): void }>();
  private listeners = new Set<(state: BrowserState) => void>();

  subscribe(listener: (state: BrowserState) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private set(state: BrowserState) {
    this.state = state;
    for (const listener of this.listeners) listener(state);
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL("./browser.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (event: MessageEvent<WorkerReply>) => this.onReply(event.data);
    worker.onerror = (event) => this.fail(event.message || "the browser engine stopped");
    this.worker = worker;
    return worker;
  }

  private fail(message: string) {
    this.set({ ...this.state, status: "failed", error: message });
    for (const { reject } of this.pending.values()) reject(new Error(message));
    this.pending.clear();
  }

  private onReply(reply: WorkerReply) {
    // A load update names its folder; one from a build the visitor has switched away from is stale.
    if ("folder" in reply && (!this.state.model || reply.folder !== BROWSER_MODELS[this.state.model])) return;
    if (reply.type === "progress") {
      this.set({ ...this.state, status: "loading", loaded: reply.loaded, total: reply.total, cached: reply.cached });
    } else if (reply.type === "ready") {
      this.set({ ...this.state, status: "ready", loadMs: reply.loadMs, cached: reply.cached });
    } else if (reply.type === "loadError") {
      this.fail(reply.message);
    } else {
      const waiter = this.pending.get(reply.id);
      if (!waiter) return;
      this.pending.delete(reply.id);
      if (reply.type === "answer") waiter.resolve(reply.raw);
      else waiter.reject(new Error(reply.message));
    }
  }

  /** Start loading `model` unless the worker holds it, is loading it, or already failed on it. */
  load(model: SpaceModelId) {
    const folder = BROWSER_MODELS[model];
    if (!folder) return;
    if (this.state.model === model && this.state.status !== "idle") return;
    this.set({ status: "loading", model, loaded: 0, total: 0 });
    this.ensureWorker().postMessage({ type: "load", folder } satisfies WorkerRequest);
  }

  /** Try loading again after a failure (settings). */
  reset() {
    this.worker?.terminate();
    this.worker = null;
    for (const { reject } of this.pending.values()) reject(new Error("the browser engine was reset"));
    this.pending.clear();
    this.set(IDLE_BROWSER);
  }

  /** An ask failed in the worker: later asks go to the server until the visitor resets the engine. */
  markFailed(message: string) {
    this.set({ ...this.state, status: "failed", error: message });
  }

  ask(canvas: HTMLCanvasElement, prompt: string, task: Task, temperature: number, seed: number | null): Promise<string> {
    const ctx = canvas.getContext("2d");
    if (!ctx || !this.worker) return Promise.reject(new Error("the browser engine is not loaded"));
    const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const id = this.nextId++;
    const worker = this.worker;
    return new Promise<string>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error("the browser engine took too long"));
      }, ASK_TIMEOUT_MS);
      this.pending.set(id, {
        resolve: (raw) => {
          clearTimeout(timer);
          resolve(raw);
        },
        reject: (error) => {
          clearTimeout(timer);
          reject(error);
        },
      });
      worker.postMessage({ type: "ask", id, image, prompt, task, temperature, seed } satisfies WorkerRequest, [image.data.buffer]);
    });
  }
}
