import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { BrowserEngine } from "../src/model/browser";
import type { WorkerReply } from "../src/model/browser.worker";

const OLD = "deixis-0.8b-games";
const NEW = "deixis-0.8b";

class FakeWorker {
  static last: FakeWorker;
  onmessage: ((event: { data: WorkerReply }) => void) | null = null;
  posted: { type: string; id?: number }[] = [];
  constructor() {
    FakeWorker.last = this;
  }
  postMessage(message: { type: string; id?: number }) {
    this.posted.push(message);
  }
  reply(data: WorkerReply) {
    this.onmessage?.({ data });
  }
}

const canvas = {
  width: 1,
  height: 1,
  getContext: () => ({ getImageData: () => ({ data: new Uint8ClampedArray(4), width: 1, height: 1 }) }),
} as unknown as HTMLCanvasElement;

/** An engine that switched from the games build to the screen build while the first was still loading. */
function switched() {
  const engine = new BrowserEngine();
  engine.load("deixis-0.8b");
  engine.load("deixis-0.8b-screen");
  return { engine, worker: FakeWorker.last };
}

beforeEach(() => void vi.stubGlobal("Worker", FakeWorker));
afterEach(() => void vi.unstubAllGlobals());

describe("switching model builds during a load", () => {
  test("late updates from the old build leave the newer load alone", () => {
    const { engine, worker } = switched();
    worker.reply({ type: "progress", folder: NEW, loaded: 5, total: 10, cached: false });
    const loading = engine.state;
    expect(loading).toMatchObject({ status: "loading", model: "deixis-0.8b-screen", loaded: 5, total: 10 });
    worker.reply({ type: "progress", folder: OLD, loaded: 9, total: 9, cached: true });
    worker.reply({ type: "ready", folder: OLD, loadMs: 1, cached: true });
    worker.reply({ type: "loadError", folder: OLD, message: "old build failed" });
    expect(engine.state).toEqual(loading);
  });

  test("late updates from the old build leave the ready model alone", () => {
    const { engine, worker } = switched();
    worker.reply({ type: "ready", folder: NEW, loadMs: 2, cached: false });
    const ready = engine.state;
    expect(ready).toMatchObject({ status: "ready", model: "deixis-0.8b-screen", loadMs: 2 });
    worker.reply({ type: "progress", folder: OLD, loaded: 1, total: 9, cached: false });
    worker.reply({ type: "loadError", folder: OLD, message: "old build failed" });
    expect(engine.state).toEqual(ready);
  });

  test("a load error of the current build still fails it", () => {
    const { engine, worker } = switched();
    worker.reply({ type: "loadError", folder: NEW, message: "no WebGPU adapter" });
    expect(engine.state).toMatchObject({ status: "failed", error: "no WebGPU adapter" });
  });

  test("a stale load error does not reject an answer that is on its way", async () => {
    const { engine, worker } = switched();
    worker.reply({ type: "ready", folder: NEW, loadMs: 2, cached: false });
    const asked = engine.ask(canvas, "the button", "click", 0, null);
    worker.reply({ type: "loadError", folder: OLD, message: "old build failed" });
    worker.reply({ type: "answer", id: worker.posted.at(-1)!.id!, raw: "42", ms: 1 });
    await expect(asked).resolves.toBe("42");
  });
});
