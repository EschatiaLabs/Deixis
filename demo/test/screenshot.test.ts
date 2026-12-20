import { describe, expect, it, vi } from "vitest";
import {
  createScreenshotLoader,
  fetchGalleryBlob,
  isDisplayCaptureCancelled,
  supportsDisplayCapture,
} from "../src/model/screenshot";
import type { Sample } from "../src/model/samples";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const sampleA = { id: "a", app: "A", lang: "en", theme: "light", viewport: "desktop", image: "/a.png", chips: [] } as unknown as Sample;
const sampleB = { id: "b", app: "B", lang: "en", theme: "light", viewport: "desktop", image: "/b.png", chips: [] } as unknown as Sample;

describe("screenshot loader ordering and error handling", () => {
  it("keeps the newest selection when two screenshot loads resolve in reverse order", async () => {
    let currentFrame: string | null = null;
    let currentSample: Sample | null = null;
    const onError = vi.fn();

    const loader = createScreenshotLoader<string>({
      onSuccess: (frame, sample) => {
        currentFrame = frame;
        currentSample = sample;
      },
      onError,
    });

    const first = deferred<string>();
    const second = deferred<string>();

    const p1 = loader.load(() => first.promise, sampleA);
    const p2 = loader.load(() => second.promise, sampleB);

    // Resolve newer request first, then older request later.
    second.resolve("frame-B");
    await p2;
    expect(currentFrame).toBe("frame-B");
    expect(currentSample).toBe(sampleB);

    first.resolve("frame-A");
    await p1;
    expect(currentFrame).toBe("frame-B");
    expect(currentSample).toBe(sampleB);
    expect(onError).not.toHaveBeenCalled();
  });

  it("reports a failed decode or gallery fetch and keeps the current frame", async () => {
    let currentFrame: string | null = "existing-frame";
    let currentSample: Sample | null = sampleA;
    const onError = vi.fn();

    const loader = createScreenshotLoader<string>({
      onSuccess: (frame, sample) => {
        currentFrame = frame;
        currentSample = sample;
      },
      onError,
    });

    const ok = await loader.load(async () => {
      throw new Error("decode failed");
    }, sampleB);

    expect(ok).toBe(false);
    expect(currentFrame).toBe("existing-frame");
    expect(currentSample).toBe(sampleA);
    expect(onError).toHaveBeenCalledTimes(1);
  });

  it("rejects non-OK gallery HTTP responses", async () => {
    const fakeFetch = vi.fn().mockResolvedValue({ ok: false, status: 404 }) as unknown as typeof fetch;
    await expect(fetchGalleryBlob("/missing.png", fakeFetch)).rejects.toThrow("404");
  });

  it("treats display-capture cancellation as a no-op without changing the frame or calling onError", async () => {
    let currentFrame: string | null = "existing-frame";
    const onError = vi.fn();

    const loader = createScreenshotLoader<string>({
      onSuccess: (frame) => {
        currentFrame = frame;
      },
      onError,
    });

    const cancelErr = Object.assign(new Error("User cancelled"), { name: "NotAllowedError" });
    expect(isDisplayCaptureCancelled(cancelErr)).toBe(true);

    const ok = await loader.load(
      async () => {
        throw cancelErr;
      },
      null,
      { ignoreCancellation: true },
    );

    expect(ok).toBe(false);
    expect(currentFrame).toBe("existing-frame");
    expect(onError).not.toHaveBeenCalled();
  });

  it("detects whether getDisplayMedia is available", () => {
    expect(supportsDisplayCapture(undefined)).toBe(false);
    expect(supportsDisplayCapture({})).toBe(false);
    expect(supportsDisplayCapture({ mediaDevices: {} })).toBe(false);
    expect(
      supportsDisplayCapture({ mediaDevices: { getDisplayMedia: () => Promise.resolve() } }),
    ).toBe(true);
  });
});
