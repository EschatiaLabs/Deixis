import type { Sample } from "./samples";

export function supportsDisplayCapture(
  nav: { mediaDevices?: { getDisplayMedia?: unknown } } | undefined =
    typeof navigator !== "undefined" ? navigator : undefined,
): boolean {
  return typeof nav?.mediaDevices?.getDisplayMedia === "function";
}

export function isDisplayCaptureCancelled(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const name = (err as { name?: unknown }).name;
  return name === "AbortError" || name === "NotAllowedError";
}

export async function fetchGalleryBlob(
  url: string,
  fetchImpl: typeof fetch = fetch,
): Promise<Blob> {
  const response = await fetchImpl(url);
  if (!response.ok) {
    throw new Error(`Gallery asset fetch failed: ${response.status}`);
  }
  return response.blob();
}

export interface ScreenshotLoaderCallbacks<TFrame> {
  onSuccess: (frame: TFrame, sample: Sample | null) => void;
  onError: (err: unknown) => void;
}

/**
 * Coordinates screenshot acquisition so only the latest request can update state
 * and all failures flow through a single awaited error path.
 */
export function createScreenshotLoader<TFrame>(
  callbacks: ScreenshotLoaderCallbacks<TFrame>,
) {
  let latestId = 0;

  return {
    async load(
      acquire: () => Promise<TFrame>,
      sample: Sample | null = null,
      options: { ignoreCancellation?: boolean } = {},
    ): Promise<boolean> {
      const id = ++latestId;
      try {
        const frame = await acquire();
        if (id !== latestId) return false;
        callbacks.onSuccess(frame, sample);
        return true;
      } catch (err) {
        if (id !== latestId) return false;
        if (options.ignoreCancellation && isDisplayCaptureCancelled(err)) {
          return false;
        }
        callbacks.onError(err);
        return false;
      }
    },
    cancelPending() {
      latestId += 1;
    },
  };
}
