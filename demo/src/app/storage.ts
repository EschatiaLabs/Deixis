/** Preferences that could not be saved, kept until the page closes. */
const unsaved = new Map<string, string>();

/** Read a saved preference, or null when there is none or the browser blocks storage. */
export function readPref(key: string): string | null {
  const value = unsaved.get(key);
  if (value !== undefined) return value;
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

/** Save a preference, or keep it for this session when the browser refuses. */
export function writePref(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
    unsaved.delete(key);
  } catch {
    unsaved.set(key, value);
  }
}
