import { describe, expect, it } from "vitest";
import { STRINGS } from "../src/app/i18n";

describe("i18n error strings", () => {
  it("defines a distinct image-loading error in English, Turkish and German", () => {
    for (const lang of ["en", "tr", "de"] as const) {
      expect(STRINGS[lang]["live.imageError"]).toBeTruthy();
      expect(STRINGS[lang]["live.imageError"]).not.toBe(STRINGS[lang]["status.error"]);
    }
  });
});
