import { describe, expect, it } from "vitest";
import type { FrameTry } from "../src/components/FrozenFrame";
import { createFreeRetryHistory } from "../src/model/free-retries";
import type { Task } from "../src/model/parser";

const frame = {};
const key = { frame, instruction: "first", task: "click" as Task };
const first: FrameTry = { answer: [10, 10], hit: null };
const second: FrameTry = { answer: [20, 20], hit: null };

describe("Live free-request retries", () => {
  it("appends sampled replies for the same frame, request and task only", () => {
    const history = createFreeRetryHistory<object>();
    expect(history.begin(key, false)!(first)).toEqual([first]);
    expect(history.begin({ ...key }, true)!(second)).toEqual([first, second]);
    expect(history.begin(key, false)!(second)).toEqual([second]);
  });

  it.each([
    { ...key, instruction: "second" },
    { ...key, task: "box" as Task },
    { ...key, task: "drag" as Task },
    { ...key, frame: {} },
  ])("rejects a retry for a different request identity", (changed) => {
    const history = createFreeRetryHistory<object>();
    history.begin(key, false)!(first);
    expect(history.begin(changed, true)).toBeNull();
  });

  it("does not revive the old tries when an edit is reverted", () => {
    const history = createFreeRetryHistory<object>();
    history.begin(key, false)!(first);
    history.reset();
    expect(history.begin(key, true)).toBeNull();
    expect(history.begin(key, false)!(second)).toEqual([second]);
  });

  it("ignores replies that finish after a reset or a newer request", () => {
    const history = createFreeRetryHistory<object>();
    history.begin(key, false)!(first);
    const staleRetry = history.begin(key, true)!;
    history.reset();
    expect(staleRetry(second)).toBeNull();
    expect(history.begin(key, true)).toBeNull();
    const staleFirst = history.begin(key, false)!;
    expect(history.begin(key, false)!(second)).toEqual([second]);
    expect(staleFirst(first)).toBeNull();
    expect(history.begin(key, true)!(first)).toEqual([second, first]);
  });
});
