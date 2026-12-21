import { describe, expect, test } from "vitest";
import { mapAnswer, parseEventStream } from "../src/model/space";

describe("event stream parser", () => {
  test("reads named events and data lines", () => {
    const text = 'event: heartbeat\ndata: \n\nevent: complete\ndata: [{"answer": {"x": 1, "y": 2}, "raw": "{}", "gpu_seconds": 0.5}]\n\n';
    const events = parseEventStream(text);
    expect(events.map((event) => event.event)).toEqual(["heartbeat", "complete"]);
    expect(JSON.parse(events[1].data)[0].answer).toEqual({ x: 1, y: 2 });
  });

  test("reads complete and error events with CRLF line endings", () => {
    const payload = '[{"answer": {"x": 1, "y": 2}, "raw": "line\\r\\n", "gpu_seconds": 0.5}]';
    const lf = `event: complete\ndata: ${payload}\n\nevent: error\ndata: "boom"  \n\n`;
    const crlf = lf.replaceAll("\n", "\r\n");
    expect(parseEventStream(crlf)).toEqual(parseEventStream(lf));
    expect(parseEventStream(crlf)).toEqual([
      { event: "complete", data: payload },
      { event: "error", data: '"boom"  ' },
    ]);
  });

  test("keeps the error payload", () => {
    const events = parseEventStream('event: error\ndata: "boom"\n\n');
    expect(events).toEqual([{ event: "error", data: '"boom"' }]);
  });
});

describe("answer mapping", () => {
  test("click point", () => {
    expect(mapAnswer({ x: 602, y: 155 }, "click")).toEqual([602, 155]);
  });

  test("box and drag", () => {
    expect(mapAnswer([1, 2, 3, 4], "box")).toEqual([1, 2, 3, 4]);
    expect(mapAnswer({ start: [1, 2], end: [3, 4] }, "drag")).toEqual({ start: [1, 2], end: [3, 4] });
  });

  test("refusal and unparseable pass through", () => {
    expect(mapAnswer("not_found", "click")).toBe("not_found");
    expect(mapAnswer(null, "drag")).toBeNull();
  });

  test("a shape from another task throws", () => {
    expect(() => mapAnswer({ x: 1, y: 2 }, "box")).toThrow();
    expect(() => mapAnswer([1, 2, 3], "box")).toThrow();
  });
});
