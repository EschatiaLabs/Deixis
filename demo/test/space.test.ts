import { afterEach, describe, expect, test, vi } from "vitest";
import { askSpace, mapAnswer, parseEventStream } from "../src/model/space";

afterEach(() => vi.unstubAllGlobals());

describe("event stream parser", () => {
  test("accepts fields without a space after the colon", () => {
    expect(parseEventStream('event:error\ndata:"boom"\n\n')).toEqual([{ event: "error", data: '"boom"' }]);
  });

  test("joins all data lines in a named event", () => {
    const data = '[\n{"answer":{"x":1,"y":2},"raw":"{}","gpu_seconds":0.5}\n]';
    const events = parseEventStream(`event: complete\n${data.split("\n").map((line) => `data: ${line}`).join("\n")}\n\n`);
    expect(events).toEqual([{ event: "complete", data }]);
    expect(JSON.parse(events[0].data)[0].answer).toEqual({ x: 1, y: 2 });
  });

  test("keeps empty data lines and removes only one optional space", () => {
    expect(parseEventStream("event: error\ndata:  first \ndata\ndata: last\n\n")).toEqual([
      { event: "error", data: " first \n\nlast" },
    ]);
  });

  test.each(["\n", "\r\n"])("reads a multiline answer through askSpace with %j line endings", async (newline) => {
    const data = '[\n{"answer":{"x":12,"y":34},"raw":"answer","gpu_seconds":0.5}\n]';
    const stream = ["event: complete", ...data.split("\n").map((line) => `data: ${line}`), "", ""].join(newline);
    const fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith("/call/answer")) return Response.json({ event_id: "test-answer" });
      return new Response(stream, { headers: { "Content-Type": "text/event-stream" } });
    });
    vi.stubGlobal("fetch", fetch);

    expect(await askSpace({ model: "deixis-0.8b", image: "data:image/png;base64,AA==", task: "click", instruction: "Click" })).toEqual({
      answer: [12, 34],
      raw: "answer",
      gpuSeconds: 0.5,
    });
    expect(fetch).toHaveBeenCalledTimes(2);
  });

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
