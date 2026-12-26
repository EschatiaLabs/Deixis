import type { Answer, BoxAnswer, ClickAnswer, DragAnswer, Point, Task } from "./parser";

export type ModelId = "deixis-0.8b" | "deixis-4b";
/** The ids the endpoint takes: the picker's models for the games, their screen models for the Live page. */
export type SpaceModelId = ModelId | `${ModelId}-screen`;

export type AnswerFor<T extends Task> = T extends "click" ? ClickAnswer : T extends "box" ? BoxAnswer : DragAnswer;

export interface SpaceAnswer<A extends Answer = Answer> {
  answer: A;
  raw: string;
  gpuSeconds: number;
}

export interface AskRequest<T extends Task = Task> {
  model: SpaceModelId;
  /** PNG data URI of the board frame. */
  image: string;
  instruction: string;
  task: T;
  /** 0 for the greedy first try; sampled retries send 0.7 and a seed. */
  temperature?: number;
  seed?: number | null;
}

const API_PATH = "/gradio/gradio_api";

/** The ask was cancelled (restart, game/mode/model switch, page leave); not a failure. */
export class CancelledError extends Error {
  constructor() {
    super("the ask was cancelled");
    this.name = "CancelledError";
  }
}

export function parseEventStream(text: string): { event: string; data: string }[] {
  const events: { event: string; data: string }[] = [];
  for (const block of text.split(/\r?\n\r?\n/)) {
    let event = "";
    const data: string[] = [];
    for (const line of block.split(/\r?\n/)) {
      const colon = line.indexOf(":");
      const field = colon === -1 ? line : line.slice(0, colon);
      const value = colon === -1 ? "" : line.slice(colon + 1).replace(/^ /, "");
      if (field === "event") event = value;
      else if (field === "data") data.push(value);
    }
    if (event) events.push({ event, data: data.join("\n") });
  }
  return events;
}

/** Map the endpoint's parsed answer onto the client Answer type. */
export function mapAnswer<T extends Task>(value: unknown, task: T): AnswerFor<T> {
  if (value === null || value === "not_found") return value as AnswerFor<T>;
  if (task === "click" && typeof value === "object" && value !== null) {
    const { x, y } = value as { x?: unknown; y?: unknown };
    if (typeof x === "number" && typeof y === "number") return [x, y] as AnswerFor<T>;
  }
  if (task === "box" && Array.isArray(value) && value.length === 4) return value as AnswerFor<T>;
  if (task === "drag" && typeof value === "object" && value !== null) {
    const { start, end } = value as { start?: unknown; end?: unknown };
    if (Array.isArray(start) && start.length === 2 && Array.isArray(end) && end.length === 2) {
      return { start: start as Point, end: end as Point } as AnswerFor<T>;
    }
  }
  throw new Error(`unexpected answer for task ${task}: ${JSON.stringify(value)}`);
}

async function callOnce<T extends Task>(base: string, request: AskRequest<T>, signal: AbortSignal): Promise<SpaceAnswer<AnswerFor<T>>> {
  const response = await fetch(`${base}${API_PATH}/call/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      data: [{ url: request.image }, request.instruction, request.task, request.model, request.temperature ?? 0, request.seed ?? null],
    }),
    signal,
  });
  if (!response.ok) throw new Error(`answer call failed: ${response.status}`);
  const { event_id: eventId } = (await response.json()) as { event_id?: string };
  if (!eventId) throw new Error("answer call returned no event id");
  const stream = await fetch(`${base}${API_PATH}/call/answer/${eventId}`, { signal });
  if (!stream.ok) throw new Error(`answer result failed: ${stream.status}`);
  const events = parseEventStream(await stream.text());
  const complete = events.find((event) => event.event === "complete");
  if (!complete) {
    const failure = events.find((event) => event.event === "error");
    throw new Error(failure?.data || "answer stream ended without a result");
  }
  const [payload] = JSON.parse(complete.data) as [{ answer: unknown; raw: string; gpu_seconds: number }];
  return { answer: mapAnswer(payload.answer, request.task), raw: payload.raw, gpuSeconds: payload.gpu_seconds };
}

/** A failure this soon after the call started is worth one retry; a later one had been waiting in the queue. */
const FAST_FAILURE_MS = 5000;

/**
 * Ask the Space, same origin. The request stays open for as long as the Space keeps it in its GPU
 * queue: closing it early drops the call there and the visitor gets nothing. Only `signal` ends it.
 */
export async function askSpace<T extends Task>(
  request: AskRequest<T>,
  { base = "", signal }: { base?: string; signal?: AbortSignal } = {},
): Promise<SpaceAnswer<AnswerFor<T>>> {
  for (let attempt = 0; ; attempt += 1) {
    if (signal?.aborted) throw new CancelledError();
    const started = Date.now();
    try {
      return await callOnce(base, request, signal ?? new AbortController().signal);
    } catch (error) {
      if (signal?.aborted) throw new CancelledError();
      if (attempt > 0 || Date.now() - started > FAST_FAILURE_MS) throw error;
    }
  }
}

/** Wake the Space and wait until `model` is warm, so the first real turn does not pay the first-call cost. Failures are ignored. */
export async function warmSpace(model: SpaceModelId, base = ""): Promise<void> {
  try {
    const response = await fetch(`${base}${API_PATH}/call/warm`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data: [model] }),
    });
    if (!response.ok) return;
    const { event_id: eventId } = (await response.json()) as { event_id?: string };
    if (eventId) await (await fetch(`${base}${API_PATH}/call/warm/${eventId}`)).text();
  } catch {
    // A warm-up that fails changes nothing: the first real ask warms the model.
  }
}
