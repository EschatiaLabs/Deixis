/**
 * One Deixis turn: up to five tries (greedy, then sampled at 0.7 with a new seed each). A miss, an answer that
 * cannot be read, a failed or slow request: each is a failed try, and Deixis tries again. A hit ends the turn and
 * the move is played; after five failed tries the turn pauses (nobody moves) until the visitor asks again.
 * Guide mode runs the same turn with a locate step that only looks and an engine step that does nothing.
 */

import type { Ask } from "../games/driver";
import { MAX_TRIES, samplingFor, type Sampling } from "./attempts";
import { hitVerdict } from "./hit";
import type { ClickAnswer, Point } from "./parser";
import { CancelledError } from "./space";

/** One try that has not answered by now is dropped and the next try starts. */
export const TRY_TIMEOUT_MS = 45_000;

/** Why a try was not a hit. `engine` means the hit could not be played on the board. */
export type MissReason = "miss" | "notFound" | "unparsed" | "timeout" | "failed" | "frame" | "engine";

export class TurnTimeoutError extends Error {
  constructor() {
    super("the try timed out");
    this.name = "TurnTimeoutError";
  }
}

/** Reject with TurnTimeoutError when the promise has not settled after `ms`. */
export function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new TurnTimeoutError()), ms);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (error) => {
        clearTimeout(timer);
        reject(error);
      },
    );
  });
}

export interface TurnSteps<F> {
  capture(): Promise<F>;
  engineAsk(): Promise<Ask>;
  ask(frame: F, ask: Ask, sampling: Sampling): Promise<{ answer: ClickAnswer; raw: string }>;
  /** Map the answer to a stage point and click it (guide mode: only look); resolves to the element there. */
  click(answer: Point): Promise<{ point: Point; elementAt: string | null }>;
  /** Abort the request in flight (called when a try times out). */
  cancel(): void;
  /** Play the move once Deixis hit it. */
  applyEngine(): Promise<unknown>;
  /** False once the game was replaced (new game, page leave): the turn is void. */
  alive(): boolean;
  tryTimeoutMs?: number;
  maxTries?: number;
  /** Called after every try, for live drawing. */
  onTry?(tries: TurnTry[]): void;
  random?: () => number;
}

export interface TurnTry {
  /** 1-based try number. */
  n: number;
  hit: boolean;
  /** null on a hit. */
  reason?: MissReason | null;
  answer: ClickAnswer;
  raw: string;
  point: Point | null;
  elementAt: string | null;
  error?: string;
}

export interface BoardMark {
  x: number;
  y: number;
  /** null when the first try hit: one mark needs no number. */
  n: number | null;
  hit: boolean;
}

/** Try numbers that answered not_found: they have no point to draw and show as amber tags on the board. */
export function notFoundTries(tries: TurnTry[]): number[] {
  return tries.filter((tried) => tried.answer === "not_found").map((tried) => tried.n);
}

/** Board marks (stage pixels) for the tries that pointed somewhere. */
export function boardMarks(tries: TurnTry[]): BoardMark[] {
  const numbered = tries.length > 1;
  return tries.flatMap((tried) =>
    tried.point ? [{ x: tried.point[0], y: tried.point[1], n: numbered ? tried.n : null, hit: tried.hit }] : [],
  );
}

export interface TurnOutcome<F> {
  hit: boolean;
  /** The try that hit, null when none did. */
  hitOn: number | null;
  tries: TurnTry[];
  /** The last try's reason; null on a hit. */
  reason: MissReason | null;
  /** Every try failed: nobody moved, the turn waits for the visitor's "Try again". */
  paused: boolean;
  /** True once the hit move was played on the board. */
  enginePlayed: boolean;
  frame: F | null;
  ask: Ask | null;
  answer: ClickAnswer;
  raw: string;
  point: Point | null;
  elementAt: string | null;
  error?: string;
}

function failureReason(error: unknown): MissReason {
  if (error instanceof TurnTimeoutError) return "timeout";
  if (error instanceof Error && (error.name === "TimeoutError" || /timed out/.test(error.message))) return "timeout";
  return "failed";
}

/** Run the turn. Resolves to null when it was cancelled (Stop) or the game was replaced, otherwise to an outcome. */
export async function playDeixisTurn<F>(steps: TurnSteps<F>): Promise<TurnOutcome<F> | null> {
  const timeout = steps.tryTimeoutMs ?? TRY_TIMEOUT_MS;
  const outcome: TurnOutcome<F> = {
    hit: false,
    hitOn: null,
    tries: [],
    reason: null,
    paused: false,
    enginePlayed: false,
    frame: null,
    ask: null,
    answer: null,
    raw: "",
    point: null,
    elementAt: null,
  };
  for (let n = 1; n <= (steps.maxTries ?? MAX_TRIES); n += 1) {
    const tried: TurnTry = { n, hit: false, reason: null, answer: null, raw: "", point: null, elementAt: null };
    try {
      if (outcome.frame === null) {
        try {
          outcome.frame = await withTimeout(steps.capture(), timeout);
        } catch (error) {
          tried.reason = "frame";
          throw error;
        }
      }
      if (outcome.ask === null) {
        try {
          outcome.ask = await steps.engineAsk();
        } catch (error) {
          tried.reason = "engine";
          throw error;
        }
      }
      // Replaced while it was still preparing: asking now would abort the new game's request.
      if (!steps.alive()) return null;
      const res = await withTimeout(steps.ask(outcome.frame, outcome.ask, samplingFor(n, steps.random)), timeout);
      if (!steps.alive()) return null;
      tried.answer = res.answer;
      tried.raw = res.raw;
      if (res.answer === null) tried.reason = "unparsed";
      else if (res.answer === "not_found") tried.reason = "notFound";
      else {
        const clicked = await steps.click(res.answer);
        tried.point = clicked.point;
        tried.elementAt = clicked.elementAt;
        tried.hit = hitVerdict(clicked.elementAt, outcome.ask.targetId);
        tried.reason = tried.hit ? null : "miss";
      }
    } catch (error) {
      if (error instanceof CancelledError) return null;
      // A replaced turn has no request of its own left to abort.
      if (error instanceof TurnTimeoutError && steps.alive()) steps.cancel();
      tried.reason ??= failureReason(error);
      tried.error = error instanceof Error ? error.message : String(error);
    }
    if (!steps.alive()) return null;
    outcome.tries.push(tried);
    Object.assign(outcome, {
      answer: tried.answer,
      raw: tried.raw,
      point: tried.point,
      elementAt: tried.elementAt,
      reason: tried.reason ?? null,
      error: tried.error,
    });
    steps.onTry?.([...outcome.tries]);
    if (tried.hit) break;
  }
  outcome.hit = outcome.tries.some((tried) => tried.hit);
  outcome.hitOn = outcome.hit ? outcome.tries.length : null;
  if (!outcome.hit) {
    outcome.paused = true;
    return outcome;
  }
  try {
    await steps.applyEngine();
    outcome.enginePlayed = true;
  } catch (error) {
    outcome.reason = "engine";
    outcome.error = error instanceof Error ? error.message : String(error);
  }
  return steps.alive() ? outcome : null;
}
