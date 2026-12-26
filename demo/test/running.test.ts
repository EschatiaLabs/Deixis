import { describe, expect, test, vi } from "vitest";
import { RunningTurn } from "../src/model/running";
import { playDeixisTurn } from "../src/model/turn";

type Reply = { answer: [number, number]; raw: string };

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => (resolve = done));
  return { promise, resolve };
}

const HIT: Reply = { answer: [500, 300], raw: '{"x":500,"y":300}' };

/** One board the way the game page runs it: a reset replaces the game, and a turn starts only while none is running. */
function board() {
  const running = new RunningTurn();
  let game = 0;
  const start = (over: { capture?: () => Promise<string>; tryTimeoutMs?: number } = {}) => {
    if (running.busy) return null;
    const own = game;
    const reply = deferred<Reply>();
    const ask = vi.fn(() => reply.promise);
    const click = vi.fn(async () => ({ point: [640, 240] as [number, number], elementAt: "fourrow_col_4" }));
    const applyEngine = vi.fn(async () => "fourrow_col_4");
    const cancel = vi.fn();
    const settled = running.start();
    const outcome = playDeixisTurn({
      capture: async () => "frame",
      engineAsk: async () => ({ instruction: "Click the column 4 drop button", targetId: "fourrow_col_4" }),
      ask,
      click,
      cancel,
      applyEngine,
      alive: () => game === own,
      ...over,
    }).finally(settled);
    return { reply, ask, click, applyEngine, cancel, outcome };
  };
  const reset = () => {
    game += 1;
    running.reset();
  };
  return { running, start, reset };
}

describe("a game reset while a Deixis turn is running", () => {
  test("the new game's turn starts at once, and the late answer plays no move and does not free it", async () => {
    const { running, start, reset } = board();
    const old = start()!;
    await vi.waitFor(() => expect(old.ask).toHaveBeenCalled());
    expect(start()).toBeNull();

    reset();
    const next = start()!;
    expect(next).not.toBeNull();

    old.reply.resolve(HIT);
    expect(await old.outcome).toBeNull();
    expect(old.click).not.toHaveBeenCalled();
    expect(old.applyEngine).not.toHaveBeenCalled();
    expect(running.busy).toBe(true);

    next.reply.resolve(HIT);
    expect(await next.outcome).toMatchObject({ hit: true, enginePlayed: true });
    expect(next.applyEngine).toHaveBeenCalledTimes(1);
    expect(running.busy).toBe(false);
  });

  test("two resets in a row leave only the last game's turn running", async () => {
    const { running, start, reset } = board();
    const first = start()!;
    reset();
    const second = start()!;
    reset();
    const third = start()!;
    first.reply.resolve(HIT);
    second.reply.resolve(HIT);
    expect(await Promise.all([first.outcome, second.outcome])).toEqual([null, null]);
    expect(running.busy).toBe(true);
    third.reply.resolve(HIT);
    expect(await third.outcome).toMatchObject({ enginePlayed: true });
    expect(running.busy).toBe(false);
  });

  // The page has one request in flight at a time, so an ask or a cancel from the old turn would abort the new one.
  test("a turn replaced during its frame capture sends no request", async () => {
    const { start, reset } = board();
    const frame = deferred<string>();
    const old = start({ capture: () => frame.promise })!;
    reset();
    frame.resolve("frame");
    expect(await old.outcome).toBeNull();
    expect(old.ask).not.toHaveBeenCalled();
  });

  test("a replaced turn that times out does not cancel the new request", async () => {
    const { start, reset } = board();
    const old = start({ tryTimeoutMs: 300 })!;
    await vi.waitFor(() => expect(old.ask).toHaveBeenCalled());
    reset();
    expect(await old.outcome).toBeNull();
    expect(old.cancel).not.toHaveBeenCalled();
  });
});
