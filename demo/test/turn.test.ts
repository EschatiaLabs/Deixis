import { describe, expect, test, vi } from "vitest";
import { readFileSync } from "node:fs";
import { CancelledError } from "../src/model/space";
import { boardMarks, playDeixisTurn, withTimeout, TurnTimeoutError, type TurnSteps } from "../src/model/turn";
import { defaultBenchStrings, loadBenchStrings } from "../src/model/benchStrings";

const ASK = { instruction: "Click the column 4 drop button", targetId: "fourrow_col_4" };

/** Steps of a turn where the model answers with a hit; each test overrides the step it breaks. */
function steps(over: Partial<TurnSteps<string>> = {}) {
  const base = {
    capture: vi.fn(async () => "frame"),
    engineAsk: vi.fn(async () => ASK),
    ask: vi.fn(async () => ({ answer: [500, 300] as [number, number], raw: '{"x":500,"y":300}' })),
    click: vi.fn(async () => ({ point: [640, 240] as [number, number], elementAt: "fourrow_col_4" as string | null })),
    cancel: vi.fn(),
    applyEngine: vi.fn(async () => "fourrow_col_4"),
    alive: vi.fn(() => true),
    tryTimeoutMs: 50,
  };
  return { ...base, ...over };
}

describe("a Deixis turn", () => {
  test("a click on the engine's target is a hit on try 1 and the move is played once", async () => {
    const turn = steps();
    const outcome = await playDeixisTurn(turn);
    expect(outcome).toMatchObject({ hit: true, hitOn: 1, reason: null, paused: false, enginePlayed: true });
    expect(turn.applyEngine).toHaveBeenCalledTimes(1);
  });

  test("five misses pause the turn: nobody moves", async () => {
    const turn = steps({ click: async () => ({ point: [10, 10], elementAt: "fourrow_col_1" }) });
    const outcome = await playDeixisTurn(turn);
    expect(outcome).toMatchObject({ hit: false, hitOn: null, reason: "miss", paused: true, enginePlayed: false });
    expect(outcome!.tries).toHaveLength(5);
    expect(turn.applyEngine).not.toHaveBeenCalled();
  });

  test.each([
    ["not_found", "notFound"],
    [null, "unparsed"],
  ])("answer %s is a failed try with its own reason and no click", async (answer, reason) => {
    const turn = steps({ ask: async () => ({ answer: answer as "not_found" | null, raw: "" }) });
    const outcome = await playDeixisTurn(turn);
    expect(outcome).toMatchObject({ hit: false, reason, paused: true });
    expect(turn.click).not.toHaveBeenCalled();
  });

  test("a failed request is retried, and a later hit plays the move", async () => {
    let calls = 0;
    const turn = steps({
      ask: vi.fn(async () => {
        calls += 1;
        if (calls < 3) throw new Error("Space answered 500");
        return { answer: [500, 300] as [number, number], raw: "" };
      }),
    });
    const outcome = await playDeixisTurn(turn);
    expect(outcome).toMatchObject({ hit: true, hitOn: 3, enginePlayed: true });
    expect(outcome!.tries.map((tried) => tried.reason)).toEqual(["failed", "failed", null]);
  });

  test("a try that never answers times out, is cancelled and the next try starts", async () => {
    let calls = 0;
    const turn = steps({
      ask: () => {
        calls += 1;
        return calls === 1 ? new Promise(() => {}) : Promise.resolve({ answer: [500, 300] as [number, number], raw: "" });
      },
    });
    const outcome = await playDeixisTurn(turn);
    expect(turn.cancel).toHaveBeenCalledTimes(1);
    expect(outcome).toMatchObject({ hit: true, hitOn: 2 });
    expect(outcome!.tries[0].reason).toBe("timeout");
  });

  test("an answer that arrives after its try timed out never clicks", async () => {
    let release: (value: { answer: [number, number]; raw: string }) => void = () => {};
    let calls = 0;
    const turn = steps({
      ask: () => {
        calls += 1;
        if (calls === 1) return new Promise((resolve) => (release = resolve));
        return Promise.resolve({ answer: "not_found" as const, raw: "" });
      },
    });
    const outcome = await playDeixisTurn(turn);
    release({ answer: [500, 300], raw: "" });
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(turn.click).not.toHaveBeenCalled();
    expect(outcome!.paused).toBe(true);
  });

  test("Stop (a cancelled request) ends the turn with nothing played", async () => {
    const turn = steps({
      ask: async () => {
        throw new CancelledError();
      },
    });
    expect(await playDeixisTurn(turn)).toBeNull();
    expect(turn.applyEngine).not.toHaveBeenCalled();
  });

  test("a failed frame capture is retried on the next try", async () => {
    let calls = 0;
    const turn = steps({
      capture: vi.fn(async () => {
        calls += 1;
        if (calls === 1) throw new Error("capture broke");
        return "frame";
      }),
    });
    const outcome = await playDeixisTurn(turn);
    expect(outcome).toMatchObject({ hit: true, hitOn: 2 });
    expect(outcome!.tries[0].reason).toBe("frame");
  });

  test("a hit the engine cannot play is reported", async () => {
    const turn = steps({
      applyEngine: async () => {
        throw new Error("no move");
      },
    });
    expect(await playDeixisTurn(turn)).toMatchObject({ hit: true, reason: "engine", enginePlayed: false });
  });

  test("a replaced game voids the turn and plays nothing", async () => {
    const turn = steps({ alive: () => false });
    expect(await playDeixisTurn(turn)).toBeNull();
    expect(turn.applyEngine).not.toHaveBeenCalled();
  });

  test("withTimeout passes a settled promise through", async () => {
    expect(await withTimeout(Promise.resolve(7), 50)).toBe(7);
    await expect(withTimeout(new Promise(() => {}), 10)).rejects.toBeInstanceOf(TurnTimeoutError);
  });
});

describe("bench page strings", () => {
  const locale = (lang: string) => JSON.parse(readFileSync(`public/bench/locales/${lang}.json`, "utf8"));
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const fast = { delayMs: 0 };

  test("the bundled defaults are the English locale file", () => {
    const en = locale("en");
    for (const game of ["fourrow", "sticks", "three", "mines"] as const) {
      expect(defaultBenchStrings(game)).toEqual(en[game]);
    }
  });

  test("English needs no request", async () => {
    const fetchImpl = vi.fn();
    expect(await loadBenchStrings("fourrow", "en", { fetchImpl, ...fast })).toEqual(locale("en").fourrow);
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  test.each(["ja", "ko", "zh"])("loads every game from the exact canonical %s locale", async (lang) => {
    expect(readFileSync(`public/bench/locales/${lang}.json`, "utf8")).toBe(
      readFileSync(`../bench/games/locales/${lang}.json`, "utf8"),
    );
    const local = locale(lang);
    for (const game of ["fourrow", "sticks", "three", "mines"] as const) {
      const fetchImpl = vi.fn().mockResolvedValue(ok(local));
      const strings = await loadBenchStrings(game, lang, { fetchImpl, ...fast });
      expect(fetchImpl).toHaveBeenCalledExactlyOnceWith(`/bench/locales/${lang}.json`, expect.anything());
      expect(strings).toEqual(local[game]);
      expect(Object.keys(strings).sort()).toEqual(Object.keys(defaultBenchStrings(game)).sort());
    }
  });

  test("a locale file that fails once loads on the retry", async () => {
    const fetchImpl = vi
      .fn()
      .mockRejectedValueOnce(new TypeError("net::ERR_NETWORK_CHANGED"))
      .mockResolvedValueOnce(ok(locale("tr")));
    expect(await loadBenchStrings("fourrow", "tr", { fetchImpl, ...fast })).toEqual(locale("tr").fourrow);
    expect(fetchImpl).toHaveBeenCalledTimes(2);
  });

  test("a locale file that never loads renders with the default locale", async () => {
    const failures = [
      vi.fn().mockRejectedValue(new TypeError("failed to fetch")),
      vi.fn().mockResolvedValue({ ok: false, status: 502 } as Response),
      vi.fn().mockResolvedValue({ ok: true, json: async () => JSON.parse("<html>") } as unknown as Response),
    ];
    for (const fetchImpl of failures) {
      const strings = await loadBenchStrings("sticks", "de", { fetchImpl, ...fast });
      expect(strings).toEqual(locale("en").sticks);
      expect(fetchImpl).toHaveBeenCalledTimes(3);
    }
  });

  test("a key the locale lacks keeps its default, so no label is ever undefined", async () => {
    const partial = { three: { game_name: "Üçlü" } };
    const strings = await loadBenchStrings("three", "tr", { fetchImpl: vi.fn().mockResolvedValue(ok(partial)), ...fast });
    const en = locale("en").three;
    expect(strings.game_name).toBe("Üçlü");
    expect(Object.keys(strings).sort()).toEqual(Object.keys(en).sort());
    for (const value of Object.values(strings)) expect(typeof value).toBe("string");
  });
});

describe("retries after a miss", () => {
  test("try 1 is greedy, later tries sample at 0.7 with a new seed each, and a hit ends the turn", async () => {
    let n = 0;
    const turn = steps({
      click: vi.fn(async () => {
        n += 1;
        return { point: [10, 10] as [number, number], elementAt: n < 4 ? "fourrow_col_1" : "fourrow_col_4" };
      }),
    });
    const outcome = await playDeixisTurn(turn);
    expect(outcome).toMatchObject({ hit: true, hitOn: 4, enginePlayed: true });
    const samplings = (turn.ask as ReturnType<typeof vi.fn>).mock.calls.map((call: unknown[]) => call[2] as { temperature: number; seed: number | null });
    expect(samplings[0]).toEqual({ temperature: 0, seed: null });
    expect(samplings.slice(1).every((sampling) => sampling.temperature === 0.7)).toBe(true);
    expect(new Set(samplings.slice(1).map((sampling) => sampling.seed)).size).toBe(3);
    expect(outcome!.tries.map((tried) => tried.hit)).toEqual([false, false, false, true]);
  });
});

describe("guide mode", () => {
  // The cause Mert hit: a guide answer only reached the small frozen frame beside the board, so on the board he
  // played nothing showed where Deixis pointed. Every try must become a numbered mark on the board.
  test("each guide try becomes a numbered mark on the board, without clicking", async () => {
    let n = 0;
    const locate = vi.fn(async (answer: [number, number]) => {
      n += 1;
      return { point: [answer[0] * 1.28, answer[1] * 0.8] as [number, number], elementAt: n < 2 ? "three_cell_1_1" : "three_cell_2_2" };
    });
    const outcome = await playDeixisTurn(
      steps({ engineAsk: async () => ({ instruction: "Tap the centre", targetId: "three_cell_2_2" }), click: locate, applyEngine: async () => null }),
    );
    expect(boardMarks(outcome!.tries)).toEqual([
      { x: 640, y: 240, n: 1, hit: false },
      { x: 640, y: 240, n: 2, hit: true },
    ]);
  });

  test("a single greedy hit draws one mark without a number", () => {
    expect(boardMarks([{ n: 1, hit: true, point: [5, 6], answer: [1, 2], raw: "", elementAt: "x" }])).toEqual([{ x: 5, y: 6, n: null, hit: true }]);
  });
});
