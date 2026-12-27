import { describe, expect, test } from "vitest";
import type { FourrowSolver } from "../src/engine/fourrow";
import { FourrowDriver } from "../src/games/fourrow";
import { SticksDriver, stickOf, takeOf } from "../src/games/sticks";
import { ThreeDriver } from "../src/games/three";
import { pickBest, type Locale } from "../src/instructions";
import { MinesDriver } from "../src/games/mines";
import { threeScores, type ThreePosition } from "../src/engine/three";

/** Column `best` scores 1, every other open column 0, full columns null. */
function solverWith(best: number): FourrowSolver {
  return {
    scores: async ({ grid }) =>
      grid[0].map((_, col) => {
        let open = false;
        for (let row = 0; row < 6; row += 1) if (grid[row][col] === 0) open = true;
        if (!open) return null;
        return col === best ? 1 : 0;
      }),
  };
}

const fakeSolver = solverWith(6);

describe("fourrow driver", () => {
  test("person drops into the lowest empty cell and the engine answers", async () => {
    const driver = new FourrowDriver(fakeSolver);
    expect(driver.personTurn()).toBe(true);
    expect(driver.personClick("fourrow_col_4")).toBe(true);
    const pos = driver.position() as { grid: number[][]; turn: number };
    expect(pos.grid[0][3]).toBe(1);
    expect(pos.turn).toBe(2);
    expect(driver.personTurn()).toBe(false);
    expect(driver.personClick("fourrow_col_5")).toBe(false);

    const ask = await driver.engineAsk("en");
    expect(ask.targetId).toBe("fourrow_col_7");
    expect(ask.instruction).toBe("Select the column 7 drop button");
    await driver.applyEngine();
    const after = driver.position() as { grid: number[][]; turn: number };
    expect(after.grid[0][6]).toBe(2);
    expect(after.turn).toBe(1);
  });

  test("a full column rejects the click", async () => {
    const driver = new FourrowDriver(solverWith(0));
    for (let index = 0; index < 3; index += 1) {
      expect(driver.personClick("fourrow_col_1")).toBe(true);
      await driver.applyEngine();
    }
    expect(driver.personClick("fourrow_col_1")).toBe(false);
  });

  test("four in a row ends the game", async () => {
    const driver = new FourrowDriver(fakeSolver);
    for (const col of [1, 2, 3]) {
      driver.personClick(`fourrow_col_${col}`);
      await driver.applyEngine();
    }
    driver.personClick("fourrow_col_4");
    const pos = driver.position() as { win: { player: number; line: [number, number][] } | null };
    expect(pos.win?.player).toBe(1);
    expect(pos.win?.line.length).toBeGreaterThanOrEqual(4);
    expect(driver.over()).toBe(true);
    expect(driver.personTurn()).toBe(false);
    expect(driver.personClick("fourrow_col_5")).toBe(false);
  });

  test("guideAsk names the engine's best column for the person", async () => {
    const driver = new FourrowDriver(fakeSolver);
    const ask = await driver.guideAsk("en");
    expect(ask.targetId).toBe("fourrow_col_7");
    expect(driver.personTurn()).toBe(true);
  });
});

describe("sticks driver", () => {
  test("take and stick indices are inverse", () => {
    const rows = [1, 3, 5, 7];
    expect(takeOf(rows, 3, 1)).toBe(7);
    expect(takeOf(rows, 3, 7)).toBe(1);
    expect(stickOf(rows, [3, 7])).toEqual([3, 1]);
    expect(stickOf(rows, [0, 1])).toEqual([0, 1]);
  });

  test("clicking a stick takes it and every stick to its right", () => {
    const driver = new SticksDriver();
    expect(driver.personClick("sticks_stick_4_3")).toBe(true);
    const pos = driver.position() as { rows: number[]; turn: number };
    expect(pos.rows).toEqual([1, 3, 5, 2]);
    expect(pos.turn).toBe(2);
    expect(driver.personClick("sticks_stick_4_3")).toBe(false);
  });

  test("engine move on the balanced start is the defensive take", async () => {
    const driver = new SticksDriver();
    const ask = await driver.engineAsk("en");
    expect(ask.targetId).toBe("sticks_stick_4_7");
  });

  test("a full game against the engine reaches an end", async () => {
    const driver = new SticksDriver();
    for (let guard = 0; guard < 20 && !driver.over(); guard += 1) {
      const pos = driver.position() as { rows: number[] };
      const row = pos.rows.findIndex((n) => n > 0);
      expect(driver.personClick(`sticks_stick_${row + 1}_1`)).toBe(true);
      if (!driver.over()) await driver.applyEngine();
    }
    expect(driver.over()).toBe(true);
    const pos = driver.position() as { rows: number[]; winner: number };
    expect(pos.rows.every((n) => n === 0)).toBe(true);
    expect([1, 2]).toContain(pos.winner);
  });
});

describe("three driver", () => {
  function firstEmpty(pos: ThreePosition): [number, number] | null {
    for (let row = 0; row < 3; row += 1) {
      for (let col = 0; col < 3; col += 1) {
        if (pos.grid[row][col] === 0) return [row, col];
      }
    }
    return null;
  }

  test("marks alternate and a full game reaches an end", async () => {
    const driver = new ThreeDriver();
    expect(driver.personClick("three_cell_1_1")).toBe(true);
    expect(driver.personClick("three_cell_1_1")).toBe(false);
    await driver.applyEngine();
    for (let guard = 0; guard < 10 && !driver.over(); guard += 1) {
      const cell = firstEmpty(driver.position() as ThreePosition);
      if (!cell) break;
      expect(driver.personClick(`three_cell_${cell[0] + 1}_${cell[1] + 1}`)).toBe(true);
      if (!driver.over()) await driver.applyEngine();
    }
    expect(driver.over()).toBe(true);
    const pos = driver.position() as ThreePosition & { win: { player: number } | null };
    const flat = pos.grid.flat();
    const x = flat.filter((value) => value === 1).length;
    const o = flat.filter((value) => value === 2).length;
    expect(Math.abs(x - o)).toBeLessThanOrEqual(1);
  });

  test("guideAsk names an optimal empty cell", async () => {
    const driver = new ThreeDriver();
    const ask = await driver.guideAsk("en");
    const cell = ask.targetId.match(/^three_cell_(\d)_(\d)$/)!;
    const pos = driver.position() as ThreePosition;
    expect(pos.grid[Number(cell[1]) - 1][Number(cell[2]) - 1]).toBe(0);
    const scores = threeScores(pos);
    const best = Math.max(...scores.values());
    expect(scores.get((Number(cell[1]) - 1) * 3 + (Number(cell[2]) - 1))).toBe(best);
  });

  test("engineAsk names an empty cell", async () => {
    const driver = new ThreeDriver();
    const ask = await driver.engineAsk("en");
    expect(ask.targetId).toMatch(/^three_cell_[123]_[123]$/);
  });

  test.each(<[Locale, string][]>[
    ["en", "Click the empty cell in row 2 column 2"],
    ["tr", "soldaki boş hücreyi seç"],
    ["de", "Klick die leere Zelle in Reihe 2, Spalte 2"],
  ])("the instruction fills every placeholder as the bench did (%s)", async (lang, expected) => {
    // The best Turkish template names the cell ({cell}); the bench fills that
    // with the word of cell row * 3 + col + 1, here the centre's "soldaki".
    const driver = new ThreeDriver();
    const ask = await driver.engineAsk(lang);
    const [row, col] = ask.targetId.split("_").slice(2).map(Number);
    const text = pickBest("three", "point_cell_empty", lang, { row, col, cell: (row - 1) * 3 + col });
    expect(ask.instruction).toBe(text);
    expect(ask.instruction).not.toMatch(/\{\w+\}|^\s|\s$/);
    if (row === 2 && col === 2) expect(ask.instruction).toBe(expected);
  });
});

describe("mines driver", () => {
  const rng = () => 0.42;

  test("the first reveal is never a mine and opens a region", () => {
    const driver = new MinesDriver();
    expect(driver.personClick("mines_cell_5_5", rng)).toBe(true);
    const pos = driver.position() as { mines_at: [number, number][]; revealed: [number, number][]; status: string };
    expect(pos.mines_at).toHaveLength(10);
    expect(pos.mines_at.some(([r, c]) => r === 4 && c === 4)).toBe(false);
    expect(pos.revealed.length).toBeGreaterThan(1);
    expect(pos.status).toBe("play");
  });

  test("flags toggle and covered ids track them", () => {
    const driver = new MinesDriver();
    driver.personClick("mines_cell_1_1", rng);
    const before = driver.coveredIds().length;
    driver.personFlag("mines_cell_9_9");
    expect(driver.coveredIds().length).toBe(before - 1);
    driver.personFlag("mines_cell_9_9");
    expect(driver.coveredIds().length).toBe(before);
  });

  test("personFlag reports whether the board changed", () => {
    const driver = new MinesDriver();
    driver.personClick("mines_cell_5_5", rng);
    const revealed = (driver.position() as { revealed: [number, number][] }).revealed[0];

    expect(driver.personFlag("mines_cell_9_9")).toBe(true);
    expect(driver.personFlag("mines_cell_9_9")).toBe(true);
    const before = JSON.stringify(driver.position());
    expect(driver.personFlag(`mines_cell_${revealed[0] + 1}_${revealed[1] + 1}`)).toBe(false);
    expect(driver.personFlag("mines_cell_bad")).toBe(false);
    expect(JSON.stringify(driver.position())).toBe(before);
  });

  test("the ask names a covered cell, certainly safe once the board is open", () => {
    const driver = new MinesDriver();
    const first = driver.ask("en");
    expect(first?.targetId).toMatch(/^mines_cell_[1-9]_[1-9]$/);
    driver.personClick("mines_cell_5_5", rng);
    const ask = driver.ask("en");
    expect(ask).not.toBeNull();
    expect(driver.coveredIds()).toContain(ask!.targetId);
    expect(ask!.instruction.length).toBeGreaterThan(0);
  });

  test("a wrong flag does not change what the solver knows or stop hints", async () => {
    const { minesCertain } = await import("../src/engine/mines");
    const driver = new MinesDriver();
    driver.personClick("mines_cell_5_5", rng);
    const pos = driver.position() as { mines_at: [number, number][]; revealed: [number, number][] };
    const isMine = (r: number, c: number) => pos.mines_at.some(([mr, mc]) => mr === r && mc === c);
    const isOpen = (r: number, c: number) => pos.revealed.some(([rr, rc]) => rr === r && rc === c);
    // Compute the solver view from opened numbers only as ground truth.
    const cleanView = Array.from({ length: 9 }, (_, r) =>
      Array.from({ length: 9 }, (_, c) => (isOpen(r, c) ? pos.mines_at.filter(([mr, mc]) => Math.abs(mr - r) <= 1 && Math.abs(mc - c) <= 1).length : -1)),
    );
    const expected = minesCertain(cleanView, 10);
    const expectedSafe = new Set(expected.safe.map(([r, c]) => `mines_cell_${r + 1}_${c + 1}`));

    // Put a wrong flag on a safe cell next to an opened number.
    let wrongCell: [number, number] | null = null;
    for (let r = 0; r < 9 && !wrongCell; r += 1) {
      for (let c = 0; c < 9 && !wrongCell; c += 1) {
        if (isOpen(r, c) || isMine(r, c)) continue;
        const touchesOpen = pos.revealed.some(([rr, rc]) => Math.abs(rr - r) <= 1 && Math.abs(rc - c) <= 1);
        if (touchesOpen) wrongCell = [r, c];
      }
    }
    expect(wrongCell).not.toBeNull();
    const wrongId = `mines_cell_${wrongCell![0] + 1}_${wrongCell![1] + 1}`;
    expect(driver.personFlag(wrongId)).toBe(true);

    const ask = driver.ask("en");
    expect(ask).not.toBeNull();
    expect(ask!.targetId).not.toBe(wrongId);
    expect(driver.coveredIds()).toContain(ask!.targetId);
    if (expectedSafe.size > 0 && expectedSafe.has(ask!.targetId) === false) {
      // Every remaining proven-safe cell must have been flagged (here only wrongId).
      expect(expectedSafe).toEqual(new Set([wrongId]));
    }
  });

  test("a correct flag is skipped without breaking hints", () => {
    const driver = new MinesDriver();
    driver.personClick("mines_cell_5_5", rng);
    const pos = driver.position() as { mines_at: [number, number][] };
    const [mr, mc] = pos.mines_at[0];
    const mineId = `mines_cell_${mr + 1}_${mc + 1}`;
    expect(driver.personFlag(mineId)).toBe(true);
    const ask = driver.ask("en");
    expect(ask).not.toBeNull();
    expect(ask!.targetId).not.toBe(mineId);
    expect(driver.coveredIds()).toContain(ask!.targetId);
  });

  test("flagging every covered cell returns no hint and no error, and unflagging restores it", () => {
    const driver = new MinesDriver();
    driver.personClick("mines_cell_5_5", rng);
    const covered = driver.coveredIds();
    expect(covered.length).toBeGreaterThan(0);
    for (const id of covered) expect(driver.personFlag(id)).toBe(true);
    expect(driver.targetCell()).toBeNull();
    expect(driver.ask("en")).toBeNull();

    const restoredId = covered[0];
    expect(driver.personFlag(restoredId)).toBe(true);
    const ask = driver.ask("en");
    expect(ask).not.toBeNull();
    expect(ask!.targetId).toBe(restoredId);
  });

  test("revealing a mine loses the game", () => {
    const driver = new MinesDriver();
    driver.personClick("mines_cell_5_5", rng);
    const pos = driver.position() as { mines_at: [number, number][] };
    const [row, col] = pos.mines_at[0];
    expect(driver.personClick(`mines_cell_${row + 1}_${col + 1}`, rng)).toBe(true);
    expect((driver.position() as { status: string }).status).toBe("lost");
    expect(driver.over()).toBe(true);
  });
});

describe("who starts and the bot", () => {
  test("the other side can move first in every game", async () => {
    const drivers = [new FourrowDriver(fakeSolver, "other"), new SticksDriver("other"), new ThreeDriver("other")];
    for (const driver of drivers) {
      expect(driver.personTurn()).toBe(false);
      await driver.botMove("hard");
      expect(driver.personTurn()).toBe(true);
    }
  });

  test("the easy bot plays a random legal move, the hard bot the solver's", async () => {
    const easy = new FourrowDriver(fakeSolver, "other");
    expect(await easy.botMove("easy", () => 0)).toBe("fourrow_col_1");
    const hard = new FourrowDriver(fakeSolver, "other");
    expect(await hard.botMove("hard", () => 0)).toBe("fourrow_col_7");
    const medium = new FourrowDriver(fakeSolver, "other");
    expect(await medium.botMove("medium", () => 0.9)).toBe("fourrow_col_7");
  });

  test("a random Stickrows move takes sticks that exist", async () => {
    const driver = new SticksDriver("other");
    const id = await driver.botMove("easy", () => 0.999);
    expect(id).toBe("sticks_stick_4_7");
    expect((driver.position() as { rows: number[] }).rows).toEqual([1, 3, 5, 6]);
  });
});
