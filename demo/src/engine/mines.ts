import { FLAG, UNKNOWN, solve } from "../vendor/minesweeper-probability-solver/solver.js";

/** Cell as [row, col]. A view row holds -1 for a covered cell, -2 for a flag and 0-8 for an open cell. */
export type Cell = [row: number, col: number];
export type MinesView = number[][];

/** Enumerate whole frontier components: the exact path stays fast on the 9 x 9 board. */
const MAX_COMPONENT_CELLS = 256;

export function minesCertain(
  view: MinesView,
  totalMines: number,
): { safe: Cell[]; mines: Cell[]; guess: Cell | null; probabilities: (number | null)[][] } {
  const result = solve(view, { totalMines, maxComponentCells: MAX_COMPONENT_CELLS });
  const cell = ({ x, y }: { x: number; y: number }): Cell => [y, x];
  return {
    safe: result.safe.map(cell),
    mines: result.mines.map(cell),
    guess: result.bestGuess ? cell(result.bestGuess) : null,
    probabilities: result.probabilities,
  };
}

export { FLAG, UNKNOWN };
