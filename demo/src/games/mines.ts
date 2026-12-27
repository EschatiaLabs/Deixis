import { pickBest } from "../instructions";
import type { Locale } from "../instructions";
import { minesCertain, type Cell, type MinesView } from "../engine/mines";
import { UNKNOWN } from "../engine/mines";
import { cellOf, type Ask } from "./driver";

export type MinesStatus = "play" | "won" | "lost";

export interface MinesPosition {
  rows: number;
  cols: number;
  mines: number;
  mines_at: Cell[];
  revealed: Cell[];
  flags: Cell[];
  moves: number;
  seconds: number;
  status: MinesStatus;
}

const ROWS = 9;
const COLS = 9;
const MINES = 10;

function key(row: number, col: number): string {
  return `${row},${col}`;
}

export class MinesDriver {
  readonly game = "mines" as const;
  private pos: MinesPosition = {
    rows: ROWS,
    cols: COLS,
    mines: MINES,
    mines_at: [],
    revealed: [],
    flags: [],
    moves: 0,
    seconds: 0,
    status: "play",
  };
  private started = false;

  position(): unknown {
    return this.pos;
  }

  over(): boolean {
    return this.pos.status !== "play";
  }

  tick(): void {
    if (!this.over() && this.started) this.pos.seconds += 1;
  }

  private mineSet(): Set<string> {
    return new Set(this.pos.mines_at.map(([row, col]) => key(row, col)));
  }

  private count(row: number, col: number): number {
    const mines = this.mineSet();
    let total = 0;
    for (let dr = -1; dr <= 1; dr += 1) {
      for (let dc = -1; dc <= 1; dc += 1) {
        if ((dr || dc) && mines.has(key(row + dr, col + dc))) total += 1;
      }
    }
    return total;
  }

  /** First reveal: place the mines away from the clicked cell and its neighbours. */
  private seed(excludeRow: number, excludeCol: number, rng: () => number): void {
    const banned = new Set<string>();
    for (let dr = -1; dr <= 1; dr += 1) {
      for (let dc = -1; dc <= 1; dc += 1) {
        banned.add(key(excludeRow + dr, excludeCol + dc));
      }
    }
    const cells: Cell[] = [];
    for (let row = 0; row < ROWS; row += 1) {
      for (let col = 0; col < COLS; col += 1) {
        if (!banned.has(key(row, col))) cells.push([row, col]);
      }
    }
    for (let index = cells.length - 1; index > 0; index -= 1) {
      const swap = Math.floor(rng() * (index + 1));
      [cells[index], cells[swap]] = [cells[swap], cells[index]];
    }
    this.pos.mines_at = cells.slice(0, MINES);
  }

  personClick(id: string, rng: () => number = Math.random): boolean {
    const cell = cellOf(id, "mines_cell");
    if (!cell || this.over()) return false;
    const [row, col] = [cell[0] - 1, cell[1] - 1];
    if (this.isRevealed(row, col) || this.isFlagged(row, col)) return false;
    if (!this.started) {
      this.seed(row, col, rng);
      this.started = true;
    }
    this.pos.moves += 1;
    if (this.mineSet().has(key(row, col))) {
      this.pos.status = "lost";
      return true;
    }
    this.reveal(row, col);
    if (this.pos.revealed.length === ROWS * COLS - MINES) this.pos.status = "won";
    return true;
  }

  personFlag(id: string): boolean {
    const cell = cellOf(id, "mines_cell");
    if (!cell || this.over()) return false;
    const [row, col] = [cell[0] - 1, cell[1] - 1];
    if (this.isRevealed(row, col)) return false;
    if (this.isFlagged(row, col)) {
      this.pos.flags = this.pos.flags.filter(([r, c]) => r !== row || c !== col);
    } else {
      this.pos.flags = [...this.pos.flags, [row, col]];
    }
    return true;
  }

  private isRevealed(row: number, col: number): boolean {
    return this.pos.revealed.some(([r, c]) => r === row && c === col);
  }

  private isFlagged(row: number, col: number): boolean {
    return this.pos.flags.some(([r, c]) => r === row && c === col);
  }

  private reveal(row: number, col: number): void {
    const stack: Cell[] = [[row, col]];
    const open = new Set(this.pos.revealed.map(([r, c]) => key(r, c)));
    while (stack.length) {
      const [r, c] = stack.pop() as Cell;
      if (r < 0 || r >= ROWS || c < 0 || c >= COLS) continue;
      if (open.has(key(r, c)) || this.isFlagged(r, c)) continue;
      open.add(key(r, c));
      this.pos.revealed.push([r, c]);
      if (this.count(r, c) === 0) {
        for (let dr = -1; dr <= 1; dr += 1) {
          for (let dc = -1; dc <= 1; dc += 1) {
            if (dr || dc) stack.push([r + dr, c + dc]);
          }
        }
      }
    }
  }

  coveredIds(): string[] {
    const ids: string[] = [];
    for (let row = 0; row < ROWS; row += 1) {
      for (let col = 0; col < COLS; col += 1) {
        if (!this.isRevealed(row, col) && !this.isFlagged(row, col)) ids.push(`mines_cell_${row + 1}_${col + 1}`);
      }
    }
    return ids;
  }

  cellIds(): string[] {
    const ids: string[] = [];
    for (let row = 0; row < ROWS; row += 1) {
      for (let col = 0; col < COLS; col += 1) ids.push(`mines_cell_${row + 1}_${col + 1}`);
    }
    return ids;
  }

  private view(): MinesView {
    // Rely on opened numbers only so a wrong flag never contradicts the solver.
    return Array.from({ length: ROWS }, (_, row) =>
      Array.from({ length: COLS }, (_, col) => (this.isRevealed(row, col) ? this.count(row, col) : UNKNOWN)),
    );
  }

  private revealedNeighbors(row: number, col: number): number {
    let total = 0;
    for (let dr = -1; dr <= 1; dr += 1) {
      for (let dc = -1; dc <= 1; dc += 1) {
        if ((dr || dc) && this.isRevealed(row + dr, col + dc)) total += 1;
      }
    }
    return total;
  }

  /** The cell Deixis is asked to click: an unflagged certainly safe cell, else the solver's best unflagged guess. */
  targetCell(): Cell | null {
    const canPick = ([row, col]: Cell): boolean => !this.isRevealed(row, col) && !this.isFlagged(row, col);
    const { safe, guess, probabilities } = minesCertain(this.view(), MINES);
    const safeCell = safe.find(canPick);
    if (safeCell) return safeCell;
    if (guess && canPick(guess)) return guess;
    let best: { cell: Cell; p: number; adj: number } | null = null;
    for (let row = 0; row < ROWS; row += 1) {
      for (let col = 0; col < COLS; col += 1) {
        if (!canPick([row, col])) continue;
        const p = probabilities[row]?.[col] ?? 1;
        const adj = this.revealedNeighbors(row, col);
        if (!best || p < best.p - 1e-12 || (Math.abs(p - best.p) <= 1e-12 && adj > best.adj)) {
          best = { cell: [row, col], p, adj };
        }
      }
    }
    return best?.cell ?? null;
  }

  /** Guidance ask: the instruction names the engine's cell, or null when every covered cell is flagged. */
  ask(lang: Locale): Ask | null {
    const cell = this.targetCell();
    if (!cell) return null;
    const [row, col] = cell;
    return {
      instruction: pickBest("mines", "point_cell", lang, { row: row + 1, col: col + 1 }),
      targetId: `mines_cell_${row + 1}_${col + 1}`,
    };
  }
}
