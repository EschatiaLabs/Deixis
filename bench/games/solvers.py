"""Exact solvers for the four DeixisBench games.

Every solver takes a position and returns ``(value, moves)``: the game value
from the side to move (1 win, 0 draw, -1 loss) and the list of optimal moves.
The mines solver is different: it returns the sets of covered cells that are
certainly safe and certainly mines (see solve_mines).

Positions and moves:
- fourrow: ``grid`` is 6 rows (bottom row first) of 7 cells, values 0/1/2.
  A move is a column index 0-6.
- sticks: ``rows`` is the remaining stick count of the four rows. A move is
  ``(row, take)`` with row 0-3 and take >= 1.
- three: ``grid`` is 3 rows (top row first) of 3 cells, values 0/1/2.
  A move is ``(row, col)``.
- mines: a board of ``rows`` x ``cols`` cells with ``total_mines`` mines.
  ``mines_at`` lists the mine cells, ``revealed`` the opened cells and
  ``flags`` the flagged cells (flags are assumed correct). Cells are (row,
  col) pairs, row 0 at the top.

The fourrow solver is an exact negamax with alpha-beta over bitboards and a
transposition table shared across calls. Below FOURROW_MIN_DISCS discs the
search can explode, so it refuses to run; the item generator only samples
positions at or above the limit.
"""

from __future__ import annotations

FOURROW_COLS = 7
FOURROW_ROWS = 6
FOURROW_MIN_DISCS = 16

# Column-major bitboards, 7 bits per column (6 cells + 1 padding bit), bit
# index col * 7 + row with row 0 at the bottom.
_FULL = sum(0b111111 << (c * 7) for c in range(FOURROW_COLS))
_ORDER = (3, 2, 4, 1, 5, 0, 6)

_tt: dict[tuple[int, int], tuple[int, int]] = {}


def fourrow_col_id(col: int) -> str:
    return f"fourrow_col_{col + 1}"


def fourrow_cell_id(col: int, row: int) -> str:
    return f"fourrow_cell_{col + 1}_{row + 1}"


def sticks_row_id(row: int) -> str:
    return f"sticks_row_{row + 1}"


def sticks_stick_id(row: int, stick: int) -> str:
    """Element id of the ``stick``-th stick (1-based) in ``row`` (0-based)."""
    return f"sticks_stick_{row + 1}_{stick}"


def sticks_take_stick_id(row: int, take: int, count: int) -> str:
    """Element id of the stick to click to take ``take`` of ``count`` sticks.

    Clicking a stick takes that stick and every stick to its right, so taking
    ``take`` sticks from a row of ``count`` means clicking the stick at
    1-based index ``count - take + 1``.
    """
    return sticks_stick_id(row, count - take + 1)


def three_cell_id(row: int, col: int) -> str:
    return f"three_cell_{row + 1}_{col + 1}"


def mines_cell_id(row: int, col: int) -> str:
    return f"mines_cell_{row + 1}_{col + 1}"


def mines_row_id(row: int) -> str:
    return f"mines_row_{row + 1}"


MINES_RESTART_ID = "mines_restart"
MINES_COUNTER_ID = "mines_counter"
MINES_TIMER_ID = "mines_timer"


def _won(bits: int) -> bool:
    for direction in (1, 7, 6, 8):
        run = bits & (bits >> direction)
        if run & (run >> (2 * direction)):
            return True
    return False


def fourrow_win_line(grid: list[list[int]], col: int, row: int) -> list[list[int]] | None:
    """Cells of the line through (col, row) if it holds four or more."""
    player = grid[row][col]
    for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
        line = [(col, row)]
        for sign in (1, -1):
            step = 1
            while True:
                c, r = col + sign * dc * step, row + sign * dr * step
                if 0 <= c < FOURROW_COLS and 0 <= r < FOURROW_ROWS and grid[r][c] == player:
                    line.append((c, r))
                    step += 1
                else:
                    break
        if len(line) >= 4:
            return [[c, r] for c, r in line]
    return None


def _fourrow_negamax(me: int, opp: int, moves: int, heights: list[int], alpha: int, beta: int) -> int:
    for col in _ORDER:
        if heights[col] < FOURROW_ROWS and _won(me | (1 << (col * 7 + heights[col]))):
            return 1
    if moves == _FULL:
        return 0
    key = (me, opp)
    entry = _tt.get(key)
    if entry is not None:
        flag, value = entry
        if flag == 0:
            return value
        if flag == 1 and value >= beta:
            return value
        if flag == -1 and value <= alpha:
            return value
    alpha0 = alpha
    beta0 = beta
    best = -1
    for col in _ORDER:
        if heights[col] >= FOURROW_ROWS:
            continue
        bit = 1 << (col * 7 + heights[col])
        heights[col] += 1
        score = -_fourrow_negamax(opp, me | bit, moves | bit, heights, -beta, -alpha)
        heights[col] -= 1
        if score > best:
            best = score
            alpha = max(alpha, best)
            if alpha >= beta:
                break
    if best <= alpha0:
        flag = -1
    elif best >= beta0:
        flag = 1
    else:
        flag = 0
    if len(_tt) > 3_000_000:
        _tt.clear()
    _tt[key] = (flag, best)
    return best


def solve_fourrow(grid: list[list[int]], turn: int) -> tuple[int, list[int]]:
    """Exact value and optimal columns for the side to move."""
    me = opp = moves = 0
    heights = [0] * FOURROW_COLS
    for col in range(FOURROW_COLS):
        for row in range(FOURROW_ROWS):
            value = grid[row][col]
            if not value:
                continue
            bit = 1 << (col * 7 + row)
            moves |= bit
            if value == turn:
                me |= bit
            else:
                opp |= bit
            heights[col] = row + 1
    discs = moves.bit_count()
    if discs < FOURROW_MIN_DISCS:
        raise ValueError(f"fourrow solve needs at least {FOURROW_MIN_DISCS} discs, got {discs}")
    if _won(me) or _won(opp):
        raise ValueError("fourrow position is already terminal")
    best = -1
    optimal: list[int] = []
    for col in _ORDER:
        if heights[col] >= FOURROW_ROWS:
            continue
        bit = 1 << (col * 7 + heights[col])
        if _won(me | bit):
            score = 1
        else:
            heights[col] += 1
            score = -_fourrow_negamax(opp, me | bit, moves | bit, heights, -1, 1)
            heights[col] -= 1
        if score > best:
            best = score
            optimal = [col]
        elif score == best:
            optimal.append(col)
    return best, sorted(optimal)


def solve_sticks(rows: list[int]) -> tuple[int, list[tuple[int, int]]]:
    """Nim value and optimal (row, take) moves via the nim-sum rule."""
    nim = 0
    for count in rows:
        nim ^= count
    if nim == 0:
        return -1, []
    optimal = [
        (row, take)
        for row, count in enumerate(rows)
        for take in range(1, count + 1)
        if nim ^ count ^ (count - take) == 0
    ]
    return 1, optimal


def three_win_line(grid: list[list[int]], row: int, col: int) -> list[list[int]] | None:
    """Cells of the line through (row, col) if it holds three marks."""
    player = grid[row][col]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        line = [(row, col)]
        for sign in (1, -1):
            step = 1
            while True:
                r, c = row + sign * dr * step, col + sign * dc * step
                if 0 <= r < 3 and 0 <= c < 3 and grid[r][c] == player:
                    line.append((r, c))
                    step += 1
                else:
                    break
        if len(line) >= 3:
            return [[r, c] for r, c in line]
    return None


def solve_three(grid: list[list[int]], turn: int) -> tuple[int, list[tuple[int, int]]]:
    """Full minimax value and optimal (row, col) moves."""
    memo: dict[tuple[tuple[int, ...], int], int] = {}

    def value_of(flat: tuple[int, ...], side: int) -> int:
        key = (flat, side)
        if key in memo:
            return memo[key]
        best = -1
        for cell in range(9):
            if flat[cell]:
                continue
            placed = list(flat)
            placed[cell] = side
            row, col = divmod(cell, 3)
            if three_win_line([list(placed[0:3]), list(placed[3:6]), list(placed[6:9])], row, col):
                score = 1
            else:
                score = -value_of(tuple(placed), 3 - side)
            if score > best:
                best = score
                if best == 1:
                    break
        if best == -1 and all(flat):
            best = 0
        memo[key] = best
        return best

    flat = tuple(value for row in grid for value in row)
    if any(flat):
        for row in range(3):
            for col in range(3):
                if grid[row][col] and three_win_line(grid, row, col):
                    raise ValueError("three position is already terminal")
    best = -1
    optimal: list[tuple[int, int]] = []
    for cell in range(9):
        if flat[cell]:
            continue
        placed = list(flat)
        placed[cell] = turn
        row, col = divmod(cell, 3)
        if three_win_line([list(placed[0:3]), list(placed[3:6]), list(placed[6:9])], row, col):
            score = 1
        else:
            score = -value_of(tuple(placed), 3 - turn)
        if score > best:
            best = score
            optimal = [(row, col)]
        elif score == best:
            optimal.append((row, col))
    return best, optimal


# ---------------------------------------------------------------- mines

# Frontier components above this size are not enumerated; their cells join
# the off-frontier absorber for the remaining-mine count. Classification
# stays sound: certainty is quantified over a superset of the feasible
# assignments, so a cell reported certain is certain in every assignment.
MINES_MAX_COMPONENT = 24


def mines_neighbors(rows: int, cols: int, row: int, col: int) -> list[tuple[int, int]]:
    return [
        (r, c)
        for r in range(max(0, row - 1), min(rows, row + 2))
        for c in range(max(0, col - 1), min(cols, col + 2))
        if (r, c) != (row, col)
    ]


def mines_numbers(rows: int, cols: int, mines_at: list[list[int]]) -> list[list[int]]:
    """Adjacency counts for every cell, mines included."""
    mine_set = {tuple(cell) for cell in mines_at}
    return [
        [
            sum((r, c) in mine_set for r, c in mines_neighbors(rows, cols, row, col))
            for col in range(cols)
        ]
        for row in range(rows)
    ]


def _convolve(left: list[int], right: list[int]) -> list[int]:
    out = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        if not a:
            continue
        for j, b in enumerate(right):
            if b:
                out[i + j] += a * b
    return out


def solve_mines(
    rows: int,
    cols: int,
    mines_at: list[list[int]],
    revealed: list[list[int]],
    flags: list[list[int]],
    total_mines: int,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Certainly safe and certainly mined covered cells, by exact deduction.

    Enumerates every mine assignment of the tractable frontier (covered,
    unflagged cells next to a revealed number, in components of at most
    MINES_MAX_COMPONENT cells) that satisfies all revealed numbers and fits
    the remaining mine count. Everything else (off-frontier cells and cells
    of oversized components) is the absorber: it takes the leftover mines,
    so an enumerated assignment of weight k is feasible when
    max(0, remaining - len(absorber)) <= k <= remaining. A tractable cell is
    certainly safe (or a certain mine) when no (or every) feasible assignment
    mines it; absorber cells are classified only when the count alone forces
    them. Flags are assumed correct and count as known mines.

    Returns (certain_safe, certain_mines) as sets of (row, col) tuples.
    """
    revealed_set = {tuple(cell) for cell in revealed}
    flag_set = {tuple(cell) for cell in flags}
    numbers = mines_numbers(rows, cols, mines_at)
    covered = {
        (row, col)
        for row in range(rows)
        for col in range(cols)
        if (row, col) not in revealed_set and (row, col) not in flag_set
    }

    constraints: list[tuple[frozenset, int]] = []
    for row, col in sorted(revealed_set):
        need = numbers[row][col]
        cells = set()
        for r, c in mines_neighbors(rows, cols, row, col):
            if (r, c) in flag_set:
                need -= 1
            elif (r, c) in covered:
                cells.add((r, c))
        if need < 0 or (need > 0 and not cells):
            raise ValueError("mines position is inconsistent")
        if cells:
            constraints.append((frozenset(cells), need))

    # Connected components over shared frontier cells.
    parent = {cell: cell for constraint in constraints for cell in constraint[0]}

    def find(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    for cells, _need in constraints:
        first = next(iter(cells))
        for cell in cells:
            parent[find(cell)] = find(first)
    components: dict[tuple[int, int], dict[str, list]] = {}
    for cells, need in constraints:
        root = find(next(iter(cells)))
        bucket = components.setdefault(root, {"cells": set(), "constraints": []})
        bucket["cells"].update(cells)
        bucket["constraints"].append((cells, need))

    # Per tractable component: every consistent assignment as (mask, weight).
    per_component: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]] = []
    absorber = set()
    for bucket in components.values():
        cells = sorted(bucket["cells"])
        if len(cells) > MINES_MAX_COMPONENT:
            absorber.update(cells)
            continue
        index = {cell: i for i, cell in enumerate(cells)}
        clist = [([index[cell] for cell in cells_], need) for cells_, need in bucket["constraints"]]
        touches = [[] for _ in cells]
        for ci, (idxs, _need) in enumerate(clist):
            for i in idxs:
                touches[i].append(ci)
        state = [[0, len(idxs)] for idxs, _need in clist]
        order = sorted(range(len(cells)), key=lambda i: -len(touches[i]))
        assignments: list[tuple[int, int]] = []

        def backtrack(pos: int, mask: int, weight: int, order=order, touches=touches, state=state, clist=clist, assignments=assignments) -> None:
            if pos == len(order):
                assignments.append((mask, weight))
                return
            i = order[pos]
            for value in (0, 1):
                for ci in touches[i]:
                    mines_so_far, unassigned = state[ci]
                    need = clist[ci][1]
                    if mines_so_far + value > need or mines_so_far + value + unassigned - 1 < need:
                        break
                else:
                    for ci in touches[i]:
                        state[ci][0] += value
                        state[ci][1] -= 1
                    backtrack(pos + 1, mask | (value << i), weight + value)
                    for ci in touches[i]:
                        state[ci][0] -= value
                        state[ci][1] += 1

        backtrack(0, 0, 0)
        if not assignments:
            raise ValueError("mines position is inconsistent")
        per_component.append((cells, assignments))

    frontier = {cell for cells, _ in per_component for cell in cells}
    absorber.update(covered - frontier)
    remaining = total_mines - len(flag_set)
    lo = max(0, remaining - len(absorber))
    hi = remaining
    if hi < 0:
        raise ValueError("mines position is inconsistent")

    # Feasible weights per component under the global count: an assignment of
    # weight k works when the other tractable components can sum into
    # [lo - k, hi - k]; the absorber takes whatever is left.
    counts = []
    for _cells, assignments in per_component:
        histogram = [0] * (max(weight for _mask, weight in assignments) + 1)
        for _mask, weight in assignments:
            histogram[weight] += 1
        counts.append(histogram)
    prefix = [[1]]
    for histogram in counts:
        prefix.append(_convolve(prefix[-1], histogram))
    suffix = [[1]]
    for histogram in reversed(counts):
        suffix.append(_convolve(histogram, suffix[-1]))
    suffix.reverse()

    certain_safe: set[tuple[int, int]] = set()
    certain_mines: set[tuple[int, int]] = set()
    for ci, (cells, assignments) in enumerate(per_component):
        others = _convolve(prefix[ci], suffix[ci + 1])
        reach = [0] * (len(others) + 1)
        for weight, count in enumerate(others):
            reach[weight + 1] = reach[weight] + count

        def completable(weight: int, others=others, reach=reach, lo=lo, hi=hi) -> bool:
            low = max(0, lo - weight)
            high = min(len(others) - 1, hi - weight)
            return low <= high and reach[high + 1] - reach[low] > 0

        feasible = [(mask, weight) for mask, weight in assignments if completable(weight)]
        if not feasible:
            raise ValueError("mines position is inconsistent")
        for i, cell in enumerate(cells):
            if all(mask >> i & 1 for mask, _weight in feasible):
                certain_mines.add(cell)
            elif not any(mask >> i & 1 for mask, _weight in feasible):
                certain_safe.add(cell)

    totals = prefix[-1]
    feasible_totals = {
        weight
        for weight in range(lo, min(hi, len(totals) - 1) + 1)
        if totals[weight]
    }
    if not feasible_totals:
        raise ValueError("mines position is inconsistent")
    if absorber:
        if all(remaining - weight == len(absorber) for weight in feasible_totals):
            certain_mines.update(absorber)
        elif all(remaining - weight == 0 for weight in feasible_totals):
            certain_safe.update(absorber)
    return certain_safe, certain_mines
