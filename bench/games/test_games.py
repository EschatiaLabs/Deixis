"""Solver tests for the DeixisBench games track."""

from __future__ import annotations

import itertools
import random

import instructions
import pytest
import solvers


def grid_from_cols(cols: list[list[int]]) -> list[list[int]]:
    grid = [[0] * 7 for _ in range(6)]
    for col, stack in enumerate(cols):
        for row, value in enumerate(stack):
            grid[row][col] = value
    return grid


def discs_of(grid: list[list[int]]) -> int:
    return sum(1 for row in grid for value in row if value)


# Independent fourrow reference: plain tuple grid, line-scan win check,
# negamax with alpha-beta and a flag memo. Deliberately shares no code with
# the bitboard solver.
def ref_fourrow(grid: list[list[int]], turn: int) -> tuple[int, list[int]]:
    start = tuple(tuple(row) for row in grid)
    memo: dict[tuple, tuple[int, int]] = {}

    def won(g, player) -> bool:
        for r in range(6):
            for c in range(7):
                if g[r][c] != player:
                    continue
                for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    run = 1
                    while True:
                        cc, rr = c + dc * run, r + dr * run
                        if 0 <= cc < 7 and 0 <= rr < 6 and g[rr][cc] == player:
                            run += 1
                        else:
                            break
                    if run >= 4:
                        return True
        return False

    def place(g, col, side):
        rows = [list(row) for row in g]
        for r in range(6):
            if not rows[r][col]:
                rows[r][col] = side
                break
        return tuple(tuple(row) for row in rows)

    def legal(g):
        return [c for c in range(7) if not g[5][c]]

    def negamax(g, side, alpha, beta) -> int:
        key = (g, side)
        entry = memo.get(key)
        if entry is not None:
            flag, value = entry
            if flag == 0:
                return value
            if flag == 1 and value >= beta:
                return value
            if flag == -1 and value <= alpha:
                return value
        alpha0, beta0 = alpha, beta
        moves = legal(g)
        if not moves:
            return 0
        best = -1
        for col in moves:
            g2 = place(g, col, side)
            score = 1 if won(g2, side) else -negamax(g2, 3 - side, -beta, -alpha)
            if score > best:
                best = score
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
        flag = -1 if best <= alpha0 else (1 if best >= beta0 else 0)
        memo[key] = (flag, best)
        return best

    best = -1
    optimal: list[int] = []
    for col in legal(start):
        g2 = place(start, col, turn)
        score = 1 if won(g2, turn) else -negamax(g2, 3 - turn, -1, 1)
        if score > best:
            best = score
            optimal = [col]
        elif score == best:
            optimal.append(col)
    return best, sorted(optimal)


def random_fourrow(rng: random.Random, min_discs: int, max_discs: int) -> tuple[list[list[int]], int]:
    while True:
        grid = [[0] * 7 for _ in range(6)]
        turn = 1
        target = rng.randint(min_discs, max_discs)
        finished = False
        while discs_of(grid) < target:
            legal = [c for c in range(7) if not grid[5][c]]
            col = rng.choice(legal)
            row = next(r for r in range(6) if not grid[r][col])
            grid[row][col] = turn
            if solvers.fourrow_win_line(grid, col, row):
                finished = True
                break
            turn = 3 - turn
        if not finished:
            return grid, turn


def test_three_empty_board_is_draw():
    empty = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    value, optimal = solvers.solve_three(empty, 1)
    assert value == 0
    assert sorted(optimal) == [(r, c) for r in range(3) for c in range(3)]


def test_three_forced_win():
    grid = [[1, 1, 0], [2, 2, 0], [0, 0, 0]]
    value, optimal = solvers.solve_three(grid, 1)
    assert value == 1
    assert optimal == [(0, 2)]


def test_three_terminal_rejected():
    grid = [[1, 1, 1], [2, 2, 0], [0, 0, 0]]
    with pytest.raises(ValueError):
        solvers.solve_three(grid, 2)


def test_sticks_matches_nim_sum():
    def ref_value(rows):
        if all(n == 0 for n in rows):
            return -1
        for row, count in enumerate(rows):
            for take in range(1, count + 1):
                child = list(rows)
                child[row] -= take
                if ref_value(tuple(child)) == -1:
                    return 1
        return -1

    for rows in itertools.product(range(2), range(4), range(6), range(8)):
        nim = 0
        for count in rows:
            nim ^= count
        expected = 1 if nim else -1
        value, optimal = solvers.solve_sticks(list(rows))
        assert value == expected == ref_value(rows), rows
        if nim == 0:
            assert optimal == []
        else:
            assert optimal
            for row, take in optimal:
                child = list(rows)
                child[row] -= take
                child_nim = 0
                for count in child:
                    child_nim ^= count
                assert child_nim == 0, (rows, row, take)


def test_sticks_play_click_convention():
    # The rules line says clicking a stick takes that stick and every stick
    # to its right, so an optimal (row, take) on a row of n sticks targets
    # the stick at 1-based index n - take + 1.
    value, optimal = solvers.solve_sticks([0, 2, 5, 0])
    assert value == 1
    assert optimal == [(2, 3)]
    assert solvers.sticks_take_stick_id(2, 3, 5) == "sticks_stick_3_3"

    # Positions where n - take + 1 differs from take.
    cases = [
        ([1, 3, 5, 6], [(0, 1, 1), (1, 1, 3), (2, 1, 5)]),
        ([0, 0, 0, 3], [(3, 3, 1)]),
        ([1, 2, 0, 0], [(1, 1, 2)]),
    ]
    for rows, expected in cases:
        value, optimal = solvers.solve_sticks(rows)
        assert value == 1, rows
        got = sorted((row, take, rows[row] - take + 1) for row, take in optimal)
        assert got == sorted(expected), rows
        assert any(stick != take for _row, take, stick in expected), rows
        for row, take, stick in expected:
            assert solvers.sticks_take_stick_id(row, take, rows[row]) == solvers.sticks_stick_id(row, stick)


def test_fourrow_matches_bruteforce():
    rng = random.Random(20261206)
    for index in range(200):
        grid, turn = random_fourrow(rng, 30, 36)
        value, optimal = solvers.solve_fourrow(grid, turn)
        ref_value, ref_optimal = ref_fourrow(grid, turn)
        assert value == ref_value, f"position {index}: value {value} != {ref_value}"
        assert optimal == ref_optimal, f"position {index}: {optimal} != {ref_optimal}"


def test_fourrow_min_discs():
    grid, turn = random_fourrow(random.Random(7), 10, 12)
    with pytest.raises(ValueError):
        solvers.solve_fourrow(grid, turn)


# Independent mines reference: enumerate every assignment of the covered,
# unflagged cells (boards are small) and keep the ones that satisfy every
# revealed number and the remaining mine count. Deliberately shares no code
# with the component solver.
def mines_bruteforce(rows, cols, mines_at, revealed, flags, total_mines):
    revealed_set = {tuple(cell) for cell in revealed}
    flag_set = {tuple(cell) for cell in flags}
    numbers = solvers.mines_numbers(rows, cols, mines_at)
    covered = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if (r, c) not in revealed_set and (r, c) not in flag_set
    ]
    index = {cell: i for i, cell in enumerate(covered)}
    constraints = []
    for r, c in sorted(revealed_set):
        need = numbers[r][c]
        cells = []
        for nr, nc in solvers.mines_neighbors(rows, cols, r, c):
            if (nr, nc) in flag_set:
                need -= 1
            elif (nr, nc) in index:
                cells.append(index[(nr, nc)])
        constraints.append((cells, need))
    remaining = total_mines - len(flag_set)
    safe = set(covered)
    mined = set(covered)
    seen = False
    for assignment in itertools.product((0, 1), repeat=len(covered)):
        if sum(assignment) != remaining:
            continue
        if any(sum(assignment[i] for i in cells) != need for cells, need in constraints):
            continue
        seen = True
        for i, cell in enumerate(covered):
            if assignment[i]:
                safe.discard(cell)
            else:
                mined.discard(cell)
    assert seen, "no consistent assignment"
    return safe, mined


def test_mines_one_one_edge():
    # 1 x 4 board: revealed 1 1, then two covered cells. The first 1 sees one
    # covered cell, so it is a mine; the second 1 is then satisfied, so the
    # last cell is safe.
    safe, mined = solvers.solve_mines(1, 4, [[0, 2]], [[0, 0], [0, 1]], [], 1)
    assert mined == {(0, 2)}
    assert safe == {(0, 3)}


def test_mines_one_two_one_edge():
    # 2 x 3 board: revealed 1 2 1 along the top, three covered cells below.
    # The classic 1-2-1 edge: the two outer covered cells are mines, the
    # middle one is safe.
    safe, mined = solvers.solve_mines(2, 3, [[1, 0], [1, 2]], [[0, 0], [0, 1], [0, 2]], [], 2)
    assert mined == {(1, 0), (1, 2)}
    assert safe == {(1, 1)}


def test_mines_flag_counts_as_known_mine():
    # The revealed 1 is satisfied by the flagged cell, so the other covered
    # cell is certainly safe and nothing is a certain mine.
    safe, mined = solvers.solve_mines(1, 3, [[0, 1]], [[0, 0]], [[0, 1]], 1)
    assert safe == {(0, 2)}
    assert mined == set()


def test_mines_matches_bruteforce():
    rng = random.Random(20261206)
    sizes = [(2, 5), (3, 4), (2, 8), (4, 4), (3, 5)]
    for index in range(200):
        rows, cols = sizes[index % len(sizes)]
        cells = [(r, c) for r in range(rows) for c in range(cols)]
        n_mines = rng.randint(1, max(1, len(cells) // 3))
        mines = sorted(rng.sample(cells, n_mines))
        safe_cells = [cell for cell in cells if cell not in mines]
        revealed = rng.sample(safe_cells, rng.randint(1, len(safe_cells)))
        flags = rng.sample(mines, rng.randint(0, len(mines)))
        expected = mines_bruteforce(rows, cols, mines, revealed, flags, n_mines)
        got = solvers.solve_mines(rows, cols, mines, revealed, flags, n_mines)
        assert got == expected, f"board {index}: {got} != {expected}"


def test_instructions_complete():
    for game, families in instructions.TEMPLATES.items():
        for family, per_locale in families.items():
            assert set(per_locale) == set(instructions.LOCALES), (game, family)
            for lang, templates in per_locale.items():
                assert templates, (game, family, lang)
                for template in templates:
                    text = template.format(**instructions.fields(lang, col=3, row=2, stick=3, player=1, cell=5, n=3))
                    assert "{" not in text, (game, family, lang, template)
    for game in instructions.TEMPLATES:
        assert instructions.ABSENT_FAMILY[game] in instructions.TEMPLATES[game]
    # box and play phrasings are sampled without replacement per screen
    for game, families in instructions.TEMPLATES.items():
        for family, minimum in (("box_line", 4), ("box_row", 2), ("box_block", 2)):
            if family in families:
                for lang in instructions.LOCALES:
                    assert len(families[family][lang]) >= minimum, (game, family, lang)
    for lang in instructions.LOCALES:
        assert len(instructions.PLAY[lang]) >= 4
        for template in instructions.PLAY[lang]:
            assert "{" not in template
        for family in ("play_safe", "play_mine"):
            templates = instructions.TEMPLATES["mines"][family][lang]
            assert len(templates) >= 4, (family, lang)
            for template in templates:
                assert "{" not in template


FORCED_WINS = [
    # Horizontal: bottom row 1 1 1 . 2 2 2, the drop in column 4 wins.
    ([[1, 2, 1], [1, 2, 1], [1, 2], [], [2, 1, 2], [2, 1, 2], [2, 1]], 1, 3),
    # Vertical: column 1 stacks three red discs, one more wins.
    ([[1, 1, 1], [1, 2, 1, 2], [2], [2], [2], [1, 2, 1, 2], [1, 2]], 1, 0),
    # Diagonal: red at (col, row) (0, 3), (1, 2), (2, 1); the drop in
    # column 4 lands at (3, 0) and completes the diagonal.
    ([[2, 2, 1, 1], [2, 1, 1], [1, 1], [], [2, 2, 2], [1, 2], [2, 1]], 1, 3),
]


@pytest.mark.parametrize("cols,turn,win_col", FORCED_WINS)
def test_fourrow_forced_wins(cols, turn, win_col):
    grid = grid_from_cols(cols)
    assert discs_of(grid) >= solvers.FOURROW_MIN_DISCS
    assert not any(solvers.fourrow_win_line(grid, c, r) for c in range(7) for r in range(6) if grid[r][c])
    value, optimal = solvers.solve_fourrow(grid, turn)
    assert value == 1
    assert win_col in optimal
    # The hand-checked move wins on the spot; other optimal moves can be
    # slower forced wins (verified against the reference on random positions).
    row = next(r for r in range(6) if not grid[r][win_col])
    grid[row][win_col] = turn
    assert solvers.fourrow_win_line(grid, win_col, row)
