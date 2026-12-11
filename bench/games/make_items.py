"""Generate the DeixisBench games track.

Renders fourrow, sticks, three and mines screens in headless Chromium
(positions sampled by seeded random play, passed to the page in the URL hash)
and writes items in the out-v2 schema under out/:

- items.jsonl: point (task click), box (task box) and absent (task not_found)
- items-play.jsonl: play items (task click) with a `targets` list holding the
  box of every optimal move from the solver; `target` is the first of them
- screens.jsonl: one record per rendered screen with the position and the
  element boxes, so validate.py can re-check every item

Per game: 300 point, 150 box, 150 absent and 300 play items spread over the
six locales, two themes and the mobile, desktop and fullhd viewports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import signal
import sys
import urllib.parse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))

import instructions
import render
import solvers

GAMES = ("fourrow", "sticks", "three", "mines")
LOCALES = instructions.LOCALES
THEMES = ("light", "dark")
VIEWPORTS = (
    {"name": "desktop", "width": 1280, "height": 800, "dpr": 1},
    {"name": "fullhd", "width": 1920, "height": 1080, "dpr": 1},
    {"name": "mobile", "width": 390, "height": 844, "dpr": 2},
)
QUOTA = {"point": 300, "box": 150, "absent": 150, "play": 300}
SEED = 20261206
SOLVE_SECONDS = 20

# Per-screen item caps. Screens are reused across items on purpose.
CAPS = {
    "fourrow": {"point": 4, "absent": 2, "play": 4, "box": 4},
    "sticks": {"point": 4, "box": 2, "absent": 2, "play": 4},
    "three": {"point": 4, "absent": 2, "play": 4, "box": 4},
    "mines": {"point": 8, "box": 2, "absent": 3, "play": 6},
}


class SolveTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise SolveTimeout()


signal.signal(signal.SIGALRM, _on_alarm)


def solve_fourrow_timed(grid, turn):
    signal.setitimer(signal.ITIMER_REAL, SOLVE_SECONDS)
    try:
        return solvers.solve_fourrow(grid, turn)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def axis_aligned(line: list[list[int]]) -> bool:
    """True when every cell of a win line shares a row or a column."""
    return len({cell[0] for cell in line}) == 1 or len({cell[1] for cell in line}) == 1


def win_line_box(game: str, elements: dict[str, dict[str, Any]], line: list[list[int]]) -> list[int]:
    """Union of the element boxes of the cells in a win line."""
    if game == "fourrow":
        ids = [solvers.fourrow_cell_id(col, row) for col, row in line]
    else:
        ids = [solvers.three_cell_id(row, col) for row, col in line]
    boxes = [elements[element_id]["bbox"] for element_id in ids]
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


# ---------------------------------------------------------------- positions

def sample_fourrow(rng: random.Random, min_discs: int, max_discs: int, want_win: bool) -> dict:
    while True:
        grid = [[0] * 7 for _ in range(6)]
        turn = 1
        moves = 0
        last = None
        win = None
        target = rng.randint(min_discs, max_discs)
        while moves < target:
            legal = [c for c in range(7) if not grid[5][c]]
            if not legal:
                break
            col = rng.choice(legal)
            row = next(r for r in range(6) if not grid[r][col])
            grid[row][col] = turn
            moves += 1
            last = [col, row]
            line = solvers.fourrow_win_line(grid, col, row)
            if line:
                win = {"player": turn, "line": line}
                break
            turn = 3 - turn
        if want_win == (win is not None):
            return {"grid": grid, "turn": turn, "win": win, "last": last, "moves": moves}


def sample_sticks(rng: random.Random, min_moves: int = 1, max_moves: int = 6) -> dict:
    while True:
        rows = [1, 3, 5, 7]
        turn = 1
        moves = 0
        target = rng.randint(min_moves, max_moves)
        while moves < target and any(rows):
            row = rng.choice([r for r, n in enumerate(rows) if n > 0])
            rows[row] -= rng.randint(1, rows[row])
            moves += 1
            turn = 3 - turn
        if any(rows):
            return {"rows": rows, "turn": turn, "moves": moves, "winner": 0}


def sample_three(rng: random.Random, want_win: bool) -> dict:
    while True:
        grid = [[0] * 3 for _ in range(3)]
        turn = 1
        moves = 0
        win = None
        target = 9 if want_win else rng.randint(2, 8)
        while moves < target:
            empty = [(r, c) for r in range(3) for c in range(3) if not grid[r][c]]
            if not empty:
                break
            row, col = rng.choice(empty)
            grid[row][col] = turn
            moves += 1
            line = solvers.three_win_line(grid, row, col)
            if line:
                win = {"player": turn, "line": line}
                break
            turn = 3 - turn
        if want_win == (win is not None):
            return {"grid": grid, "turn": turn, "win": win, "moves": moves}


def sample_mines(rng: random.Random) -> dict | None:
    """Mid-game mines position: first click safe, then random safe reveals
    with flood fill, and some mines flagged correctly. None when the board
    came out too open for frontier play."""
    rows, cols, total = (9, 9, 10) if rng.random() < 0.6 else (16, 16, 40)
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    first = rng.choice(cells)
    mines = set(rng.sample([cell for cell in cells if cell != first], total))
    numbers = solvers.mines_numbers(rows, cols, [list(cell) for cell in mines])
    revealed: set[tuple[int, int]] = set()

    def reveal(start: tuple[int, int]) -> None:
        stack = [start]
        while stack:
            cell = stack.pop()
            if cell in revealed or cell in mines:
                continue
            revealed.add(cell)
            if numbers[cell[0]][cell[1]] == 0:
                stack.extend(solvers.mines_neighbors(rows, cols, *cell))

    reveal(first)
    steps = rng.randint(3, 10) if total == 10 else rng.randint(6, 18)
    for _ in range(steps):
        safe = [cell for cell in cells if cell not in mines and cell not in revealed]
        if not safe:
            break
        reveal(rng.choice(safe))
    if len(cells) - len(revealed) < max(8, total // 2):
        return None
    n_flags = rng.randint(1, max(1, min(5, total // 3)))
    flags = rng.sample(sorted(mines), n_flags)
    moves = steps + n_flags + 1
    return {
        "rows": rows,
        "cols": cols,
        "mines": total,
        "mines_at": sorted(list(mine) for mine in mines),
        "revealed": sorted(list(cell) for cell in revealed),
        "flags": [list(flag) for flag in flags],
        "moves": moves,
        "seconds": moves * rng.randint(2, 6),
        "status": "play",
    }


def mines_sets(position: dict) -> tuple[set, set]:
    """Solver deduction for a mines position: (certainly safe, certain mines)."""
    return solvers.solve_mines(
        position["rows"],
        position["cols"],
        position["mines_at"],
        position["revealed"],
        position["flags"],
        position["mines"],
    )


# ---------------------------------------------------------------- rendering

def load_strings(locale: str, game: str) -> dict[str, Any]:
    with (BASE_DIR / "locales" / f"{locale}.json").open(encoding="utf-8") as source:
        return json.load(source)[game]


def render_screen(
    browser: Any,
    *,
    game: str,
    locale: str,
    viewport: dict[str, Any],
    theme: str,
    position: dict[str, Any],
    screen_id: str,
    out_dir: Path,
) -> dict[str, Any]:
    screens_dir = out_dir / "screens"
    screens_dir.mkdir(parents=True, exist_ok=True)
    png_path = screens_dir / f"{screen_id}.png"
    init_script = f"window.DEIXIS_LOCALE={json.dumps(render.LOCALE_TAGS[locale])};window.DEIXIS_STRINGS={json.dumps(load_strings(locale, game))};"
    context = browser.new_context(
        viewport={"width": viewport["width"], "height": viewport["height"]},
        device_scale_factor=viewport["dpr"],
        color_scheme=theme,
        locale=render.LOCALE_TAGS[locale],
    )
    try:
        context.add_init_script(init_script)
        page = context.new_page()
        page.set_default_timeout(15000)
        url = (BASE_DIR / f"{game}.html").as_uri() + "#" + urllib.parse.quote(json.dumps(position))
        page.goto(url)
        page.wait_for_selector("body[data-deixis-ready='1']")
        raw_elements = page.evaluate(render.DUMP_SCRIPT)
        page.screenshot(path=str(png_path), full_page=False)
    finally:
        context.close()
    image_width, image_height = render.png_size(png_path)
    elements = []
    for raw in raw_elements:
        bbox = render.rect_to_bbox(raw["rect"], viewport["dpr"], image_width, image_height)
        if bbox is None:
            continue
        elements.append(
            {
                "id": raw["id"],
                "role": raw["role"],
                "text": raw["text"],
                "aria_label": raw["aria_label"],
                "bbox": bbox,
            }
        )
    return {
        "screen_id": screen_id,
        "game": game,
        "locale": locale,
        "viewport": viewport["name"],
        "theme": theme,
        "image": f"screens/{screen_id}.png",
        "image_size": [image_width, image_height],
        "position": position,
        "elements": elements,
    }


# ---------------------------------------------------------------- items

def make_item(
    screen: dict[str, Any],
    instruction: str,
    task: str,
    target: list[int] | None,
    targets: list[list[int]] | None = None,
) -> dict[str, Any]:
    item = {
        "id": "",
        "image": screen["image"],
        "image_size": screen["image_size"],
        "instruction": instruction,
        "task": task,
        "target": target,
        "drag_start": None,
        "drag_end": None,
        "absent": task == "not_found",
        "lang": screen["locale"],
        "app": screen["game"],
        "viewport": screen["viewport"],
        "theme": screen["theme"],
    }
    if targets is not None:
        item["targets"] = targets
    blob = json.dumps(
        {key: item[key] for key in ("image", "instruction", "task", "target", "targets") if key in item},
        sort_keys=True,
        ensure_ascii=False,
    )
    item["id"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return item


def unique_items(candidate, count):
    """Build count items from candidate(), skipping duplicate phrasings of the
    same target on the same screen."""
    items = []
    seen = set()
    attempts = 0
    while len(items) < count:
        attempts += 1
        if attempts > count * 40:
            raise RuntimeError("too many item collisions on one screen")
        item = candidate()
        key = (item["instruction"], json.dumps(item["target"]), item["task"])
        if key in seen:
            continue
        seen.add(key)
        items.append(item)
    return items


def shown_numbers(pos: dict) -> dict[int, list[tuple[int, int]]]:
    """Revealed cells grouped by the number they show (zeros excluded)."""
    numbers = solvers.mines_numbers(pos["rows"], pos["cols"], pos["mines_at"])
    shown: dict[int, list[tuple[int, int]]] = {}
    for row, col in map(tuple, pos["revealed"]):
        n = numbers[row][col]
        if n:
            shown.setdefault(n, []).append((row, col))
    return shown


def point_items(rng, screen, count):
    game = screen["game"]
    lang = screen["locale"]
    els = {e["id"]: e for e in screen["elements"]}
    pos = screen["position"]

    def candidate():
        if game == "fourrow":
            if rng.random() < 0.55:
                col = rng.randrange(7)
                return make_item(screen, instructions.pick(rng, game, "point_col", lang, col=col + 1), "click", els[solvers.fourrow_col_id(col)]["bbox"])
            col, row = rng.randrange(7), rng.randrange(6)
            value = pos["grid"][row][col]
            family = "point_cell_disc" if value else "point_cell_empty"
            return make_item(
                screen,
                instructions.pick(rng, game, family, lang, col=col + 1, row=row + 1, player=value or 1),
                "click",
                els[solvers.fourrow_cell_id(col, row)]["bbox"],
            )
        if game == "sticks":
            if rng.random() < 0.5:
                row = rng.choice([r for r, n in enumerate(pos["rows"]) if n > 0])
                stick = rng.randint(1, pos["rows"][row])
                return make_item(
                    screen,
                    instructions.pick(rng, game, "point_stick", lang, row=row + 1, stick=stick),
                    "click",
                    els[solvers.sticks_stick_id(row, stick)]["bbox"],
                )
            row = rng.choice([r for r, n in enumerate(pos["rows"]) if n > 0])
            return make_item(screen, instructions.pick(rng, game, "point_row", lang, row=row + 1), "click", els[solvers.sticks_row_id(row)]["bbox"])
        if game == "mines":
            unique = [n for n, cells in shown_numbers(pos).items() if len(cells) == 1]
            roll = rng.random()
            if roll < 0.5 or not unique:
                row, col = rng.randrange(pos["rows"]), rng.randrange(pos["cols"])
                return make_item(
                    screen,
                    instructions.pick(rng, game, "point_cell", lang, row=row + 1, col=col + 1),
                    "click",
                    els[solvers.mines_cell_id(row, col)]["bbox"],
                )
            if roll < 0.75:
                n = rng.choice(unique)
                cell = shown_numbers(pos)[n][0]
                return make_item(
                    screen,
                    instructions.pick(rng, game, "point_number", lang, n=n),
                    "click",
                    els[solvers.mines_cell_id(*cell)]["bbox"],
                )
            if roll < 0.9:
                return make_item(screen, instructions.pick(rng, game, "point_restart", lang), "click", els[solvers.MINES_RESTART_ID]["bbox"])
            return make_item(screen, instructions.pick(rng, game, "point_counter", lang), "click", els[solvers.MINES_COUNTER_ID]["bbox"])
        row, col = rng.randrange(3), rng.randrange(3)
        value = pos["grid"][row][col]
        cell = row * 3 + col + 1
        if value:
            return make_item(
                screen,
                instructions.pick(rng, game, "point_mark", lang, row=row + 1, col=col + 1, player=value, cell=cell),
                "click",
                els[solvers.three_cell_id(row, col)]["bbox"],
            )
        return make_item(
            screen,
            instructions.pick(rng, game, "point_cell_empty", lang, row=row + 1, col=col + 1, cell=cell),
            "click",
            els[solvers.three_cell_id(row, col)]["bbox"],
        )

    return unique_items(candidate, count)


def block4_box(screen) -> list[int] | None:
    """Union of the 3 x 3 block around the cell showing 4, when exactly one
    cell shows 4 and the block fits on the board."""
    pos = screen["position"]
    els = {e["id"]: e for e in screen["elements"]}
    shown = shown_numbers(pos)
    if len(shown.get(4, [])) != 1:
        return None
    row, col = shown[4][0]
    if not (0 < row < pos["rows"] - 1 and 0 < col < pos["cols"] - 1):
        return None
    boxes = [
        els[solvers.mines_cell_id(r, c)]["bbox"]
        for r in range(row - 1, row + 2)
        for c in range(col - 1, col + 2)
    ]
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def box_items(rng, screen, count):
    game = screen["game"]
    lang = screen["locale"]
    els = {e["id"]: e for e in screen["elements"]}
    pos = screen["position"]
    items = []
    if game == "mines":
        block = block4_box(screen)
        if block is not None:
            template = rng.choice(instructions.TEMPLATES[game]["box_block"][lang])
            items.append(make_item(screen, template.format(**instructions.fields(lang, n=4)), "box", block))
        rows = list(range(pos["rows"]))
        rng.shuffle(rows)
        for row in rows[: count - len(items)]:
            template = rng.choice(instructions.TEMPLATES[game]["box_row"][lang])
            items.append(make_item(screen, template.format(**instructions.fields(lang, row=row + 1)), "box", els[solvers.mines_row_id(row)]["bbox"]))
        return items
    if game == "sticks":
        family = "box_row"
    else:
        family = "box_line"
    templates = rng.sample(instructions.TEMPLATES[game][family][lang], count)
    for template in templates:
        if game == "sticks":
            row = rng.choice([r for r, n in enumerate(pos["rows"]) if n > 0])
            instruction = template.format(**instructions.fields(lang, row=row + 1))
            items.append(make_item(screen, instruction, "box", els[solvers.sticks_row_id(row)]["bbox"]))
        else:
            items.append(make_item(screen, template, "box", win_line_box(game, els, pos["win"]["line"])))
    return items


def absent_items(rng, screen, count):
    game = screen["game"]
    lang = screen["locale"]
    pos = screen["position"]

    def candidate():
        if game == "fourrow":
            empty = [(c, r) for c in range(7) for r in range(6) if not pos["grid"][r][c]]
            col, row = rng.choice(empty)
            return make_item(
                screen,
                instructions.pick(rng, game, "point_cell_disc", lang, col=col + 1, row=row + 1, player=rng.randint(1, 2)),
                "not_found",
                None,
            )
        if game == "sticks":
            row = rng.choice([r for r, n in enumerate(pos["rows"]) if n < 7])
            stick = rng.randint(pos["rows"][row] + 1, 7)
            return make_item(screen, instructions.pick(rng, game, "point_stick", lang, row=row + 1, stick=stick), "not_found", None)
        if game == "mines":
            shown = shown_numbers(pos)
            missing = [n for n in range(1, 9) if n not in shown]
            flag_rows = {flag[0] for flag in pos["flags"]}
            no_flag = [r for r in range(pos["rows"]) if r not in flag_rows]
            if missing and (not no_flag or rng.random() < 0.6):
                return make_item(screen, instructions.pick(rng, game, "point_number", lang, n=rng.choice(missing)), "not_found", None)
            return make_item(screen, instructions.pick(rng, game, "absent_flag", lang, row=rng.choice(no_flag) + 1), "not_found", None)
        row, col = rng.randrange(3), rng.randrange(3)
        value = pos["grid"][row][col]
        player = rng.choice([p for p in (1, 2) if p != value])
        return make_item(
            screen,
            instructions.pick(rng, game, "point_mark", lang, row=row + 1, col=col + 1, player=player, cell=row * 3 + col + 1),
            "not_found",
            None,
        )

    return unique_items(candidate, count)


def play_items(rng, screen, count, solution):
    game = screen["game"]
    lang = screen["locale"]
    els = {e["id"]: e for e in screen["elements"]}
    pos = screen["position"]
    if game == "mines":
        certain_safe, certain_mines = solution
        families = []
        if certain_safe:
            families.append(("play_safe", sorted(certain_safe)))
        if certain_mines:
            families.append(("play_mine", sorted(certain_mines)))
        items = []
        base, extra = divmod(count, len(families))
        for index, (family, cells) in enumerate(families):
            boxes = [els[solvers.mines_cell_id(row, col)]["bbox"] for row, col in cells]
            n_items = min(base + (1 if index < extra else 0), len(instructions.TEMPLATES[game][family][lang]))
            for instruction in rng.sample(instructions.TEMPLATES[game][family][lang], n_items):
                items.append(make_item(screen, instruction, "click", boxes[0], list(boxes)))
        return items
    _value, optimal = solution
    if game == "fourrow":
        boxes = [els[solvers.fourrow_col_id(col)]["bbox"] for col in optimal]
    elif game == "sticks":
        boxes = [
            els[solvers.sticks_take_stick_id(row, take, pos["rows"][row])]["bbox"]
            for row, take in optimal
        ]
    else:
        boxes = [els[solvers.three_cell_id(row, col)]["bbox"] for row, col in optimal]
    items = []
    for instruction in rng.sample(instructions.PLAY[lang], count):
        items.append(make_item(screen, instruction, "click", boxes[0], list(boxes)))
    return items


# ---------------------------------------------------------------- driver

def combo_quotas(total: int, combos: int, rng: random.Random) -> list[int]:
    base, extra = divmod(total, combos)
    order = list(range(combos))
    rng.shuffle(order)
    quotas = [base] * combos
    for index in order[:extra]:
        quotas[index] += 1
    return quotas


def play_solution(game, position):
    """Solver result for a play screen, or None if the position is unusable.

    A play item needs a nonempty optimal set that is smaller than the legal
    move set; on a lost position every move is equally bad and on a won
    position every move can win, and both make a meaningless item.
    """
    if game == "fourrow":
        solution = solve_fourrow_timed(position["grid"], position["turn"])
        legal = sum(1 for c in range(7) if not position["grid"][5][c])
    elif game == "sticks":
        solution = solvers.solve_sticks(position["rows"])
        legal = sum(position["rows"])
    else:
        solution = solvers.solve_three(position["grid"], position["turn"])
        legal = sum(1 for row in position["grid"] for v in row if not v)
    value, optimal = solution
    if value < 0 or not optimal or len(optimal) >= legal:
        return None
    return solution


def gen_combo(browser, game, locale, theme, viewport, quotas, out_dir):
    rng = random.Random(f"{SEED}:{game}:{locale}:{theme}:{viewport['name']}")
    caps = CAPS[game]
    screens = []
    items = {"point": [], "box": [], "absent": [], "play": []}
    prefix = f"{game}__{locale}__{viewport['name']}__{theme}"

    def add(screen, kind, produced):
        items[kind].extend(produced)

    if game == "mines":
        n_screens = max(
            math.ceil(quotas["point"] / caps["point"]),
            math.ceil(quotas["box"] / caps["box"]),
            math.ceil(quotas["absent"] / caps["absent"]),
            math.ceil(quotas["play"] / caps["play"]),
        )
        for k in range(n_screens):
            # Play items need both solver sets nonempty, so every screen can
            # carry both the safe-reveal and the flag-a-mine families.
            solution = None
            for _attempt in range(40):
                position = sample_mines(rng)
                if position is None:
                    continue
                try:
                    solution = mines_sets(position)
                except ValueError:
                    solution = None
                if solution is not None and solution[0] and solution[1]:
                    break
                solution = None
            if solution is None:
                raise RuntimeError(f"no deducible mines position for {prefix} s{k}")
            screen = render_screen(
                browser, game=game, locale=locale, viewport=viewport, theme=theme,
                position=position, screen_id=f"{prefix}__s{k}", out_dir=out_dir,
            )
            screens.append(screen)
            add(screen, "point", point_items(rng, screen, caps["point"]))
            add(screen, "box", box_items(rng, screen, caps["box"]))
            add(screen, "absent", absent_items(rng, screen, caps["absent"]))
            add(screen, "play", play_items(rng, screen, caps["play"], solution))
    elif game == "sticks":
        n_screens = max(
            math.ceil(quotas["point"] / caps["point"]),
            math.ceil(quotas["box"] / caps["box"]),
            math.ceil(quotas["absent"] / caps["absent"]),
            math.ceil(quotas["play"] / caps["play"]),
        )
        for k in range(n_screens):
            solution = None
            for _attempt in range(20):
                position = sample_sticks(rng)
                solution = play_solution(game, position)
                if solution is not None:
                    break
            if solution is None:
                raise RuntimeError(f"no solvable sticks position for {prefix} s{k}")
            screen = render_screen(
                browser, game=game, locale=locale, viewport=viewport, theme=theme,
                position=position, screen_id=f"{prefix}__s{k}", out_dir=out_dir,
            )
            screens.append(screen)
            add(screen, "point", point_items(rng, screen, caps["point"]))
            add(screen, "box", box_items(rng, screen, caps["box"]))
            add(screen, "absent", absent_items(rng, screen, caps["absent"]))
            add(screen, "play", play_items(rng, screen, caps["play"], solution))
    else:
        n_live = max(
            math.ceil(quotas["point"] / caps["point"]),
            math.ceil(quotas["absent"] / caps["absent"]),
            math.ceil(quotas["play"] / caps["play"]),
        )
        n_fin = math.ceil(quotas["box"] / caps["box"])
        for k in range(n_live):
            solution = None
            for _attempt in range(8):
                if game == "fourrow":
                    position = sample_fourrow(rng, solvers.FOURROW_MIN_DISCS, 36, want_win=False)
                    try:
                        solution = play_solution(game, position)
                    except SolveTimeout:
                        solution = None
                else:
                    position = sample_three(rng, want_win=False)
                    solution = play_solution(game, position)
                if solution is not None:
                    break
            if solution is None:
                raise RuntimeError(f"no solvable {game} position for {prefix} s{k}")
            screen = render_screen(
                browser, game=game, locale=locale, viewport=viewport, theme=theme,
                position=position, screen_id=f"{prefix}__s{k}", out_dir=out_dir,
            )
            screens.append(screen)
            add(screen, "point", point_items(rng, screen, caps["point"]))
            add(screen, "absent", absent_items(rng, screen, caps["absent"]))
            add(screen, "play", play_items(rng, screen, caps["play"], solution))
        for k in range(n_fin):
            # Box items cover row and column wins only; the bounding box of a
            # diagonal win says nothing about the line.
            while True:
                if game == "fourrow":
                    position = sample_fourrow(rng, 7, 38, want_win=True)
                else:
                    position = sample_three(rng, want_win=True)
                if axis_aligned(position["win"]["line"]):
                    break
            screen = render_screen(
                browser, game=game, locale=locale, viewport=viewport, theme=theme,
                position=position, screen_id=f"{prefix}__f{k}", out_dir=out_dir,
            )
            screens.append(screen)
            add(screen, "box", box_items(rng, screen, caps["box"]))

    trimmed = {}
    for kind, produced in items.items():
        unique = {item["id"]: item for item in produced}
        produced = list(unique.values())
        rng.shuffle(produced)
        trimmed[kind] = produced[: quotas[kind]]
        if len(trimmed[kind]) < quotas[kind]:
            raise RuntimeError(f"{game} {locale} {theme} {viewport['name']}: {kind} quota missed")
    return screens, trimmed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE_DIR / "out")
    parser.add_argument("--games", nargs="*", choices=GAMES, default=list(GAMES))
    parser.add_argument("--locales", nargs="*", choices=LOCALES, default=list(LOCALES))
    parser.add_argument("--viewports", nargs="*", choices=[v["name"] for v in VIEWPORTS], default=[v["name"] for v in VIEWPORTS])
    parser.add_argument("--themes", nargs="*", choices=THEMES, default=list(THEMES))
    args = parser.parse_args(argv)

    from playwright.sync_api import sync_playwright

    viewports = [v for v in VIEWPORTS if v["name"] in args.viewports]
    screens_records = []
    items = []
    play_items_all = []
    with sync_playwright() as playwright:
        browser = render.launch_browser(playwright)
        try:
            for game in args.games:
                combos = [(locale, theme, viewport) for locale in args.locales for theme in args.themes for viewport in viewports]
                quota_rng = random.Random(f"{SEED}:{game}:quotas")
                per_kind = {kind: combo_quotas(total, len(combos), quota_rng) for kind, total in QUOTA.items()}
                for index, (locale, theme, viewport) in enumerate(combos):
                    quotas = {kind: per_kind[kind][index] for kind in QUOTA}
                    screens, produced = gen_combo(browser, game, locale, theme, viewport, quotas, args.out)
                    screens_records.extend(screens)
                    for kind in ("point", "box", "absent"):
                        items.extend(produced[kind])
                    play_items_all.extend(produced["play"])
                    print(
                        f"{game} {locale} {theme} {viewport['name']}: "
                        + " ".join(f"{kind}={len(produced[kind])}" for kind in QUOTA),
                        flush=True,
                    )
        finally:
            browser.close()

    args.out.mkdir(parents=True, exist_ok=True)
    render.write_jsonl(args.out / "screens.jsonl", screens_records)
    render.write_jsonl(args.out / "items.jsonl", items)
    render.write_jsonl(args.out / "items-play.jsonl", play_items_all)

    total_bytes = sum(path.stat().st_size for path in (args.out / "screens").glob("*.png"))
    counts: dict[str, dict[str, int]] = {}
    for item in items + play_items_all:
        kind = "play" if "targets" in item else {"click": "point", "box": "box", "not_found": "absent"}[item["task"]]
        counts.setdefault(item["app"], {}).setdefault(kind, 0)
        counts[item["app"]][kind] += 1
    print(f"screens={len(screens_records)} images={total_bytes / 1e6:.1f} MB")
    for game in args.games:
        print(f"  {game}: {counts.get(game, {})}")
    print(f"wrote {len(items)} items and {len(play_items_all)} play items to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
