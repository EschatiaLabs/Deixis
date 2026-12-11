"""Validate the generated games items against the rendered screens.

Checks, over out/items.jsonl and out/items-play.jsonl:
- ids are unique across both files
- every referenced image exists and image_size matches the PNG header
- every target box lies inside the image and exactly matches the box of a DOM
  element dumped for that screen (screens.jsonl); for box items on fourrow
  and three the target is instead the union of the winning cells' element
  boxes, recomputed from the screen's position, and the win must be a row or
  column win; for box items on mines the target is a row element box or the
  union of the 3 x 3 block around the unique cell showing 4
- absent items (task not_found) have target null and carry no targets
- play items have a nonempty targets list, every entry matches a DOM element,
  and the set of targets equals one of the solver's sets for the screen's
  position (the optimal-move boxes, or for mines the certainly-safe or the
  certain-mine boxes; a point inside any of them counts as correct)
- drag_start and drag_end are null everywhere (the games track has no drags)

Exits non-zero and prints every failure when a check fails.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))

import render
import solvers
from make_items import axis_aligned, solve_fourrow_timed, win_line_box


def optimal_boxes(screen: dict[str, Any]) -> list[list[list[int]]]:
    """Acceptable target sets for a play screen: element boxes per set.

    Games with one optimal-move set return a single-entry list; mines returns
    the certainly-safe set and the certain-mine set (each when nonempty), and
    a play item's targets must equal one of them.
    """
    game = screen["game"]
    position = screen["position"]
    elements = {element["id"]: element for element in screen["elements"]}
    if game == "fourrow":
        _value, optimal = solve_fourrow_timed(position["grid"], position["turn"])
        ids = [solvers.fourrow_col_id(col) for col in optimal]
    elif game == "sticks":
        _value, optimal = solvers.solve_sticks(position["rows"])
        ids = [
            solvers.sticks_take_stick_id(row, take, position["rows"][row])
            for row, take in optimal
        ]
    elif game == "mines":
        certain_safe, certain_mines = solvers.solve_mines(
            position["rows"], position["cols"], position["mines_at"],
            position["revealed"], position["flags"], position["mines"],
        )
        return [
            [elements[solvers.mines_cell_id(row, col)]["bbox"] for row, col in sorted(cells)]
            for cells in (certain_safe, certain_mines)
            if cells
        ]
    else:
        _value, optimal = solvers.solve_three(position["grid"], position["turn"])
        ids = [solvers.three_cell_id(row, col) for row, col in optimal]
    return [[elements[element_id]["bbox"] for element_id in ids]]


def mines_block_box(screen: dict[str, Any]) -> list[int] | None:
    """Union of the 3 x 3 block around the cell showing 4, when that cell is
    unique and the block fits; the only mines box target that is no element."""
    position = screen["position"]
    elements = {element["id"]: element for element in screen["elements"]}
    numbers = solvers.mines_numbers(position["rows"], position["cols"], position["mines_at"])
    shown = [
        (row, col)
        for row, col in map(tuple, position["revealed"])
        if numbers[row][col] == 4
    ]
    if len(shown) != 1:
        return None
    row, col = shown[0]
    if not (0 < row < position["rows"] - 1 and 0 < col < position["cols"] - 1):
        return None
    boxes = [
        elements[solvers.mines_cell_id(r, c)]["bbox"]
        for r in range(row - 1, row + 2)
        for c in range(col - 1, col + 2)
    ]
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def box_key(box: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(value) for value in box)


def validate(out_dir: Path) -> list[str]:
    errors: list[str] = []
    screens = {record["image"]: record for record in render.read_jsonl(out_dir / "screens.jsonl")}
    items = render.read_jsonl(out_dir / "items.jsonl")
    play_items = render.read_jsonl(out_dir / "items-play.jsonl")

    seen: set[str] = set()
    for item in items + play_items:
        if item["id"] in seen:
            errors.append(f"duplicate id {item['id']}")
        seen.add(item["id"])

    play_solutions: dict[str, list[list[int]]] = {}
    for item in items + play_items:
        label = f"{item['id'][:12]} ({item['app']} {item['lang']} {item['task']})"
        if item["drag_start"] is not None or item["drag_end"] is not None:
            errors.append(f"{label}: drag fields must be null")
        screen = screens.get(item["image"])
        if screen is None:
            errors.append(f"{label}: no screen record for {item['image']}")
            continue
        png = out_dir / item["image"]
        if not png.exists():
            errors.append(f"{label}: missing image {item['image']}")
            continue
        if list(render.png_size(png)) != list(item["image_size"]):
            errors.append(f"{label}: image_size {item['image_size']} != PNG size")
        width, height = item["image_size"]
        element_boxes = {box_key(element["bbox"]) for element in screen["elements"]}

        def check_bounds(box, field, width=width, height=height, label=label):
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                errors.append(f"{label}: {field} box {box} outside {width}x{height}")

        def check_box(box, field, label=label, element_boxes=element_boxes):
            check_bounds(box, field)
            if box_key(box) not in element_boxes:
                errors.append(f"{label}: {field} box {box} matches no DOM element")

        if item["task"] == "not_found":
            if item["target"] is not None or item.get("targets"):
                errors.append(f"{label}: absent item must have target null and no targets")
            if not item["absent"]:
                errors.append(f"{label}: not_found item must have absent true")
            continue
        if item["target"] is None:
            errors.append(f"{label}: present item needs a target")
            continue
        if item["task"] == "box" and item["app"] in ("fourrow", "three"):
            # The box target is the union of the winning cells' element
            # boxes, and only row and column wins are used.
            line = screen["position"]["win"]["line"]
            if not axis_aligned(line):
                errors.append(f"{label}: box item on a diagonal win")
            expected = win_line_box(
                item["app"],
                {element["id"]: element for element in screen["elements"]},
                line,
            )
            if box_key(item["target"]) != box_key(expected):
                errors.append(f"{label}: box target {item['target']} != winning-cells union {expected}")
            check_bounds(item["target"], "target")
        elif item["task"] == "box" and item["app"] == "mines" and box_key(item["target"]) not in element_boxes:
            # Row boxes are element boxes; the 3 x 3 block around the unique
            # cell showing 4 is the only accepted union.
            expected = mines_block_box(screen)
            if expected is None or box_key(item["target"]) != box_key(expected):
                errors.append(f"{label}: box target {item['target']} matches no row element or 3 x 3 block")
            check_bounds(item["target"], "target")
        else:
            check_box(item["target"], "target")

        if "targets" in item:
            targets = item["targets"]
            if not targets:
                errors.append(f"{label}: play item needs a nonempty targets list")
                continue
            if box_key(item["target"]) != box_key(targets[0]):
                errors.append(f"{label}: target must be the first of targets")
            for box in targets:
                check_box(box, "targets")
            if item["image"] not in play_solutions:
                play_solutions[item["image"]] = [
                    sorted(box_key(box) for box in boxes) for boxes in optimal_boxes(screen)
                ]
            if sorted(box_key(box) for box in targets) not in play_solutions[item["image"]]:
                errors.append(f"{label}: targets differ from the solver optimal set")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE_DIR / "out")
    args = parser.parse_args(argv)

    errors = validate(args.out)
    items = render.read_jsonl(args.out / "items.jsonl")
    play_items = render.read_jsonl(args.out / "items-play.jsonl")
    print(f"checked {len(items)} items and {len(play_items)} play items: {len(errors)} errors")
    for error in errors:
        print(f"ERROR {error}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
