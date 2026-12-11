"""Join the play items with their screen positions for the engine tests.

demo/fixtures/items-play.jsonl names a rendered screen per item but carries no
board position. bench/games/out/screens.jsonl (gitignored, written by
make_items.py) holds the position and the element boxes of every screen. This
script joins both, turns each item's target boxes into the solver's move set,
and writes demo/fixtures/play-positions.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEMO = Path(__file__).resolve().parent.parent
KEEP = {
    "fourrow": ("grid", "turn"),
    "sticks": ("rows",),
    "three": ("grid", "turn"),
    "mines": ("rows", "cols", "mines", "mines_at", "revealed", "flags"),
}


def move_of(game: str, element_id: str, position: dict[str, Any]) -> Any:
    """The move a play-target element names, or None when it names none."""
    parts = element_id.split("_")
    if game == "fourrow" and parts[:2] == ["fourrow", "col"]:
        return int(parts[2]) - 1
    if game == "sticks" and parts[:2] == ["sticks", "stick"]:
        row, index = int(parts[2]) - 1, int(parts[3])
        return [row, position["rows"][row] - index + 1]
    if game in ("three", "mines") and parts[:2] == [game, "cell"]:
        return [int(parts[2]) - 1, int(parts[3]) - 1]
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screens", type=Path, default=DEMO.parent / "bench" / "games" / "out" / "screens.jsonl")
    parser.add_argument("--items", type=Path, default=DEMO / "fixtures" / "items-play.jsonl")
    parser.add_argument("--out", type=Path, default=DEMO / "fixtures" / "play-positions.json")
    args = parser.parse_args(argv)

    screens = {}
    for line in args.screens.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            screens[record["image"]] = record

    out_screens: list[dict[str, Any]] = []
    out_items: list[dict[str, Any]] = []
    index_of: dict[str, int] = {}
    per_game: dict[str, int] = {}
    for line in args.items.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        game = item["app"]
        screen = screens[item["image"]]
        if screen["game"] != game:
            raise SystemExit(f"{item['id']}: screen game {screen['game']} != item app {game}")
        if item["image"] not in index_of:
            index_of[item["image"]] = len(out_screens)
            out_screens.append(
                {"game": game, "image": item["image"], "position": {key: screen["position"][key] for key in KEEP[game]}}
            )
        by_box = {tuple(element["bbox"]): element["id"] for element in screen["elements"]}
        optimal = []
        for box in item["targets"]:
            element_id = by_box.get(tuple(box))
            move = move_of(game, element_id, screen["position"]) if element_id else None
            if move is None:
                raise SystemExit(f"{item['id']}: target {box} is not a play element")
            optimal.append(move)
        out_items.append(
            {
                "screen": index_of[item["image"]],
                "lang": item["lang"],
                "instruction": item["instruction"],
                "optimal": optimal,
            }
        )
        per_game[game] = per_game.get(game, 0) + 1

    for game, count in per_game.items():
        if count < 50:
            raise SystemExit(f"{game}: only {count} play items, need at least 50")

    args.out.write_text(
        json.dumps({"screens": out_screens, "items": out_items}, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(out_items)} play items on {len(out_screens)} screens to {args.out}")
    print(json.dumps(per_game, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
