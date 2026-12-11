"""Export the DeixisBench games instruction templates to JSON for the demo.

The templates come from bench/games/instructions.py, unchanged. The demo
formats them in the browser, so only the tables travel: ordinal words, disc
colours, named cells, the per-locale templates and the best-move prompts. The
module docstring, which records that the non-English text is machine-written,
travels as the note. --check compares the export with the committed file and
exits non-zero when they differ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEMO = Path(__file__).resolve().parent.parent
OUT = DEMO / "src" / "data" / "instructions.json"

sys.path.insert(0, str(DEMO.parent / "bench" / "games"))

import instructions


def export() -> dict[str, Any]:
    return {
        "note": instructions.__doc__.strip(),
        "locales": list(instructions.LOCALES),
        "ord_rows": instructions.ORD_ROWS,
        "ord_sticks": instructions.ORD_STICKS,
        "colors": {lang: {str(player): color for player, color in colors.items()} for lang, colors in instructions.COLORS.items()},
        "marks": {str(player): mark for player, mark in instructions.MARKS.items()},
        "cells": instructions.CELLS,
        "templates": instructions.TEMPLATES,
        "play": instructions.PLAY,
    }


def render(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed export instead of writing")
    args = parser.parse_args(argv)
    text = render(export())
    if args.check:
        if OUT.exists() and OUT.read_text(encoding="utf-8") == text:
            print(f"{OUT} matches the bench templates")
            return 0
        print(f"{OUT} differs from the bench templates; rerun scripts/export_instructions.py")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    templates = sum(len(rows) for game in instructions.TEMPLATES.values() for family in game.values() for rows in family.values())
    print(
        f"wrote {OUT}: {len(instructions.LOCALES)} locales, {templates} templates, "
        f"{sum(len(game) for game in instructions.TEMPLATES.values())} families, "
        f"{len(instructions.PLAY['en'])} play prompts"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
