"""Find screens with two or more elements sharing the same visible text and role.

Reads screens.jsonl and writes which_one.jsonl with one record per ambiguous
group: the shared role and text plus every member element with its box. An
element without visible text (an icon-only button) is grouped by its
aria-label instead, so repeated icons form groups too.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import render


def find_groups(record: dict[str, Any]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for element in record["elements"]:
        text = " ".join(element["text"].split())
        label = " ".join(element.get("aria_label", "").split())
        if not text and not label:
            continue
        # Text elements keep their (role, text) key; icon-only ones group by label.
        key = (element["role"], text) if text else (element["role"], "aria:" + label)
        by_key.setdefault(key, []).append(element)

    groups = []
    for members in by_key.values():
        if len(members) < 2:
            continue
        first = members[0]
        groups.append(
            {
                "screen_id": record["screen_id"],
                "app": record["app"],
                "locale": record["locale"],
                "viewport": record["viewport"],
                "theme": record["theme"],
                "role": first["role"],
                "text": " ".join(first["text"].split()),
                "aria_label": " ".join(first.get("aria_label", "").split()),
                "count": len(members),
                "members": [
                    {"id": member["id"], "bbox": member["bbox"]} for member in members
                ],
            }
        )
    return groups


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=render.BASE_DIR / "out")
    args = parser.parse_args(argv)

    screens_path = args.out / "screens.jsonl"
    groups = []
    for record in render.read_jsonl(screens_path):
        groups.extend(find_groups(record))

    jsonl_path = args.out / "which_one.jsonl"
    render.write_jsonl(jsonl_path, groups)
    print(f"wrote {len(groups)} groups to {jsonl_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
