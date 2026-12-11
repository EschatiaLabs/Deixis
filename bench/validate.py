"""Validate rendered Deixis screens and pairs.

Checks every recorded bbox lies inside its screenshot and is non-empty, that
PNG dimensions match the viewport and device scale, that element ids are
unique per screen, that no dumped element is partly clipped by the viewport
or a scroll container and none is hidden under another element at its bbox
center (both measured in the browser at render time and stored as the
element flags "clipped" and "covered"), and that pair targets are present in
the base dump and really absent from both erased variants. Prints a per app
and viewport summary (element count, icon-only share, clipped and covered
counts) and exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import render

FLAGS = ("clipped", "covered")


def check_record(record: dict[str, Any], out_dir: Path, errors: list[str]) -> None:
    name = record["screen_id"]
    png_path = out_dir / record["image"]
    if not png_path.is_file():
        errors.append(f"{name}: missing image {png_path}")
        return
    expected_width, expected_height = record["image_size"]
    actual = render.png_size(png_path)
    if actual != (expected_width, expected_height):
        errors.append(
            f"{name}: PNG size {actual} does not match image_size "
            f"{(expected_width, expected_height)}"
        )

    viewport = render.VIEWPORTS_BY_NAME[record["viewport"]]
    expected_dims = (
        viewport["width"] * viewport["dpr"],
        viewport["height"] * viewport["dpr"],
    )
    if (expected_width, expected_height) != expected_dims:
        errors.append(
            f"{name}: image_size {(expected_width, expected_height)} does not "
            f"match viewport x dpr {expected_dims}"
        )

    seen_ids = set()
    for element in record["elements"]:
        element_id = element["id"]
        if element_id in seen_ids:
            errors.append(f"{name}: duplicate element id {element_id}")
        seen_ids.add(element_id)
        for flag in FLAGS:
            if element.get(flag):
                errors.append(f"{name}: {element_id} is {flag} {element['bbox']}")
        x1, y1, x2, y2 = element["bbox"]
        if x2 - x1 < 1 or y2 - y1 < 1:
            errors.append(f"{name}: {element_id} has empty bbox {element['bbox']}")
        if x1 < 0 or y1 < 0 or x2 > expected_width or y2 > expected_height:
            errors.append(
                f"{name}: {element_id} bbox {element['bbox']} outside image "
                f"{expected_width}x{expected_height}"
            )


def summarize(screens: Sequence[dict[str, Any]]) -> list[list[str]]:
    """One row per app and viewport, pooled over locales and themes."""
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    for record in screens:
        elements = record["elements"]
        row = stats.setdefault(
            (record["app"], record["viewport"]),
            {"screens": 0, "total": 0, "min": len(elements), "max": 0},
        )
        row["screens"] += 1
        row["total"] += len(elements)
        row["min"] = min(row["min"], len(elements))
        row["max"] = max(row["max"], len(elements))
        for flag in ("icon_only", *FLAGS):
            row[flag] = row.get(flag, 0) + sum(bool(e.get(flag)) for e in elements)

    table = []
    for (app, viewport), row in stats.items():
        count = str(row["min"]) if row["min"] == row["max"] else f"{row['min']}-{row['max']}"
        share = row.get("icon_only", 0) / row["total"] if row["total"] else 0.0
        table.append(
            [
                app,
                viewport,
                str(row["screens"]),
                count,
                f"{share:.0%}",
                str(row.get("clipped", 0)),
                str(row.get("covered", 0)),
            ]
        )
    return table


def check_pairs(
    out_dir: Path, errors: list[str]
) -> int:
    pairs_path = out_dir / "pairs.jsonl"
    if not pairs_path.is_file():
        return 0
    pairs = render.read_jsonl(pairs_path)
    for pair in pairs:
        name = pair["pair_id"]
        for variant in ("base", "removed", "hidden"):
            check_record(pair[variant], out_dir, errors)
        base_ids = {el["id"] for el in pair["base"]["elements"]}
        if pair["target_id"] not in base_ids:
            errors.append(f"{name}: target missing from base dump")
        for variant in ("removed", "hidden"):
            variant_ids = {el["id"] for el in pair[variant]["elements"]}
            if pair["target_id"] in variant_ids:
                errors.append(f"{name}: target still present in {variant} dump")
    return len(pairs)


def check_which_one(out_dir: Path, errors: list[str]) -> int:
    which_path = out_dir / "which_one.jsonl"
    if not which_path.is_file():
        return 0
    screens = {
        record["screen_id"]: record
        for record in render.read_jsonl(out_dir / "screens.jsonl")
    }
    groups = render.read_jsonl(which_path)
    for group in groups:
        screen = screens.get(group["screen_id"])
        if screen is None:
            errors.append(f"which_one: unknown screen {group['screen_id']}")
            continue
        elements = {el["id"]: el for el in screen["elements"]}
        if group["count"] != len(group["members"]):
            errors.append(
                f"which_one {group['screen_id']}: count {group['count']} != "
                f"members {len(group['members'])}"
            )
        for member in group["members"]:
            element = elements.get(member["id"])
            if element is None:
                errors.append(
                    f"which_one {group['screen_id']}: member {member['id']} "
                    "not in screen dump"
                )
            elif element["bbox"] != member["bbox"]:
                errors.append(
                    f"which_one {group['screen_id']}: member {member['id']} "
                    "bbox mismatch"
                )
    return len(groups)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=render.BASE_DIR / "out")
    args = parser.parse_args(argv)

    errors: list[str] = []
    screens = render.read_jsonl(args.out / "screens.jsonl")
    for record in screens:
        check_record(record, args.out, errors)
    pair_count = check_pairs(args.out, errors)
    group_count = check_which_one(args.out, errors)

    header = ["app", "viewport", "screens", "elements", "icon_only", "clipped", "covered"]
    rows = [header, *summarize(screens)]
    widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
    for row in rows:
        print("  ".join(cell.rjust(widths[index]) for index, cell in enumerate(row)))

    if errors:
        for error in errors:
            print(f"FAIL {error}", file=sys.stderr)
        print(f"VALIDATE FAIL errors={len(errors)}", file=sys.stderr)
        return 1
    print(
        f"VALIDATE PASS screens={len(screens)} pairs={pair_count} "
        f"groups={group_count}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
