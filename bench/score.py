"""Score DeixisBench predictions against the item ground truth.

Items (``--items``, one JSON object per line) share the fields ``id``,
``track``, ``app``, ``locale``, ``viewport``, ``theme`` and ``image_size``
(``[width, height]`` in screenshot pixels). The tracks are:

- ``click``: one present target element; ``bbox`` is its box
  ``[x1, y1, x2, y2]`` in screenshot pixels (from screens.jsonl).
- ``pair``: one rendered copy of a here / not here pair (bench/pairs.py).
  ``pair_id`` groups the copies of one pair; ``present`` is true for the
  base copy (with ``bbox`` = the target box) and false for an erased copy
  (removed or hidden variant, no box needed).
- ``which_one``: one ambiguous group (bench/which_one.py); ``bbox`` is the
  named member's box, the only box that counts as a hit.

Predictions (``--pred``, one JSON object per line) carry ``id``,
``raw_answer`` (the model's 0-1000 coordinates as JSON ``x`` and ``y``),
``prediction_normalized`` (a two-number click point on the 0-1 scale, or null)
and ``correct`` (the producer's own verdict, ignored here).
Legacy ``prediction_normalized`` points with ``max(point) > 1`` are accepted
as already on the 0-1000 grid. Points with ``max(point) <= 1`` are rescaled
by multiplying both coordinates by 1000.
A refusal is a ``"not_found": true`` field or a ``{"not_found": true}``
raw answer (docs/answer-format.md).

Scoring (docs/answer-format.md):

- Present target (click, which_one, pair base copy): a point inside the box
  is a hit; a refusal is a false refusal; an unparseable answer is a miss.
- Erased pair copy: correct only on a refusal; any point is a wrong click.
- Pair score: a pair is correct only when every copy is correct.
- Items without a prediction count as wrong and are tallied as ``missing``.

Every number is reported overall and split by locale, app, viewport and
theme.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import render

NOT_FOUND = "not_found"
TRACKS = ("click", "pair", "which_one")
SPLIT_FIELDS = ("locale", "app", "viewport", "theme")


def parse_answer(answer: str | None) -> tuple[int, int] | str | None:
    """Return a valid 0-1000 point, NOT_FOUND for a refusal, or None.

    Mirrors parse_answer in harness/eval_screenspot_pro.py.
    """
    if not isinstance(answer, str):
        return None

    decoder = json.JSONDecoder()
    for offset, character in enumerate(answer):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(answer[offset:])
        except json.JSONDecodeError:
            continue

        if not isinstance(value, dict):
            continue
        x = value.get("x")
        y = value.get("y")
        if type(x) is int and type(y) is int and 0 <= x <= 1000 and 0 <= y <= 1000:
            return (x, y)
        if value.get("not_found") is True:
            return NOT_FOUND

    return None


def as_point(value: Any) -> tuple[float, float] | None:
    """Return a numeric [x, y] pair as a point, else None."""
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    ):
        return (value[0], value[1])
    return None


def pred_refused(pred: dict[str, Any]) -> bool:
    """True when the answer was the {"not_found": true} refusal marker."""
    if "not_found" in pred:
        return bool(pred["not_found"])
    return parse_answer(pred.get("raw_answer")) == NOT_FOUND


def pred_point(pred: dict[str, Any]) -> tuple[float, float] | None:
    """The predicted 0-1000 point, from prediction_normalized or raw_answer."""
    point = as_point(pred.get("prediction_normalized"))
    if point is not None:
        # The harness writes prediction_normalized on the 0-1 scale.
        if max(point) <= 1.0:
            return (point[0] * 1000.0, point[1] * 1000.0)
        return point
    parsed = parse_answer(pred.get("raw_answer"))
    return parsed if isinstance(parsed, tuple) else None


def hit(
    point: tuple[float, float] | None,
    bbox: Sequence[int | float] | None,
    image_size: Sequence[int | float],
) -> bool:
    """Inclusive point-in-box test; point on the 0-1000 grid, box in pixels."""
    if point is None or bbox is None:
        return False
    width, height = float(image_size[0]), float(image_size[1])
    x = point[0] / 1000.0 * width
    y = point[1] / 1000.0 * height
    x1, y1, x2, y2 = (float(value) for value in bbox)
    return x1 <= x <= x2 and y1 <= y <= y2


def check_item(item: dict[str, Any]) -> None:
    if item.get("track") not in TRACKS:
        raise ValueError(f"{item.get('id')}: unknown track {item.get('track')!r}")
    for field in ("id", "app", "locale", "viewport", "theme", "image_size"):
        if field not in item:
            raise ValueError(f"{item.get('id')}: missing field {field!r}")
    if item["track"] == "pair" and ("pair_id" not in item or "present" not in item):
        raise ValueError(f"{item['id']}: pair items need pair_id and present")
    if item.get("present", True) and "bbox" not in item:
        raise ValueError(f"{item['id']}: present items need bbox")


def score_item(item: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
    refused = pred_refused(pred) if pred is not None else False
    point = pred_point(pred) if pred is not None else None
    present = bool(item["present"]) if item["track"] == "pair" else True
    if present:
        correct = not refused and hit(point, item.get("bbox"), item["image_size"])
    else:
        # Erased copy: correct only on a refusal; any point is a wrong click.
        correct = refused
    return {
        "id": str(item["id"]),
        "track": item["track"],
        "pair_id": item.get("pair_id"),
        "present": present,
        "locale": item["locale"],
        "app": item["app"],
        "viewport": item["viewport"],
        "theme": item["theme"],
        "correct": bool(correct),
        "refused": refused,
        "unparseable": pred is not None and not refused and point is None,
        "missing": pred is None,
    }


def acc_block(
    results: list[dict[str, Any]], false_refusal: bool = False
) -> dict[str, Any]:
    count = len(results)
    correct = sum(1 for result in results if result["correct"])
    block: dict[str, Any] = {
        "correct": correct,
        "item_count": count,
        "accuracy": correct / count if count else None,
        "accuracy_percent": round(100 * correct / count, 1) if count else None,
        "unparseable": sum(1 for result in results if result["unparseable"]),
        "missing": sum(1 for result in results if result["missing"]),
    }
    if false_refusal:
        refused = sum(1 for result in results if result["refused"])
        block["false_refusals"] = refused
        block["false_refusal_rate"] = refused / count if count else None
    return block


def pair_block(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Pair-level score: a pair is correct only when every copy is correct."""
    pairs: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        pairs.setdefault(result["pair_id"], []).append(result)
    count = len(pairs)
    correct = sum(
        1 for lines in pairs.values() if all(line["correct"] for line in lines)
    )
    return {
        "correct": correct,
        "pair_count": count,
        "accuracy": correct / count if count else None,
        "accuracy_percent": round(100 * correct / count, 1) if count else None,
        "missing": sum(
            1 for lines in pairs.values() if any(line["missing"] for line in lines)
        ),
    }


def present_block(results: list[dict[str, Any]]) -> dict[str, Any]:
    return acc_block(results, false_refusal=True)


def pair_track_block(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "present": present_block([r for r in results if r["present"]]),
        "absent": acc_block([r for r in results if not r["present"]]),
        "pair": pair_block(results),
    }


def split_blocks(results: list[dict[str, Any]], builder: Any) -> dict[str, Any]:
    """Overall block plus one block per locale, app, viewport and theme."""
    blocks = {"overall": builder(results)}
    for field in SPLIT_FIELDS:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for result in results:
            grouped.setdefault(result[field], []).append(result)
        blocks[f"by_{field}"] = {
            value: builder(grouped[value]) for value in sorted(grouped)
        }
    return blocks


def score(
    items: list[dict[str, Any]], preds: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    results = []
    for item in items:
        check_item(item)
        results.append(score_item(item, preds.get(str(item["id"]))))
    report = {
        "click": split_blocks(
            [r for r in results if r["track"] == "click"], present_block
        ),
        "pair": split_blocks(
            [r for r in results if r["track"] == "pair"], pair_track_block
        ),
        "which_one": split_blocks(
            [r for r in results if r["track"] == "which_one"], present_block
        ),
        "missing": sum(1 for result in results if result["missing"]),
    }
    return report


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    preds: dict[str, dict[str, Any]] = {}
    for pred in render.read_jsonl(path):
        pred_id = str(pred["id"])
        if pred_id in preds:
            raise ValueError(f"Duplicate prediction ID {pred_id!r} in {path}")
        preds[pred_id] = pred
    return preds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True, help="items JSONL")
    parser.add_argument("--pred", type=Path, required=True, help="predictions JSONL")
    parser.add_argument("--out", type=Path, default=None, help="write the report here")
    args = parser.parse_args(argv)

    items = render.read_jsonl(args.items)
    try:
        preds = load_predictions(args.pred)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = score(items, preds)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
