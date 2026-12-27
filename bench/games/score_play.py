"""Re-score a harness out.jsonl on the games play items.

A play item (out/items-play.jsonl) is correct when the predicted point lands
inside any of its `targets` boxes (the solver's optimal moves). A refusal is
wrong: every play position has at least one best move. Missing predictions
count as wrong. Prints accuracy overall and per game and language.

Prediction records use the harness format (see bench/score.py). Each line
carries ``id``, ``raw_answer`` (the model's 0-1000 coordinates as JSON ``x``
and ``y``), and ``prediction_normalized`` (a two-number click point on the
0-1 scale, or null). Legacy ``prediction_normalized`` points with
``max(point) > 1`` are accepted as already on the 0-1000 grid. Points with
``max(point) <= 1`` are rescaled by multiplying both coordinates by 1000.
A refusal is a ``not_found`` field or a ``{"not_found": true}`` raw answer.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))

import render
import score as bench_score


def score_play(
    items: list[dict[str, Any]], preds: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    results = []
    for item in items:
        pred = preds.get(str(item["id"]))
        refused = bench_score.pred_refused(pred) if pred is not None else False
        point = bench_score.pred_point(pred) if pred is not None else None
        correct = not refused and any(
            bench_score.hit(point, box, item["image_size"]) for box in item["targets"]
        )
        results.append(
            {
                "id": str(item["id"]),
                "game": item["app"],
                "lang": item["lang"],
                "correct": bool(correct),
                "refused": refused,
                "missing": pred is None,
            }
        )

    def block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(rows)
        correct = sum(1 for row in rows if row["correct"])
        return {
            "correct": correct,
            "item_count": count,
            "accuracy": correct / count if count else None,
            "accuracy_percent": round(100 * correct / count, 1) if count else None,
            "refusals": sum(1 for row in rows if row["refused"]),
            "missing": sum(1 for row in rows if row["missing"]),
        }

    report = {"overall": block(results)}
    for field in ("game", "lang"):
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in results:
            grouped.setdefault(row[field], []).append(row)
        report[f"by_{field}"] = {value: block(grouped[value]) for value in sorted(grouped)}
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=BASE_DIR / "out" / "items-play.jsonl")
    parser.add_argument("--pred", type=Path, required=True, help="harness out.jsonl")
    parser.add_argument("--out", type=Path, default=None, help="write the report here")
    args = parser.parse_args(argv)

    items = render.read_jsonl(args.items)
    try:
        preds = bench_score.load_predictions(args.pred)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = score_play(items, preds)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
