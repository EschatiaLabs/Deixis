"""Rescore an existing predictions out.jsonl on the dxb2-baseline subset (no GPU).

Keeps the records whose ids are in subsets/dxb2-baseline.jsonl and reports the accuracy per
task group (click, box, drag, not_found), the refusal block, and per-language accuracy, so our
own models' numbers on the same items come from runs we already have.

Usage: python subset_score.py <out.jsonl> [subset]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval_screenspot_pro import (
    accuracy_block,
    box_task_metrics,
    category_accuracy,
    drag_task_metrics,
    load_existing_results,
    load_subset_ids,
    refusal_metrics,
)

DEFAULT_SUBSET = Path(__file__).parent / "subsets" / "dxb2-baseline.jsonl"


def subset_records(
    records: Sequence[dict[str, Any]], ids: Sequence[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep the records the subset names; return them with the missing ids."""
    wanted = set(ids)
    kept = [record for record in records if str(record["id"]) in wanted]
    found = {str(record["id"]) for record in kept}
    missing = [item_id for item_id in ids if item_id not in found]
    return kept, missing


def group_of(record: dict[str, Any]) -> str:
    """click / box / drag / not_found for a prediction record."""
    if record.get("task", "click") == "click" and not record.get("target_present", True):
        return "not_found"
    return str(record.get("task", "click"))


def score_subset(records: Sequence[dict[str, Any]], *, missing_count: int = 0) -> dict[str, Any]:
    total = len(records) + missing_count
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(group_of(record), []).append(record)
    summary: dict[str, Any] = {
        "item_count": len(records),
        "accuracy": (
            sum(int(record["correct"]) for record in records) / total
            if total
            else None
        ),
        "groups": {
            name: accuracy_block(
                sum(int(record["correct"]) for record in group), len(group)
            )
            for name, group in sorted(groups.items())
        },
        "by_lang": category_accuracy(records, "lang"),
        "refusal": refusal_metrics(records),
        "box_iou50": None,
        "drag_hit": None,
    }
    if "box" in groups:
        summary["box_iou50"] = box_task_metrics(groups["box"])["box_iou50"]
    if "drag" in groups:
        summary["drag_hit"] = drag_task_metrics(groups["drag"])["drag_hit"]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="predictions JSONL written by eval_screenspot_pro.py")
    parser.add_argument("subset", type=Path, nargs="?", default=DEFAULT_SUBSET)
    args = parser.parse_args(argv)

    records = load_existing_results(args.jsonl, repair=False)
    if not records:
        raise SystemExit(f"No records found in {args.jsonl}.")
    ids = load_subset_ids(args.subset)
    kept, missing = subset_records(records, ids)
    if not kept:
        raise SystemExit(f"No records of {args.jsonl} are in the subset {args.subset}.")

    summary = score_subset(kept, missing_count=len(missing))
    summary["subset"] = str(args.subset)
    summary["predictions"] = str(args.jsonl)
    summary["subset_size"] = len(ids)
    summary["missing_ids"] = len(missing)

    groups = summary["groups"]

    def pct(name: str) -> str:
        block = groups.get(name)
        return f"{name}={block['accuracy_percent']:.1f}%" if block else f"{name}=na"

    print(
        f"DXB2-BASELINE items={summary['item_count']}/{summary['subset_size']} "
        f"accuracy={100 * summary['accuracy']:.1f}% "
        f"{pct('click')} {pct('box')} {pct('drag')} {pct('not_found')} "
        f"missing={summary['missing_ids']}",
        flush=True,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
