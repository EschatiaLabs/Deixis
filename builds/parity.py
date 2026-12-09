from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or "id" not in record:
                raise ValueError(f"{path}:{line_number}: expected an object with an id")
            item_id = str(record["id"])
            if item_id in records:
                raise ValueError(f"{path}:{line_number}: duplicate id {item_id!r}")
            if not isinstance(record.get("correct"), bool):
                raise ValueError(f"{path}:{line_number}: correct must be a boolean")
            records[item_id] = record
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def point(record: dict[str, Any]) -> tuple[float, float] | None:
    value = record.get("prediction_normalized")
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("prediction_normalized must be null or a two-number list")
    if not all(
        isinstance(coordinate, (int, float)) and not isinstance(coordinate, bool)
        for coordinate in value
    ):
        raise ValueError("prediction_normalized must be null or a two-number list")
    normalized = float(value[0]), float(value[1])
    if not all(math.isfinite(coordinate) and 0 <= coordinate <= 1 for coordinate in normalized):
        raise ValueError("prediction_normalized coordinates must be finite and in [0, 1]")
    return normalized


def compare(
    bf16_records: dict[str, dict[str, Any]],
    quantized_records: dict[str, dict[str, Any]],
) -> dict[str, int | float | None]:
    bf16_ids = set(bf16_records)
    quantized_ids = set(quantized_records)
    if bf16_ids != quantized_ids:
        missing = sorted(bf16_ids - quantized_ids)
        extra = sorted(quantized_ids - bf16_ids)
        raise ValueError(f"record ids differ; missing={missing}, extra={extra}")

    item_count = len(bf16_records)
    bf16_hits = sum(record["correct"] for record in bf16_records.values())
    quantized_hits = sum(record["correct"] for record in quantized_records.values())
    distances = []
    for item_id in bf16_records:
        bf16_point = point(bf16_records[item_id])
        quantized_point = point(quantized_records[item_id])
        if bf16_point is not None and quantized_point is not None:
            distances.append(math.dist(bf16_point, quantized_point))

    bf16_hit_rate = bf16_hits / item_count
    quantized_hit_rate = quantized_hits / item_count
    delta = quantized_hit_rate - bf16_hit_rate
    return {
        "item_count": item_count,
        "bf16_hits": bf16_hits,
        "bf16_hit_rate": bf16_hit_rate,
        "quantized_hits": quantized_hits,
        "quantized_hit_rate": quantized_hit_rate,
        "hit_rate_delta": delta,
        "hit_rate_delta_percentage_points": delta * 100,
        "point_pair_count": len(distances),
        "excluded_point_pair_count": item_count - len(distances),
        "mean_point_distance_normalized": (
            sum(distances) / len(distances) if distances else None
        ),
    }


def compare_files(bf16_path: Path, quantized_path: Path) -> dict[str, int | float | None]:
    return compare(load_records(bf16_path), load_records(quantized_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare quantized and bf16 ScreenSpot-Pro prediction JSONL files."
    )
    parser.add_argument("bf16_jsonl", type=Path)
    parser.add_argument("quantized_jsonl", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compare_files(args.bf16_jsonl, args.quantized_jsonl)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
