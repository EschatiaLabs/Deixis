import json
import math
from pathlib import Path

import pytest

from parity import compare_files, point


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


@pytest.mark.parametrize("boolean", [True, False])
@pytest.mark.parametrize("coordinate_index", [0, 1])
def test_point_rejects_boolean_coordinates(boolean: bool, coordinate_index: int) -> None:
    coordinates = [0, 0]
    coordinates[coordinate_index] = boolean

    with pytest.raises(ValueError, match="two-number list"):
        point({"prediction_normalized": coordinates})


@pytest.mark.parametrize("coordinates", [[0, 1], [0.25, 0.75], [1, 0.5]])
def test_point_accepts_numeric_coordinates(coordinates: list[int | float]) -> None:
    assert point({"prediction_normalized": coordinates}) == tuple(coordinates)


def test_point_accepts_null_prediction() -> None:
    assert point({"prediction_normalized": None}) is None


def test_compare_matches_ids_and_reports_delta_and_distance(tmp_path: Path) -> None:
    bf16_path = tmp_path / "bf16.jsonl"
    quantized_path = tmp_path / "quantized.jsonl"
    write_jsonl(
        bf16_path,
        [
            {"id": "a", "correct": True, "prediction_normalized": [0, 0]},
            {"id": "b", "correct": True, "prediction_normalized": [0.3, 0.4]},
        ],
    )
    write_jsonl(
        quantized_path,
        [
            {"id": "b", "correct": False, "prediction_normalized": [0.6, 0.8]},
            {"id": "a", "correct": True, "prediction_normalized": [0, 0]},
        ],
    )

    result = compare_files(bf16_path, quantized_path)

    assert result["item_count"] == 2
    assert result["bf16_hit_rate"] == 1.0
    assert result["quantized_hit_rate"] == 0.5
    assert result["hit_rate_delta"] == -0.5
    assert result["hit_rate_delta_percentage_points"] == -50.0
    assert result["point_pair_count"] == 2
    assert result["mean_point_distance_normalized"] == 0.25


def test_compare_excludes_items_without_two_predictions(tmp_path: Path) -> None:
    bf16_path = tmp_path / "bf16.jsonl"
    quantized_path = tmp_path / "quantized.jsonl"
    write_jsonl(
        bf16_path,
        [
            {"id": "a", "correct": False, "prediction_normalized": None},
            {"id": "b", "correct": True, "prediction_normalized": [0.1, 0.1]},
        ],
    )
    write_jsonl(
        quantized_path,
        [
            {"id": "a", "correct": False, "prediction_normalized": [0.4, 0.4]},
            {"id": "b", "correct": True, "prediction_normalized": [0.4, 0.5]},
        ],
    )

    result = compare_files(bf16_path, quantized_path)

    assert result["point_pair_count"] == 1
    assert result["excluded_point_pair_count"] == 1
    assert math.isclose(result["mean_point_distance_normalized"], 0.5)


def test_compare_rejects_different_id_sets(tmp_path: Path) -> None:
    bf16_path = tmp_path / "bf16.jsonl"
    quantized_path = tmp_path / "quantized.jsonl"
    write_jsonl(
        bf16_path,
        [{"id": "a", "correct": True, "prediction_normalized": [0.1, 0.2]}],
    )
    write_jsonl(
        quantized_path,
        [{"id": "b", "correct": True, "prediction_normalized": [0.1, 0.2]}],
    )

    with pytest.raises(ValueError, match="record ids differ"):
        compare_files(bf16_path, quantized_path)


def test_compare_rejects_duplicate_ids(tmp_path: Path) -> None:
    bf16_path = tmp_path / "bf16.jsonl"
    quantized_path = tmp_path / "quantized.jsonl"
    duplicate = {"id": "a", "correct": True, "prediction_normalized": [0.1, 0.2]}
    write_jsonl(bf16_path, [duplicate, duplicate])
    write_jsonl(quantized_path, [duplicate])

    with pytest.raises(ValueError, match="duplicate id"):
        compare_files(bf16_path, quantized_path)
