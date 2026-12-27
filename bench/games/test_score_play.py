import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import score
from games import score_play


def test_harness_point_on_unit_scale_hits_its_box():
    # Harness output: {"x": 369, "y": 631} is stored as [0.369, 0.631].
    pred = {"prediction_normalized": [0.369, 0.631], "raw_answer": '{"x": 369, "y": 631}'}
    point = score.pred_point(pred)
    assert point == (369.0, 631.0)
    assert score.hit(point, [439, 480, 513, 530], [1280, 800])


def test_point_on_1000_grid_is_kept():
    assert score.pred_point({"prediction_normalized": [369, 631]}) == (369, 631)

def test_main_creates_missing_output_directories(tmp_path):
    items = [
        {
            "id": "g1",
            "app": "game",
            "lang": "en",
            "image_size": [1000, 1000],
            "targets": [[100, 100, 200, 200]],
        }
    ]
    preds = [
        {
            "id": "g1",
            "prediction_normalized": [150, 150],
            "raw_answer": '{"x": 150, "y": 150}',
        }
    ]

    items_path = tmp_path / "items.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    out_path = tmp_path / "nested" / "reports" / "score.json"

    items_path.write_text(
        "".join(json.dumps(item) + "\n" for item in items)
    )
    pred_path.write_text(
        "".join(json.dumps(pred) + "\n" for pred in preds)
    )

    argv = [
        "--items", str(items_path),
        "--pred", str(pred_path),
        "--out", str(out_path),
    ]

    assert score_play.main(argv) == 0

    report = json.loads(out_path.read_text())
    assert report["overall"]["correct"] == 1
    assert report["overall"]["accuracy"] == 1.0


def test_main_rejects_duplicate_prediction_ids(tmp_path, capsys):
    items = [
        {
            "id": "g1",
            "app": "game",
            "lang": "en",
            "image_size": [1000, 1000],
            "targets": [[100, 100, 200, 200]],
        }
    ]
    preds = [
        {
            "id": "g1",
            "prediction_normalized": [150, 150],
            "raw_answer": '{"x": 150, "y": 150}',
        },
        {
            "id": "g1",
            "prediction_normalized": [500, 500],
            "raw_answer": '{"x": 500, "y": 500}',
        },
    ]

    items_path = tmp_path / "items.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    out_path = tmp_path / "score.json"
    items_path.write_text("".join(json.dumps(item) + "\n" for item in items))
    pred_path.write_text("".join(json.dumps(pred) + "\n" for pred in preds))
    argv = ["--items", str(items_path), "--pred", str(pred_path), "--out", str(out_path)]

    assert score_play.main(argv) == 1
    captured = capsys.readouterr()
    assert "g1" in captured.err
    assert str(pred_path) in captured.err
    assert not out_path.exists()