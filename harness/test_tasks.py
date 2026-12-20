"""Box and drag tasks (--task) and the generic items file (--items).

docs/answer-format.md: box hit = IoU >= 0.5 (centre hit also reported), drag
hit = both endpoints inside their boxes (point targets: within 2% of width),
and every task may answer {"not_found": true}.
"""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import eval_screenspot_pro
import pytest
from eval_screenspot_pro import (
    BOX_REFUSAL_SCHEMA,
    BOX_SCHEMA,
    DRAG_REFUSAL_SCHEMA,
    DRAG_SCHEMA,
    NOT_FOUND,
    box_iou,
    box_task_metrics,
    build_prompt,
    drag_task_metrics,
    load_item_ids,
    load_items_file,
    load_subset_ids,
    make_record,
    parse_args,
    parse_box_answer,
    parse_drag_answer,
    parse_task_answer,
    subset_examples,
)
from PIL import Image


def schema_accepts(schema, value) -> bool:
    """Just enough JSON Schema for the harness answer schemas: anyOf, object,
    array, integer, boolean, const, required, minimum/maximum, min/maxItems."""
    if "anyOf" in schema:
        return any(schema_accepts(branch, value) for branch in schema["anyOf"])
    if "const" in schema:
        return type(value) is type(schema["const"]) and value == schema["const"]
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            return False
        if any(key not in value for key in schema.get("required", [])):
            return False
        return all(
            schema_accepts(subschema, value[key])
            for key, subschema in schema.get("properties", {}).items()
            if key in value
        )
    if expected == "array":
        if not isinstance(value, list):
            return False
        if len(value) < schema.get("minItems", 0):
            return False
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return False
        items = schema.get("items")
        return items is None or all(schema_accepts(items, item) for item in value)
    if expected == "integer":
        return (
            type(value) is int
            and schema.get("minimum", value) <= value <= schema.get("maximum", value)
        )
    if expected == "boolean":
        return type(value) is bool
    return True


def test_box_schema_accepts_valid_and_rejects_invalid_answers():
    assert schema_accepts(BOX_SCHEMA, {"box": [0, 0, 1000, 1000]})
    assert schema_accepts(BOX_REFUSAL_SCHEMA, {"box": [10, 20, 30, 40]})
    assert schema_accepts(BOX_REFUSAL_SCHEMA, {"not_found": True})
    assert not schema_accepts(BOX_SCHEMA, {"not_found": True})
    assert not schema_accepts(BOX_SCHEMA, {"box": [1, 2, 3]})
    assert not schema_accepts(BOX_SCHEMA, {"box": [1, 2, 3, 1001]})
    assert not schema_accepts(BOX_SCHEMA, {"box": [1.5, 2, 3, 4]})
    assert not schema_accepts(BOX_SCHEMA, {"box": [True, 2, 3, 4]})
    assert not schema_accepts(BOX_SCHEMA, {"x": 1, "y": 2})


def test_drag_schema_accepts_valid_and_rejects_invalid_answers():
    valid = {"start": {"x": 1, "y": 2}, "end": {"x": 3, "y": 4}}
    assert schema_accepts(DRAG_SCHEMA, valid)
    assert schema_accepts(DRAG_REFUSAL_SCHEMA, valid)
    assert schema_accepts(DRAG_REFUSAL_SCHEMA, {"not_found": True})
    assert not schema_accepts(DRAG_SCHEMA, {"not_found": True})
    assert not schema_accepts(DRAG_SCHEMA, {"start": {"x": 1, "y": 2}})
    assert not schema_accepts(DRAG_SCHEMA, {"start": {"x": 1}, "end": {"x": 3, "y": 4}})
    assert not schema_accepts(
        DRAG_SCHEMA, {"start": {"x": 1001, "y": 2}, "end": {"x": 3, "y": 4}}
    )
    assert not schema_accepts(
        DRAG_SCHEMA, {"start": {"x": 1, "y": 2}, "end": {"x": 3, "y": "4"}}
    )


def test_build_prompt_box_and_drag_tasks():
    # The instruction may be Turkish or German; the prompt itself stays English.
    target = "Kaydet düğmesine tıkla"
    box = build_prompt(target, task="box")
    assert box == (
        "Localize an element on the GUI image according to the provided target "
        "and output its bounding box.\n"
        f" * You must output a valid JSON following the format: {BOX_SCHEMA}\n"
        f" Your target is:\n{target}"
    )
    drag = build_prompt(target, task="drag")
    assert drag == (
        "Localize an element on the GUI image according to the provided target "
        "and output the drag start and end positions.\n"
        f" * You must output a valid JSON following the format: {DRAG_SCHEMA}\n"
        f" Your target is:\n{target}"
    )
    refusal = build_prompt(target, "refusal", "box")
    assert str(BOX_REFUSAL_SCHEMA) in refusal
    assert (
        ' * If the target is not visible on the screen, output {"not_found": true} instead.\n'
        in refusal
    )
    assert str(DRAG_REFUSAL_SCHEMA) in build_prompt(target, "refusal", "drag")
    with pytest.raises(ValueError, match="Unknown task"):
        build_prompt(target, task="other")


def test_parse_box_answer():
    assert parse_box_answer('{"box": [10, 20, 300, 400]}') == (10, 20, 300, 400)
    assert parse_box_answer('Result:\n```json\n{"box": [0, 0, 5, 5]}\n```') == (0, 0, 5, 5)
    assert parse_box_answer('{"not_found": true}') == NOT_FOUND
    assert parse_box_answer('{"box": [1, 2, 3]}') is None
    assert parse_box_answer('{"box": [1, 2, 3, 1001]}') is None
    assert parse_box_answer('{"box": [1.0, 2, 3, 4]}') is None
    assert parse_box_answer('{"box": [true, 2, 3, 4]}') is None
    assert parse_box_answer('{"x": 1, "y": 2}') is None
    assert parse_box_answer(None) is None


def test_parse_drag_answer():
    parsed = parse_drag_answer('{"start": {"x": 10, "y": 20}, "end": {"x": 30, "y": 40}}')
    assert parsed == {"start": (10, 20), "end": (30, 40)}
    assert parse_drag_answer('{"not_found": true}') == NOT_FOUND
    assert parse_drag_answer('{"start": {"x": 10, "y": 20}}') is None
    assert (
        parse_drag_answer('{"start": {"x": 10, "y": 20}, "end": {"x": 30, "y": 1001}}')
        is None
    )
    assert parse_drag_answer('{"box": [1, 2, 3, 4]}') is None


def test_parse_task_answer_dispatches_on_the_task():
    assert parse_task_answer('{"x": 1, "y": 2}', "click") == (1, 2)
    assert parse_task_answer('{"box": [1, 2, 3, 4]}', "box") == (1, 2, 3, 4)
    assert parse_task_answer(
        '{"start": {"x": 1, "y": 2}, "end": {"x": 3, "y": 4}}', "drag"
    ) == {"start": (1, 2), "end": (3, 4)}
    assert parse_task_answer('{"not_found": true}', "box") == NOT_FOUND
    assert parse_task_answer('{"box": [1, 2, 3, 4]}', "click") is None


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert box_iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3)
    assert box_iou([0, 0, 0, 10], [0, 0, 10, 10]) == 0.0
    assert box_iou([0, 0, 0.5, 0.5], [0, 0, 1, 1]) == pytest.approx(0.25)


def box_example(item_id="b1", present=True):
    return {
        "id": item_id,
        "img_filename": f"{item_id}.png",
        "instruction": f"box {item_id}",
        "application": "app",
        "group": "items",
        "platform": "unknown",
        "ui_type": "unknown",
        "bbox": [100, 100, 300, 300] if present else None,
        "img_size": [1000, 500],
        "target_present": present,
        "task": "box",
    }


def drag_example(item_id="d1", present=True):
    return {
        "id": item_id,
        "img_filename": f"{item_id}.png",
        "instruction": f"drag {item_id}",
        "application": "app",
        "group": "items",
        "platform": "unknown",
        "ui_type": "unknown",
        "bbox": None,
        "drag_start": [100, 100, 200, 200] if present else None,
        "drag_end": [700, 300, 800, 400] if present else None,
        "img_size": [1000, 500],
        "target_present": present,
        "task": "drag",
    }


def test_make_record_box_scores_iou():
    # Target [100, 100, 300, 300] px on 1000x500 normalizes to [0.1, 0.2, 0.3, 0.6].
    hit = make_record(box_example(), '{"box": [100, 200, 300, 600]}')
    assert hit["correct"] is True
    assert hit["iou"] == pytest.approx(1.0)
    assert hit["pred_box"] == [100, 200, 300, 600]
    assert hit["pred_drag"] is None
    assert hit["task"] == "box"
    assert hit["holo_point_0_1000"] is None
    assert hit["prediction_normalized"] is None

    # IoU exactly 0.5 still hits: pred [0.1, 0.2, 0.2, 0.6] over the target.
    edge = make_record(box_example(), '{"box": [100, 200, 200, 600]}')
    assert edge["iou"] == pytest.approx(0.5)
    assert edge["correct"] is True

    miss = make_record(box_example(), '{"box": [500, 200, 700, 600]}')
    assert miss["iou"] == 0.0
    assert miss["correct"] is False

    unparseable = make_record(box_example(), "no box")
    assert unparseable["iou"] is None
    assert unparseable["pred_box"] is None
    assert unparseable["correct"] is False


def test_make_record_box_absent_scores_refusal():
    refused = make_record(box_example(present=False), '{"not_found": true}')
    assert refused["correct"] is True
    assert refused["not_found"] is True
    assert refused["pred_box"] is None
    assert refused["target_present"] is False

    wrong = make_record(box_example(present=False), '{"box": [0, 0, 10, 10]}')
    assert wrong["correct"] is False
    assert wrong["iou"] is None


def test_make_record_drag_scores_both_endpoints():
    # Start box [100, 100, 200, 200] -> [0.1, 0.2, 0.2, 0.4]; end box
    # [700, 300, 800, 400] -> [0.7, 0.6, 0.8, 0.8] on 1000x500.
    both = make_record(
        drag_example(), '{"start": {"x": 150, "y": 300}, "end": {"x": 750, "y": 700}}'
    )
    assert both["correct"] is True
    assert both["drag_start_hit"] is True
    assert both["drag_end_hit"] is True
    assert both["pred_drag"] == {"start": [150, 300], "end": [750, 700]}
    assert both["pred_box"] is None
    assert both["iou"] is None
    assert both["task"] == "drag"

    half = make_record(
        drag_example(), '{"start": {"x": 150, "y": 300}, "end": {"x": 100, "y": 100}}'
    )
    assert half["correct"] is False
    assert half["drag_start_hit"] is True
    assert half["drag_end_hit"] is False

    unparseable = make_record(drag_example(), "no drag")
    assert unparseable["correct"] is False
    assert unparseable["pred_drag"] is None
    assert unparseable["drag_start_hit"] is False
    assert unparseable["drag_end_hit"] is False


def test_make_record_drag_point_targets_use_two_percent_of_width():
    example = drag_example()
    example["drag_start"] = [500, 250]
    example["drag_end"] = [900, 450]
    # 2% of the 1000 px width is 20 px: grid (510, 500) is (510, 250) px, 10 px off.
    hit = make_record(
        example, '{"start": {"x": 510, "y": 500}, "end": {"x": 900, "y": 900}}'
    )
    assert hit["correct"] is True
    # Grid (530, 500) is 30 px off the start point.
    miss = make_record(
        example, '{"start": {"x": 530, "y": 500}, "end": {"x": 900, "y": 900}}'
    )
    assert miss["drag_start_hit"] is False
    assert miss["drag_end_hit"] is True
    assert miss["correct"] is False


def test_make_record_drag_absent_scores_refusal():
    refused = make_record(drag_example(present=False), '{"not_found": true}')
    assert refused["correct"] is True
    assert refused["not_found"] is True
    assert refused["drag_start_hit"] is None
    assert refused["drag_end_hit"] is None

    wrong = make_record(
        drag_example(present=False), '{"start": {"x": 1, "y": 1}, "end": {"x": 2, "y": 2}}'
    )
    assert wrong["correct"] is False


def test_box_and_drag_task_metrics():
    box_records = [
        make_record(box_example("a"), '{"box": [100, 200, 300, 600]}'),
        make_record(box_example("b"), '{"box": [100, 200, 200, 600]}'),
        make_record(box_example("c"), '{"box": [500, 200, 700, 600]}'),
        make_record(box_example("d", present=False), '{"not_found": true}'),
    ]
    metrics = box_task_metrics(box_records)
    assert metrics["box_iou50"] == pytest.approx(2 / 3)
    assert metrics["box_centre_hit"] == pytest.approx(2 / 3)

    drag_records = [
        make_record(
            drag_example("a"), '{"start": {"x": 150, "y": 300}, "end": {"x": 750, "y": 700}}'
        ),
        make_record(
            drag_example("b"), '{"start": {"x": 150, "y": 300}, "end": {"x": 100, "y": 100}}'
        ),
    ]
    metrics = drag_task_metrics(drag_records)
    assert metrics["drag_hit"] == 0.5
    assert metrics["drag_start_hit"] == 1.0
    assert metrics["drag_end_hit"] == 0.5

    assert box_task_metrics([]) == {"box_iou50": None, "box_centre_hit": None}
    assert drag_task_metrics([]) == {
        "drag_hit": None,
        "drag_start_hit": None,
        "drag_end_hit": None,
    }


def write_image(path, size=(40, 20)):
    Image.new("RGB", size, (10, 20, 30)).save(path)
    return path


def items_file(tmp_path, name, items):
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )
    return path


def test_load_items_file_maps_click_items(tmp_path):
    image_path = write_image(tmp_path / "screen.png")
    path = items_file(
        tmp_path,
        "items.jsonl",
        [
            {
                "id": "c1",
                "image_path": str(image_path),
                "instruction": "click it",
                "task": "click",
                "target_box": [1, 2, 10, 12],
                "lang": "en",
            },
            {
                "id": "c2",
                "image_path": str(image_path),
                "instruction": "yok",
                "task": "click",
                "absent": True,
                "lang": "de",
            },
        ],
    )

    examples = load_items_file(path, tmp_path / "cache", task="click")

    assert [example["id"] for example in examples] == ["c1", "c2"]
    first, second = examples
    assert first["task"] == "click"
    assert first["bbox"] == [1.0, 2.0, 10.0, 12.0]
    assert first["img_size"] == [40, 20]
    assert first["image_path"] == str(image_path)
    assert first["img_filename"] == "screen.png"
    assert first["lang"] == "en"
    assert first["target_present"] is True
    assert second["target_present"] is False
    assert second["bbox"] is None
    assert second["lang"] == "de"


def test_load_items_file_maps_box_and_drag_items(tmp_path):
    image_path = write_image(tmp_path / "screen.png")
    box_path = items_file(
        tmp_path,
        "box.jsonl",
        [
            {
                "id": "b1",
                "image_path": str(image_path),
                "instruction": "box it",
                "task": "box",
                "target_box": [1, 2, 10, 12],
            }
        ],
    )
    (box,) = load_items_file(box_path, tmp_path / "cache", task="box")
    assert box["bbox"] == [1.0, 2.0, 10.0, 12.0]
    assert box["task"] == "box"

    drag_path = items_file(
        tmp_path,
        "drag.jsonl",
        [
            {
                "id": "d1",
                "image_path": str(image_path),
                "instruction": "drag it",
                "task": "drag",
                "drag_start": [1, 2, 10, 12],
                "drag_end": [20, 5],
            }
        ],
    )
    (drag,) = load_items_file(drag_path, tmp_path / "cache", task="drag")
    assert drag["drag_start"] == [1.0, 2.0, 10.0, 12.0]
    assert drag["drag_end"] == [20.0, 5.0]
    assert drag["bbox"] is None


def test_load_items_file_decodes_base64_images(tmp_path):
    image_path = write_image(tmp_path / "screen.png", size=(8, 6))
    payload = base64.b64encode(image_path.read_bytes()).decode()
    path = items_file(
        tmp_path,
        "items.jsonl",
        [
            {
                "id": "b64",
                "image_b64": payload,
                "instruction": "click",
                "task": "click",
                "target_box": [0, 0, 4, 4],
                "image_wh": [8, 6],
            }
        ],
    )

    (example,) = load_items_file(path, tmp_path / "cache", task="click")

    written = Path(example["image_path"])
    assert written.read_bytes() == image_path.read_bytes()
    assert example["img_size"] == [8, 6]


FIXTURE_ITEMS = (
    Path(__file__).parent / "fixtures" / "deixisbench" / "test" / "items.jsonl"
)


def test_load_items_file_reads_the_bench_fixture_under_click(tmp_path, capsys):
    # The fixture is the first 20 lines of the real DeixisBench test items
    # (10 click, 10 box) plus its first drag and first not_found lines.
    examples = load_items_file(FIXTURE_ITEMS, tmp_path / "cache", task="click")

    assert len(examples) == 11
    present = [example for example in examples if example["target_present"]]
    absent = [example for example in examples if not example["target_present"]]
    assert len(present) == 10
    assert len(absent) == 1
    first = present[0]
    assert first["task"] == "click"
    assert first["bbox"] == [518.0, 0.0, 688.0, 30.0]
    assert first["img_size"] == [1280, 800]
    assert first["image_path"] == str(
        FIXTURE_ITEMS.parent.parent / "screens" / "editor__en__desktop__light__s0.png"
    )
    assert first["img_filename"] == "editor__en__desktop__light__s0.png"
    assert first["lang"] == "en"
    assert first["application"] == "editor"
    not_found = absent[0]
    assert (
        not_found["id"]
        == "979038932f1f82196ee07d4f7d4f14e5a2fa881b26564872584127a2d39aaf63"
    )
    assert not_found["task"] == "click"
    assert not_found["bbox"] is None

    # A not_found item scores as an absent target: refusal correct, any point wrong.
    refused = make_record(not_found, '{"not_found": true}')
    assert refused["correct"] is True
    assert refused["not_found"] is True
    clicked = make_record(not_found, '{"x": 100, "y": 200}')
    assert clicked["correct"] is False

    line = capsys.readouterr().out
    assert "kept per task: click=10 not_found=1" in line
    assert "skipped: box=10 drag=1" in line


def test_load_items_file_reads_the_bench_fixture_under_box_and_drag(tmp_path):
    boxes = load_items_file(FIXTURE_ITEMS, tmp_path / "cache", task="box")
    assert len(boxes) == 10
    assert all(example["target_present"] for example in boxes)
    assert all(example["bbox"] is not None for example in boxes)
    assert boxes[0]["bbox"] == [518.0, 0.0, 688.0, 30.0]

    drags = load_items_file(FIXTURE_ITEMS, tmp_path / "cache", task="drag")
    assert len(drags) == 1
    drag = drags[0]
    assert drag["task"] == "drag"
    assert drag["drag_start"] == [52.0, 316.0, 255.0, 340.0]
    assert drag["drag_end"] == [52.0, 394.0, 255.0, 418.0]
    assert drag["bbox"] is None
    assert drag["target_present"] is True


def test_load_items_file_resolves_relative_images_folder_first(tmp_path):
    items_dir = tmp_path / "test"
    (items_dir / "screens").mkdir(parents=True)
    (tmp_path / "screens").mkdir()
    write_image(items_dir / "screens" / "s.png", size=(8, 6))
    write_image(tmp_path / "screens" / "s.png", size=(40, 20))
    path = items_file(
        items_dir,
        "items.jsonl",
        [
            {
                "id": "r1",
                "image": "screens/s.png",
                "instruction": "i",
                "task": "click",
                "target": [0, 0, 4, 4],
            }
        ],
    )

    (example,) = load_items_file(path, tmp_path / "cache", task="click")

    assert example["image_path"] == str(items_dir / "screens" / "s.png")
    assert example["img_size"] == [8, 6]


def test_load_items_file_validates_task_and_image(tmp_path):
    image_path = write_image(tmp_path / "screen.png")
    path = items_file(
        tmp_path,
        "items.jsonl",
        [
            {
                "id": "x",
                "image_path": str(image_path),
                "instruction": "i",
                "task": "box",
                "target_box": [0, 0, 1, 1],
            }
        ],
    )
    with pytest.raises(ValueError, match="task"):
        load_items_file(path, tmp_path / "cache", task="click")

    path = items_file(
        tmp_path,
        "missing.jsonl",
        [
            {
                "id": "x",
                "image_path": str(tmp_path / "nope.png"),
                "instruction": "i",
                "task": "click",
                "target_box": [0, 0, 1, 1],
            }
        ],
    )
    with pytest.raises(ValueError, match="image"):
        load_items_file(path, tmp_path / "cache", task="click")

    path = items_file(
        tmp_path,
        "noimage.jsonl",
        [{"id": "x", "instruction": "i", "task": "click", "target_box": [0, 0, 1, 1]}],
    )
    with pytest.raises(ValueError, match="image"):
        load_items_file(path, tmp_path / "cache", task="click")


def test_parse_args_task_and_items(monkeypatch, tmp_path):
    monkeypatch.delenv("HARNESS_TASK", raising=False)
    monkeypatch.delenv("HARNESS_ITEMS", raising=False)

    args = parse_args([])
    assert args.task == "click"
    assert args.items is None

    monkeypatch.setenv("HARNESS_TASK", "box")
    monkeypatch.setenv("HARNESS_ITEMS", str(tmp_path / "items.jsonl"))
    args = parse_args([])
    assert args.task == "box"
    assert args.items == tmp_path / "items.jsonl"

    assert parse_args(["--task", "drag"]).task == "drag"
    with pytest.raises(SystemExit):
        parse_args(["--task", "other"])


def fake_runtime(monkeypatch):
    monkeypatch.setattr(
        eval_screenspot_pro,
        "require_supported_gpu",
        lambda: (SimpleNamespace(__version__="0.0"), "Fake GPU"),
    )
    monkeypatch.setattr(
        eval_screenspot_pro, "ensure_runtime_packages", lambda engine: None
    )
    monkeypatch.setattr(
        eval_screenspot_pro, "has_lora_adapter", lambda model_ref: False
    )


def test_main_box_task_on_an_items_file(monkeypatch, tmp_path, capsys):
    image_path = write_image(tmp_path / "screen.png", size=(100, 50))
    path = items_file(
        tmp_path,
        "items.jsonl",
        [
            {
                "id": "hit",
                "image_path": str(image_path),
                "instruction": "box the button",
                "task": "box",
                "target_box": [10, 10, 30, 30],
                "lang": "en",
            },
            {
                "id": "miss",
                "image_path": str(image_path),
                "instruction": "box the icon",
                "task": "box",
                "target_box": [60, 10, 80, 30],
                "lang": "tr",
            },
            {
                "id": "gone",
                "image_path": str(image_path),
                "instruction": "box nothing",
                "task": "box",
                "absent": True,
                "lang": "de",
            },
        ],
    )
    fake_runtime(monkeypatch)
    captured = {}

    def fake_load_vllm(model, revision, schema):
        captured["schema"] = schema
        return object(), None

    answers = {
        # Target [10, 10, 30, 30] px on 100x50 is grid [100, 200, 300, 600].
        "box the button": '{"box": [100, 200, 300, 600]}',
        "box the icon": '{"box": [0, 0, 100, 200]}',
        "box nothing": '{"not_found": true}',
    }

    def fake_generate(batch, model, params, max_pixels, prompt_mode, task):
        captured["prompt_mode"] = prompt_mode
        captured["task"] = task
        return [answers[item["instruction"]] for item in batch]

    monkeypatch.setattr(eval_screenspot_pro, "load_vllm_model", fake_load_vllm)
    monkeypatch.setattr(eval_screenspot_pro, "generate_batch_vllm", fake_generate)
    out = tmp_path / "box" / "out"

    assert (
        eval_screenspot_pro.main(
            ["--items", str(path), "--task", "box", "--out", str(out)]
        )
        == 0
    )

    assert captured["schema"] == BOX_SCHEMA
    assert captured["prompt_mode"] == "plain"
    assert captured["task"] == "box"
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["benchmark"] == "DeixisBench items"
    assert summary["task"] == "box"
    assert summary["items"] == str(path)
    assert summary["accuracy_percent"] == 66.7
    assert summary["box_iou50"] == 0.5
    assert summary["box_centre_hit"] == 0.5
    assert summary["drag_hit"] is None
    records = [
        json.loads(line)
        for line in out.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_id = {record["id"]: record for record in records}
    assert by_id["hit"]["pred_box"] == [100, 200, 300, 600]
    assert by_id["hit"]["iou"] == pytest.approx(1.0)
    assert by_id["hit"]["correct"] is True
    assert by_id["hit"]["lang"] == "en"
    assert by_id["miss"]["iou"] == 0.0
    assert by_id["miss"]["correct"] is False
    assert by_id["gone"]["not_found"] is True
    assert by_id["gone"]["correct"] is True
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("ITEMS accuracy=66.7% items=3")
    assert "box_iou50=50.0%" in line
    assert "box_centre_hit=50.0%" in line


def test_main_drag_task_on_an_items_file(monkeypatch, tmp_path, capsys):
    image_path = write_image(tmp_path / "screen.png", size=(100, 50))
    path = items_file(
        tmp_path,
        "items.jsonl",
        [
            {
                "id": "ok",
                "image_path": str(image_path),
                "instruction": "drag ok",
                "task": "drag",
                "drag_start": [10, 10, 30, 30],
                "drag_end": [60, 20, 90, 40],
            },
            {
                "id": "half",
                "image_path": str(image_path),
                "instruction": "drag half",
                "task": "drag",
                "drag_start": [10, 10, 30, 30],
                "drag_end": [60, 20, 90, 40],
            },
        ],
    )
    fake_runtime(monkeypatch)
    answers = {
        # Start box [10, 10, 30, 30] px -> [0.1, 0.2, 0.3, 0.6] on 100x50;
        # end box [60, 20, 90, 40] -> [0.6, 0.4, 0.9, 0.8].
        "drag ok": '{"start": {"x": 200, "y": 400}, "end": {"x": 750, "y": 600}}',
        "drag half": '{"start": {"x": 200, "y": 400}, "end": {"x": 100, "y": 100}}',
    }
    monkeypatch.setattr(
        eval_screenspot_pro,
        "load_vllm_model",
        lambda model, revision, schema: (object(), None),
    )
    monkeypatch.setattr(
        eval_screenspot_pro,
        "generate_batch_vllm",
        lambda batch, *args: [answers[item["instruction"]] for item in batch],
    )
    out = tmp_path / "drag" / "out"

    assert (
        eval_screenspot_pro.main(
            ["--items", str(path), "--task", "drag", "--out", str(out)]
        )
        == 0
    )

    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["task"] == "drag"
    assert summary["accuracy_percent"] == 50.0
    assert summary["drag_hit"] == 0.5
    assert summary["drag_start_hit"] == 1.0
    assert summary["drag_end_hit"] == 0.5
    assert summary["box_iou50"] is None
    line = capsys.readouterr().out.splitlines()[-1]
    assert "drag_hit=50.0%" in line
    assert "drag_start_hit=100.0%" in line
    assert "drag_end_hit=50.0%" in line


# The baseline queue runs one task per run on the shared subset
# (harness/README.md#outside-baseline-models, "Subset and queue").
SUBSET_IDS = ["d1", "b2", "n2", "c1", "b1", "n1", "c2"]


def mixed_items(image_path):
    """Two click, two box, one drag and two not_found items of one screen."""
    box = [1, 2, 10, 12]

    def item(item_id, task, instruction):
        return {
            "id": item_id,
            "image_path": str(image_path),
            "instruction": instruction,
            "task": task,
            "target_box": box,
            "lang": "en",
        }

    return [
        item("c1", "click", "click c1"),
        item("b2", "box", "box b2"),
        item("n1", "not_found", "nf n1"),
        dict(
            item("d1", "drag", "drag d1"),
            drag_start=box,
            drag_end=[20, 5, 30, 8],
        ),
        item("c2", "click", "click c2"),
        item("b1", "box", "box b1"),
        item("n2", "not_found", "nf n2"),
    ]


def subset_file(tmp_path, ids, name="subset.jsonl"):
    path = tmp_path / name
    path.write_text(
        "".join(json.dumps({"id": item_id}) + "\n" for item_id in ids),
        encoding="utf-8",
    )
    return path


def test_subset_keeps_the_task_ids_of_a_single_task_run(tmp_path, capsys):
    image_path = write_image(tmp_path / "screen.png")
    path = items_file(tmp_path, "items-all.jsonl", mixed_items(image_path))
    ids = load_subset_ids(subset_file(tmp_path, SUBSET_IDS))
    expected = {
        "click": ["n2", "c1", "n1", "c2"],  # not_found items run under click
        "box": ["b2", "b1"],
        "drag": ["d1"],
    }
    for task, task_ids in expected.items():
        examples = load_items_file(path, tmp_path / "cache", task=task)

        kept = subset_examples(examples, ids, load_item_ids(path), task)

        # Exactly the subset ids of that task, in the subset's order.
        assert [example["id"] for example in kept] == task_ids
        lines = capsys.readouterr().out.splitlines()
        assert f"SUBSET kept {len(task_ids)} of 7 ids for task {task}" in lines


def test_subset_guard_fails_on_a_stale_subset_and_a_task_without_items(
    tmp_path, capsys
):
    image_path = write_image(tmp_path / "screen.png")
    path = items_file(tmp_path, "items-all.jsonl", mixed_items(image_path))
    examples = load_items_file(path, tmp_path / "cache", task="box")
    source_ids = load_item_ids(path)

    # An id the items file does not hold is still a loud failure.
    stale = load_subset_ids(subset_file(tmp_path, ["b2", "b1", "ghost"]))
    with pytest.raises(RuntimeError, match="missing"):
        subset_examples(examples, stale, source_ids, "box")

    # A subset without one item of the task fails as well.
    with pytest.raises(RuntimeError, match="keeps no item for task 'box'"):
        subset_examples(examples, ["c1", "c2"], source_ids, "box")
    assert "SUBSET kept 0 of 2 ids for task box" in capsys.readouterr().out


def test_not_found_run_keeps_every_item_of_items_nf(tmp_path, capsys):
    image_path = write_image(tmp_path / "screen.png")
    not_found = [
        item for item in mixed_items(image_path) if item["task"] == "not_found"
    ]
    items_nf = items_file(tmp_path, "items-nf.jsonl", not_found)
    ids = load_subset_ids(subset_file(tmp_path, SUBSET_IDS))

    # items-nf.jsonl holds a slice of the subset: each of its ids must be in it.
    examples = load_items_file(items_nf, tmp_path / "cache", task="click")
    kept = subset_examples(examples, ids, load_item_ids(items_nf), "click")

    assert [example["id"] for example in kept] == ["n2", "n1"]
    assert not any(example["target_present"] for example in kept)
    assert "SUBSET kept 2 of 7 ids for task click" in capsys.readouterr().out

    # An items file with an id outside the subset is rejected.
    grown = items_file(
        tmp_path, "grown-nf.jsonl", not_found + [{**not_found[0], "id": "n3"}]
    )
    examples = load_items_file(grown, tmp_path / "cache", task="click")
    with pytest.raises(RuntimeError, match="outside the subset"):
        subset_examples(examples, ids, load_item_ids(grown), "click")


def test_main_single_task_runs_with_the_shared_subset(monkeypatch, tmp_path, capsys):
    image_path = write_image(tmp_path / "screen.png", size=(100, 50))
    items_all = items_file(tmp_path, "items-all.jsonl", mixed_items(image_path))
    items_nf = items_file(
        tmp_path,
        "items-nf.jsonl",
        [item for item in mixed_items(image_path) if item["task"] == "not_found"],
    )
    subset = subset_file(tmp_path, SUBSET_IDS)
    fake_runtime(monkeypatch)
    monkeypatch.setattr(
        eval_screenspot_pro,
        "load_vllm_model",
        lambda model, revision, schema: (object(), None),
    )
    monkeypatch.setattr(
        eval_screenspot_pro,
        "generate_batch_vllm",
        lambda batch, *args: ['{"not_found": true}'] * len(batch),
    )
    runs = (
        ("box", items_all, "box", ["b2", "b1"]),
        ("drag", items_all, "drag", ["d1"]),
        ("click", items_all, "click", ["n2", "c1", "n1", "c2"]),
        ("click", items_nf, "nf", ["n2", "n1"]),  # the not_found queue line
    )
    for task, items, name, expected in runs:
        out = tmp_path / name / "out"
        assert (
            eval_screenspot_pro.main(
                [
                    "--items",
                    str(items),
                    "--task",
                    task,
                    "--subset",
                    str(subset),
                    "--out",
                    str(out),
                ]
            )
            == 0
        )

        records = [
            json.loads(line)
            for line in (
                out.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
            )
        ]
        assert sorted(record["id"] for record in records) == sorted(expected)
        assert f"SUBSET kept {len(expected)} of 7 ids for task {task}" in (
            capsys.readouterr().out.splitlines()
        )


def test_main_selects_the_schema_for_the_task_and_prompt_mode(monkeypatch, tmp_path):
    captured = {}
    fake_runtime(monkeypatch)
    monkeypatch.setattr(
        eval_screenspot_pro,
        "load_benchmark_examples",
        lambda benchmark, cache_dir, **kwargs: [box_example()],
    )

    def fake_load_vllm(model, revision, schema):
        captured["schema"] = schema
        return object(), None

    monkeypatch.setattr(eval_screenspot_pro, "load_vllm_model", fake_load_vllm)
    monkeypatch.setattr(
        eval_screenspot_pro,
        "generate_batch_vllm",
        lambda batch, *args: ['{"box": [100, 200, 300, 600]}'],
    )

    assert (
        eval_screenspot_pro.main(["--task", "box", "--out", str(tmp_path / "a")]) == 0
    )
    assert captured["schema"] == BOX_SCHEMA
    assert (
        eval_screenspot_pro.main(
            ["--task", "box", "--prompt-mode", "refusal", "--out", str(tmp_path / "b")]
        )
        == 0
    )
    assert captured["schema"] == BOX_REFUSAL_SCHEMA


def test_main_task_guards(monkeypatch, tmp_path):
    fake_runtime(monkeypatch)
    image_path = write_image(tmp_path / "screen.png")
    click_items = items_file(
        tmp_path,
        "click.jsonl",
        [
            {
                "id": "c",
                "image_path": str(image_path),
                "instruction": "click",
                "task": "click",
                "target_box": [0, 0, 4, 4],
            }
        ],
    )

    with pytest.raises(SystemExit, match="--zoom"):
        eval_screenspot_pro.main(["--task", "box", "--zoom"])
    with pytest.raises(SystemExit, match="--samples"):
        eval_screenspot_pro.main(["--task", "drag", "--samples", "4"])

    # An items file whose task does not match the run is rejected.
    with pytest.raises(ValueError, match="task"):
        eval_screenspot_pro.main(
            ["--items", str(click_items), "--task", "box", "--out", str(tmp_path / "o1")]
        )

    # Built-in benchmarks carry no drag targets.
    monkeypatch.setattr(
        eval_screenspot_pro,
        "load_benchmark_examples",
        lambda benchmark, cache_dir, **kwargs: [box_example()],
    )
    with pytest.raises(SystemExit, match="drag_start"):
        eval_screenspot_pro.main(
            ["--task", "drag", "--out", str(tmp_path / "o2")]
        )
    box_less = box_example()
    box_less["bbox"] = None
    monkeypatch.setattr(
        eval_screenspot_pro,
        "load_benchmark_examples",
        lambda benchmark, cache_dir, **kwargs: [box_less],
    )
    with pytest.raises(SystemExit, match="target box"):
        eval_screenspot_pro.main(["--task", "box", "--out", str(tmp_path / "o3")])
