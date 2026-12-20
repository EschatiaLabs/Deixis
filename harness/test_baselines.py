"""Baseline adapters (harness/baselines.py) and their hooks in eval_screenspot_pro.py.

Prompts and answers come from each model's card or repo examples (harness/README.md#outside-baseline-models
has the URLs); no model runs here. The byte-identity test pins the Holo/Deixis
prompts to the exact strings the harness produced before the adapters existed.
"""

import json
from types import SimpleNamespace

import baselines
import eval_screenspot_pro
import pytest
from baselines import NOT_FOUND, REFUSAL_LINE, adapter_for_model
from eval_screenspot_pro import build_messages, build_prompt, make_record

TARGET = "Kaydet düğmesine tıkla"
IMAGE = [1920, 1080]

EXPECTED_HOLO_PROMPTS = {
    ("click", "plain"): "Localize an element on the GUI image according to the provided target and output a click position.\n * You must output a valid JSON following the format: {'properties': {'x': {'description': 'X coordinate as integer in [0, 1000]', 'maximum': 1000, 'minimum': 0, 'title': 'X', 'type': 'integer'}, 'y': {'description': 'Y coordinate as integer in [0, 1000]', 'maximum': 1000, 'minimum': 0, 'title': 'Y', 'type': 'integer'}}, 'required': ['x', 'y'], 'title': 'VisualLocalizerOutput', 'type': 'object'}\n Your target is:\nKaydet düğmesine tıkla",
    ("click", "refusal"): 'Localize an element on the GUI image according to the provided target and output a click position.\n * You must output a valid JSON following the format: {\'anyOf\': [{\'properties\': {\'x\': {\'description\': \'X coordinate as integer in [0, 1000]\', \'maximum\': 1000, \'minimum\': 0, \'title\': \'X\', \'type\': \'integer\'}, \'y\': {\'description\': \'Y coordinate as integer in [0, 1000]\', \'maximum\': 1000, \'minimum\': 0, \'title\': \'Y\', \'type\': \'integer\'}}, \'required\': [\'x\', \'y\'], \'title\': \'VisualLocalizerOutput\', \'type\': \'object\'}, {\'properties\': {\'not_found\': {\'const\': True, \'title\': \'Not Found\', \'type\': \'boolean\'}}, \'required\': [\'not_found\'], \'title\': \'NotFound\', \'type\': \'object\'}]}\n * If the target is not visible on the screen, output {"not_found": true} instead.\n Your target is:\nKaydet düğmesine tıkla',
    ("box", "plain"): "Localize an element on the GUI image according to the provided target and output its bounding box.\n * You must output a valid JSON following the format: {'properties': {'box': {'description': 'Bounding box [x1, y1, x2, y2] as integers in [0, 1000]', 'items': {'maximum': 1000, 'minimum': 0, 'type': 'integer'}, 'maxItems': 4, 'minItems': 4, 'title': 'Box', 'type': 'array'}}, 'required': ['box'], 'title': 'VisualBoxOutput', 'type': 'object'}\n Your target is:\nKaydet düğmesine tıkla",
    ("box", "refusal"): 'Localize an element on the GUI image according to the provided target and output its bounding box.\n * You must output a valid JSON following the format: {\'anyOf\': [{\'properties\': {\'box\': {\'description\': \'Bounding box [x1, y1, x2, y2] as integers in [0, 1000]\', \'items\': {\'maximum\': 1000, \'minimum\': 0, \'type\': \'integer\'}, \'maxItems\': 4, \'minItems\': 4, \'title\': \'Box\', \'type\': \'array\'}}, \'required\': [\'box\'], \'title\': \'VisualBoxOutput\', \'type\': \'object\'}, {\'properties\': {\'not_found\': {\'const\': True, \'title\': \'Not Found\', \'type\': \'boolean\'}}, \'required\': [\'not_found\'], \'title\': \'NotFound\', \'type\': \'object\'}]}\n * If the target is not visible on the screen, output {"not_found": true} instead.\n Your target is:\nKaydet düğmesine tıkla',
    ("drag", "plain"): "Localize an element on the GUI image according to the provided target and output the drag start and end positions.\n * You must output a valid JSON following the format: {'properties': {'start': {'properties': {'x': {'description': 'X coordinate as integer in [0, 1000]', 'maximum': 1000, 'minimum': 0, 'title': 'X', 'type': 'integer'}, 'y': {'description': 'Y coordinate as integer in [0, 1000]', 'maximum': 1000, 'minimum': 0, 'title': 'Y', 'type': 'integer'}}, 'required': ['x', 'y'], 'title': 'Start', 'type': 'object'}, 'end': {'properties': {'x': {'description': 'X coordinate as integer in [0, 1000]', 'maximum': 1000, 'minimum': 0, 'title': 'X', 'type': 'integer'}, 'y': {'description': 'Y coordinate as integer in [0, 1000]', 'maximum': 1000, 'minimum': 0, 'title': 'Y', 'type': 'integer'}}, 'required': ['x', 'y'], 'title': 'End', 'type': 'object'}}, 'required': ['start', 'end'], 'title': 'VisualDragOutput', 'type': 'object'}\n Your target is:\nKaydet düğmesine tıkla",
    ("drag", "refusal"): 'Localize an element on the GUI image according to the provided target and output the drag start and end positions.\n * You must output a valid JSON following the format: {\'anyOf\': [{\'properties\': {\'start\': {\'properties\': {\'x\': {\'description\': \'X coordinate as integer in [0, 1000]\', \'maximum\': 1000, \'minimum\': 0, \'title\': \'X\', \'type\': \'integer\'}, \'y\': {\'description\': \'Y coordinate as integer in [0, 1000]\', \'maximum\': 1000, \'minimum\': 0, \'title\': \'Y\', \'type\': \'integer\'}}, \'required\': [\'x\', \'y\'], \'title\': \'Start\', \'type\': \'object\'}, \'end\': {\'properties\': {\'x\': {\'description\': \'X coordinate as integer in [0, 1000]\', \'maximum\': 1000, \'minimum\': 0, \'title\': \'X\', \'type\': \'integer\'}, \'y\': {\'description\': \'Y coordinate as integer in [0, 1000]\', \'maximum\': 1000, \'minimum\': 0, \'title\': \'Y\', \'type\': \'integer\'}}, \'required\': [\'x\', \'y\'], \'title\': \'End\', \'type\': \'object\'}}, \'required\': [\'start\', \'end\'], \'title\': \'VisualDragOutput\', \'type\': \'object\'}, {\'properties\': {\'not_found\': {\'const\': True, \'title\': \'Not Found\', \'type\': \'boolean\'}}, \'required\': [\'not_found\'], \'title\': \'NotFound\', \'type\': \'object\'}]}\n * If the target is not visible on the screen, output {"not_found": true} instead.\n Your target is:\nKaydet düğmesine tıkla',
}


def test_holo_and_deixis_prompts_are_byte_identical():
    for (task, mode), expected in EXPECTED_HOLO_PROMPTS.items():
        assert build_prompt(TARGET, mode, task) == expected


def test_adapter_selection_by_harness_model():
    # Holo and Deixis keep the current path: no adapter.
    for model_id in (
        "Hcompany/Holo-3.1-0.8B",
        "Hcompany/Holo-3.1-4B",
        "Hcompany/Holo2-8B",
        "Hcompany/Holo2-4B",
        "Hcompany/Holo2-30B-A3B",
        "eschatialabs/Deixis-0.8B",
        "/content/checkpoints/deixis",
    ):
        assert adapter_for_model(model_id) is None
    expected = {
        "Qwen/Qwen3-VL-4B-Instruct": "qwen3-vl-4b",
        "mPLUG/GUI-Owl-1.5-8B-Instruct": "gui-owl-1.5-8b",
        "mPLUG/GUI-Owl-1.5-32B-Instruct": "gui-owl-1.5-32b",
        "inclusionAI/UI-Venus-1.5-8B": "ui-venus-1.5-8b",
        "inclusionAI/UI-Venus-1.5-30B-A3B": "ui-venus-1.5-30b-a3b",
        "Salesforce/GTA1-7B": "gta1-7b",
        "InfiX-ai/InfiGUI-G1-7B": "infigui-g1-7b",
    }
    for model_id, name in expected.items():
        adapter = adapter_for_model(model_id)
        assert adapter is not None and adapter.name == name


ALL_ADAPTERS = list(baselines.ADAPTERS.values())


def test_every_adapter_prompt_carries_the_refusal_line_unchanged():
    for adapter in ALL_ADAPTERS:
        for task in ("click", "box", "drag"):
            prompt = baselines.build_prompt(adapter, TARGET, task, IMAGE)
            assert prompt.endswith("\n" + REFUSAL_LINE)
            assert prompt.count(REFUSAL_LINE) == 1


def test_every_adapter_refusal_answer_parses_as_not_found():
    for adapter in ALL_ADAPTERS:
        for task in ("click", "box", "drag"):
            assert adapter.parse('{"not_found": true}', task, IMAGE) == NOT_FOUND
            assert adapter.parse("I cannot find it. {\"not_found\": true}", task, IMAGE) == NOT_FOUND


def test_every_adapter_unparseable_answer_returns_none():
    for adapter in ALL_ADAPTERS:
        for task in ("click", "box", "drag"):
            assert adapter.parse("no coordinates here", task, IMAGE) is None


def test_qwen3vl_adapter():
    adapter = adapter_for_model("Qwen/Qwen3-VL-4B-Instruct")
    prompt = baselines.build_prompt(adapter, TARGET, "click", IMAGE)
    assert prompt.startswith(
        f"Locate {TARGET} with a point, report its point coordinates in JSON format "
        'like this: {"point_2d": [x, y], "label": "target"}.'
    )
    # Answers as in the model card's 2d_grounding cookbook (relative 0-1000).
    assert adapter.parse('[{"point_2d": [512, 340], "label": "target"}]', "click", IMAGE) == (512, 340)
    assert adapter.parse('{"point_2d": [512.4, 339.6]}', "click", IMAGE) == (512, 340)
    assert adapter.parse('[{"point_2d": [1001, 340]}]', "click", IMAGE) is None
    box_prompt = baselines.build_prompt(adapter, TARGET, "box", IMAGE)
    assert '"bbox_2d": [x1, y1, x2, y2]' in box_prompt
    assert adapter.parse('[{"bbox_2d": [100, 200, 300, 400], "label": "target"}]', "box", IMAGE) == (100, 200, 300, 400)
    drag = adapter.parse("start [100, 200] end [300, 400]", "drag", IMAGE)
    assert drag == {"start": (100, 200), "end": (300, 400)}


def test_guiowl_adapter():
    adapter = adapter_for_model("mPLUG/GUI-Owl-1.5-8B-Instruct")
    # The authors' grounding eval system prompt, verbatim (two-action computer_use).
    assert adapter.system is baselines.GUIOWL_SYSTEM
    assert "The screen's resolution is 1000x1000." in adapter.system
    assert '"name": "computer_use"' in adapter.system
    # User text is the raw instruction (their eval sends it unwrapped).
    assert adapter.user(TARGET, "click", IMAGE) == TARGET
    # tool_call JSON as produced by the model in the cookbook.
    answer = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [512, 340]}}\n</tool_call>'
    assert adapter.parse(answer, "click", IMAGE) == (512, 340)
    # Their eval parses the last (x, y) or [x, y] of the answer.
    assert adapter.parse("I would click (12, 34). (512, 340)", "click", IMAGE) == (512, 340)
    assert adapter.parse("[512, 340]", "click", IMAGE) == (512, 340)
    assert adapter.parse("(1001, 340)", "click", IMAGE) is None
    assert adapter.parse("[100, 200, 300, 400]", "box", IMAGE) == (100, 200, 300, 400)
    drag = adapter.parse("(100, 200) (300, 400)", "drag", IMAGE)
    assert drag == {"start": (100, 200), "end": (300, 400)}


def test_uivenus_adapter():
    adapter = adapter_for_model("inclusionAI/UI-Venus-1.5-8B")
    assert adapter.system is None
    prompt = baselines.build_prompt(adapter, TARGET, "click", IMAGE)
    # The report's appendix A.2 grounding prompt.
    assert prompt.startswith(
        "Output the center point of the position corresponding to the following instruction: \n"
        f"{TARGET}. \n\n"
        "The output should just be the coordinates of a point, in the format [x,y]. "
        "Additionally, if the task is infeasible (e.g., the task is not related to the image), "
        "the output should be [-1,-1]."
    )
    assert adapter.parse("[512, 340]", "click", IMAGE) == (512, 340)
    assert adapter.parse("The point is [512, 340].", "click", IMAGE) == (512, 340)
    # [-1, -1] is the model's own infeasible-task marker.
    assert adapter.parse("[-1,-1]", "click", IMAGE) == NOT_FOUND
    assert adapter.parse("[-1, -1]", "click", IMAGE) == NOT_FOUND
    assert adapter.parse("[1001, 340]", "click", IMAGE) is None
    assert adapter.parse("[100, 200, 300, 400]", "box", IMAGE) == (100, 200, 300, 400)


def test_gta1_adapter():
    adapter = adapter_for_model("Salesforce/GTA1-7B")
    # The card's system prompt, verbatim.
    assert adapter.system == (
        "You are a GUI agent. You are given a task and a screenshot of the screen. "
        "You need to perform a series of pyautogui actions to complete the task."
    )
    assert adapter.user(TARGET, "click", IMAGE) == TARGET
    # smart_resize(1080, 1920, factor 28, 3136, 12845056) = (1092, 1932).
    assert baselines._resized_wh(IMAGE, *baselines.GTA1_SPACE) == (1932, 1092)
    # Card-style answers, absolute pixels of the resized image.
    assert adapter.parse("pyautogui.click(x=966, y=546)", "click", IMAGE) == (500, 500)
    assert adapter.parse("Action: click(966, 546)", "click", IMAGE) == (500, 500)
    assert adapter.parse("pyautogui.click(x=2000, y=546)", "click", IMAGE) is None
    assert adapter.parse("no action", "click", IMAGE) is None
    assert adapter.parse("[0, 0, 966, 546]", "box", IMAGE) == (0, 0, 500, 500)
    drag = adapter.parse("[0, 0] [966, 546]", "drag", IMAGE)
    assert drag == {"start": (0, 0), "end": (500, 500)}


def test_infigui_adapter():
    adapter = adapter_for_model("InfiX-ai/InfiGUI-G1-7B")
    assert adapter.system == (
        "You FIRST think about the reasoning process as an internal monologue and then provide "
        "the final answer.\nThe reasoning process MUST BE enclosed within <think> </think> tags."
    )
    # The card's user prompt with the smart-resized resolution.
    prompt = baselines.build_prompt(adapter, TARGET, "click", IMAGE)
    assert prompt.startswith(
        "The screen's resolution is 1932x1092.\n"
        f'Locate the UI element(s) for "{TARGET}", output the coordinates using JSON format: '
        '[{"point_2d": [x, y]}, ...]'
    )
    # Card-style answer: reasoning in <think>, then the JSON list, resized pixels.
    answer = '<think>the button is at the center</think>[{"point_2d": [966, 546]}]'
    assert adapter.parse(answer, "click", IMAGE) == (500, 500)
    assert adapter.parse('[{"point_2d": [2000, 546]}]', "click", IMAGE) is None
    assert adapter.parse("[0, 0, 966, 546]", "box", IMAGE) == (0, 0, 500, 500)


def test_build_messages_hook():
    example = {"instruction": TARGET, "img_size": IMAGE}
    image_content = {"type": "image_pil", "image_pil": object()}
    # Default path: a single user message, byte-identical prompt.
    messages = build_messages(example, image_content, "refusal", "click")
    assert messages == [
        {
            "role": "user",
            "content": [
                image_content,
                {"type": "text", "text": build_prompt(TARGET, "refusal", "click")},
            ],
        }
    ]
    # Adapter path: system prompt plus the adapter user text.
    adapter = adapter_for_model("Salesforce/GTA1-7B")
    messages = build_messages(example, image_content, "refusal", "click", adapter)
    assert messages[0] == {"role": "system", "content": adapter.system}
    assert messages[1]["role"] == "user"
    assert messages[1]["content"][1]["text"] == baselines.build_prompt(
        adapter, TARGET, "click", IMAGE
    )
    # User-only adapters add no system message.
    adapter = adapter_for_model("inclusionAI/UI-Venus-1.5-8B")
    messages = build_messages(example, image_content, "plain", "click", adapter)
    assert len(messages) == 1


def click_example(item_id="c1", present=True):
    return {
        "id": item_id,
        "img_filename": f"{item_id}.png",
        "instruction": TARGET,
        "application": "app",
        "group": "items",
        "platform": "unknown",
        "ui_type": "unknown",
        "bbox": [480, 270, 960, 540] if present else None,
        "img_size": [1920, 1080],
        "target_present": present,
        "task": "click",
    }


def test_make_record_scores_adapter_answers():
    adapter = adapter_for_model("Salesforce/GTA1-7B")
    # 966, 546 in the resized 1932x1092 space is grid (500, 500), inside the box.
    record = make_record(click_example(), "pyautogui.click(x=966, y=546)", adapter=adapter)
    assert record["holo_point_0_1000"] == [500, 500]
    assert record["prediction_normalized"] == [0.5, 0.5]
    assert record["correct"] is True
    assert record["unparseable"] is False

    refused = make_record(click_example(present=False), '{"not_found": true}', adapter=adapter)
    assert refused["correct"] is True
    assert refused["not_found"] is True

    wrong = make_record(click_example(present=False), "pyautogui.click(x=966, y=546)", adapter=adapter)
    assert wrong["correct"] is False

    unparseable = make_record(click_example(), "no action", adapter=adapter)
    assert unparseable["correct"] is False
    assert unparseable["unparseable"] is True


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


def write_image(path, size=(40, 20)):
    from PIL import Image

    Image.new("RGB", size, (10, 20, 30)).save(path)
    return path


def test_main_baseline_run_uses_the_adapter(monkeypatch, tmp_path):
    image_path = write_image(tmp_path / "screen.png", size=(100, 50))
    items = [
        {
            "id": "hit",
            "image_path": str(image_path),
            "instruction": TARGET,
            "task": "click",
            "target_box": [40, 20, 60, 30],
        },
        {
            "id": "gone",
            "image_path": str(image_path),
            "instruction": "yok",
            "task": "not_found",
            "absent": True,
        },
    ]
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )
    fake_runtime(monkeypatch)
    captured = {}

    def fake_load_vllm(model, revision, schema):
        captured["schema"] = schema
        return object(), None

    def fake_generate(batch, model, params, max_pixels, prompt_mode, task, adapter=None):
        captured["adapter"] = adapter
        # smart_resize(50, 100, 28, 3136, 12845056) = (56, 112); grid (500, 500).
        answers = {
            TARGET: "pyautogui.click(x=56, y=28)",
            "yok": '{"not_found": true}',
        }
        return [answers[item["instruction"]] for item in batch]

    monkeypatch.setattr(eval_screenspot_pro, "load_vllm_model", fake_load_vllm)
    monkeypatch.setattr(eval_screenspot_pro, "generate_batch_vllm", fake_generate)
    out = tmp_path / "baseline" / "out"

    assert (
        eval_screenspot_pro.main(
            [
                "--items",
                str(items_path),
                "--model",
                "Salesforce/GTA1-7B",
                "--out",
                str(out),
            ]
        )
        == 0
    )

    assert captured["schema"] is None
    assert captured["adapter"] is adapter_for_model("Salesforce/GTA1-7B")
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["adapter"] == "gta1-7b"
    assert summary["constrained"] is False
    assert summary["accuracy_percent"] == 100.0
    records = [
        json.loads(line)
        for line in out.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_id = {record["id"]: record for record in records}
    assert by_id["hit"]["holo_point_0_1000"] == [500, 500]
    assert by_id["hit"]["correct"] is True
    assert by_id["gone"]["not_found"] is True
    assert by_id["gone"]["correct"] is True


def test_main_baseline_rejects_zoom_and_samples(monkeypatch):
    fake_runtime(monkeypatch)
    with pytest.raises(SystemExit, match="Baseline adapters"):
        eval_screenspot_pro.main(["--model", "Salesforce/GTA1-7B", "--zoom"])
    with pytest.raises(SystemExit, match="Baseline adapters"):
        eval_screenspot_pro.main(["--model", "Salesforce/GTA1-7B", "--samples", "4"])


def test_main_without_baselines_module_rejects_a_baseline_model(monkeypatch):
    # No fake_runtime here: the guard must fire before the GPU check, the pip
    # install and any model load.
    monkeypatch.setattr(eval_screenspot_pro, "baselines", None)
    for model_id in ("Salesforce/GTA1-7B", "Qwen/Qwen3-VL-4B-Instruct"):
        with pytest.raises(SystemExit, match="baselines.py"):
            eval_screenspot_pro.main(["--model", model_id])


def test_main_without_baselines_module_keeps_the_holo_path(monkeypatch, tmp_path):
    image_path = write_image(tmp_path / "screen.png", size=(100, 50))
    item = {
        "id": "hit",
        "image_path": str(image_path),
        "instruction": TARGET,
        "task": "click",
        "target_box": [40, 20, 60, 30],
    }
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    fake_runtime(monkeypatch)
    monkeypatch.setattr(eval_screenspot_pro, "baselines", None)
    captured = {}

    def fake_load_vllm(model, revision, schema):
        captured["schema"] = schema
        return object(), None

    def fake_generate(batch, model, params, max_pixels, prompt_mode, task, adapter=None):
        captured["adapter"] = adapter
        return ['{"x": 500, "y": 500}' for item in batch]

    monkeypatch.setattr(eval_screenspot_pro, "load_vllm_model", fake_load_vllm)
    monkeypatch.setattr(eval_screenspot_pro, "generate_batch_vllm", fake_generate)
    out = tmp_path / "holo" / "out"

    assert (
        eval_screenspot_pro.main(
            [
                "--items",
                str(items_path),
                "--model",
                "Hcompany/Holo-3.1-0.8B",
                "--out",
                str(out),
            ]
        )
        == 0
    )

    # The default path: constrained Holo schema, no adapter.
    assert captured["schema"] is not None
    assert captured["adapter"] is None
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["adapter"] is None
    assert summary["constrained"] is True
    assert summary["accuracy_percent"] == 100.0
