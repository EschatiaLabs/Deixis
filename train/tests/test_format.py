"""Format identity with the eval harness, answer construction, max_pixels."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest

from train import format as fmt
from train import sft


class FakeIds:
    shape = (1, 7)


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeOut:
    def __getitem__(self, key):
        return object()


class FakeProcessor:
    """Captures the apply_chat_template call the harness makes."""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversations, **kwargs):
        self.calls.append((conversations, kwargs))
        return FakeBatch(input_ids=FakeIds())

    def decode(self, ids, skip_special_tokens=True):
        return '{"x": 500, "y": 400}'


class FakeModel:
    device = "cpu"

    def generate(self, **kwargs):
        return FakeOut()


FAKE_TORCH = SimpleNamespace(inference_mode=contextlib.nullcontext)


def harness_render(instruction: str, monkeypatch):
    monkeypatch.setattr(fmt.harness, "load_dataset_image", lambda example: "/tmp/img.png")
    processor = FakeProcessor()
    example = {"id": "1", "img_filename": "x.png", "instruction": instruction}
    answers = fmt.harness.generate_batch([example], processor, FakeModel(), FAKE_TORCH)
    assert answers == ['{"x": 500, "y": 400}']
    assert len(processor.calls) == 1
    return processor.calls[0]


def box_record():
    return {
        "id": "r1",
        "source": "os_atlas",
        "image_sha": "ab" * 32,
        "image_wh": [1000, 800],
        "instruction": "Click Save",
        "bbox_xyxy": [100.0, 200.0, 300.0, 400.0],
        "point": None,
        "drag_start": None,
        "drag_end": None,
        "action": "click",
        "app": "gimp",
        "platform": "ubuntu",
        "lang": "en",
    }


def test_prompt_matches_harness(monkeypatch):
    instruction = "Click the Save button"
    conversations, kwargs = harness_render(instruction, monkeypatch)

    # Harness template call: generation prompt, thinking disabled.
    assert kwargs["add_generation_prompt"] is True
    assert kwargs["enable_thinking"] is False
    assert fmt.CHAT_TEMPLATE_KWARGS == {"enable_thinking": False}

    (harness_message,) = conversations[0]
    ours = fmt.build_messages(instruction)
    assert [m["role"] for m in ours] == [m["role"] for m in conversations[0]] == ["user"]

    harness_content = harness_message["content"]
    our_content = ours[0]["content"]
    # Same parts in the same order: image first, prompt text second. The
    # harness attaches a URL; TRL fills the placeholder from "images".
    assert [part["type"] for part in our_content] == [part["type"] for part in harness_content] == [
        "image",
        "text",
    ]
    assert our_content[1] == harness_content[1]
    assert our_content[1]["text"] == fmt.build_prompt(instruction)
    assert fmt.build_prompt is fmt.harness.build_prompt


def test_box_target_is_centre_and_hits_box():
    record = box_record()
    answer = fmt.build_answer(record)
    assert answer == '{"x": 200, "y": 375}'  # centre (200, 300) on a 1000x800 image
    point = fmt.harness.parse_answer(answer)
    assert point == (200, 375)
    normalized = fmt.harness.holo_point_to_normalized(point)
    assert fmt.harness.hit_test(normalized, record["bbox_xyxy"], record["image_wh"])


def test_point_target_passthrough():
    record = box_record()
    record["bbox_xyxy"] = None
    record["point"] = [50.0, 40.0]
    assert fmt.build_answer(record) == '{"x": 50, "y": 50}'


def test_grid_clamps_to_0_1000():
    assert fmt.point_to_grid(-5.0, 2000.0, 100.0, 100.0) == (0, 1000)


def test_targetless_records_are_skipped():
    record = box_record()
    record["bbox_xyxy"] = None
    record["drag_start"] = [1.0, 2.0]
    record["drag_end"] = [3.0, 4.0]
    assert fmt.build_answer(record) is None
    assert fmt.build_example(record, image=object()) is None


def test_build_example_shape():
    example = fmt.build_example(box_record(), image="PIL")
    assert example["images"] == ["PIL"]
    assert example["chat_template_kwargs"] == {"enable_thinking": False}
    assert example["completion"] == [{"role": "assistant", "content": '{"x": 200, "y": 375}'}]
    assert example["prompt"] == fmt.build_messages("Click Save")


def negative_record():
    """A data/negatives record: no geometry, negative_kind set."""
    record = box_record()
    record.update(
        source="negatives",
        bbox_xyxy=None,
        negative_kind="erased",
        source_record_id="r1",
    )
    return record


def test_negative_answer_is_not_found():
    answer = fmt.build_answer(negative_record())
    assert answer == '{"not_found": true}'
    assert json.loads(answer) == {"not_found": True}
    example = fmt.build_example(negative_record(), image="PIL")
    assert example["completion"] == [{"role": "assistant", "content": '{"not_found": true}'}]


# docs/answer-format.md, written out as the spec states it.
SPEC_REFUSAL_SCHEMA = {
    "anyOf": [
        fmt.harness.GROUNDING_SCHEMA,
        {
            "properties": {"not_found": {"const": True, "title": "Not Found", "type": "boolean"}},
            "required": ["not_found"],
            "title": "NotFound",
            "type": "object",
        },
    ]
}
SPEC_REFUSAL_LINE = ' * If the target is not visible on the screen, output {"not_found": true} instead.'


def test_refusal_prompt_matches_the_spec():
    target = "Click the Save button"
    assert fmt.REFUSAL_SCHEMA == SPEC_REFUSAL_SCHEMA
    head = "Localize an element on the GUI image according to the provided target and output a click position.\n"
    tail = f" Your target is:\n{target}"
    # plain: the schema in the format line, nothing else.
    assert fmt.build_prompt(target) == (
        head + f" * You must output a valid JSON following the format: {fmt.harness.GROUNDING_SCHEMA}\n" + tail
    )
    # refusal: REFUSAL_SCHEMA in its place, then one extra line after the format line.
    refusal = (
        head
        + f" * You must output a valid JSON following the format: {SPEC_REFUSAL_SCHEMA}\n"
        + SPEC_REFUSAL_LINE
        + "\n"
        + tail
    )
    assert fmt.build_refusal_prompt(target) == refusal
    text = fmt.build_messages(target, prompt_mode="refusal")[0]["content"][1]["text"]
    assert text == refusal
    assert text.splitlines()[2] == SPEC_REFUSAL_LINE
    with pytest.raises(ValueError):
        fmt.build_messages(target, prompt_mode="other")


def test_default_prompt_mode_is_plain_and_unchanged():
    target = "Click the Save button"
    plain = fmt.build_messages(target)
    assert plain == fmt.build_messages(target, prompt_mode="plain")
    assert plain[0]["content"][1]["text"] == fmt.harness.build_prompt(target)
    assert SPEC_REFUSAL_LINE not in plain[0]["content"][1]["text"]
    assert fmt.build_example(box_record(), image="PIL") == fmt.build_example(box_record(), image="PIL", prompt_mode="plain")
    args = sft.parse_args(["--mix", "unused.yaml", "--ckpt-repo", "some/repo"])
    assert args.prompt_mode == "plain"
    assert sft.parse_args(["--mix", "m", "--ckpt-repo", "r", "--prompt-mode", "refusal"]).prompt_mode == "refusal"
    with pytest.raises(SystemExit):
        sft.parse_args(["--mix", "m", "--ckpt-repo", "r", "--prompt-mode", "other"])


def task_record(action, **overrides):
    record = box_record()
    record["action"] = action
    record.update(overrides)
    return record


def test_task_comes_from_the_action():
    assert fmt.record_task(box_record()) == "click"
    assert fmt.record_task(task_record("box")) == "box"
    assert fmt.record_task(task_record("drag")) == "drag"
    assert fmt.record_task(task_record("hover")) == "click"
    record = box_record()
    del record["action"]
    assert fmt.record_task(record) == "click"


def test_box_answer_is_the_grid_box():
    # bbox [100, 200, 300, 400] px on a 1000x800 image.
    record = task_record("box")
    answer = fmt.build_answer(record)
    assert answer == '{"box": [100, 250, 300, 500]}'
    example = fmt.build_example(record, image="PIL")
    assert example["completion"] == [{"role": "assistant", "content": answer}]
    assert example["prompt"][0]["content"][1]["text"] == fmt.prompt_text(
        record["instruction"], task="box"
    )


def test_drag_answer_is_start_and_end():
    record = task_record(
        "drag", bbox_xyxy=None, drag_start=[100.0, 200.0], drag_end=[300.0, 400.0]
    )
    answer = fmt.build_answer(record)
    assert answer == '{"start": {"x": 100, "y": 250}, "end": {"x": 300, "y": 500}}'
    example = fmt.build_example(record, image="PIL")
    assert example["completion"] == [{"role": "assistant", "content": answer}]


def test_box_and_drag_prompts_are_one_english_line():
    target = "Kaydet düğmesine tıkla"  # the instruction may be non-English
    for task in ("box", "drag"):
        lead = fmt.harness.TASK_LEADS[task]
        assert lead.isascii() and "\n" not in lead
        text = fmt.prompt_text(target, task=task)
        assert text == fmt.harness.build_prompt(target, task=task)
        assert text.splitlines()[0] == lead
        assert text.endswith(f" Your target is:\n{target}")
    assert str(fmt.harness.BOX_SCHEMA) in fmt.prompt_text(target, task="box")
    assert str(fmt.harness.DRAG_SCHEMA) in fmt.prompt_text(target, task="drag")
    # The refusal mode offers not_found on every task (docs/answer-format.md).
    for task in ("box", "drag"):
        refusal = fmt.prompt_text(target, prompt_mode="refusal", task=task)
        assert SPEC_REFUSAL_LINE in refusal
        assert str(fmt.harness.TASK_REFUSAL_SCHEMAS[task]) in refusal
    with pytest.raises(ValueError):
        fmt.prompt_text(target, task="other")


def test_negative_keeps_not_found_on_any_action():
    for action in ("box", "drag"):
        record = negative_record()
        record["action"] = action
        assert fmt.build_answer(record) == '{"not_found": true}'


def test_box_drag_records_without_geometry_are_skipped():
    assert fmt.build_answer(task_record("box", bbox_xyxy=None)) is None
    record = task_record("drag", bbox_xyxy=None, drag_start=[1.0, 2.0], drag_end=None)
    assert fmt.build_answer(record) is None
    assert fmt.build_example(record, image=object()) is None


def test_click_path_stays_byte_identical():
    record = box_record()
    assert fmt.record_task(record) == "click"
    assert fmt.build_answer(record) == '{"x": 200, "y": 375}'
    target = "Click the Save button"
    assert fmt.prompt_text(target) == fmt.harness.build_prompt(target)
    assert fmt.prompt_text(target, task="click") == fmt.build_prompt(target)
    assert fmt.build_messages(target) == fmt.build_messages(target, task="click")
    assert fmt.build_example(record, image="PIL") == fmt.build_example(
        record, image="PIL", prompt_mode="plain"
    )


class FakeImageProcessor:
    def __init__(self):
        self.size = {"shortest_edge": 3136, "longest_edge": 12_845_056}


def test_apply_max_pixels_mirrors_harness():
    processor = SimpleNamespace(image_processor=FakeImageProcessor())
    fmt.apply_max_pixels(processor, 1_003_520)
    assert processor.image_processor.size == {"shortest_edge": 3136, "longest_edge": 1_003_520}
    with pytest.raises(ValueError):
        fmt.apply_max_pixels(processor, 100)
    fmt.apply_max_pixels(processor, None)  # no-op
    with pytest.raises(RuntimeError):
        fmt.apply_max_pixels(SimpleNamespace(image_processor=SimpleNamespace(size=None)), 1000)
