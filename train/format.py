"""Prompt and answer formatting, identical to the eval harness.

The prompt text is imported from harness/eval_screenspot_pro.py (loaded by
file path so the harness directory stays untouched). The message shape mirrors
harness generate_batch: one user turn, image first, then the text, no system
message, chat template applied with enable_thinking=False. A model trained on
another format scores worse, so any change here must keep the identity tests
in train/tests/test_format.py green.

Two prompt modes (docs/answer-format.md): plain is the harness prompt, refusal
adds the not_found option. A negative record from data/negatives (negative_kind
set) is answered with {"not_found": true}.

The answer task comes from the record's action (docs/answer-format.md): "box"
answers {"box": [X1, Y1, X2, Y2]} and "drag" answers {"start": ..., "end": ...}
on the 0-1000 grid; anything else stays a click. Box and drag prompts are the
harness build_prompt leads for those tasks; the click prompt is byte-identical
to earlier runs.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_HARNESS_PATH = REPO_ROOT / "harness" / "eval_screenspot_pro.py"


def _load_harness() -> Any:
    spec = importlib.util.spec_from_file_location("deixis_harness_eval", _HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the eval harness from {_HARNESS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = _load_harness()
build_prompt = harness.build_prompt
PROMPT_MODES = ("plain", "refusal")

# Spec: docs/answer-format.md. Move both to harness/eval_screenspot_pro.py
# (build_prompt with prompt_mode) once lane/evals lands, and import them from there.
REFUSAL_SCHEMA = {
    "anyOf": [
        harness.GROUNDING_SCHEMA,
        {
            "properties": {"not_found": {"const": True, "title": "Not Found", "type": "boolean"}},
            "required": ["not_found"],
            "title": "NotFound",
            "type": "object",
        },
    ]
}
REFUSAL_LINE = ' * If the target is not visible on the screen, output {"not_found": true} instead.\n'
NOT_FOUND_ANSWER = json.dumps({"not_found": True})

# The harness calls processor.apply_chat_template(..., enable_thinking=False).
# TRL passes per-example chat_template_kwargs through to the same call.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def build_refusal_prompt(target: str) -> str:
    """The harness prompt with REFUSAL_SCHEMA in place of GROUNDING_SCHEMA and one extra line."""
    format_line = f" * You must output a valid JSON following the format: {harness.GROUNDING_SCHEMA}\n"
    plain = build_prompt(target)
    if plain.count(format_line) != 1:
        raise RuntimeError("the harness prompt changed: the refusal prompt must be rebuilt with it")
    schema_line = f" * You must output a valid JSON following the format: {REFUSAL_SCHEMA}\n"
    return plain.replace(format_line, schema_line + REFUSAL_LINE)


def prompt_text(instruction: str, prompt_mode: str = "plain", task: str = "click") -> str:
    if prompt_mode == "plain":
        return build_prompt(instruction, task=task)
    if prompt_mode == "refusal":
        if task == "click":
            return build_refusal_prompt(instruction)
        return build_prompt(instruction, prompt_mode, task)
    raise ValueError(f"unknown prompt mode {prompt_mode!r}")


def record_task(record: dict[str, Any]) -> str:
    """The answer task of a record (docs/answer-format.md): its action when that
    is box or drag, else click."""
    action = record.get("action")
    return action if action in ("box", "drag") else "click"


def target_point(record: dict[str, Any]) -> tuple[float, float] | None:
    """Pixel-space click supervision point: box centre for box records, the
    point itself for point records."""
    bbox = record.get("bbox_xyxy")
    if bbox:
        x1, y1, x2, y2 = (float(value) for value in bbox)
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    point = record.get("point")
    if point:
        return float(point[0]), float(point[1])
    return None


def point_to_grid(x: float, y: float, width: float, height: float) -> tuple[int, int]:
    """Convert pixel coordinates to Holo's integer [0, 1000] grid."""
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    gx = min(1000, max(0, round(1000.0 * x / width)))
    gy = min(1000, max(0, round(1000.0 * y / height)))
    return int(gx), int(gy)


def is_negative(record: dict[str, Any]) -> bool:
    """A data/negatives record: its target is absent and the answer is not_found."""
    return bool(record.get("negative_kind"))


def build_answer(record: dict[str, Any]) -> str | None:
    """The assistant target on the 0-1000 grid, picked by the record's action
    (docs/answer-format.md): {"box": [...]}, {"start": ..., "end": ...}, the
    harness {"x", "y"} click JSON, or {"not_found": true} for negatives."""
    if is_negative(record):
        return NOT_FOUND_ANSWER
    task = record_task(record)
    if task == "box":
        bbox = record.get("bbox_xyxy")
        if not bbox:
            return None
        width, height = (float(value) for value in record["image_wh"])
        x1, y1 = point_to_grid(float(bbox[0]), float(bbox[1]), width, height)
        x2, y2 = point_to_grid(float(bbox[2]), float(bbox[3]), width, height)
        return json.dumps({"box": [x1, y1, x2, y2]})
    if task == "drag":
        start, end = record.get("drag_start"), record.get("drag_end")
        if not start or not end:
            return None
        width, height = (float(value) for value in record["image_wh"])
        sx, sy = point_to_grid(float(start[0]), float(start[1]), width, height)
        ex, ey = point_to_grid(float(end[0]), float(end[1]), width, height)
        return json.dumps({"start": {"x": sx, "y": sy}, "end": {"x": ex, "y": ey}})
    point = target_point(record)
    if point is None:
        return None
    width, height = (float(value) for value in record["image_wh"])
    gx, gy = point_to_grid(point[0], point[1], width, height)
    return json.dumps({"x": gx, "y": gy})


def build_messages(
    instruction: str, prompt_mode: str = "plain", task: str = "click"
) -> list[dict[str, Any]]:
    # Same shape as harness generate_batch: a single user turn with the image
    # first and the prompt text second. TRL fills the image placeholder from
    # the example's "images" entry, so no URL is attached here.
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text(instruction, prompt_mode, task)},
            ],
        }
    ]


def build_example(record: dict[str, Any], image: Any, prompt_mode: str = "plain") -> dict[str, Any] | None:
    """One TRL prompt-completion vision example, or None for targetless records."""
    answer = build_answer(record)
    if answer is None:
        return None
    return {
        "prompt": build_messages(record["instruction"], prompt_mode, record_task(record)),
        "completion": [{"role": "assistant", "content": answer}],
        "images": [image],
        "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
    }


def image_token_count(image_processor: Any, width: float, height: float) -> int:
    """Vision tokens the processor emits for one image, from its own grid math.

    get_number_of_image_patches returns grid_h * grid_w for the (height, width)
    input after smart_resize; the spatial merge folds merge_size**2 patches
    into one placeholder token in input_ids. No pixels are loaded.
    """
    patches = image_processor.get_number_of_image_patches(int(height), int(width))
    merge = image_processor.merge_size
    return patches // (merge * merge)


def rendered_length(processor: Any, record: dict[str, Any], prompt_mode: str = "plain") -> int:
    """Token count of the collator-rendered sample, measured without pixels.

    Text side: the chat-templated prompt+completion (the same render TRL's
    data_utils.apply_chat_template produces) tokenized with add_special_tokens=False,
    matching the collator. The one image block in build_messages contributes a
    single placeholder token there; the collator expands it to the grid token
    count from the stored image_wh, so that placeholder is swapped for the real
    count here.
    """
    answer = build_answer(record)
    if answer is None:
        raise ValueError(f"record {record.get('id')} has no click target")
    messages = build_messages(record["instruction"], prompt_mode, record_task(record)) + [
        {"role": "assistant", "content": answer}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, **CHAT_TEMPLATE_KWARGS)
    text_ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"]
    width, height = record["image_wh"]
    return len(text_ids) - 1 + image_token_count(processor.image_processor, width, height)


def apply_max_pixels(processor: Any, max_pixels: int | None) -> None:
    """HARNESS_MAX_PIXELS semantics: cap size.longest_edge of the image processor.

    Mirrors harness load_model: the Qwen2VL image processor maps max_pixels to
    size.longest_edge, and values below shortest_edge are rejected.
    """
    if max_pixels is None:
        return
    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", None)
    try:
        limits = dict(size)
    except (TypeError, ValueError):
        raise RuntimeError(
            "This processor does not expose Qwen-style image size limits; "
            "drop --max-pixels."
        ) from None
    minimum_pixels = limits.get("shortest_edge", 0)
    if max_pixels < minimum_pixels:
        raise ValueError(f"--max-pixels must be at least {minimum_pixels} for this processor.")
    limits["longest_edge"] = max_pixels
    image_processor.size = limits
