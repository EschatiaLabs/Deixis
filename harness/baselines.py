"""Prompt builders and answer parsers for the outside baseline models on DeixisBench.

Each adapter maps the harness tasks (click, box, drag; not_found items run under click) onto the
model's own documented grounding format and converts its answers to the harness 0-1000 integer
grid, so the existing scoring in eval_screenspot_pro.py applies unchanged. Every prompt ends with
the refusal line from docs/answer-format.md, unchanged, so every model has the same chance to say
not found. Models without a documented box or drag format get the shared plain-words wording
(PLAIN_BOX_REQUEST / PLAIN_DRAG_REQUEST). Sources and the selection rule: harness/README.md#outside-baseline-models.

Selected by HARNESS_MODEL through adapter_for_model(). Hcompany (Holo-3.1, Holo2) and Deixis
models return None and keep the default path in eval_screenspot_pro.py.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

NOT_FOUND = "not_found"

# docs/answer-format.md, verbatim. Appended to every adapter prompt.
REFUSAL_LINE = ' * If the target is not visible on the screen, output {"not_found": true} instead.'

# Shared wording for models with no documented box or drag format (harness/README.md#outside-baseline-models).
PLAIN_BOX_REQUEST = "Output the bounding box of the target as [x1, y1, x2, y2]."
PLAIN_DRAG_REQUEST = "Output the drag as two points: start [x1, y1] and end [x2, y2]."

TASKS = ("click", "box", "drag")


@dataclass(frozen=True)
class Adapter:
    """A baseline model's documented grounding format.

    system: static system prompt, or None for a user-only prompt.
    user: (instruction, task, image_size) -> user text, without the refusal line.
    parse: (answer, task, image_size) -> the harness internal shape for the task
        (click: (x, y) on the 0-1000 grid; box: (x1, y1, x2, y2); drag:
        {"start": (x, y), "end": (x, y)}), NOT_FOUND for a refusal, None when unparseable.
    """

    name: str
    system: str | None
    user: Callable[[str, str, Sequence[int]], str]
    parse: Callable[[str, str, Sequence[int]], Any]


def build_prompt(adapter: Adapter, instruction: str, task: str, image_size: Sequence[int]) -> str:
    """The adapter's user text with the SPEC-refusal.md line appended unchanged."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    return adapter.user(instruction, task, image_size) + "\n" + REFUSAL_LINE


# ---------------------------------------------------------------------------
# Shared parsing helpers
# ---------------------------------------------------------------------------

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_NOT_FOUND_RE = re.compile(r'"not_found"\s*:\s*true')


def _iter_json_values(text: str):
    """Yield every JSON value that starts at a '{' or '[' in the text."""
    decoder = json.JSONDecoder()
    for offset, character in enumerate(text):
        if character not in "{[":
            continue
        try:
            value, _ = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            continue
        yield value


def detect_refusal(answer: str | None) -> bool:
    """True when the answer carries the {"not_found": true} marker."""
    if not isinstance(answer, str):
        return False
    for value in _iter_json_values(answer):
        if isinstance(value, dict) and value.get("not_found") is True:
            return True
    return bool(_NOT_FOUND_RE.search(answer))


def smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """The Qwen smart_resize rule: both sides divisible by factor, total pixels in range."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _resized_wh(
    image_size: Sequence[int], factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """(resized_width, resized_height) for an image_size of [width, height]."""
    width, height = int(image_size[0]), int(image_size[1])
    resized_height, resized_width = smart_resize(height, width, factor, min_pixels, max_pixels)
    return resized_width, resized_height


def _grid_point(x: float, y: float) -> tuple[int, int] | None:
    """Validate a point already in the 0-1000 space."""
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return (round(x), round(y))


def _grid_box(box: Sequence[float]) -> tuple[int, int, int, int] | None:
    if len(box) != 4 or not all(0 <= float(edge) <= 1000 for edge in box):
        return None
    return tuple(round(float(edge)) for edge in box)


def _resized_point(
    x: float, y: float, image_size: Sequence[int], factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int] | None:
    """Convert a point in the smart-resized pixel space to the 0-1000 grid."""
    resized_width, resized_height = _resized_wh(image_size, factor, min_pixels, max_pixels)
    return _grid_point(x / resized_width * 1000.0, y / resized_height * 1000.0)


def _resized_box(
    box: Sequence[float], image_size: Sequence[int], factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int, int, int] | None:
    if len(box) != 4:
        return None
    resized_width, resized_height = _resized_wh(image_size, factor, min_pixels, max_pixels)
    return _grid_box(
        [
            box[0] / resized_width * 1000.0,
            box[1] / resized_height * 1000.0,
            box[2] / resized_width * 1000.0,
            box[3] / resized_height * 1000.0,
        ]
    )


def _plain_numbers(answer: str) -> list[float]:
    """Numbers of the answer: all bracketed groups in order, else every number in the text."""
    arrays = re.findall(r"[\[\(]([\d.,\s-]+)[\]\)]", answer)
    if arrays:
        return [float(value) for array in arrays for value in _NUMBER.findall(array)]
    return [float(value) for value in _NUMBER.findall(answer)]


def _parse_plain(
    answer: str,
    task: str,
    image_size: Sequence[int],
    space: tuple[int, int, int] | None,
) -> Any:
    """Parse a plain-words box or drag answer: the last four numbers win.

    space is None for answers already on the 0-1000 grid, else
    (factor, min_pixels, max_pixels) of the model's smart-resized pixel space.
    """
    numbers = _plain_numbers(answer)
    if len(numbers) < 4:
        return None
    x1, y1, x2, y2 = numbers[-4:]
    if space is None:
        point_start = _grid_point(x1, y1)
        point_end = _grid_point(x2, y2)
        box = _grid_box([x1, y1, x2, y2])
    else:
        factor, min_pixels, max_pixels = space
        point_start = _resized_point(x1, y1, image_size, factor, min_pixels, max_pixels)
        point_end = _resized_point(x2, y2, image_size, factor, min_pixels, max_pixels)
        box = _resized_box([x1, y1, x2, y2], image_size, factor, min_pixels, max_pixels)
    if task == "box":
        return box
    if point_start is None or point_end is None:
        return None
    return {"start": point_start, "end": point_end}


def _first_point_2d(answer: str) -> list[float] | None:
    """The first point_2d of a JSON answer like [{"point_2d": [x, y], ...}]."""
    for value in _iter_json_values(answer):
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("point_2d"), list):
                point = item["point_2d"]
                if len(point) == 2 and all(isinstance(v, (int, float)) for v in point):
                    return [float(point[0]), float(point[1])]
    return None


def _first_bbox_2d(answer: str) -> list[float] | None:
    """The first bbox_2d of a JSON answer like [{"bbox_2d": [x1, y1, x2, y2], ...}]."""
    for value in _iter_json_values(answer):
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("bbox_2d"), list):
                box = item["bbox_2d"]
                if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                    return [float(v) for v in box]
    return None


# ---------------------------------------------------------------------------
# Qwen3-VL (Qwen/Qwen3-VL-4B-Instruct): relative [0, 1000] JSON points and boxes
# Prompt: cookbooks/2d_grounding.ipynb of QwenLM/Qwen3-VL.
# ---------------------------------------------------------------------------


def _qwen3vl_user(instruction: str, task: str, image_size: Sequence[int]) -> str:
    if task == "box":
        return (
            f"Locate {instruction}, output its bbox coordinates using JSON format like this: "
            '{"bbox_2d": [x1, y1, x2, y2], "label": "target"}.'
        )
    if task == "drag":
        return f"{instruction}\n{PLAIN_DRAG_REQUEST}"
    return (
        f"Locate {instruction} with a point, report its point coordinates in JSON format "
        'like this: {"point_2d": [x, y], "label": "target"}.'
    )


def _parse_qwen3vl(answer: str, task: str, image_size: Sequence[int]) -> Any:
    if detect_refusal(answer):
        return NOT_FOUND
    if task == "click":
        point = _first_point_2d(answer)
        return _grid_point(*point) if point else None
    if task == "box":
        box = _first_bbox_2d(answer)
        return _grid_box(box) if box else None
    return _parse_plain(answer, task, image_size, None)


# ---------------------------------------------------------------------------
# GUI-Owl-1.5 (mPLUG/GUI-Owl-1.5-8B-Instruct, mPLUG/GUI-Owl-1.5-32B-Instruct):
# the authors' grounding eval (Mobile-Agent-v3.5/grounding_and_kb/
# eval_grounding_benchmarks.py) uses a two-action computer_use system prompt with
# "The screen's resolution is 1000x1000" and parses the last (x, y) or [x, y].
# ---------------------------------------------------------------------------

GUIOWL_SYSTEM = '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\n* The screen\'s resolution is 1000x1000.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don\'t click boxes on their edges unless asked.\n* don\'t use any other computer use tool like type, key, scroll, left_click_drag and so on.\n* you can only use the left_click and mouse_move action to interact with the computer. if you can\'t find the element, you should terminate the task and report the failure.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\n* `left_click`: Click the left mouse button with coordinate (x, y) pixel coordinate on the screen.", "enum": ["mouse_move", "left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=mouse_move` and `action=left_click`.", "type": "array"}}, "required": ["action"], "type": "object"}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>\n'


_GUIOWL_PAREN = re.compile(r"\((\d+),\s*(\d+)\)")
_GUIOWL_BRACKET = re.compile(r"\[(\d+), (\d+)\]")


def _guiowl_user(instruction: str, task: str, image_size: Sequence[int]) -> str:
    if task == "box":
        return f"{instruction}\n{PLAIN_BOX_REQUEST}"
    if task == "drag":
        return f"{instruction}\n{PLAIN_DRAG_REQUEST}"
    return instruction


def _parse_guiowl(answer: str, task: str, image_size: Sequence[int]) -> Any:
    if detect_refusal(answer):
        return NOT_FOUND
    if task in ("box", "drag"):
        return _parse_plain(answer, task, image_size, None)
    for value in _iter_json_values(answer):
        if isinstance(value, dict) and isinstance(value.get("arguments"), dict):
            coordinate = value["arguments"].get("coordinate")
            if (
                isinstance(coordinate, list)
                and len(coordinate) == 2
                and all(isinstance(v, (int, float)) for v in coordinate)
            ):
                return _grid_point(float(coordinate[0]), float(coordinate[1]))
    matches = _GUIOWL_PAREN.findall(answer) or _GUIOWL_BRACKET.findall(answer)
    if not matches:
        return None
    x, y = matches[-1]
    return _grid_point(float(x), float(y))


# ---------------------------------------------------------------------------
# UI-Venus-1.5 (inclusionAI/UI-Venus-1.5-8B, inclusionAI/UI-Venus-1.5-30B-A3B):
# the report's appendix A.2 grounding prompt, user-only, point in [0, 1000],
# [-1, -1] is the model's own infeasible-task marker.
# ---------------------------------------------------------------------------


def _uivenus_user(instruction: str, task: str, image_size: Sequence[int]) -> str:
    if task == "box":
        return f"{instruction}\n{PLAIN_BOX_REQUEST}"
    if task == "drag":
        return f"{instruction}\n{PLAIN_DRAG_REQUEST}"
    return (
        "Output the center point of the position corresponding to the following instruction: \n"
        f"{instruction}. \n\n"
        "The output should just be the coordinates of a point, in the format [x,y]. "
        "Additionally, if the task is infeasible (e.g., the task is not related to the image), "
        "the output should be [-1,-1]."
    )


def _parse_uivenus(answer: str, task: str, image_size: Sequence[int]) -> Any:
    if detect_refusal(answer):
        return NOT_FOUND
    numbers = _plain_numbers(answer)
    if task == "click":
        if len(numbers) < 2:
            return None
        x, y = numbers[-2:]
        if x == -1 and y == -1:
            return NOT_FOUND
        return _grid_point(x, y)
    if numbers[-4:] == [-1.0, -1.0, -1.0, -1.0] or numbers[-2:] == [-1.0, -1.0]:
        return NOT_FOUND
    return _parse_plain(answer, task, image_size, None)


# ---------------------------------------------------------------------------
# GTA1-7B (Salesforce/GTA1-7B): card-documented pyautogui system prompt and
# click(x=..., y=...) answers in absolute pixels of the smart-resized image
# (factor 28, min_pixels 3136, max_pixels 12845056 per its preprocessor_config.json).
# ---------------------------------------------------------------------------

GTA1_SYSTEM = (
    "You are a GUI agent. You are given a task and a screenshot of the screen. "
    "You need to perform a series of pyautogui actions to complete the task."
)

GTA1_SPACE = (28, 3136, 12845056)
_GTA1_CLICK_NAMED = re.compile(r"click\s*\(\s*x\s*=\s*(\d+)\s*,\s*y\s*=\s*(\d+)\s*\)", re.IGNORECASE)
_GTA1_CLICK_BARE = re.compile(r"click\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", re.IGNORECASE)


def _gta1_user(instruction: str, task: str, image_size: Sequence[int]) -> str:
    if task == "box":
        return f"{instruction}\n{PLAIN_BOX_REQUEST}"
    if task == "drag":
        return f"{instruction}\n{PLAIN_DRAG_REQUEST}"
    return instruction


def _parse_gta1(answer: str, task: str, image_size: Sequence[int]) -> Any:
    if detect_refusal(answer):
        return NOT_FOUND
    if task in ("box", "drag"):
        return _parse_plain(answer, task, image_size, GTA1_SPACE)
    if "click" not in answer.lower():
        return None
    for regex in (_GTA1_CLICK_NAMED, _GTA1_CLICK_BARE):
        match = regex.search(answer)
        if match:
            return _resized_point(
                float(match.group(1)), float(match.group(2)), image_size, *GTA1_SPACE
            )
    return None


# ---------------------------------------------------------------------------
# InfiGUI-G1-7B (InfiX-ai/InfiGUI-G1-7B): card-documented think-then-answer prompt
# with the resized resolution in the user text and [{"point_2d": [x, y]}] answers
# in that resized space (factor 28, min_pixels 3136, max_pixels 12845056 per its
# preprocessor_config.json).
# ---------------------------------------------------------------------------

INFIGUI_SYSTEM = (
    "You FIRST think about the reasoning process as an internal monologue and then provide the "
    "final answer.\nThe reasoning process MUST BE enclosed within <think> </think> tags."
)

INFIGUI_SPACE = (28, 3136, 12845056)


def _infigui_user(instruction: str, task: str, image_size: Sequence[int]) -> str:
    resized_width, resized_height = _resized_wh(image_size, *INFIGUI_SPACE)
    resolution = f"The screen's resolution is {resized_width}x{resized_height}.\n"
    if task == "box":
        return f"{resolution}{instruction}\n{PLAIN_BOX_REQUEST}"
    if task == "drag":
        return f"{resolution}{instruction}\n{PLAIN_DRAG_REQUEST}"
    return (
        f'{resolution}Locate the UI element(s) for "{instruction}", output the coordinates using '
        'JSON format: [{"point_2d": [x, y]}, ...]'
    )


def _parse_infigui(answer: str, task: str, image_size: Sequence[int]) -> Any:
    if detect_refusal(answer):
        return NOT_FOUND
    if "</think>" in answer:
        answer = answer.split("</think>")[-1]
    if task in ("box", "drag"):
        return _parse_plain(answer, task, image_size, INFIGUI_SPACE)
    point = _first_point_2d(answer)
    if point is None:
        return None
    return _resized_point(point[0], point[1], image_size, *INFIGUI_SPACE)


# ---------------------------------------------------------------------------
# Registry, keyed by the pinned HF id (HARNESS_MODEL). Hcompany/Holo2-8B is
# intentionally absent: its documented contract is the harness's own prompt and
# JSON point format, so it keeps the default path (harness/README.md#outside-baseline-models).
# ---------------------------------------------------------------------------

ADAPTERS = {
    "Qwen/Qwen3-VL-4B-Instruct": Adapter(
        "qwen3-vl-4b", None, _qwen3vl_user, _parse_qwen3vl
    ),
    "mPLUG/GUI-Owl-1.5-8B-Instruct": Adapter(
        "gui-owl-1.5-8b", GUIOWL_SYSTEM, _guiowl_user, _parse_guiowl
    ),
    "mPLUG/GUI-Owl-1.5-32B-Instruct": Adapter(
        "gui-owl-1.5-32b", GUIOWL_SYSTEM, _guiowl_user, _parse_guiowl
    ),
    "inclusionAI/UI-Venus-1.5-8B": Adapter(
        "ui-venus-1.5-8b", None, _uivenus_user, _parse_uivenus
    ),
    "inclusionAI/UI-Venus-1.5-30B-A3B": Adapter(
        "ui-venus-1.5-30b-a3b", None, _uivenus_user, _parse_uivenus
    ),
    "Salesforce/GTA1-7B": Adapter("gta1-7b", GTA1_SYSTEM, _gta1_user, _parse_gta1),
    "InfiX-ai/InfiGUI-G1-7B": Adapter(
        "infigui-g1-7b", INFIGUI_SYSTEM, _infigui_user, _parse_infigui
    ),
}


def adapter_for_model(model_id: str) -> Adapter | None:
    """The adapter for a baseline HF id, or None for Holo/Deixis (default path)."""
    return ADAPTERS.get(model_id)
