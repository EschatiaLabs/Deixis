"""Score a Holo model on ScreenSpot-Pro, OSWorld-G, or VenusBench-GD."""

from __future__ import annotations

import argparse
import base64
import importlib
import importlib.metadata
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

try:
    import baselines
except ImportError:
    # Single-file Colab uploads of this script run the Holo path only.
    baselines = None


def is_holo_or_deixis(model_ref: str) -> bool:
    """True for the models that keep the default prompt path without an adapter.

    baselines.adapter_for_model applies the same rule through its table: only
    baseline models get an adapter. When baselines.py is missing the table is
    unavailable, so the family name in the model reference decides.
    """
    name = model_ref.lower()
    return "holo" in name or "deixis" in name


DEFAULT_MODEL = "Hcompany/Holo-3.1-0.8B"
DEFAULT_REVISION = "72da4c53b351eb60e10a7022279019633c479292"
DATASET_ID = "likaixin/ScreenSpot-Pro"
DATASET_REVISION = "210e78d3844251110bff86c95835ebd37a6930fa"
BENCHMARKS = ("screenspot_pro", "osworld_g", "venusbench_gd")
DEFAULT_BENCHMARK = "screenspot_pro"
BENCHMARK_LABELS = {
    "screenspot_pro": "SCREENSPOT_PRO",
    "osworld_g": "OSWORLD_G",
    "venusbench_gd": "VENUSBENCH_GD",
}
BENCHMARK_NAMES = {
    "screenspot_pro": "ScreenSpot-Pro",
    "osworld_g": "OSWorld-G",
    "venusbench_gd": "VenusBench-GD",
}
# OSWorld-G: the HF parquet holds the 510 present-target rows with embedded
# images; the 54 refusal rows, the polygon outlines, the refined instructions
# and the official bucket classification live only in the xlang-ai/OSWorld-G
# GitHub repo, pinned to a commit.
OSWORLD_G_DATASET_ID = "MMInstruction/OSWorld-G"
OSWORLD_G_REVISION = "e387cfda6fbc69a98034decb2f6f52552883d3cc"
OSWORLD_G_REPO_REVISION = "daa6bd8e0e629f0917ad2984df930bf0bd967540"
# The standard OSWorld-G protocol: original instructions and the official hit
# rule (point in polygon for polygon rows). The refined instructions and the
# bounding-box rule for polygon rows stay available as variants.
OSWORLD_G_INSTRUCTION_MODES = ("original", "refined")
DEFAULT_OSWORLD_G_INSTRUCTIONS = "original"
OSWORLD_G_HIT_RULES = ("polygon", "bbox")
DEFAULT_OSWORLD_G_HIT = "polygon"
VENUSBENCH_DATASET_ID = "inclusionAI/VenusBench-GD"
VENUSBENCH_REVISION = "7e5714566f912203c9989b06ef4c08bdf913e3fa"
VENUSBENCH_CATEGORIES = (
    "element_grounding",
    "functional_grounding",
    "reason_grounding",
    "refusal_grounding",
    "spatial_grounding",
    "visual_grounding",
)
PROMPT_MODES = ("plain", "refusal")
DEFAULT_PROMPT_MODE = "plain"
NOT_FOUND = "not_found"
BENCHMARK_SOURCES = {
    "screenspot_pro": {
        "dataset_repo": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "split": "author annotations, English instruction, positive targets",
    },
    "osworld_g": {
        "dataset_repo": OSWORLD_G_DATASET_ID,
        "dataset_revision": OSWORLD_G_REVISION,
        "split": (
            "test split, English instructions (original by default, refined "
            "behind --osworld-g-instructions), box_type refusal items scored as "
            "absent targets; refusal rows, polygon outlines and bucket "
            f"classification from xlang-ai/OSWorld-G@{OSWORLD_G_REPO_REVISION}"
        ),
    },
    "venusbench_gd": {
        "dataset_repo": VENUSBENCH_DATASET_ID,
        "dataset_revision": VENUSBENCH_REVISION,
        "split": (
            "instruction/*.json categories, English instructions, "
            "refusal_grounding scored as absent targets"
        ),
    },
}
ENGINES = ("vllm", "transformers")
DEFAULT_ENGINE = "vllm"
DEFAULT_TEMPERATURE = 0.7
SAMPLE_TOP_P = 0.95
DEFAULT_VOTE_WIDTH_FRACTION = 0.02

# The version pins keep the Colab runtime reproducible. PyTorch is supplied by
# the Colab GPU image so pip does not replace its CUDA build. pyarrow reads the
# OSWorld-G parquet.
RUNTIME_REQUIREMENTS = (
    "transformers==5.26.0",
    "flash-linear-attention==0.6.1",
    "pyarrow>=14.0",
)
VLLM_REQUIREMENTS = ("vllm>=0.34", "nvidia-cutlass-dsl[cu13]==4.8.0", "pyarrow>=14.0")

# Prompt text and schema follow H Company's Python example, lines 26-45:
# https://hub.hcompany.ai/models-api/element-localization.md
# Holo's normalized coordinate contract is documented at lines 58-65:
# https://hub.hcompany.ai/models-api/build-an-agent/core-concepts.md
GROUNDING_SCHEMA = {
    "properties": {
        "x": {
            "description": "X coordinate as integer in [0, 1000]",
            "maximum": 1000,
            "minimum": 0,
            "title": "X",
            "type": "integer",
        },
        "y": {
            "description": "Y coordinate as integer in [0, 1000]",
            "maximum": 1000,
            "minimum": 0,
            "title": "Y",
            "type": "integer",
        },
    },
    "required": ["x", "y"],
    "title": "VisualLocalizerOutput",
    "type": "object",
}

# docs/answer-format.md: the refusal mode offers {"not_found": true} as an
# alternative answer for targets that are not visible on the screen.
NOT_FOUND_SCHEMA = {
    "properties": {
        "not_found": {"const": True, "title": "Not Found", "type": "boolean"}
    },
    "required": ["not_found"],
    "title": "NotFound",
    "type": "object",
}
REFUSAL_SCHEMA = {"anyOf": [GROUNDING_SCHEMA, NOT_FOUND_SCHEMA]}

# docs/answer-format.md: box and drag answers on the same 0..1000 grid.
BOX_SCHEMA = {
    "properties": {
        "box": {
            "description": "Bounding box [x1, y1, x2, y2] as integers in [0, 1000]",
            "items": {"maximum": 1000, "minimum": 0, "type": "integer"},
            "maxItems": 4,
            "minItems": 4,
            "title": "Box",
            "type": "array",
        }
    },
    "required": ["box"],
    "title": "VisualBoxOutput",
    "type": "object",
}
DRAG_SCHEMA = {
    "properties": {
        "start": {**GROUNDING_SCHEMA, "title": "Start"},
        "end": {**GROUNDING_SCHEMA, "title": "End"},
    },
    "required": ["start", "end"],
    "title": "VisualDragOutput",
    "type": "object",
}
BOX_REFUSAL_SCHEMA = {"anyOf": [BOX_SCHEMA, NOT_FOUND_SCHEMA]}
DRAG_REFUSAL_SCHEMA = {"anyOf": [DRAG_SCHEMA, NOT_FOUND_SCHEMA]}

TASKS = ("click", "box", "drag")
DEFAULT_TASK = "click"
TASK_SCHEMAS = {"click": GROUNDING_SCHEMA, "box": BOX_SCHEMA, "drag": DRAG_SCHEMA}
TASK_REFUSAL_SCHEMAS = {
    "click": REFUSAL_SCHEMA,
    "box": BOX_REFUSAL_SCHEMA,
    "drag": DRAG_REFUSAL_SCHEMA,
}
TASK_LEADS = {
    "click": "Localize an element on the GUI image according to the provided target and output a click position.",
    "box": "Localize an element on the GUI image according to the provided target and output its bounding box.",
    "drag": "Localize an element on the GUI image according to the provided target and output the drag start and end positions.",
}
BOX_IOU_THRESHOLD = 0.5
# docs/answer-format.md: a drag endpoint with a point target counts as hit
# within 2% of the image width.
DRAG_POINT_TOLERANCE_FRACTION = 0.02


def build_prompt(
    target: str,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    task: str = DEFAULT_TASK,
) -> str:
    if task not in TASK_SCHEMAS:
        raise ValueError(f"Unknown task: {task}")
    if prompt_mode == "plain":
        schema = TASK_SCHEMAS[task]
        refusal_line = ""
    elif prompt_mode == "refusal":
        schema = TASK_REFUSAL_SCHEMAS[task]
        refusal_line = ' * If the target is not visible on the screen, output {"not_found": true} instead.\n'
    else:
        raise ValueError(f"Unknown prompt mode: {prompt_mode}")
    return (
        f"{TASK_LEADS[task]}\n"
        f" * You must output a valid JSON following the format: {schema}\n"
        f"{refusal_line}"
        f" Your target is:\n{target}"
    )


def parse_answer(answer: str | None) -> tuple[int, int] | str | None:
    """Return a valid Holo JSON point, NOT_FOUND for a refusal, or None."""
    if not isinstance(answer, str):
        return None

    decoder = json.JSONDecoder()
    for offset, character in enumerate(answer):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(answer[offset:])
        except json.JSONDecodeError:
            continue

        if not isinstance(value, dict):
            continue
        x = value.get("x")
        y = value.get("y")
        if type(x) is int and type(y) is int and 0 <= x <= 1000 and 0 <= y <= 1000:
            return x, y
        if value.get("not_found") is True:
            return NOT_FOUND

    return None


def _is_grid_point(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and type(value.get("x")) is int
        and type(value.get("y")) is int
        and 0 <= value["x"] <= 1000
        and 0 <= value["y"] <= 1000
    )


def parse_box_answer(answer: str | None) -> tuple[int, int, int, int] | str | None:
    """Return a valid Holo JSON box on the [0, 1000] grid, NOT_FOUND, or None."""
    if not isinstance(answer, str):
        return None

    decoder = json.JSONDecoder()
    for offset, character in enumerate(answer):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(answer[offset:])
        except json.JSONDecodeError:
            continue

        if not isinstance(value, dict):
            continue
        box = value.get("box")
        if (
            isinstance(box, list)
            and len(box) == 4
            and all(type(edge) is int and 0 <= edge <= 1000 for edge in box)
        ):
            return (box[0], box[1], box[2], box[3])
        if value.get("not_found") is True:
            return NOT_FOUND

    return None


def parse_drag_answer(
    answer: str | None,
) -> dict[str, tuple[int, int]] | str | None:
    """Return {"start": (x, y), "end": (x, y)} on the grid, NOT_FOUND, or None."""
    if not isinstance(answer, str):
        return None

    decoder = json.JSONDecoder()
    for offset, character in enumerate(answer):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(answer[offset:])
        except json.JSONDecodeError:
            continue

        if not isinstance(value, dict):
            continue
        start = value.get("start")
        end = value.get("end")
        if _is_grid_point(start) and _is_grid_point(end):
            return {"start": (start["x"], start["y"]), "end": (end["x"], end["y"])}
        if value.get("not_found") is True:
            return NOT_FOUND

    return None


def parse_task_answer(answer: str | None, task: str = DEFAULT_TASK) -> Any:
    """Parse an answer with the rule of its task; the refusal marker is shared."""
    if task == "box":
        return parse_box_answer(answer)
    if task == "drag":
        return parse_drag_answer(answer)
    return parse_answer(answer)


def holo_point_to_normalized(
    point: tuple[int, int] | str | None,
) -> tuple[float, float] | None:
    """Convert Holo's [0, 1000] point to ScreenSpot-Pro's [0, 1] space."""
    if point is None or point == NOT_FOUND:
        return None
    x, y = point
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return x / 1000.0, y / 1000.0


def normalize_bbox(
    bbox: Sequence[int | float], image_size: Sequence[int | float]
) -> tuple[float, float, float, float]:
    """Normalize an xyxy pixel box using img_size=[width, height]."""
    if len(bbox) != 4:
        raise ValueError("bbox must contain x1, y1, x2, y2")
    if len(image_size) != 2:
        raise ValueError("img_size must contain width, height")

    width, height = float(image_size[0]), float(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError("img_size dimensions must be positive")

    x1, y1, x2, y2 = (float(value) for value in bbox)
    return x1 / width, y1 / height, x2 / width, y2 / height


def hit_test(
    point: tuple[float, float] | None,
    bbox: Sequence[int | float] | None,
    image_size: Sequence[int | float],
) -> bool:
    """Use the official inclusive point-in-box ScreenSpot-Pro rule."""
    # Author reference: eval_screenspot_pro.py lines 138-150.
    # https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/main/eval_screenspot_pro.py#L138-L150
    if point is None or bbox is None:
        return False
    x, y = point
    x1, y1, x2, y2 = normalize_bbox(bbox, image_size)
    return x1 <= x <= x2 and y1 <= y <= y2


def point_in_polygon(
    point: tuple[float, float] | None,
    polygon: Sequence[int | float] | None,
    image_size: Sequence[int | float],
) -> bool:
    """Use the official OSWorld-G ray-casting rule on a flat xy pixel polygon."""
    # Author reference: evaluation/eval.py lines 47-61.
    # https://github.com/xlang-ai/OSWorld-G/blob/main/evaluation/eval.py#L47-L61
    if point is None or not polygon:
        return False
    width, height = float(image_size[0]), float(image_size[1])
    x, y = point
    count = len(polygon) // 2
    inside = False
    previous = count - 1
    for index in range(count):
        xi, yi = polygon[index * 2] / width, polygon[index * 2 + 1] / height
        xj = polygon[previous * 2] / width
        yj = polygon[previous * 2 + 1] / height
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        previous = index
    return inside


def target_hit(
    point: tuple[float, float] | None,
    bbox: Sequence[int | float] | None,
    polygon: Sequence[int | float] | None,
    image_size: Sequence[int | float],
) -> bool:
    """Score against the polygon outline when one is annotated, else the box."""
    if polygon:
        return point_in_polygon(point, polygon, image_size)
    return hit_test(point, bbox, image_size)


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection over union of two xyxy boxes in the same coordinate space."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def grid_box_to_normalized(box: Sequence[int]) -> tuple[float, float, float, float]:
    """Convert a [0, 1000] grid box to the [0, 1] space the targets use."""
    return (box[0] / 1000.0, box[1] / 1000.0, box[2] / 1000.0, box[3] / 1000.0)


def drag_endpoint_hit(
    point: tuple[int, int],
    target: Sequence[float] | None,
    image_size: Sequence[int | float],
) -> bool:
    """Score one drag endpoint: inside a box target, or within 2% of the image
    width of a point target (docs/answer-format.md)."""
    if target is None:
        return False
    if len(target) == 4:
        return hit_test((point[0] / 1000.0, point[1] / 1000.0), target, image_size)
    width, height = float(image_size[0]), float(image_size[1])
    x = point[0] / 1000.0 * width
    y = point[1] / 1000.0 * height
    distance = math.hypot(x - float(target[0]), y - float(target[1]))
    return distance <= width * DRAG_POINT_TOLERANCE_FRACTION


def drag_hits(
    pred_drag: dict[str, tuple[int, int]],
    start_target: Sequence[float] | None,
    end_target: Sequence[float] | None,
    image_size: Sequence[int | float],
) -> tuple[bool, bool]:
    """Return (start_hit, end_hit) for a parsed drag answer."""
    return (
        drag_endpoint_hit(pred_drag["start"], start_target, image_size),
        drag_endpoint_hit(pred_drag["end"], end_target, image_size),
    )


def zoom_box(
    point: tuple[float, float], image_size: Sequence[int | float], factor: int
) -> list[int]:
    """Return the integer xyxy crop of size W/f x H/f around a full-image point."""
    width, height = int(image_size[0]), int(image_size[1])
    crop_width = max(1, width // factor)
    crop_height = max(1, height // factor)
    x1 = min(max(0, round(point[0] * width) - crop_width // 2), width - crop_width)
    y1 = min(max(0, round(point[1] * height) - crop_height // 2), height - crop_height)
    return [x1, y1, x1 + crop_width, y1 + crop_height]


def map_crop_point(point: tuple[float, float], box: Sequence[int]) -> list[float]:
    """Map a [0, 1] crop point to full-image pixels."""
    x1, y1, x2, y2 = box
    return [x1 + point[0] * (x2 - x1), y1 + point[1] * (y2 - y1)]


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive number") from exc
    if not number > 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=os.environ.get("HARNESS_MODEL", DEFAULT_MODEL)
    )
    parser.add_argument(
        "--revision", default=os.environ.get("HARNESS_REVISION", DEFAULT_REVISION)
    )
    parser.add_argument(
        "--benchmark",
        choices=BENCHMARKS,
        default=os.environ.get("HARNESS_BENCHMARK", DEFAULT_BENCHMARK),
    )
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default=os.environ.get("HARNESS_PROMPT_MODE", DEFAULT_PROMPT_MODE),
    )
    parser.add_argument(
        "--task",
        choices=TASKS,
        default=os.environ.get("HARNESS_TASK", DEFAULT_TASK),
    )
    parser.add_argument(
        "--items",
        type=Path,
        default=os.environ.get("HARNESS_ITEMS"),
        help="JSONL of generic items (DeixisBench) to score instead of a built-in benchmark",
    )
    parser.add_argument(
        "--osworld-g-instructions",
        choices=OSWORLD_G_INSTRUCTION_MODES,
        default=os.environ.get(
            "HARNESS_OSWORLD_G_INSTRUCTIONS", DEFAULT_OSWORLD_G_INSTRUCTIONS
        ),
    )
    parser.add_argument(
        "--osworld-g-hit",
        choices=OSWORLD_G_HIT_RULES,
        default=os.environ.get("HARNESS_OSWORLD_G_HIT", DEFAULT_OSWORLD_G_HIT),
    )
    parser.add_argument(
        "--limit", type=positive_int, default=os.environ.get("HARNESS_LIMIT")
    )
    parser.add_argument(
        "--subset", type=Path, default=os.environ.get("HARNESS_SUBSET")
    )
    parser.add_argument(
        "--max-pixels",
        type=positive_int,
        default=os.environ.get("HARNESS_MAX_PIXELS"),
    )
    parser.add_argument(
        "--out", type=Path, default=os.environ.get("HARNESS_OUT", "/content/out")
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=os.environ.get("HARNESS_BATCH_SIZE"),
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default=os.environ.get("HARNESS_ENGINE", DEFAULT_ENGINE),
    )
    parser.add_argument(
        "--zoom", action="store_true", default=os.environ.get("HARNESS_ZOOM") == "1"
    )
    parser.add_argument(
        "--zoom-factor",
        type=positive_int,
        default=os.environ.get("HARNESS_ZOOM_FACTOR") or 3,
    )
    parser.add_argument(
        "--samples", type=positive_int, default=os.environ.get("HARNESS_SAMPLES")
    )
    parser.add_argument(
        "--temperature",
        type=positive_float,
        default=os.environ.get("HARNESS_TEMPERATURE") or DEFAULT_TEMPERATURE,
    )
    parser.add_argument(
        "--vote-radius",
        type=positive_int,
        default=os.environ.get("HARNESS_VOTE_RADIUS"),
    )
    args = parser.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 32 if args.engine == "vllm" else 1
    return args


def run_pip_install(requirements: Sequence[str]) -> None:
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
    ]
    command.extend(requirements)
    print(f"Ensuring packages: {', '.join(requirements)}", flush=True)
    subprocess.check_call(command)


def ensure_runtime_packages(engine: str) -> None:
    requirements = VLLM_REQUIREMENTS if engine == "vllm" else RUNTIME_REQUIREMENTS
    run_pip_install(requirements)


def require_supported_gpu() -> tuple[Any, str]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("The Colab GPU runtime must provide PyTorch.") from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU is available. Start the script with colab run --gpu L4."
        )

    gpu_name = torch.cuda.get_device_name(0)
    bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    if "T4" in gpu_name.upper():
        raise RuntimeError(
            "Colab T4 is unsupported: Qwen3.5 Gated DeltaNet's Triton kernels "
            "do not support sm75. "
            "Choose an L4, A100, or H100 GPU."
        )
    if not bf16_supported:
        raise RuntimeError(f"{gpu_name} does not support the BF16 model weights.")
    return torch, gpu_name


def has_lora_adapter(model_ref: str) -> bool:
    local_path = Path(model_ref).expanduser()
    if local_path.is_dir():
        return (local_path / "adapter_config.json").is_file()
    if local_path.exists():
        return False

    from huggingface_hub import HfApi

    return HfApi().file_exists(
        model_ref,
        filename="adapter_config.json",
        repo_type="model",
        token=False,
    )


def load_model(
    model_ref: str,
    revision: str,
    torch: Any,
    max_pixels: int | None,
    has_adapter: bool,
) -> tuple[Any, Any]:
    """Load the processor and model through Holo's documented Transformers path."""
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    model_source = model_ref
    peft_config = None
    if has_adapter:
        from peft import PeftConfig

        peft_config = PeftConfig.from_pretrained(model_ref, token=False)
        model_source = peft_config.base_model_name_or_path
        if not model_source:
            raise RuntimeError("The LoRA adapter does not name its base model.")

    processor = AutoProcessor.from_pretrained(
        model_source,
        revision=revision,
        token=False,
        trust_remote_code=False,
    )
    if max_pixels is not None:
        image_processor = getattr(processor, "image_processor", None)
        size = getattr(image_processor, "size", None)
        try:
            image_size_limits = dict(size)
        except (TypeError, ValueError):
            raise RuntimeError(
                "This processor does not expose Qwen-style image size limits; "
                "remove --max-pixels."
            ) from None
        minimum_pixels = image_size_limits.get("shortest_edge", 0)
        if max_pixels < minimum_pixels:
            raise ValueError(
                f"--max-pixels must be at least {minimum_pixels} for this processor."
            )
        # Qwen2VLImageProcessor maps max_pixels to size.longest_edge, lines 96-116
        # and 169: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
        image_size_limits["longest_edge"] = max_pixels
        image_processor.size = image_size_limits

    model = AutoModelForMultimodalLM.from_pretrained(
        model_source,
        revision=revision,
        device_map="auto",
        dtype=torch.bfloat16,
        token=False,
        trust_remote_code=False,
    )
    if has_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_ref, token=False)

    model.eval()
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.padding_side = "left"
    return processor, model


def constrained_params(schema: dict[str, Any] = GROUNDING_SCHEMA, **options: Any) -> Any:
    """Return vLLM SamplingParams that bind the answer to the given schema."""
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    return SamplingParams(
        structured_outputs=StructuredOutputsParams(json=schema), **options
    )


def load_vllm_model(
    model_ref: str, revision: str, schema: dict[str, Any] | None = GROUNDING_SCHEMA
) -> tuple[Any, Any]:
    """Load vLLM with schema-constrained JSON generation; schema=None for the
    free-form answers of the baseline adapters."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_ref,
        revision=revision,
        dtype="bfloat16",
        max_model_len=32768,
        limit_mm_per_prompt={"image": 1},
    )
    if schema is None:
        sampling_params = SamplingParams(temperature=0, max_tokens=512)
    else:
        sampling_params = constrained_params(schema, temperature=0, max_tokens=128)
    return llm, sampling_params


def load_sample_params(
    samples: int, temperature: float, schema: dict[str, Any] = GROUNDING_SCHEMA
) -> Any:
    """Return the parameters that ask for k sampled answers in one request."""
    return constrained_params(
        schema, n=samples, temperature=temperature, top_p=SAMPLE_TOP_P, max_tokens=128
    )


def load_screenspot_examples() -> list[dict[str, Any]]:
    """Download only the author-published annotations from the pinned HF repo."""
    # The author repo and its annotation layout are linked from:
    # https://huggingface.co/datasets/likaixin/ScreenSpot-Pro
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=DATASET_ID,
            repo_type="dataset",
            revision=DATASET_REVISION,
            allow_patterns=["annotations/*.json"],
            token=False,
        )
    )
    annotation_files = sorted((snapshot / "annotations").glob("*.json"))
    if not annotation_files:
        raise RuntimeError("No annotation JSON files were found in the dataset repo.")

    examples: list[dict[str, Any]] = []
    for annotation_file in annotation_files:
        with annotation_file.open(encoding="utf-8") as source:
            rows = json.load(source)
        if not isinstance(rows, list):
            # Keep ValueError: malformed annotation files raise ValueError here,
            # and changing the type would change the error shape for callers.
            raise ValueError(f"Expected a list in {annotation_file.name}.")  # noqa: TRY004
        examples.extend(rows)
    return examples


def stratified_subset(
    examples: Sequence[dict[str, Any]],
    size: int,
    seed: int = 0,
    fields: Sequence[str] = ("group", "ui_type"),
) -> list[str]:
    """Return `size` example ids, each `fields` stratum represented by its share.

    Strata get floor(size * share) ids; leftovers go to the largest fractional
    parts. Ids are sorted before the seeded shuffle, so the pick does not depend
    on the annotation order.
    """
    if size >= len(examples):
        return sorted(str(example["id"]) for example in examples)
    strata: dict[tuple[str, ...], list[str]] = {}
    for example in examples:
        key = tuple(str(example[field]) for field in fields)
        strata.setdefault(key, []).append(str(example["id"]))

    total = len(examples)
    quotas = {key: size * len(ids) // total for key, ids in strata.items()}
    by_fraction = sorted(
        strata,
        key=lambda key: (-(size * len(strata[key]) % total), key),
    )
    for key in by_fraction[: size - sum(quotas.values())]:
        quotas[key] += 1

    rng = random.Random(seed)
    picked: list[str] = []
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        picked.extend(ids[: quotas[key]])
    return sorted(picked)


def load_subset_ids(path: Path) -> list[str]:
    """Read a subset file: a JSON object with an `ids` list, a bare JSON list,
    or a JSONL file with one {"id": ...} (or bare id) per line."""
    path = Path(path)
    if path.suffix == ".jsonl":
        ids = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            value = json.loads(line)
            ids.append(str(value["id"] if isinstance(value, dict) else value))
        return ids
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = payload["ids"] if isinstance(payload, dict) else payload
    return [str(value) for value in ids]


def load_item_ids(path: Path) -> list[str]:
    """Every id of an items JSONL, whatever its task, in file order."""
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.append(str(json.loads(line)["id"]))
    return ids


def subset_examples(
    examples: Sequence[dict[str, Any]],
    ids: Sequence[str],
    source_ids: Sequence[str] | None = None,
    task: str | None = None,
) -> list[dict[str, Any]]:
    """Keep the examples the subset names, in the subset's order.

    A single-task run of an items file passes `source_ids`, every id of the
    file before the task filter, and its `task`: each subset id must be in the
    file, or the file must hold a slice of the subset only (items-nf.jsonl
    holds the not_found items), when each of its ids must be in the subset.
    The examples kept are then the subset's items of that task; the count is
    printed and keeping none is an error.
    """
    ids = [str(value) for value in ids]
    by_id = {str(example["id"]): example for example in examples}
    if source_ids is None:
        missing = [value for value in ids if value not in by_id]
        if missing:
            raise RuntimeError(
                f"The subset names {len(missing)} ids missing from the annotations, "
                f"such as {missing[0]}."
            )
        return [by_id[value] for value in ids]
    wanted = set(ids)
    known = set(source_ids)
    missing = [value for value in ids if value not in known]
    outside = [value for value in source_ids if value not in wanted]
    if missing and outside:
        raise RuntimeError(
            f"The subset names {len(missing)} ids missing from the annotations, "
            f"such as {missing[0]}, and the items file holds {len(outside)} ids "
            f"outside the subset, such as {outside[0]}."
        )
    kept = [by_id[value] for value in ids if value in by_id]
    print(f"SUBSET kept {len(kept)} of {len(ids)} ids for task {task}", flush=True)
    if not kept:
        raise RuntimeError(f"The subset keeps no item for task {task!r}.")
    return kept


def download_file(url: str, path: Path) -> Path:
    """Fetch a URL into the cache once; an existing file is kept."""
    import urllib.request
    from urllib.parse import quote, urlsplit, urlunsplit

    path = Path(path)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Quote non-ASCII path segments (VenusBench-GD has Chinese image names).
    parts = urlsplit(url)
    url = urlunsplit(
        (parts.scheme, parts.netloc, quote(parts.path), parts.query, parts.fragment)
    )
    temporary = path.with_name(path.name + ".tmp")
    urllib.request.urlretrieve(url, temporary)
    temporary.replace(path)
    return path


def osworld_g_paths(cache_dir: Path) -> dict[str, Path]:
    """Fetch the pinned OSWorld-G parquet and the GitHub-only annotation files."""
    base = (
        f"https://huggingface.co/datasets/{OSWORLD_G_DATASET_ID}"
        f"/resolve/{OSWORLD_G_REVISION}"
    )
    github = (
        f"https://raw.githubusercontent.com/xlang-ai/OSWorld-G"
        f"/{OSWORLD_G_REPO_REVISION}/benchmark"
    )
    cache_dir = Path(cache_dir) / "osworld_g"
    return {
        "parquet": download_file(
            f"{base}/data/test-00000-of-00001.parquet", cache_dir / "test.parquet"
        ),
        "annotations": download_file(
            f"{github}/OSWorld-G.json", cache_dir / "OSWorld-G.json"
        ),
        "refined": download_file(
            f"{github}/OSWorld-G_refined.json", cache_dir / "OSWorld-G_refined.json"
        ),
        "classification": download_file(
            f"{github}/classification_result.json",
            cache_dir / "classification_result.json",
        ),
    }


def load_osworld_g_examples(
    parquet_path: Path,
    annotations_path: Path,
    classification_path: Path,
    refined_path: Path | None = None,
    instructions: str = DEFAULT_OSWORLD_G_INSTRUCTIONS,
    hit: str = DEFAULT_OSWORLD_G_HIT,
) -> list[dict[str, Any]]:
    """Map OSWorld-G to harness examples; box_type refusal marks an absent target.

    Present rows come from the HF parquet (mimo_bbox is xyxy pixels). Refusal
    rows, polygon outlines and the refined instructions exist only in the
    GitHub annotation files; refusal rows carry box_coordinates [0, 0, 0, 0].
    With hit="polygon" every polygon row carries its outline for scoring; with
    hit="bbox" polygon rows are scored by their bounding box like any other row.
    """
    import pyarrow.parquet as pq

    classified = json.loads(Path(classification_path).read_text(encoding="utf-8"))[
        "classified"
    ]
    buckets_by_id: dict[str, list[str]] = {}
    for bucket, rows in classified.items():
        for row in rows:
            buckets_by_id.setdefault(str(row["id"]), []).append(bucket)

    def group_of(item_id: str) -> list[str]:
        return buckets_by_id.get(item_id, ["unknown"])

    annotations = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    annotations_by_id = {str(row["id"]): row for row in annotations}

    refined_by_id: dict[str, str] = {}
    if instructions == "refined":
        if refined_path is None:
            raise ValueError("The refined instruction mode needs the refined file.")
        refined_by_id = {
            str(row["id"]): str(row["instruction"])
            for row in json.loads(Path(refined_path).read_text(encoding="utf-8"))
        }

    def instruction_of(item_id: str, original: str) -> str:
        if instructions == "original":
            return original
        if item_id not in refined_by_id:
            raise ValueError(f"The refined instructions miss item {item_id}.")
        return refined_by_id[item_id]

    def polygon_of(item_id: str, box_type: str) -> list[float] | None:
        if hit != "polygon" or box_type != "polygon":
            return None
        outline = [float(value) for value in annotations_by_id[item_id]["box_coordinates"]]
        if len(outline) <= 4:
            raise ValueError(f"The GitHub annotations miss the polygon of item {item_id}.")
        return outline

    examples: list[dict[str, Any]] = []
    columns = [
        "id",
        "image_path",
        "image_size",
        "instruction",
        "box_type",
        "GUI_types",
        "mimo_bbox",
    ]
    parquet_rows = pq.ParquetFile(parquet_path).read(columns=columns).to_pylist()
    for row in parquet_rows:
        if row["box_type"] == "refusal":
            continue
        item_id = str(row["id"])
        example = {
            "id": item_id,
            "img_filename": str(row["image_path"]),
            "instruction": instruction_of(item_id, str(row["instruction"])),
            "application": "unknown",
            "group": group_of(item_id),
            "platform": "desktop",
            "ui_type": [str(value) for value in row["GUI_types"]],
            "bbox": [float(value) for value in row["mimo_bbox"]],
            "img_size": [int(value) for value in row["image_size"]],
            "target_present": True,
            "benchmark": "osworld_g",
        }
        polygon = polygon_of(item_id, str(row["box_type"]))
        if polygon is not None:
            example["polygon"] = polygon
        examples.append(example)

    refusal_rows = [row for row in annotations if row["box_type"] == "refusal"]
    for row in refusal_rows:
        item_id = str(row["id"])
        examples.append(
            {
                "id": item_id,
                "img_filename": str(row["image_path"]),
                "instruction": instruction_of(item_id, str(row["instruction"])),
                "application": "unknown",
                "group": group_of(item_id),
                "platform": "desktop",
                "ui_type": [str(value) for value in row["GUI_types"]],
                "bbox": None,
                "img_size": [int(value) for value in row["image_size"]],
                "target_present": False,
                "benchmark": "osworld_g",
            }
        )

    present_ids = {str(row["id"]) for row in parquet_rows}
    annotation_present_ids = {
        str(row["id"]) for row in annotations if row["box_type"] != "refusal"
    }
    if present_ids != annotation_present_ids:
        raise ValueError(
            "The HF parquet and the GitHub OSWorld-G.json disagree on present items."
        )
    return examples


def extract_osworld_g_images(
    examples: Sequence[dict[str, Any]], parquet_path: Path, image_dir: Path
) -> None:
    """Write each example's screenshot to image_dir and set its image_path.

    Images come from the parquet's embedded image column; the few screenshots
    missing there fall back to the pinned GitHub repo.
    """
    import pyarrow.parquet as pq

    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    wanted = {str(example["img_filename"]) for example in examples}
    found: dict[str, bytes] = {}
    parquet = pq.ParquetFile(parquet_path)
    for batch in parquet.iter_batches(columns=["image_path", "image"], batch_size=64):
        for row in batch.to_pylist():
            name = str(row["image_path"])
            if name in wanted and name not in found:
                found[name] = row["image"]["bytes"]
        if len(found) == len(wanted):
            break
    for example in examples:
        name = str(example["img_filename"])
        target = image_dir / name
        if not target.is_file():
            if name in found:
                target.write_bytes(found[name])
            else:
                download_file(
                    f"https://raw.githubusercontent.com/xlang-ai/OSWorld-G"
                    f"/{OSWORLD_G_REPO_REVISION}/benchmark/images/{name}",
                    target,
                )
        example["image_path"] = str(target)


def venusbench_paths(cache_dir: Path) -> dict[str, Path]:
    """Fetch the pinned VenusBench-GD instruction files and image metadata."""
    base = (
        f"https://huggingface.co/datasets/{VENUSBENCH_DATASET_ID}"
        f"/resolve/{VENUSBENCH_REVISION}"
    )
    cache_dir = Path(cache_dir) / "venusbench_gd"
    paths = {"meta": download_file(f"{base}/meta.json", cache_dir / "meta.json")}
    for category in VENUSBENCH_CATEGORIES:
        paths[category] = download_file(
            f"{base}/instruction/{category}.json",
            cache_dir / "instruction" / f"{category}.json",
        )
    return paths


def load_venusbench_examples(instruction_dir: Path, meta_path: Path) -> list[dict[str, Any]]:
    """Map VenusBench-GD to harness examples; refusal_grounding marks an absent target.

    bbox is xyxy pixels; img_size is not annotated and is filled from the image
    file when it is downloaded. The English instruction is used.
    """
    meta = {
        str(entry["img_filename"]): entry
        for entry in json.loads(Path(meta_path).read_text(encoding="utf-8"))
    }
    examples: list[dict[str, Any]] = []
    for category in VENUSBENCH_CATEGORIES:
        rows = json.loads(
            (Path(instruction_dir) / f"{category}.json").read_text(encoding="utf-8")
        )
        for index, row in enumerate(rows):
            info = meta.get(str(row["img_filename"]), {})
            bbox = row.get("bbox")
            examples.append(
                {
                    "id": f"{category}-{index}",
                    "img_filename": str(row["img_filename"]),
                    "instruction": str(row["instruction"]),
                    "application": str(info.get("application", "unknown")),
                    "group": category,
                    "platform": str(info.get("platform", "unknown")),
                    "ui_type": str(row.get("label") or "unknown"),
                    "bbox": [int(value) for value in bbox] if bbox else None,
                    "img_size": None,
                    "target_present": category != "refusal_grounding",
                    "benchmark": "venusbench_gd",
                }
            )
    return examples


def load_benchmark_examples(
    benchmark: str,
    cache_dir: Path,
    osworld_g_instructions: str = DEFAULT_OSWORLD_G_INSTRUCTIONS,
    osworld_g_hit: str = DEFAULT_OSWORLD_G_HIT,
) -> list[dict[str, Any]]:
    if benchmark == "screenspot_pro":
        return load_screenspot_examples()
    if benchmark == "osworld_g":
        paths = osworld_g_paths(cache_dir)
        examples = load_osworld_g_examples(
            paths["parquet"],
            paths["annotations"],
            paths["classification"],
            refined_path=paths["refined"],
            instructions=osworld_g_instructions,
            hit=osworld_g_hit,
        )
        extract_osworld_g_images(
            examples, paths["parquet"], Path(cache_dir) / "osworld_g" / "images"
        )
        return examples
    if benchmark == "venusbench_gd":
        paths = venusbench_paths(cache_dir)
        return load_venusbench_examples(
            Path(cache_dir) / "venusbench_gd" / "instruction", paths["meta"]
        )
    raise ValueError(f"Unknown benchmark: {benchmark}")


def load_items_file(
    path: Path, image_dir: Path, task: str = DEFAULT_TASK
) -> list[dict[str, Any]]:
    """Map a DeixisBench items JSONL to harness examples.

    Each line holds: id, instruction, task, an image ("image_path" or the
    bench/synth.py name "image" as a local file, or "image_b64" as base64 bytes
    decoded under image_dir), the target ("target_box" or the bench name
    "target", xyxy pixels for click and box, "drag_start"/"drag_end" boxes or
    points for drag), an "absent" flag and a "lang" code. A relative image path
    resolves against the items file's folder first, then its parent, the same
    rule as the packer in tools/colab-harness-run.sh. Items of task not_found
    are absent targets under the click task. Items of another task are skipped;
    the kept and skipped counts per task are printed. img_size comes from
    image_wh or image_size when the item carries it, else from the image file.
    """
    items_path = Path(path)
    image_dir = Path(image_dir)
    examples: list[dict[str, Any]] = []
    kept: dict[str, int] = {}
    skipped: dict[str, int] = {}
    lines = items_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        item = json.loads(line)
        item_id = str(item["id"])
        written_task = str(item.get("task", task))
        item_task = "click" if written_task == "not_found" else written_task
        if item_task != task:
            skipped[written_task] = skipped.get(written_task, 0) + 1
            continue
        kept[written_task] = kept.get(written_task, 0) + 1
        example: dict[str, Any] = {
            "id": item_id,
            "instruction": str(item["instruction"]),
            "application": str(item.get("app", "unknown")),
            "group": str(item.get("group", "items")),
            "platform": str(item.get("platform", "unknown")),
            "ui_type": str(item.get("ui_type", "unknown")),
            "target_present": not (
                bool(item.get("absent", False)) or written_task == "not_found"
            ),
            "benchmark": "items",
            "task": task,
        }
        if item.get("lang") is not None:
            example["lang"] = str(item["lang"])
        image_ref = item.get("image_path") or item.get("image")
        if image_ref:
            image_path = Path(str(image_ref)).expanduser()
            if image_path.is_absolute():
                if not image_path.is_file():
                    raise ValueError(
                        f"Item {item_id}: no such image file: {image_path}"
                    )
            else:
                for root in (items_path.parent, items_path.parent.parent):
                    candidate = root / image_path
                    if candidate.is_file():
                        image_path = candidate
                        break
                else:
                    raise ValueError(
                        f"Item {item_id}: no such image file: {image_ref} "
                        f"(tried {items_path.parent} and its parent)"
                    )
            example["image_path"] = str(image_path)
            example["img_filename"] = image_path.name
        elif item.get("image_b64"):
            image_dir.mkdir(parents=True, exist_ok=True)
            image_path = image_dir / f"{item_id}.png"
            if not image_path.is_file():
                image_path.write_bytes(base64.b64decode(item["image_b64"]))
            example["image_path"] = str(image_path)
            example["img_filename"] = image_path.name
        else:
            raise ValueError(
                f"Item {item_id} has no image (image_path, image or image_b64)."
            )
        image_size = item.get("image_wh") or item.get("image_size")
        if image_size:
            example["img_size"] = [int(value) for value in image_size]
        else:
            from PIL import Image

            with Image.open(example["image_path"]) as image:
                example["img_size"] = list(image.size)
        if not example["target_present"]:
            example["bbox"] = None
        elif task == "drag":
            example["bbox"] = None
            for key in ("drag_start", "drag_end"):
                target = item[key]
                if len(target) not in (2, 4):
                    raise ValueError(
                        f"Item {item_id}: {key} must be a point or an xyxy box."
                    )
                example[key] = [float(value) for value in target]
        else:
            target_box = item.get("target_box") or item.get("target")
            if target_box is None:
                raise ValueError(f"Item {item_id} has no target_box or target.")
            if len(target_box) != 4:
                raise ValueError(f"Item {item_id}: target must be xyxy.")
            example["bbox"] = [float(value) for value in target_box]
        examples.append(example)

    def counts_text(counts: dict[str, int]) -> str:
        return " ".join(f"{name}={counts[name]}" for name in sorted(counts)) or "none"

    print(
        f"Items kept per task: {counts_text(kept)}; "
        f"skipped: {counts_text(skipped)}.",
        flush=True,
    )
    if not examples:
        raise ValueError(f"No items for task {task!r} found in {path}.")
    return examples


def load_dataset_image(example: dict[str, Any]) -> str:
    from huggingface_hub import hf_hub_download

    relative_path = PurePosixPath(str(example["img_filename"]))
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Invalid image path in annotation: {relative_path}")

    if example.get("benchmark") == "venusbench_gd":
        path = hf_hub_download(
            repo_id=VENUSBENCH_DATASET_ID,
            filename=f"images/{relative_path.as_posix()}",
            repo_type="dataset",
            revision=VENUSBENCH_REVISION,
            token=False,
        )
        if not example.get("img_size"):
            from PIL import Image

            with Image.open(path) as image:
                example["img_size"] = list(image.size)
        return path

    return hf_hub_download(
        repo_id=DATASET_ID,
        filename=f"images/{relative_path.as_posix()}",
        repo_type="dataset",
        revision=DATASET_REVISION,
        token=False,
    )


def example_image_path(example: dict[str, Any]) -> str:
    """Return the local file of a zoom crop item, or the dataset screenshot."""
    if "image_path" in example:
        return example["image_path"]
    return load_dataset_image(example)


def batch_iter(iterable: Iterable[dict[str, Any]], batch_size: int) -> Iterable[list[dict[str, Any]]]:
    iterator = iter(iterable)
    while True:
        batch = list(itertools.islice(iterator, batch_size))
        if not batch:
            return
        yield batch


def result_paths(out_path: Path) -> tuple[Path, Path]:
    out_path = out_path.expanduser()
    if not out_path.suffix:
        out_path = out_path.with_suffix(".json")
    return out_path, out_path.with_suffix(".jsonl")


def load_existing_results(
    jsonl_path: Path, repair: bool = True
) -> list[dict[str, Any]]:
    """Read the finished records; repair drops a torn last line and closes the file."""
    if not jsonl_path.is_file():
        return []

    records: list[dict[str, Any]] = []
    with jsonl_path.open("rb+" if repair else "rb") as source:
        lines = source.readlines()
        valid_length = 0
        discarded_partial_line = False
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                valid_length += len(line)
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line_number == len(lines) and not line.endswith(b"\n"):
                    if repair:
                        source.truncate(valid_length)
                    discarded_partial_line = True
                    break
                raise
            if not isinstance(record, dict):
                # Keep ValueError: malformed JSONL rows raise ValueError here,
                # and changing the type would change the error shape for callers.
                raise ValueError(  # noqa: TRY004
                    f"Expected a JSON object on line {line_number} of {jsonl_path}."
                )
            records.append(record)
            valid_length += len(line)
        if lines and not lines[-1].endswith(b"\n") and not discarded_partial_line and repair:
            source.seek(0, os.SEEK_END)
            source.write(b"\n")
            source.flush()
    return records


def unscored_examples(
    examples: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    completed_ids = {str(record["id"]) for record in records}
    return [example for example in examples if str(example["id"]) not in completed_ids]


def zoom_fields(
    pass1_point: tuple[float, float] | None,
    box: Sequence[int] | None,
    answer: str | None,
    correct_pass1: bool,
    bbox: Sequence[int | float] | None,
    image_size: Sequence[int | float],
    polygon: Sequence[int | float] | None = None,
) -> dict[str, Any]:
    """Return the fields of a zoomed item; `correct` then uses the final point."""
    width, height = float(image_size[0]), float(image_size[1])
    pass1_xy = final_xy = None
    point = pass1_point
    if pass1_point is not None:
        pass1_xy = [pass1_point[0] * width, pass1_point[1] * height]
        final_xy = pass1_xy
        crop_point = holo_point_to_normalized(parse_answer(answer))
        if box is not None and crop_point is not None:
            final_xy = map_crop_point(crop_point, box)
            point = (final_xy[0] / width, final_xy[1] / height)
    if bbox is None:
        # Absent target: a refusal is correct, any final point is a wrong click.
        correct = correct_pass1 if pass1_point is None else parse_answer(answer) == NOT_FOUND
    else:
        correct = target_hit(point, bbox, polygon, image_size)
    return {
        "prediction_normalized": list(point) if point else None,
        "correct": correct,
        "correct_pass1": correct_pass1,
        "pass1_point": pass1_xy,
        "zoom_box_xyxy": list(box) if box is not None else None,
        "raw_answer_pass2": answer,
        "final_point": final_xy,
    }


def cluster_vote(
    points: Sequence[Sequence[float]],
    radius: float,
    greedy: Sequence[float] | None = None,
) -> int | None:
    """Return the index of the point with the most other points within radius pixels.

    Ties go to the point closest to `greedy`, then to the earliest sample.
    """
    if not points:
        return None

    def rank(index: int) -> tuple[int, float, int]:
        point = points[index]
        neighbours = sum(
            1
            for other_index, other in enumerate(points)
            if other_index != index and math.dist(point, other) <= radius
        )
        to_greedy = math.dist(point, greedy) if greedy is not None else 0.0
        return -neighbours, to_greedy, index

    return min(range(len(points)), key=rank)


def medoid(points: Sequence[Sequence[float]]) -> int | None:
    """Return the index of the point with the smallest distance sum to the others."""
    if not points:
        return None
    return min(
        range(len(points)),
        key=lambda index: sum(math.dist(points[index], other) for other in points),
    )


def vote_fields(
    sample_points: Sequence[tuple[float, float] | None],
    greedy_point: tuple[float, float] | None,
    correct_greedy: bool,
    radius: float | None,
    bbox: Sequence[int | float],
    image_size: Sequence[int | float],
    polygon: Sequence[int | float] | None = None,
) -> dict[str, Any]:
    """Return the fields of a sampled item.

    `correct` then uses the vote point, or the greedy answer when no sample parses.
    The radius defaults to 2% of the image width.
    """
    width, height = float(image_size[0]), float(image_size[1])
    if radius is None:
        radius = width * DEFAULT_VOTE_WIDTH_FRACTION

    def to_pixels(
        point: tuple[float, float] | None,
    ) -> tuple[float, float] | None:
        if point is None:
            return None
        return (point[0] * width, point[1] * height)

    all_pixels = [to_pixels(point) for point in sample_points]
    parsed = [point for point in sample_points if point is not None]
    pixels = [point for point in all_pixels if point is not None]
    greedy_xy = to_pixels(greedy_point)
    vote_index = cluster_vote(pixels, radius, greedy_xy)
    medoid_index = medoid(pixels)
    fields: dict[str, Any] = {
        "greedy_point": list(greedy_xy) if greedy_xy is not None else None,
        "sample_points": [
            list(point) if point is not None else None for point in all_pixels
        ],
        "vote_point": list(pixels[vote_index]) if vote_index is not None else None,
        "correct_greedy": correct_greedy,
        "correct_medoid": (
            target_hit(parsed[medoid_index], bbox, polygon, image_size)
            if medoid_index is not None
            else False
        ),
    }
    if vote_index is not None:
        fields["prediction_normalized"] = list(parsed[vote_index])
        fields["correct"] = target_hit(parsed[vote_index], bbox, polygon, image_size)
    return fields


def base_record(
    example: dict[str, Any],
    bbox: list[int] | None,
    image_size: list[int],
) -> dict[str, Any]:
    """The fields every prediction record carries, before scoring."""
    return {
        "id": str(example["id"]),
        "img_filename": str(example["img_filename"]),
        "instruction": str(example["instruction"]),
        "application": str(example["application"]),
        "group": example["group"]
        if isinstance(example["group"], list)
        else str(example["group"]),
        "platform": str(example["platform"]),
        "ui_type": example["ui_type"]
        if isinstance(example["ui_type"], list)
        else str(example["ui_type"]),
        "bbox_xyxy_pixels": bbox,
        "img_size_wh": image_size,
    }


def make_record(
    example: dict[str, Any],
    answer: str,
    zoom: dict[str, Any] | None = None,
    vote: dict[str, Any] | None = None,
    adapter: Any = None,
) -> dict[str, Any]:
    task = example.get("task", DEFAULT_TASK)
    if task != DEFAULT_TASK:
        if zoom is not None or vote is not None:
            raise ValueError("zoom and vote scoring are click-only")
        return make_task_record(example, answer, task, adapter)
    if adapter is None:
        holo_point = parse_answer(answer)
    else:
        holo_point = adapter.parse(answer, task, example["img_size"])
    refused = holo_point == NOT_FOUND
    normalized_point = holo_point_to_normalized(holo_point)
    target_present = bool(example.get("target_present", True))
    raw_bbox = example.get("bbox")
    bbox = [int(value) for value in raw_bbox] if raw_bbox is not None else None
    polygon = example.get("polygon")
    image_size = [int(value) for value in example["img_size"]]
    if target_present:
        correct = target_hit(normalized_point, bbox, polygon, image_size)
    else:
        # Absent target: correct only on a refusal; any point is a wrong click.
        correct = refused
    record = base_record(example, bbox, image_size)
    record.update(
        {
            "holo_point_0_1000": list(holo_point) if isinstance(holo_point, tuple) else None,
            "prediction_normalized": list(normalized_point) if normalized_point else None,
            "raw_answer": answer,
            "correct": correct,
        }
    )
    if adapter is not None:
        record["unparseable"] = holo_point is None
    if example.get("lang") is not None:
        record["lang"] = str(example["lang"])
    if not target_present:
        record["target_present"] = False
    if refused:
        record["not_found"] = True
    if polygon:
        record["polygon"] = [float(value) for value in polygon]
    if zoom is not None:
        record.update(
            zoom_fields(
                normalized_point,
                zoom["box"],
                zoom["answer"],
                correct,
                bbox,
                image_size,
                polygon,
            )
        )
    if vote is not None:
        record.update(
            vote_fields(
                vote["points"],
                normalized_point,
                correct,
                vote["radius"],
                bbox,
                image_size,
                polygon,
            )
        )
    return record


def make_task_record(
    example: dict[str, Any], answer: str, task: str, adapter: Any = None
) -> dict[str, Any]:
    """Score a box or drag answer per docs/answer-format.md.

    Box: hit at IoU >= 0.5 with the target box. Drag: hit when the start lands
    in the start box and the end in the end box. Absent targets score like the
    click path: correct only on a refusal.
    """
    target_present = bool(example.get("target_present", True))
    raw_bbox = example.get("bbox")
    bbox = [int(value) for value in raw_bbox] if raw_bbox is not None else None
    image_size = [int(value) for value in example["img_size"]]
    if adapter is None:
        parsed = parse_task_answer(answer, task)
    else:
        parsed = adapter.parse(answer, task, image_size)
    refused = parsed == NOT_FOUND
    record = base_record(example, bbox, image_size)
    if task == "box":
        pred_box = list(parsed) if isinstance(parsed, tuple) else None
        iou = None
        if pred_box is not None and target_present and bbox is not None:
            iou = box_iou(
                grid_box_to_normalized(pred_box), normalize_bbox(bbox, image_size)
            )
        if target_present:
            correct = iou is not None and iou >= BOX_IOU_THRESHOLD
        else:
            correct = refused
        record.update(
            {
                "holo_point_0_1000": None,
                "prediction_normalized": None,
                "raw_answer": answer,
                "correct": correct,
                "task": task,
                "pred_box": pred_box,
                "pred_drag": None,
                "iou": iou,
            }
        )
    else:
        pred_drag = (
            {"start": list(parsed["start"]), "end": list(parsed["end"])}
            if isinstance(parsed, dict)
            else None
        )
        if target_present:
            if isinstance(parsed, dict):
                start_hit, end_hit = drag_hits(
                    parsed,
                    example.get("drag_start"),
                    example.get("drag_end"),
                    image_size,
                )
            else:
                start_hit = end_hit = False
            correct = start_hit and end_hit
        else:
            start_hit = end_hit = None
            correct = refused
        record.update(
            {
                "holo_point_0_1000": None,
                "prediction_normalized": None,
                "raw_answer": answer,
                "correct": correct,
                "task": task,
                "pred_box": None,
                "pred_drag": pred_drag,
                "iou": None,
                "drag_start_hit": start_hit,
                "drag_end_hit": end_hit,
            }
        )
    if adapter is not None:
        record["unparseable"] = parsed is None
    if example.get("lang") is not None:
        record["lang"] = str(example["lang"])
    if not target_present:
        record["target_present"] = False
    if refused:
        record["not_found"] = True
    return record


def write_crops(
    batch: Sequence[dict[str, Any]],
    answers: Sequence[str],
    factor: int,
    crop_dir: str,
) -> list[dict[str, Any]]:
    """Crop every item with a valid pass-1 point and return the pass-2 items."""
    from PIL import Image

    items: list[dict[str, Any]] = []
    for index, (example, answer) in enumerate(zip(batch, answers)):
        point = holo_point_to_normalized(parse_answer(answer))
        if point is None:
            continue
        path = example_image_path(example)
        box = zoom_box(point, example["img_size"], factor)
        crop_path = Path(crop_dir) / f"{index}.png"
        with Image.open(path) as image:
            image.convert("RGB").crop(tuple(box)).save(crop_path)
        items.append(
            {
                "index": index,
                "box": box,
                "instruction": example["instruction"],
                "image_path": str(crop_path),
            }
        )
    return items


def zoom_pass(
    scorer: Any,
    batch: Sequence[dict[str, Any]],
    answers: Sequence[str],
    factor: int | None,
    crop_dir: str | None,
) -> list[dict[str, Any] | None]:
    """Run the second pass on every crop of a chunk in one scorer call."""
    if factor is None:
        return [None] * len(batch)

    zoom: list[dict[str, Any] | None] = [
        {"box": None, "answer": None} for _ in batch
    ]
    items = write_crops(batch, answers, factor, crop_dir)
    crop_answers = scorer(items)
    if len(crop_answers) != len(items):
        raise RuntimeError(
            f"Scorer returned {len(crop_answers)} answers for {len(items)} crops."
        )
    for item, answer in zip(items, crop_answers):
        zoom[item["index"]] = {"box": item["box"], "answer": answer}
    return zoom


def vote_pass(
    sampler: Any | None,
    batch: Sequence[dict[str, Any]],
    radius: int | None,
) -> list[dict[str, Any] | None]:
    """Parse the sampled answers of a chunk; None entries when the mode is off."""
    if sampler is None:
        return [None] * len(batch)

    sample_answers = sampler(batch)
    if len(sample_answers) != len(batch):
        raise RuntimeError(
            f"Sampler returned {len(sample_answers)} sample lists for {len(batch)} items."
        )
    return [
        {
            "points": [
                holo_point_to_normalized(parse_answer(answer)) for answer in answers
            ],
            "radius": radius,
        }
        for answers in sample_answers
    ]


def score_examples(
    examples: Sequence[dict[str, Any]],
    scorer: Any,
    jsonl_path: Path,
    batch_size: int,
    records: list[dict[str, Any]] | None = None,
    on_chunk: Any = None,
    zoom_factor: int | None = None,
    sampler: Any | None = None,
    vote_radius: int | None = None,
    adapter: Any = None,
) -> list[dict[str, Any]]:
    if records is None:
        records = load_existing_results(jsonl_path)
    pending = unscored_examples(examples, records)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    crops = (
        tempfile.TemporaryDirectory(prefix="harness-zoom-")
        if zoom_factor is not None
        else None
    )
    crop_dir = crops.name if crops is not None else None
    try:
        with jsonl_path.open("a", encoding="utf-8") as output:
            for batch in batch_iter(pending, batch_size):
                answers = scorer(batch)
                if len(answers) != len(batch):
                    raise RuntimeError(
                        f"Scorer returned {len(answers)} answers for {len(batch)} examples."
                    )
                zoom = zoom_pass(scorer, batch, answers, zoom_factor, crop_dir)
                votes = vote_pass(sampler, batch, vote_radius)
                chunk_records = [
                    make_record(example, answer, item, vote, adapter)
                    for example, answer, item, vote in zip(
                        batch, answers, zoom, votes
                    )
                ]
                for record in chunk_records:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                records.extend(chunk_records)
                if on_chunk is not None:
                    on_chunk(records)
    finally:
        if crops is not None:
            crops.cleanup()
    return records


def build_messages(
    example: dict[str, Any],
    image_content: dict[str, Any],
    prompt_mode: str,
    task: str,
    adapter: Any = None,
) -> list[dict[str, Any]]:
    """The chat messages for one example; the adapter path adds its system prompt."""
    if adapter is None:
        text = build_prompt(example["instruction"], prompt_mode, task)
        return [{"role": "user", "content": [image_content, {"type": "text", "text": text}]}]
    messages = []
    if adapter.system is not None:
        messages.append({"role": "system", "content": adapter.system})
    text = baselines.build_prompt(adapter, example["instruction"], task, example["img_size"])
    messages.append(
        {"role": "user", "content": [image_content, {"type": "text", "text": text}]}
    )
    return messages


def generate_batch(
    batch: Sequence[dict[str, Any]],
    processor: Any,
    model: Any,
    torch: Any,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    task: str = DEFAULT_TASK,
    adapter: Any = None,
) -> list[str]:
    conversations = []
    for example in batch:
        image_path = example_image_path(example)
        conversations.append(
            build_messages(
                example,
                {"type": "image", "url": image_path},
                prompt_mode,
                task,
                adapter,
            )
        )

    inputs = processor.apply_chat_template(
        conversations,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        enable_thinking=False,
    )
    prompt_length = inputs["input_ids"].shape[-1]
    inputs = inputs.to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )

    return [
        processor.decode(output_ids[index, prompt_length:], skip_special_tokens=True)
        for index in range(len(batch))
    ]


def vllm_chat(
    batch: Sequence[dict[str, Any]],
    llm: Any,
    sampling_params: Any,
    max_pixels: int | None,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    task: str = DEFAULT_TASK,
    adapter: Any = None,
) -> list[Any]:
    """Send one chat request for the batch and return the raw outputs."""
    from PIL import Image

    conversations = []
    for example in batch:
        with Image.open(example_image_path(example)) as image:
            image_pil = image.convert("RGB")
        conversations.append(
            build_messages(
                example,
                {"type": "image_pil", "image_pil": image_pil},
                prompt_mode,
                task,
                adapter,
            )
        )

    chat_kwargs = {"chat_template_kwargs": {"enable_thinking": False}}
    if max_pixels is not None:
        chat_kwargs["mm_processor_kwargs"] = {"max_pixels": max_pixels}
    return llm.chat(
        conversations,
        sampling_params=sampling_params,
        **chat_kwargs,
    )


def generate_batch_vllm(
    batch: Sequence[dict[str, Any]],
    llm: Any,
    sampling_params: Any,
    max_pixels: int | None,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    task: str = DEFAULT_TASK,
    adapter: Any = None,
) -> list[str]:
    outputs = vllm_chat(batch, llm, sampling_params, max_pixels, prompt_mode, task, adapter)
    return [output.outputs[0].text for output in outputs]


def generate_samples_vllm(
    batch: Sequence[dict[str, Any]],
    llm: Any,
    sampling_params: Any,
    max_pixels: int | None,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    task: str = DEFAULT_TASK,
) -> list[list[str]]:
    """Return the k sampled answers of every item from one request per batch."""
    outputs = vllm_chat(batch, llm, sampling_params, max_pixels, prompt_mode, task)
    samples = [[candidate.text for candidate in output.outputs] for output in outputs]
    counts = sorted({len(item) for item in samples})
    if counts != [sampling_params.n]:
        raise RuntimeError(
            f"vLLM returned {counts} samples per item instead of {sampling_params.n}."
        )
    return samples


def accuracy_block(correct: int, count: int) -> dict[str, Any]:
    return {
        "correct": correct,
        "item_count": count,
        "accuracy": correct / count,
        "accuracy_percent": round(100 * correct / count, 1),
    }


def category_accuracy(
    records: Sequence[dict[str, Any]], field: str, correct_key: str = "correct"
) -> dict[str, dict[str, Any]]:
    counts: dict[str, list[int]] = {}
    for record in records:
        value = record.get(field) or "unknown"
        # A list-valued field (OSWorld-G buckets, GUI types) counts the record
        # once under each of its categories.
        categories = value if isinstance(value, list) else [value]
        for category in categories:
            key = str(category)
            if key not in counts:
                counts[key] = [0, 0]
            counts[key][0] += int(record[correct_key])
            counts[key][1] += 1

    return {
        category: accuracy_block(correct, count)
        for category, (correct, count) in sorted(counts.items())
    }


PIXEL_TOLERANCES = (10, 25, 50, 100)
WIDTH_PERCENT_TOLERANCES = (1, 2, 5)


def final_point_of(record: dict[str, Any]) -> tuple[float, float] | None:
    point = record["prediction_normalized"]
    return (point[0], point[1]) if point else None


def pass1_point_of(record: dict[str, Any]) -> tuple[float, float] | None:
    return holo_point_to_normalized(record.get("holo_point_0_1000"))


def box_distance_px(
    record: dict[str, Any], point: tuple[float, float] | None
) -> float | None:
    """Return the pixel distance from a normalized point to the box, 0 inside it."""
    bbox = record["bbox_xyxy_pixels"]
    if point is None or bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    x = point[0] * record["img_size_wh"][0]
    y = point[1] * record["img_size_wh"][1]
    return math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2))


def near_miss_metrics(
    records: Sequence[dict[str, Any]],
    correct_key: str = "correct",
    point_of: Any = final_point_of,
) -> dict[str, Any]:
    """Return exact accuracy, hit rates near the box, and the median miss distance."""
    distances = [box_distance_px(record, point_of(record)) for record in records]
    correct = [int(record[correct_key]) for record in records]
    count = len(records)
    misses = [
        distance
        for distance, hit in zip(distances, correct)
        if not hit and distance is not None
    ]
    return {
        **accuracy_block(sum(correct), count),
        "within_px": {
            str(tolerance): accuracy_block(
                sum(
                    distance is not None and distance <= tolerance
                    for distance in distances
                ),
                count,
            )
            for tolerance in PIXEL_TOLERANCES
        },
        "within_width_percent": {
            str(percent): accuracy_block(
                sum(
                    distance is not None
                    and distance <= record["img_size_wh"][0] * percent / 100
                    for record, distance in zip(records, distances)
                ),
                count,
            )
            for percent in WIDTH_PERCENT_TOLERANCES
        },
        "median_miss_distance_px": statistics.median(misses) if misses else None,
        "group_accuracy": category_accuracy(records, "group", correct_key),
        "ui_type_accuracy": category_accuracy(records, "ui_type", correct_key),
    }


def vote_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return the greedy near-miss metrics and the medoid accuracy of a sampled run."""
    return {
        "greedy": near_miss_metrics(records, "correct_greedy", point_of=pass1_point_of),
        "medoid": accuracy_block(
            sum(int(record["correct_medoid"]) for record in records), len(records)
        ),
    }


def record_refused(record: dict[str, Any]) -> bool:
    """True when the answer was the {"not_found": true} refusal marker."""
    if "not_found" in record:
        return bool(record["not_found"])
    return parse_answer(record.get("raw_answer")) == NOT_FOUND


def record_unparseable(record: dict[str, Any]) -> bool:
    """True when the raw answer is neither valid for its task nor a refusal."""
    if "unparseable" in record:
        # Adapter runs store the parse result at creation; re-parsing the raw
        # answer with the Holo parsers would misclassify baseline answers.
        return bool(record["unparseable"])
    answer = record.get("raw_answer")
    if answer is None:
        return False
    return parse_task_answer(answer, record.get("task", DEFAULT_TASK)) is None


def refusal_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Refusal scoring per docs/answer-format.md: accuracy on present items,
    refusal accuracy on absent items, false-refusal rate on present items, and
    unparseable counts. Absent items have no box, so near-miss skips them."""
    present = [record for record in records if record.get("target_present", True)]
    absent = [record for record in records if not record.get("target_present", True)]
    block: dict[str, Any] = {
        "present": (
            accuracy_block(sum(int(r["correct"]) for r in present), len(present))
            if present
            else None
        ),
        "absent": (
            accuracy_block(sum(int(r["correct"]) for r in absent), len(absent))
            if absent
            else None
        ),
        "false_refusal": None,
        "unparseable": {
            "count": sum(1 for r in records if record_unparseable(r)),
            "present": sum(1 for r in present if record_unparseable(r)),
            "absent": sum(1 for r in absent if record_unparseable(r)),
        },
    }
    if present:
        false_refusals = sum(1 for r in present if record_refused(r))
        rate = false_refusals / len(present)
        block["false_refusal"] = {
            "count": false_refusals,
            "rate": rate,
            "rate_percent": round(100 * rate, 1),
        }
    return block


def box_record_centre_hit(record: dict[str, Any]) -> bool:
    """True when the centre of the predicted box lands inside the target box."""
    pred_box = record.get("pred_box")
    bbox = record.get("bbox_xyxy_pixels")
    if not pred_box or not bbox:
        return False
    centre = (
        (pred_box[0] + pred_box[2]) / 2000.0,
        (pred_box[1] + pred_box[3]) / 2000.0,
    )
    return hit_test(centre, bbox, record["img_size_wh"])


def box_task_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Box-run summary per docs/answer-format.md: the IoU >= 0.5 rate and the
    target-centre hit rate over present items."""
    present = [record for record in records if record.get("target_present", True)]
    if not present:
        return {"box_iou50": None, "box_centre_hit": None}
    return {
        "box_iou50": sum(
            1
            for record in present
            if record.get("iou") is not None and record["iou"] >= BOX_IOU_THRESHOLD
        )
        / len(present),
        "box_centre_hit": sum(1 for record in present if box_record_centre_hit(record))
        / len(present),
    }


def drag_task_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Drag-run summary per docs/answer-format.md: the both-endpoints hit rate
    and the per-endpoint rates over present items."""
    present = [record for record in records if record.get("target_present", True)]
    if not present:
        return {"drag_hit": None, "drag_start_hit": None, "drag_end_hit": None}
    return {
        "drag_hit": sum(int(record["correct"]) for record in present) / len(present),
        "drag_start_hit": sum(1 for record in present if record.get("drag_start_hit"))
        / len(present),
        "drag_end_hit": sum(1 for record in present if record.get("drag_end_hit"))
        / len(present),
    }


def metrics_log_fields(
    metrics: dict[str, Any],
    pass1_metrics: dict[str, Any] | None = None,
    vote: dict[str, Any] | None = None,
    refusal: dict[str, Any] | None = None,
) -> str:
    """Format near-miss metrics as log-line fields, then any refusal, pass-1 or vote accuracy."""
    median_miss = metrics["median_miss_distance_px"]
    fields = [
        f"hit_le_{tolerance}px={rate['accuracy_percent']:.1f}%"
        for tolerance, rate in metrics["within_px"].items()
    ]
    fields += [
        f"hit_le_{percent}pct_width={rate['accuracy_percent']:.1f}%"
        for percent, rate in metrics["within_width_percent"].items()
    ]
    fields.append(
        f"median_miss_px={median_miss:.1f}"
        if median_miss is not None
        else "median_miss_px=na"
    )
    fields += [
        f"group_{group}={rate['accuracy_percent']:.1f}%"
        for group, rate in metrics["group_accuracy"].items()
    ]
    fields += [
        f"ui_type_{ui_type}={rate['accuracy_percent']:.1f}%"
        for ui_type, rate in metrics["ui_type_accuracy"].items()
    ]
    if refusal is not None:
        absent = refusal["absent"]
        if absent is not None:
            fields.append(f"refusal_accuracy={absent['accuracy_percent']:.1f}%")
        false_refusal = refusal["false_refusal"]
        if false_refusal is not None and (
            false_refusal["count"] or absent is not None
        ):
            fields.append(f"false_refusal_rate={false_refusal['rate_percent']:.1f}%")
        if refusal["unparseable"]["count"]:
            fields.append(f"unparseable={refusal['unparseable']['count']}")
    if pass1_metrics is not None:
        fields.append(f"pass1_accuracy={pass1_metrics['accuracy_percent']:.1f}%")
    if vote is not None:
        fields.append(f"greedy_accuracy={vote['greedy']['accuracy_percent']:.1f}%")
        fields.append(f"medoid_accuracy={vote['medoid']['accuracy_percent']:.1f}%")
    return " ".join(fields)


def package_versions(torch: Any) -> dict[str, str | None]:
    distributions = {
        "transformers": "transformers",
        "vllm": "vllm",
        "huggingface_hub": "huggingface-hub",
        "accelerate": "accelerate",
        "Pillow": "Pillow",
        "flash_linear_attention": "flash-linear-attention",
        "causal_conv1d": "causal-conv1d",
        "ninja": "ninja",
        "peft": "peft",
    }
    versions: dict[str, str | None] = {"torch": str(torch.__version__)}
    for key, distribution in distributions.items():
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def optional_import_status() -> dict[str, bool]:
    status = {}
    for module_name in ("fla", "causal_conv1d"):
        try:
            importlib.import_module(module_name)
        except ImportError:
            status[module_name] = False
        else:
            status[module_name] = True
    return status


def report_progress(
    records: Sequence[dict[str, Any]], total: int, stop_event: threading.Event
) -> None:
    while not stop_event.wait(15):
        print(f"Progress {len(records)}/{total} items.", flush=True)


def write_results(
    out_path: Path,
    summary: dict[str, Any],
) -> Path:
    out_path, jsonl_path = result_paths(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary["predictions_jsonl"] = str(jsonl_path)
    with out_path.open("w", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return jsonl_path


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if baselines is None and not is_holo_or_deixis(args.model):
        raise SystemExit(
            f"{args.model} needs its adapter from harness/baselines.py, which could "
            "not be imported. Upload baselines.py next to eval_screenspot_pro.py; "
            "tools/colab-harness-run.sh does this."
        )
    if args.samples and (args.engine != "vllm" or args.zoom):
        raise SystemExit(
            "HARNESS_SAMPLES needs the vllm engine and does not combine with --zoom."
        )
    if args.task != DEFAULT_TASK and (args.zoom or args.samples):
        raise SystemExit("--task box/drag does not combine with --zoom or --samples.")
    baseline_adapter = baselines.adapter_for_model(args.model) if baselines is not None else None
    if baseline_adapter is not None and (args.zoom or args.samples):
        raise SystemExit("Baseline adapters do not combine with --zoom or --samples.")
    adapter_kwargs = {"adapter": baseline_adapter} if baseline_adapter is not None else {}
    started = time.monotonic()
    try:
        torch, gpu_name = require_supported_gpu()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"GPU: {gpu_name}", flush=True)
    ensure_runtime_packages(args.engine)

    print(f"Checking model reference: {args.model}@{args.revision}", flush=True)
    adapter = has_lora_adapter(args.model)

    if args.items is not None:
        benchmark_label = "ITEMS"
        print(
            f"Reading items from {args.items} "
            f"(task: {args.task}, prompt mode: {args.prompt_mode}).",
            flush=True,
        )
        examples = load_items_file(args.items, Path(".cache") / "items", args.task)
    else:
        benchmark_label = BENCHMARK_LABELS[args.benchmark]
        print(
            f"Reading annotations for {BENCHMARK_NAMES[args.benchmark]} "
            f"(prompt mode: {args.prompt_mode}).",
            flush=True,
        )
        examples = load_benchmark_examples(
            args.benchmark,
            Path(".cache"),
            osworld_g_instructions=args.osworld_g_instructions,
            osworld_g_hit=args.osworld_g_hit,
        )
    for example in examples:
        example.setdefault("task", args.task)
    if args.subset is not None:
        subset_ids = load_subset_ids(args.subset)
        if args.items is None:
            examples = subset_examples(examples, subset_ids)
        else:
            examples = subset_examples(
                examples, subset_ids, load_item_ids(args.items), args.task
            )
    if args.limit is not None:
        examples = examples[: args.limit]
    if not examples:
        raise RuntimeError("The selected split contains no examples.")
    if args.task == "box":
        missing = [
            str(example["id"])
            for example in examples
            if example.get("target_present", True) and not example.get("bbox")
        ]
        if missing:
            raise SystemExit(
                f"--task box needs a target box on every present item; "
                f"{len(missing)} miss it, such as {missing[0]}."
            )
    if args.task == "drag":
        missing = [
            str(example["id"])
            for example in examples
            if example.get("target_present", True)
            and not (example.get("drag_start") and example.get("drag_end"))
        ]
        if missing:
            raise SystemExit(
                f"--task drag needs drag_start and drag_end on every present item; "
                f"{len(missing)} miss them, such as {missing[0]}."
            )

    present_count = sum(1 for example in examples if example.get("target_present", True))
    source_name = str(args.items) if args.items is not None else BENCHMARK_NAMES[args.benchmark]
    print(
        f"Loaded {len(examples)} annotation rows from {source_name} "
        f"({present_count} present, {len(examples) - present_count} absent refusal targets).",
        flush=True,
    )
    out_path, jsonl_path = result_paths(args.out)
    records = load_existing_results(jsonl_path)
    if args.zoom and any("correct_pass1" not in record for record in records):
        raise SystemExit(
            f"{jsonl_path} holds records from a run without zoom. "
            "Point HARNESS_OUT at a new prefix."
        )
    if args.samples and any(
        "correct_greedy" not in record
        or len(record["sample_points"]) != args.samples
        for record in records
    ):
        raise SystemExit(
            f"{jsonl_path} holds records from a run with other sample settings. "
            "Point HARNESS_OUT at a new prefix."
        )
    pending = unscored_examples(examples, records)
    total_items = len(records) + len(pending)
    stop_event = threading.Event()
    progress_thread = None
    if pending:
        progress_thread = threading.Thread(
            target=report_progress,
            args=(records, total_items, stop_event),
            daemon=True,
        )
        progress_thread.start()
    try:
        if pending:
            print(f"Loading model with the {args.engine} engine.", flush=True)
            schema = (
                TASK_REFUSAL_SCHEMAS[args.task]
                if args.prompt_mode == "refusal"
                else TASK_SCHEMAS[args.task]
            )
            if baseline_adapter is not None:
                # Baseline adapters answer in the model's own format: no schema.
                schema = None
            if args.engine == "vllm":
                if adapter:
                    raise RuntimeError("The vLLM engine does not support PEFT LoRA adapters.")
                model, sampling_params = load_vllm_model(args.model, args.revision, schema)
                sample_params = (
                    load_sample_params(args.samples, args.temperature, schema)
                    if args.samples
                    else None
                )

                def scorer(batch: Sequence[dict[str, Any]]) -> list[str]:
                    return generate_batch_vllm(
                        batch, model, sampling_params, args.max_pixels, args.prompt_mode, args.task,
                        **adapter_kwargs,
                    )

                def sampler(batch: Sequence[dict[str, Any]]) -> list[list[str]]:
                    return generate_samples_vllm(
                        batch, model, sample_params, args.max_pixels, args.prompt_mode, args.task
                    )
            else:
                processor, model = load_model(
                    args.model, args.revision, torch, args.max_pixels, adapter
                )
                sampler = None

                def scorer(batch: Sequence[dict[str, Any]]) -> list[str]:
                    return generate_batch(batch, processor, model, torch, args.prompt_mode, args.task, **adapter_kwargs)

            def report_chunk(updated_records: Sequence[dict[str, Any]]) -> None:
                batch_end = len(updated_records)
                print(
                    f"Progress {batch_end}/{total_items} accuracy="
                    f"{100 * sum(int(record['correct']) for record in updated_records) / len(updated_records):.1f}%",
                    flush=True,
                )

            score_examples(
                pending,
                scorer,
                jsonl_path,
                args.batch_size,
                records=records,
                on_chunk=report_chunk,
                zoom_factor=args.zoom_factor if args.zoom else None,
                sampler=sampler if args.samples else None,
                vote_radius=args.vote_radius,
                adapter=baseline_adapter,
            )

        records = load_existing_results(jsonl_path)
    finally:
        stop_event.set()
        if progress_thread is not None:
            progress_thread.join()

    correct_count = sum(int(record["correct"]) for record in records)
    accuracy = correct_count / len(records)
    versions = package_versions(torch)
    refusal = refusal_metrics(records)
    if args.items is not None:
        source_summary = {
            "benchmark": "DeixisBench items",
            "dataset_repo": None,
            "dataset_revision": None,
            "split": str(args.items),
        }
    else:
        source_summary = {
            "benchmark": BENCHMARK_NAMES[args.benchmark],
            "dataset_repo": BENCHMARK_SOURCES[args.benchmark]["dataset_repo"],
            "dataset_revision": BENCHMARK_SOURCES[args.benchmark]["dataset_revision"],
            "split": BENCHMARK_SOURCES[args.benchmark]["split"],
        }
    task_metrics = {
        "box_iou50": None,
        "box_centre_hit": None,
        "drag_hit": None,
        "drag_start_hit": None,
        "drag_end_hit": None,
    }
    if args.task == "box":
        task_metrics.update(box_task_metrics(records))
    elif args.task == "drag":
        task_metrics.update(drag_task_metrics(records))
    summary = {
        **source_summary,
        "subset": str(args.subset) if args.subset is not None else None,
        "task": args.task,
        "items": str(args.items) if args.items is not None else None,
        "prompt_mode": args.prompt_mode,
        "osworld_g_instructions": (
            args.osworld_g_instructions if args.benchmark == "osworld_g" else None
        ),
        "osworld_g_hit": args.osworld_g_hit if args.benchmark == "osworld_g" else None,
        "model": args.model,
        "model_revision": args.revision,
        "adapter": baseline_adapter.name if baseline_adapter is not None else None,
        "engine": args.engine,
        "constrained": args.engine == "vllm" and baseline_adapter is None,
        "vllm_version": versions["vllm"],
        "accuracy": accuracy,
        "accuracy_percent": round(100 * accuracy, 1),
        "correct_count": correct_count,
        "item_count": len(records),
        "application_group_accuracy": category_accuracy(records, "group"),
        "text_vs_icon_accuracy": category_accuracy(records, "ui_type"),
        "refusal": refusal,
        **task_metrics,
        "zoom": args.zoom,
        "zoom_factor": args.zoom_factor if args.zoom else None,
        "samples": args.samples,
        "sampling": (
            {"n": args.samples, "temperature": args.temperature, "top_p": SAMPLE_TOP_P}
            if args.samples
            else None
        ),
        "vote_radius": args.vote_radius,
        "near_miss": near_miss_metrics(records),
        "near_miss_pass1": (
            near_miss_metrics(records, "correct_pass1", point_of=pass1_point_of)
            if args.zoom
            else None
        ),
        "vote": vote_metrics(records) if args.samples else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "gpu_name": gpu_name,
        "max_pixels": args.max_pixels,
        "batch_size": args.batch_size,
        "decoding": {"strategy": "greedy", "temperature": 0.0, "max_new_tokens": 128},
        "package_versions": versions,
        "optional_imports": optional_import_status(),
    }
    write_results(out_path, summary)
    log_fields = metrics_log_fields(
        summary["near_miss"], summary["near_miss_pass1"], summary["vote"], refusal
    )
    task_log_fields = []
    if summary["box_iou50"] is not None:
        task_log_fields.append(f"box_iou50={100 * summary['box_iou50']:.1f}%")
        task_log_fields.append(f"box_centre_hit={100 * summary['box_centre_hit']:.1f}%")
    if summary["drag_hit"] is not None:
        task_log_fields.append(f"drag_hit={100 * summary['drag_hit']:.1f}%")
        task_log_fields.append(f"drag_start_hit={100 * summary['drag_start_hit']:.1f}%")
        task_log_fields.append(f"drag_end_hit={100 * summary['drag_end_hit']:.1f}%")
    if task_log_fields:
        log_fields = f"{log_fields} {' '.join(task_log_fields)}"
    print(
        f"{benchmark_label} accuracy={summary['accuracy_percent']:.1f}% "
        f"items={summary['item_count']} elapsed={summary['elapsed_seconds']:.1f}s "
        f"engine={args.engine} gpu={gpu_name} {log_fields}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
