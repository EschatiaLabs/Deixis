"""Pure scoring helpers for teacher labels: targets, hits, distances, logprobs.

The prompt, the answer format, and the bbox hit rule come from the eval
harness (harness/eval_screenspot_pro.py) so labels and benchmark scores use
the same semantics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from harness.eval_screenspot_pro import hit_test, holo_point_to_normalized

TOP_K_LOGPROBS = 64
DEFAULT_POINT_TOLERANCE_PX = 20.0


def target_of(record: dict[str, Any]) -> tuple[str, list[float]] | None:
    """Return ("bbox", xyxy) or ("point", xy) for a dataset record, else None."""
    bbox = record.get("bbox_xyxy")
    if bbox:
        return "bbox", [float(value) for value in bbox]
    point = record.get("point")
    if point:
        return "point", [float(value) for value in point]
    return None


def grid_to_pixels(
    grid_point: Sequence[int | float], image_wh: Sequence[int | float]
) -> tuple[float, float]:
    """Convert a [0, 1000] grid point to image pixels."""
    return (
        float(grid_point[0]) / 1000.0 * float(image_wh[0]),
        float(grid_point[1]) / 1000.0 * float(image_wh[1]),
    )


def score_point(
    grid_point: Sequence[int | float] | None,
    target: tuple[str, list[float]],
    image_wh: Sequence[int | float],
    point_tolerance_px: float,
) -> tuple[bool, float | None]:
    """Return (hit, distance_px) for a predicted [0, 1000] grid point.

    A bbox target is hit under the harness point-in-box rule and the distance
    is the pixel distance to the box, 0 inside it. A point target is hit
    within point_tolerance_px and the distance is the pixel distance to it.
    """
    if grid_point is None:
        return False, None
    kind, values = target
    x, y = grid_to_pixels(grid_point, image_wh)
    if kind == "bbox":
        distance = box_distance_px((x, y), values)
        normalized = holo_point_to_normalized((int(grid_point[0]), int(grid_point[1])))
        return hit_test(normalized, values, image_wh), distance
    distance = math.hypot(x - values[0], y - values[1])
    return distance <= point_tolerance_px, distance


def box_distance_px(
    point_px: Sequence[float], bbox_xyxy: Sequence[float]
) -> float:
    """Return the pixel distance from a pixel point to a box, 0 inside it."""
    x1, y1, x2, y2 = (float(value) for value in bbox_xyxy)
    x, y = float(point_px[0]), float(point_px[1])
    return math.hypot(max(x1 - x, 0.0, x - x2), max(y1 - y, 0.0, y - y2))


def sample_stats(sample_hits: Sequence[bool]) -> tuple[bool, float]:
    """Return (pass_at_k, hit_share) for the sampled answers of one record."""
    if not sample_hits:
        return False, 0.0
    hits = sum(1 for hit in sample_hits if hit)
    return hits > 0, hits / len(sample_hits)


def logprob_payload(completion: Any, top_k: int = TOP_K_LOGPROBS) -> dict[str, Any]:
    """Extract token ids and per-token top-k logprobs from a vLLM completion.

    completion is a vLLM CompletionOutput (or a test fake) with token_ids and
    logprobs, where logprobs[i] maps token id to an object with .logprob.
    """
    token_ids = [int(token_id) for token_id in completion.token_ids]
    topk_token_ids: list[list[int]] = []
    topk_logprobs: list[list[float]] = []
    for position in completion.logprobs or []:
        entries = sorted(
            position.items(), key=lambda item: item[1].logprob, reverse=True
        )[:top_k]
        topk_token_ids.append([int(token_id) for token_id, _ in entries])
        topk_logprobs.append([float(entry.logprob) for _, entry in entries])
    return {
        "answer_token_ids": token_ids,
        "topk_token_ids": topk_token_ids,
        "topk_logprobs": topk_logprobs,
    }
