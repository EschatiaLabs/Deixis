"""Click rewards and dynamic sampling for stage C GRPO.

Scores completions in Holo's integer [0, 1000] grid, the same space the
harness parses with parse_answer (imported through train/format.py):
a click hits when it lands inside the target box (inclusive edges, the
harness hit_test rule); point targets use a radius instead of a box.

ClickRewardConfig.mode selects the value of a scored click (--reward):

- binary: 1.0 for a hit, 0.0 otherwise.
- shaped (the original reward): 1.0 for a hit, otherwise a shaped term in
  [0, shaped_max] (default 0.5) that falls exponentially with the distance
  to the box in units of the box diagonal (point targets: distance beyond
  the radius in units of the diameter).
- gauss: exp(-0.5 * (((x-cx)/sx)^2 + ((y-cy)/sy)^2)) around the box centre
  with sx and sy half the box sides (floor 1 grid unit; point targets use
  the radius for both). The hit is then only a metric.

0.0 for unparseable output; a separate format reward checks parseability.
make_refusal_reward scores the not_found answers of docs/answer-format.md;
its click_mode picks how a click on a present target is scored (default binary).

Dynamic sampling (DAPO): a prompt whose group carries no signal is dropped by
zeroing its advantages, which removes it from the policy gradient. The keep
rule keys on hit variance for the binary reward (all-hit and all-miss groups
are dropped) and on reward variance for the shaped and Gaussian rewards (only
all-equal groups are dropped), so the continuous reward is never thrown away
(plan R-12). The kept share is logged per batch.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from .format import NOT_FOUND_ANSWER, harness  # noqa: F401 - re-exported: train.vista and tests import it from train.rewards

GRID = 1000.0
GAUSS_SIGMA_FLOOR = 1.0  # grid units
NOT_FOUND = harness.NOT_FOUND  # the harness parser's refusal marker
ABSENT_NEGATIVE_ADVANTAGE_SCALE = 0.5  # plan R-03: negative advantages on absent items x 0.5


@dataclass(frozen=True)
class ClickRewardConfig:
    shaped_max: float = 0.5
    shaped_tau: float = 1.0  # decay constant, in units of the box diagonal
    point_radius: float = 25.0  # grid units
    mode: str = "shaped"  # binary, shaped or gauss


def completion_text(completion: Any) -> str:
    """Text of a GRPO completion: conversational ([{"role", "content"}]) or raw."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        completion = [completion]
    if isinstance(completion, list):
        parts = []
        for message in completion:
            if not isinstance(message, dict):
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(
                    block.get("text", "") for block in content if isinstance(block, dict)
                )
        return "".join(parts)
    return ""


def parse_output(completion: Any) -> tuple[int, int] | str | None:
    """(x, y) grid point, NOT_FOUND for a refusal, or None for an invalid answer.

    The harness parser (lane/evals) returns NOT_FOUND for a refusal JSON, so
    both sides share one rule.
    """
    return harness.parse_answer(completion_text(completion))


def parse_click(completion: Any) -> tuple[int, int] | None:
    """Grid point of a completion via the harness parser, or None (invalid or a refusal)."""
    parsed = parse_output(completion)
    return parsed if isinstance(parsed, tuple) else None


def target_geometry(record: dict[str, Any]) -> dict[str, Any] | None:
    """Grid-space target columns for one record, or None when it has no target.

    Box records carry target_box [x1, y1, x2, y2] as grid floats; point
    records carry target_point [x, y]. The other column is None so both keys
    always exist for the reward kwargs.
    """
    width, height = (float(value) for value in record["image_wh"])
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")

    def grid(x: float, y: float) -> list[float]:
        return [
            min(GRID, max(0.0, GRID * x / width)),
            min(GRID, max(0.0, GRID * y / height)),
        ]

    bbox = record.get("bbox_xyxy")
    if bbox:
        x1, y1 = grid(float(bbox[0]), float(bbox[1]))
        x2, y2 = grid(float(bbox[2]), float(bbox[3]))
        return {"target_box": [x1, y1, x2, y2], "target_point": None}
    point = record.get("point")
    if point:
        return {"target_box": None, "target_point": grid(float(point[0]), float(point[1]))}
    return None


def box_distance(x: float, y: float, box: Sequence[float]) -> float:
    """Euclidean distance from a point to a box; 0 inside (edges inclusive)."""
    dx = max(box[0] - x, 0.0, x - box[2])
    dy = max(box[1] - y, 0.0, y - box[3])
    return math.hypot(dx, dy)


def gaussian_score(
    x: float,
    y: float,
    target_box: Sequence[float] | None = None,
    target_point: Sequence[float] | None = None,
    config: ClickRewardConfig = ClickRewardConfig(),
) -> float:
    """Box-normalised Gaussian of a click: 1.0 at the centre of the target.

    sx and sy are half the box sides (floor GAUSS_SIGMA_FLOOR grid units);
    point targets use the point radius for both.
    """
    if target_box is not None:
        cx = (target_box[0] + target_box[2]) / 2.0
        cy = (target_box[1] + target_box[3]) / 2.0
        sx = max(0.5 * (target_box[2] - target_box[0]), GAUSS_SIGMA_FLOOR)
        sy = max(0.5 * (target_box[3] - target_box[1]), GAUSS_SIGMA_FLOOR)
    elif target_point is not None:
        cx, cy = target_point
        sx = sy = max(config.point_radius, GAUSS_SIGMA_FLOOR)
    else:
        raise ValueError("a target box or a target point is required")
    return math.exp(-0.5 * ((x - cx) ** 2 / sx**2 + (y - cy) ** 2 / sy**2))


def click_score(
    parsed: tuple[int, int] | None,
    target_box: Sequence[float] | None = None,
    target_point: Sequence[float] | None = None,
    config: ClickRewardConfig = ClickRewardConfig(),
) -> tuple[float, bool]:
    """(reward, hit) for one parsed click against one target, per config.mode."""
    if parsed is None:
        return 0.0, False
    x, y = float(parsed[0]), float(parsed[1])
    if target_box is not None:
        distance = box_distance(x, y, target_box)
        inside = distance == 0.0
        diagonal = math.hypot(target_box[2] - target_box[0], target_box[3] - target_box[1])
        scale = max(diagonal, 1e-6)
    elif target_point is not None:
        distance = math.hypot(x - target_point[0], y - target_point[1]) - config.point_radius
        inside = distance <= 0.0
        scale = max(2.0 * config.point_radius, 1e-6)
    else:
        raise ValueError("a target box or a target point is required")
    if config.mode == "binary":
        return (1.0, True) if inside else (0.0, False)
    if config.mode == "gauss":
        return gaussian_score(x, y, target_box, target_point, config), inside
    if inside:
        return 1.0, True
    shaped = config.shaped_max * math.exp(-config.shaped_tau * distance / scale)
    return min(shaped, config.shaped_max), False


def keep_mask(hits: Sequence[bool], num_generations: int) -> list[bool]:
    """One bool per prompt: False when its group is all-hit or all-miss.

    Groups are consecutive runs of num_generations rows, matching how
    GRPOTrainer lays out generations (rewards.view(-1, num_generations)).
    """
    if num_generations < 1 or len(hits) % num_generations != 0:
        raise ValueError(f"{len(hits)} hits do not split into groups of {num_generations}")
    mask = []
    for start in range(0, len(hits), num_generations):
        group = hits[start : start + num_generations]
        mask.append(any(group) and not all(group))
    return mask


def reward_keep_mask(rewards: Sequence[float], num_generations: int) -> list[bool]:
    """One bool per prompt: False when every rollout of its group has the same reward.

    The continuous rewards (shaped, gauss) carry signal even when every
    rollout hits or every one misses, so for them the DAPO keep rule keys on
    reward variance instead of hit variance (plan R-12); keying on hits threw
    the continuous reward away. Identical answers give exactly equal rewards,
    so an all-equal group is still dropped.
    """
    if num_generations < 1 or len(rewards) % num_generations != 0:
        raise ValueError(f"{len(rewards)} rewards do not split into groups of {num_generations}")
    mask = []
    for start in range(0, len(rewards), num_generations):
        group = rewards[start : start + num_generations]
        mask.append(max(group) > min(group))
    return mask


def zero_dropped_advantages(advantages: Any, mask: Sequence[bool], num_generations: int) -> Any:
    """Zero the advantages of every row whose prompt was dropped."""
    rows = [kept for kept in mask for _ in range(num_generations)]
    if len(rows) != advantages.shape[0]:
        raise ValueError(f"mask covers {len(rows)} rows, advantages has {advantages.shape[0]}")
    drop = torch.tensor([not kept for kept in rows], dtype=torch.bool, device=advantages.device)
    advantages = advantages.clone()
    advantages[drop] = 0.0
    return advantages


def scale_negative_advantages(
    advantages: Any, absent: Sequence[bool], scale: float = ABSENT_NEGATIVE_ADVANTAGE_SCALE
) -> Any:
    """Multiply the negative advantages of absent-target rows by scale (plan R-03)."""
    if len(absent) != advantages.shape[0]:
        raise ValueError(f"{len(absent)} absent flags, advantages has {advantages.shape[0]} rows")
    advantages = advantages.clone()
    negative = torch.tensor(list(absent), dtype=torch.bool, device=advantages.device) & (advantages < 0)
    advantages[negative] *= scale
    return advantages


class DynamicSamplingTracker:
    """Collects per-batch hit flags from the click reward and reports kept share.

    GRPOTrainer calls the reward functions once per generation batch, on the
    local process's rows, so last_mask and last_hits line up with the process
    slice of the advantages the trainer returns. The keep mask keys on hit
    variance, or on reward variance when the caller passes the rewards
    (shaped and gauss, plan R-12); last_hits always holds the hit flags.
    """

    def __init__(self, num_generations: int) -> None:
        self.num_generations = num_generations
        self.last_mask: list[bool] | None = None
        self.last_hits: list[bool] | None = None
        self.kept = 0
        self.total = 0

    def update(
        self,
        hits: Sequence[bool],
        log_metric: Callable[[str, float], None] | None = None,
        rewards: Sequence[float] | None = None,
    ) -> None:
        mask = keep_mask(hits, self.num_generations) if rewards is None else reward_keep_mask(rewards, self.num_generations)
        self.last_mask = mask
        self.last_hits = list(hits)
        self.kept += sum(mask)
        self.total += len(mask)
        if log_metric is not None and mask:
            log_metric("dynamic_sampling/kept_share", sum(mask) / len(mask))

    def pop_mask(self) -> list[bool] | None:
        mask, self.last_mask = self.last_mask, None
        return mask


def make_click_reward(config: ClickRewardConfig, tracker: DynamicSamplingTracker):
    """TRL reward func: hit 1.0 / shaped / 0 (per config.mode), feeding the dynamic sampling tracker.

    Logs click/hit_rate, the share of rollouts inside the target, apart from
    the shaped and Gaussian reward values. Binary keys the keep mask on hit
    variance; shaped and gauss key it on reward variance (plan R-12).
    """

    def click_reward(completions, target_box, target_point, log_metric=None, **kwargs):
        rewards, hits = [], []
        for completion, box, point in zip(completions, target_box, target_point, strict=True):
            reward, hit = click_score(parse_click(completion), box, point, config)
            rewards.append(reward)
            hits.append(hit)
        tracker.update(hits, log_metric, None if config.mode == "binary" else rewards)
        if log_metric is not None and hits:
            log_metric("click/hit_rate", sum(hits) / len(hits))
        return rewards

    return click_reward


def make_refusal_reward(
    config: ClickRewardConfig, tracker: DynamicSamplingTracker, *, click_mode: str = "binary"
):
    """TRL reward func for docs/answer-format.md, replacing the click and format rewards.

    Present target: a click is scored by click_score in click_mode (binary:
    hit +1, miss 0; shaped and gauss give a near miss partial credit),
    not_found -1. Absent target (target_absent rows): not_found +1, any
    click 0. A correct refusal counts as a hit for the dynamic sampling
    tracker. Binary keys the keep mask on hit variance; shaped and gauss key
    it on reward variance.
    """
    click_config = replace(config, mode=click_mode)

    def refusal_reward(completions, target_box, target_point, target_absent, log_metric=None, **kwargs):
        rewards, hits = [], []
        present = present_hits = present_refusals = 0
        absent = absent_refusals = unparseable = 0
        for completion, box, point, is_absent in zip(
            completions, target_box, target_point, target_absent, strict=True
        ):
            parsed = parse_output(completion)
            unparseable += parsed is None
            if is_absent:
                absent += 1
                correct = parsed == NOT_FOUND
                absent_refusals += correct
                rewards.append(1.0 if correct else 0.0)
                hits.append(correct)
                continue
            present += 1
            if parsed == NOT_FOUND:
                present_refusals += 1
                rewards.append(-1.0)
                hits.append(False)
                continue
            reward, hit = click_score(parsed, box, point, click_config)
            present_hits += hit
            rewards.append(reward)
            hits.append(hit)
        tracker.update(hits, log_metric, None if click_mode == "binary" else rewards)
        if log_metric is not None and completions:
            log_metric("refusal/unparseable_rate", unparseable / len(completions))
        if log_metric is not None and present:
            log_metric("click/hit_rate", present_hits / present)  # accuracy on present items
            log_metric("refusal/false_refusal_rate", present_refusals / present)
        if log_metric is not None and absent:
            log_metric("refusal/absent_refusal_rate", absent_refusals / absent)
        return rewards

    return refusal_reward


def format_reward(completions, **kwargs):
    """TRL reward func: 1.0 when the completion parses as a harness click."""
    return [1.0 if parse_click(completion) is not None else 0.0 for completion in completions]
