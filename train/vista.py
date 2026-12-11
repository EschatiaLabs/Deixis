"""VISTA groups for stage C GRPO (arXiv 2606.14579).

TRL's GRPOTrainer repeats one prompt num_generations times and samples every
copy on the same image. VISTA builds the group from views of one screen
instead: view 0 is the full screenshot, the others are random crops of scale
0.5 to 1.0 (aspect kept) that keep the whole target box inside, with the
target remapped exactly to the crop's 0-1000 grid. One rollout per view, and
the rollouts of the K views form one GRPO group.

VistaGRPOTrainer adds small overrides to DynamicSamplingGRPOTrainer, since
TRL has no hook for either:

- _generate_and_score_completions rewrites the repeated rows of each group to
  the views before TRL generates and scores them (colocate vLLM and
  transformers generation take the image of every row).
- Self-verified anchor: when at least one rollout of a group hits the target
  (the maximum reward of the binary and shaped rewards), the oracle answer of
  one random view (the box centre) is trained as an extra sequence whose loss
  weight is the group's maximum advantage. The anchor never enters the reward
  table, so it stays outside the group mean and std and outside every reward
  metric. TRL cannot take an extra row once the group baseline is computed,
  so _prepare_inputs hands the anchor rows of a generation batch to its first
  micro-batch and compute_loss adds their term:
  -A_max * sum_t log p(oracle_t) with TRL's dapo normalization, which at
  importance ratio 1 is the gradient an extra sequence with advantage A_max
  gets. Other loss types are rejected: their normalizers change with the
  extra rows.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from trl.data_utils import prepare_multimodal_messages
from trl.trainer.utils import pad

from .grpo import DynamicSamplingGRPOTrainer
from .rewards import GRID, NOT_FOUND_ANSWER

VISTA_MIN_SCALE = 0.5


@dataclass(frozen=True)
class View:
    crop: tuple[int, int, int, int] | None  # xyxy pixels in the screenshot, None: the full screen
    target_box: list[float] | None  # grid coordinates inside the view
    target_point: list[float] | None


def remap_to_crop(grid: float, full: int, origin: int, size: int) -> float:
    """Grid coordinate of the screenshot at the same pixel inside the crop.

    A grid coordinate g is the pixel g * full / 1000; the crop places that
    pixel at (g * full / 1000 - origin) / size of its width, so the same
    pixel is at (g * full - 1000 * origin) / size on the crop's grid.
    """
    return (grid * full - 1000.0 * origin) / size


def _random_crop(width: int, height: int, box: Sequence[float], rng: random.Random) -> tuple[int, int, int, int]:
    """Random crop of scale VISTA_MIN_SCALE to 1.0 (aspect kept) that contains every pixel of the box."""
    scale = max(rng.uniform(VISTA_MIN_SCALE, 1.0), (box[2] - box[0]) / width, (box[3] - box[1]) / height)
    # Integer pixels: the box covers the pixel columns floor(left) to ceil(right) - 1,
    # so the crop is never smaller than that, whatever the rounded scale gives.
    crop_w = min(width, max(1, round(scale * width), math.ceil(box[2]) - math.floor(box[0])))
    crop_h = min(height, max(1, round(scale * height), math.ceil(box[3]) - math.floor(box[1])))
    x0 = rng.randint(max(0, math.ceil(box[2]) - crop_w), min(math.floor(box[0]), width - crop_w))
    y0 = rng.randint(max(0, math.ceil(box[3]) - crop_h), min(math.floor(box[1]), height - crop_h))
    return x0, y0, x0 + crop_w, y0 + crop_h


def _view(crop, width: int, height: int, target_box: Sequence[float] | None, target_point) -> View:
    """A crop with the target remapped exactly to its grid."""
    x0, y0, x1, y1 = crop

    def remap(x: float, y: float) -> list[float]:
        return [remap_to_crop(x, width, x0, x1 - x0), remap_to_crop(y, height, y0, y1 - y0)]

    if target_box is not None:
        return View(crop, remap(target_box[0], target_box[1]) + remap(target_box[2], target_box[3]), None)
    return View(crop, None, remap(*target_point))


def vista_views(
    image_size: Sequence[int],
    target_box: Sequence[float] | None,
    target_point: Sequence[float] | None,
    count: int,
    rng: random.Random,
) -> list[View]:
    """The `count` views of one screenshot: the full screen, then random crops.

    Box targets keep the whole box inside every crop; a point target is a
    degenerate box. An absent target has nothing to keep inside, so every
    view is the full screen.
    """
    width, height = int(image_size[0]), int(image_size[1])
    full = View(
        None,
        list(target_box) if target_box is not None else None,
        list(target_point) if target_point is not None else None,
    )
    if target_box is not None:
        pixel_box = (
            target_box[0] * width / GRID,
            target_box[1] * height / GRID,
            target_box[2] * width / GRID,
            target_box[3] * height / GRID,
        )
    elif target_point is not None:
        pixel_box = (
            target_point[0] * width / GRID,
            target_point[1] * height / GRID,
            target_point[0] * width / GRID,
            target_point[1] * height / GRID,
        )
    else:
        return [full] * count
    views = [full]
    for _ in range(1, count):
        crop = _random_crop(width, height, pixel_box, rng)
        views.append(_view(crop, width, height, target_box, target_point))
    return views


def oracle_answer(view: View) -> str:
    """The oracle answer of a view: box centre or point on its 0-1000 grid, else not_found."""
    if view.target_box is not None:
        x = (view.target_box[0] + view.target_box[2]) / 2.0
        y = (view.target_box[1] + view.target_box[3]) / 2.0
    elif view.target_point is not None:
        x, y = view.target_point
    else:
        return NOT_FOUND_ANSWER
    return json.dumps({"x": _grid_int(x), "y": _grid_int(y)})


def _grid_int(value: float) -> int:
    return int(min(1000, max(0, round(value))))


class VistaGRPOTrainer(DynamicSamplingGRPOTrainer):
    """GRPO over crop views of one screen, with the optional self-verified anchor."""

    def __init__(self, *args, vista_views: int, vista_anchor: bool = False, seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        if vista_views != self.num_generations:
            raise ValueError(f"vista_views ({vista_views}) must equal num_generations ({self.num_generations})")
        if vista_anchor and self.loss_type != "dapo":
            raise NotImplementedError(f"the VISTA anchor needs loss_type='dapo', got '{self.loss_type}'")
        self.vista_views = vista_views
        self.vista_anchor = vista_anchor
        self._rng = random.Random(seed)
        self._views: list[list[View]] | None = None  # views of the last generation batch
        self._anchors: dict[str, Any] | None = None  # anchor rows of the last generation batch

    def _generate_and_score_completions(self, inputs):
        self._views = self._assign_views(inputs) if self.model.training else None
        return super()._generate_and_score_completions(inputs)

    def _after_scoring(self, inputs, output) -> None:
        super()._after_scoring(inputs, output)
        if self.vista_anchor and self.model.training:
            self._anchors = self._build_anchors(inputs, self._views, output)

    def _prepare_inputs(self, generation_batch):
        inputs = super()._prepare_inputs(generation_batch)
        # Anchors ride on the first micro-batch of every pass over a generation batch.
        if self._anchors and self.model.training and self._step % self.args.steps_per_generation == 0:
            return {**inputs, "vista_anchor": self._anchors}
        return inputs

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        anchors = inputs.get("vista_anchor")
        if anchors is not None:
            loss = loss + self._anchor_loss(model, anchors)
        return loss

    def _assign_views(self, inputs) -> list[list[View]]:
        """Row j of a group gets view j: its crop as image and the target remapped to it."""
        views = []
        for start in range(0, len(inputs), self.num_generations):
            rows = inputs[start : start + self.num_generations]
            image = rows[0]["images"][0]
            group = vista_views(
                image.size, rows[0]["target_box"], rows[0]["target_point"], self.num_generations, self._rng
            )
            for row, view in zip(rows, group, strict=True):
                if view.crop is not None:
                    row["images"] = [image.crop(view.crop)]
                row["target_box"], row["target_point"] = view.target_box, view.target_point
            views.append(group)
        return views

    def _build_anchors(self, inputs, views, output) -> dict[str, Any] | None:
        """Anchor rows of the groups with a hit and a positive maximum advantage, or None."""
        hits = self._dynamic_sampling.last_hits
        if hits is None or len(hits) != len(inputs):
            raise RuntimeError("the dynamic sampling tracker holds no hits for this generation batch")
        advantages = output["advantages"]
        anchors = []
        for group, group_views in enumerate(views):
            rows = slice(group * self.num_generations, (group + 1) * self.num_generations)
            top = float(advantages[rows].max())
            if any(hits[rows]) and top > 0:
                index = self._rng.randrange(self.num_generations)
                row = inputs[group * self.num_generations + index]
                anchors.append((row["prompt"], row["images"][0], group_views[index], top))
        self._metrics["train"]["vista/anchor_share"].append(len(anchors) / len(views))
        return self._anchor_tensors(anchors, output["num_items_in_batch"]) if anchors else None

    def _render(self, messages, add_generation_prompt=False) -> str:
        return self.processing_class.apply_chat_template(
            messages,
            tools=self.tools or None,
            chat_template=self.chat_template,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            **self.chat_template_kwargs,
        )

    def _anchor_tensors(self, anchors, num_items_in_batch) -> dict[str, Any]:
        """Model inputs of the anchor rows: prompt (left-padded) + oracle answer (right-padded)."""
        device = self.accelerator.device
        type_keys = ("mm_token_type_ids", "token_type_ids")
        prompts, completions, token_types, images, advantages = [], [], [], [], []
        for messages, image, view, advantage in anchors:
            prepared = prepare_multimodal_messages(messages, images=[image])
            # One image for one text, nested like the image lists TRL passes for a batch.
            prompt_inputs = self.processing_class(
                images=[[image]], text=[self._render(prepared, add_generation_prompt=True)], return_tensors="pt"
            )
            answer = {"role": "assistant", "content": [{"type": "text", "text": oracle_answer(view)}]}
            full_inputs = self.processing_class(
                images=[[image]],
                text=[self._render(prepared + [answer])],
                return_tensors="pt",
            )
            prompt_ids, full_ids = prompt_inputs["input_ids"][0], full_inputs["input_ids"][0]
            if not torch.equal(full_ids[: prompt_ids.numel()], prompt_ids):
                raise RuntimeError("the chat template does not keep the prompt as a prefix of its answer")
            # Like a sampled completion (TRL's _generate_single_turn): stop at the first end-of-turn token.
            completion = full_ids[prompt_ids.numel() :]
            eos = next(
                (position + 1 for position, token in enumerate(completion.tolist()) if token in self.eos_token_ids),
                completion.numel(),
            )
            prompts.append(prompt_ids)
            completions.append(completion[:eos])
            token_types.append({key: full_inputs[key][0] for key in type_keys if key in full_inputs})
            images.append((full_inputs["pixel_values"], full_inputs["image_grid_thw"]))
            advantages.append(advantage)
        pad_token = self._tokenizer.pad_token_id
        ones = [torch.ones_like(ids, dtype=torch.long) for ids in prompts]
        prompt_ids = pad(prompts, padding_value=pad_token, padding_side="left").to(device)
        prompt_mask = pad(ones, padding_value=0, padding_side="left").to(device)
        completion_ids = pad(completions, padding_value=pad_token, padding_side="right").to(device)
        completion_mask = pad(
            [torch.ones_like(ids, dtype=torch.long) for ids in completions], padding_value=0, padding_side="right"
        ).to(device)
        batch = {
            "input_ids": torch.cat([prompt_ids, completion_ids], dim=1),
            "attention_mask": torch.cat([prompt_mask, completion_mask], dim=1),
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "pixel_values": torch.cat([pixels for pixels, _ in images]).to(device),
            "image_grid_thw": torch.cat([grid for _, grid in images]).to(device),
            "advantages": torch.tensor(advantages, dtype=torch.float32, device=device),
            "num_items_in_batch": num_items_in_batch,
        }
        for key in token_types[0]:
            rows = []
            for types, ids in zip(token_types, prompts, strict=True):
                row = torch.zeros(prompt_ids.size(1) + completion_ids.size(1), dtype=types[key].dtype)
                offset = prompt_ids.size(1) - ids.numel()  # left padding, then the full conversation
                row[offset : offset + types[key].numel()] = types[key]
                rows.append(row)
            batch[key] = torch.stack(rows).to(device)
        return batch

    def _anchor_loss(self, model, anchors) -> torch.Tensor:
        """-A_max * sum_t log p(oracle_t) over the anchor rows, with TRL's dapo normalizer."""
        logps, _, _ = self._get_per_token_logps_and_entropies(
            model,
            anchors["input_ids"],
            anchors["attention_mask"],
            logits_to_keep=anchors["completion_ids"].size(1),
            batch_size=self.args.per_device_train_batch_size,
            num_images=[1] * anchors["input_ids"].size(0),
            pixel_values=anchors["pixel_values"],
            image_grid_thw=anchors["image_grid_thw"],
            mm_token_type_ids=anchors.get("mm_token_type_ids"),
            token_type_ids=anchors.get("token_type_ids"),
        )
        per_row = (logps * anchors["completion_mask"]).sum(dim=1)
        normalizer = anchors["num_items_in_batch"].clamp(min=1.0) / self.accelerator.num_processes
        normalizer = normalizer * self.current_gradient_accumulation_steps / self.args.steps_per_generation
        return -(per_row * anchors["advantages"]).sum() / normalizer
