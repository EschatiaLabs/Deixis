"""VISTA crop views and the self-verified anchor, on the real trainer with the tiny model.

The view geometry is checked as a property over random boxes and screens; the
trainer tests script the completions (scripted_generate) because a random
model never hits a target.
"""

from __future__ import annotations

import random

import pytest
import torch

from train import grpo, vista
from train.rewards import (
    NOT_FOUND_ANSWER,
    ClickRewardConfig,
    DynamicSamplingTracker,
    format_reward,
    make_click_reward,
)
from train.tests.test_trainer_datasets import (
    TinyProcessor,
    TinyTokenizer,
    make_grpo_trainer,
    make_records,
    q4_lines,
    scripted_generate,
)

FULL_BOX = [250.0, 250.0, 500.0, 500.0]  # the box of make_records on the 0-1000 grid


def click_text(x, y):
    return f'{{"x": {x}, "y": {y}}}'


def pixel_box(box, size):
    return [box[0] * size[0] / 1000.0, box[1] * size[1] / 1000.0, box[2] * size[0] / 1000.0, box[3] * size[1] / 1000.0]


def test_crops_keep_the_whole_box_inside_and_remap_it_exactly():
    rng = random.Random(7)
    for _ in range(300):
        size = (rng.randint(64, 3000), rng.randint(64, 2000))
        x1, y1 = rng.uniform(0.0, 950.0), rng.uniform(0.0, 950.0)
        box = [x1, y1, rng.uniform(x1, 1000.0), rng.uniform(y1, 1000.0)]
        views = vista.vista_views(size, box, None, 8, rng)
        assert len(views) == 8
        for index, view in enumerate(views):
            if index == 0:
                # View 0 is the full screen with the target unchanged.
                assert view.crop is None
                assert view.target_box == box and view.target_point is None
                continue
            left, top, right, bottom = view.crop
            assert 0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]
            # Scale 0.5 to 1.0 of each side (1 pixel of rounding), aspect kept.
            assert right - left >= 0.5 * size[0] - 1 and bottom - top >= 0.5 * size[1] - 1
            assert (right - left) / size[0] == pytest.approx((bottom - top) / size[1], abs=0.03)
            pixels = pixel_box(box, size)
            assert left <= pixels[0] and pixels[2] <= right
            assert top <= pixels[1] and pixels[3] <= bottom
            # The same pixel: grid coordinate of the screenshot on its grid, of the crop on the view's.
            for grid, pixel, origin, span, full in (
                (box[0], pixels[0], left, right - left, size[0]),
                (box[1], pixels[1], top, bottom - top, size[1]),
                (box[2], pixels[2], left, right - left, size[0]),
                (box[3], pixels[3], top, bottom - top, size[1]),
            ):
                assert vista.remap_to_crop(grid, full, origin, span) == pytest.approx(
                    1000.0 * (pixel - origin) / span
                )
            assert 0.0 <= view.target_box[0] < view.target_box[2] <= 1000.0
            assert 0.0 <= view.target_box[1] < view.target_box[3] <= 1000.0


def test_edge_boxes_stay_inside_the_crops():
    rng = random.Random(3)
    size = (1920, 1080)
    for box in (
        [0.0, 0.0, 1000.0, 1000.0],  # the whole screen
        [0.0, 0.0, 10.0, 10.0],  # top-left corner
        [990.0, 1070.0 / 1080.0 * 1000.0, 1000.0, 1000.0],  # bottom-right corner
        [0.0, 400.0, 1000.0, 600.0],  # a full-width bar
        [500.0, 500.0, 500.5, 500.5],  # a dot
    ):
        for view in vista.vista_views(size, box, None, 6, rng)[1:]:
            left, top, right, bottom = view.crop
            pixels = pixel_box(box, size)
            assert left <= pixels[0] and pixels[2] <= right
            assert top <= pixels[1] and pixels[3] <= bottom
            assert 0.0 <= view.target_box[0] and view.target_box[2] <= 1000.0
            assert 0.0 <= view.target_box[1] and view.target_box[3] <= 1000.0


def test_point_and_absent_targets():
    size = (1000, 500)
    point = [600.0, 200.0]  # the pixel (600, 100) on this screen
    views = vista.vista_views(size, None, point, 4, random.Random(1))
    assert views[0].crop is None and views[0].target_point == point
    for view in views[1:]:
        left, top, right, bottom = view.crop
        assert left <= 600.0 <= right and top <= 100.0 <= bottom
        assert view.target_box is None
        x, y = view.target_point
        # The remapped point is the same pixel in the crop.
        assert x * (right - left) / 1000.0 + left == pytest.approx(600.0)
        assert y * (bottom - top) / 1000.0 + top == pytest.approx(100.0)
    # Absent target: nothing to keep inside, every view is the full screen.
    views = vista.vista_views(size, None, None, 3, random.Random(1))
    assert all(view.crop is None and view.target_box is None and view.target_point is None for view in views)
    assert vista.oracle_answer(views[0]) == NOT_FOUND_ANSWER
    # Same seed, same views.
    assert vista.vista_views(size, FULL_BOX, None, 4, random.Random(5)) == vista.vista_views(
        size, FULL_BOX, None, 4, random.Random(5)
    )


def test_oracle_answer_is_the_box_centre_of_its_view():
    assert vista.oracle_answer(vista.View(None, FULL_BOX, None)) == click_text(375, 375)
    assert vista.oracle_answer(vista.View(None, None, [600.0, 200.0])) == click_text(600, 200)
    views = vista.vista_views((64, 64), FULL_BOX, None, 2, random.Random(2))
    crop = views[1]
    centre = click_text(
        round((crop.target_box[0] + crop.target_box[2]) / 2), round((crop.target_box[1] + crop.target_box[3]) / 2)
    )
    assert vista.oracle_answer(crop) == centre
    # The centre of the remapped box is the box centre of the screenshot, in the crop.
    x = int(centre.split('"x": ')[1].split(",")[0])
    assert vista.remap_to_crop(375.0, 64, crop.crop[0], crop.crop[2] - crop.crop[0]) == pytest.approx(x, abs=0.5)


def make_vista_trainer(tmp_path, dataset, processor, name, anchor=True, step_log=None, **options):
    tracker = DynamicSamplingTracker(2)
    rewards = [make_click_reward(ClickRewardConfig(), tracker), format_reward]
    return make_grpo_trainer(
        tmp_path,
        dataset,
        processor,
        rewards,
        tracker,
        name,
        step_log=step_log,
        trainer_class=vista.VistaGRPOTrainer,
        vista_views=2,
        vista_anchor=anchor,
        seed=3,
        **options,
    )


def record_views(monkeypatch, trainer):
    """Wrap _assign_views so a script can read the views of the current generation batch."""
    calls = []
    assign = trainer._assign_views

    def recording(inputs):
        calls.append(assign(inputs))
        return calls[-1]

    monkeypatch.setattr(trainer, "_assign_views", recording)
    return calls


def view_of(calls, index):
    """The view of row index in the latest generation batch (groups of 2)."""
    return calls[-1][index // 2][index % 2]


def far_corner(view):
    """A click outside the box: the grid corner opposite to its centre."""
    box = view.target_box
    return click_text(0 if box[0] + box[2] > 1000 else 1000, 0 if box[1] + box[3] > 1000 else 1000)


def test_views_reach_the_rows_and_the_anchor_stays_out_of_the_baseline(tmp_path, monkeypatch):
    records, stores = make_records(tmp_path, count=2)
    dataset = grpo.build_grpo_dataset(records, stores)
    processor = TinyProcessor(TinyTokenizer())
    trainer = make_vista_trainer(tmp_path, dataset, processor, "vista-baseline", anchor=True)
    calls = record_views(monkeypatch, trainer)

    def answer(index, prompt):
        view = view_of(calls, index)
        return vista.oracle_answer(view) if index % 2 == 0 else far_corner(view)  # one hit, one miss

    monkeypatch.setattr(trainer, "_generate", scripted_generate(trainer, processor, answer))
    trainer.model.train()
    rows = [dataset[0], dataset[0]]
    trainer._rng = random.Random(11)
    output = trainer._generate_and_score_completions(rows)
    ((full, crop),) = calls[0]  # one generation batch so far, one group, its two views
    advantages = output["advantages"].tolist()

    # Row 0 keeps the full screen, row 1 gets the crop with the box remapped into it.
    assert full.crop is None and crop.crop is not None
    assert rows[0]["images"][0].size == (64, 64)
    assert rows[1]["images"][0].size == (crop.crop[2] - crop.crop[0], crop.crop[3] - crop.crop[1])
    assert rows[0]["target_box"] == FULL_BOX
    assert rows[1]["target_box"] == crop.target_box != FULL_BOX
    assert advantages[0] > 0.0 > advantages[1]  # the hit on the full screen beats the miss on the crop

    # Self-verified anchor: one extra sequence for a view of the hit group,
    # weighted with the group's maximum advantage.
    assert trainer._anchors["advantages"].tolist() == [pytest.approx(max(advantages))]
    # The template's end-of-turn marker follows the answer, as in a sampled completion.
    expected = [processor._ids(vista.oracle_answer(view) + "<|end|>") for view in (full, crop)]
    assert trainer._anchors["completion_ids"][0].tolist() in expected
    assert trainer._metrics["train"]["vista/anchor_share"][-1] == 1.0

    # The anchor term is the gradient TRL's own loss gives an extra sequence
    # with that advantage (importance ratio 1, dapo normalization).
    width = trainer._anchors["completion_ids"].size(1)
    as_sampled = {
        "prompt_ids": trainer._anchors["input_ids"][:, :-width],
        "prompt_mask": trainer._anchors["attention_mask"][:, :-width],
        "completion_ids": trainer._anchors["completion_ids"],
        "completion_mask": trainer._anchors["completion_mask"],
        "advantages": trainer._anchors["advantages"],
        "pixel_values": trainer._anchors["pixel_values"],
        "image_grid_thw": trainer._anchors["image_grid_thw"],
        "num_images": [1] * trainer._anchors["input_ids"].size(0),
        "num_items_in_batch": trainer._anchors["num_items_in_batch"],
        "mm_token_type_ids": trainer._anchors["mm_token_type_ids"],
    }
    # The training loop sets this before the first micro-batch.
    trainer.current_gradient_accumulation_steps = trainer.args.gradient_accumulation_steps
    parameters = [parameter for parameter in trainer.model.parameters() if parameter.requires_grad]

    def gradients(loss):
        for parameter in parameters:
            parameter.grad = None
        loss.backward()
        return torch.cat([parameter.grad.flatten() for parameter in parameters]).clone()

    from_trl = gradients(trainer._compute_loss(trainer.model, as_sampled))
    from_anchor = gradients(trainer._anchor_loss(trainer.model, trainer._anchors))
    assert from_trl.abs().sum() > 0
    assert torch.allclose(from_anchor, from_trl, rtol=1e-4, atol=1e-8)

    # Excluded from the baseline: the same views without the anchor give the same advantages.
    trainer.vista_anchor = False
    trainer._rng = random.Random(11)
    again = trainer._generate_and_score_completions([dataset[0], dataset[0]])
    assert again["advantages"].tolist() == advantages

    # A group without a hit is not self-verified: no anchor. Both answers
    # unparseable makes the group all-equal, so it is also dropped (R-12b).
    trainer.vista_anchor = True
    monkeypatch.setattr(
        trainer, "_generate", scripted_generate(trainer, processor, lambda index, prompt: "junk")
    )
    assert trainer._generate_and_score_completions([dataset[1], dataset[1]])["advantages"].tolist() == [0.0, 0.0]
    assert trainer._anchors is None
    assert trainer._metrics["train"]["vista/anchor_share"][-1] == 0.0


def test_vista_trains_with_the_anchors_on_the_first_micro_batch(tmp_path, capsys, monkeypatch):
    records, stores = make_records(tmp_path, count=4)
    dataset = grpo.build_grpo_dataset(records, stores)
    processor = TinyProcessor(TinyTokenizer())
    for name, accum in (("vista-accum1", 1), ("vista-accum2", 2)):
        step_log = grpo.StepMetricsLog()
        trainer = make_vista_trainer(
            tmp_path, dataset, processor, name, anchor=True, step_log=step_log,
            config={"gradient_accumulation_steps": accum},
        )
        calls = record_views(monkeypatch, trainer)

        def answer(index, prompt, calls=calls):
            view = view_of(calls, index)
            return vista.oracle_answer(view) if index % 2 == 0 else far_corner(view)

        monkeypatch.setattr(trainer, "_generate", scripted_generate(trainer, processor, answer))
        anchored = []
        compute_loss = trainer.compute_loss

        def counting(model, inputs, return_outputs=False, num_items_in_batch=None, anchored=anchored, compute_loss=compute_loss):
            anchored.append("vista_anchor" in inputs)
            return compute_loss(model, inputs, return_outputs, num_items_in_batch)

        monkeypatch.setattr(trainer, "compute_loss", counting)
        before = [parameter.detach().clone() for parameter in trainer.model.parameters() if parameter.requires_grad]
        trainer.train()
        assert trainer.state.global_step == 2
        # One generation batch per optimizer step; its anchors ride on its first micro-batch.
        assert anchored == ([True] + [False] * (accum - 1)) * 2
        assert any(
            not torch.equal(old, new)
            for old, new in zip(before, (p.detach() for p in trainer.model.parameters() if p.requires_grad), strict=True)
        )
        lines = q4_lines(capsys.readouterr())
        assert len(lines) == 2
        for line in lines:
            fields = dict(piece.split("=") for piece in line.split()[2:])
            assert fields["anchor_share"] == "1.0000"
            assert fields["hit_rate"] == "0.5000"
            assert fields["kept_share"] == "1.0000"
            assert float(fields["entropy"]) > 0


def test_vista_trainer_rejects_other_group_sizes_and_loss_types(tmp_path):
    records, stores = make_records(tmp_path, count=2)
    dataset = grpo.build_grpo_dataset(records, stores)
    processor = TinyProcessor(TinyTokenizer())
    tracker = DynamicSamplingTracker(2)
    rewards = [make_click_reward(ClickRewardConfig(), tracker), format_reward]
    with pytest.raises(ValueError, match="num_generations"):
        make_grpo_trainer(
            tmp_path, dataset, processor, rewards, tracker, "vista-size",
            trainer_class=vista.VistaGRPOTrainer, vista_views=3, vista_anchor=False, seed=1,
        )
    with pytest.raises(NotImplementedError, match="dapo"):
        make_grpo_trainer(
            tmp_path, dataset, processor, rewards, tracker, "vista-loss",
            trainer_class=vista.VistaGRPOTrainer, vista_views=2, vista_anchor=True, seed=1,
            config={"loss_type": "grpo"},
        )
