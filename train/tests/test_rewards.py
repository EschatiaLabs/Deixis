"""Click reward values, refusal reward, format reward, dynamic sampling mask and tracker."""

from __future__ import annotations

import math

import pytest
import torch

from train.rewards import (
    NOT_FOUND,
    ClickRewardConfig,
    DynamicSamplingTracker,
    box_distance,
    click_score,
    completion_text,
    format_reward,
    keep_mask,
    make_click_reward,
    make_refusal_reward,
    parse_click,
    parse_output,
    reward_keep_mask,
    scale_negative_advantages,
    target_geometry,
    zero_dropped_advantages,
)

CONFIG = ClickRewardConfig()  # shaped_max 0.5, tau 1.0, point radius 25
BOX = [400.0, 400.0, 600.0, 600.0]  # grid xyxy, diagonal 200 * sqrt(2)
DIAGONAL = math.hypot(200.0, 200.0)


def click(x, y):
    return parse_click(f'{{"x": {x}, "y": {y}}}')


def test_inside_box_scores_one():
    assert click_score(click(500, 500), target_box=BOX, config=CONFIG) == (1.0, True)
    assert click_score(click(401, 599), target_box=BOX, config=CONFIG) == (1.0, True)


def test_box_edges_are_inclusive():
    # The harness hit_test rule: points on the edge count as hits.
    for x, y in [(400, 500), (600, 500), (500, 400), (500, 600), (400, 400), (600, 600)]:
        assert click_score(click(x, y), target_box=BOX, config=CONFIG) == (1.0, True)


def test_just_outside_box_gets_shaped_reward():
    reward, hit = click_score(click(700, 500), target_box=BOX, config=CONFIG)
    assert hit is False
    assert reward == pytest.approx(0.5 * math.exp(-100.0 / DIAGONAL))
    assert 0.0 < reward < 0.5


def test_far_miss_approaches_zero():
    small_box = [480.0, 480.0, 520.0, 520.0]  # diagonal 40 * sqrt(2)
    small_diagonal = math.hypot(40.0, 40.0)
    reward, hit = click_score(click(0, 0), target_box=small_box, config=CONFIG)
    assert hit is False
    distance = box_distance(0.0, 0.0, small_box)
    assert reward == pytest.approx(0.5 * math.exp(-distance / small_diagonal))
    assert reward < 0.001


def test_shaped_reward_falls_with_distance():
    near, _ = click_score(click(620, 500), target_box=BOX, config=CONFIG)
    mid, _ = click_score(click(700, 500), target_box=BOX, config=CONFIG)
    far, _ = click_score(click(900, 500), target_box=BOX, config=CONFIG)
    assert near > mid > far


def test_unparseable_scores_zero():
    for bad in ["no json here", '{"x": "a", "y": 1}', '{"x": 1200, "y": 5}', ""]:
        assert click_score(parse_click(bad), target_box=BOX, config=CONFIG) == (0.0, False)


def test_point_target_uses_radius():
    point = [500.0, 500.0]
    assert click_score(click(500, 500), target_point=point, config=CONFIG) == (1.0, True)
    # Exactly at the radius still hits.
    assert click_score(click(525, 500), target_point=point, config=CONFIG) == (1.0, True)
    reward, hit = click_score(click(530, 500), target_point=point, config=CONFIG)
    assert hit is False
    # 5 grid units beyond the radius, scaled by the diameter (2 * 25).
    assert reward == pytest.approx(0.5 * math.exp(-5.0 / 50.0))


def test_shaped_max_is_configurable():
    config = ClickRewardConfig(shaped_max=0.25)
    reward, _ = click_score(click(700, 500), target_box=BOX, config=config)
    assert reward == pytest.approx(0.25 * math.exp(-100.0 / DIAGONAL))


def test_missing_target_raises():
    with pytest.raises(ValueError):
        click_score(click(1, 1), config=CONFIG)


def test_completion_text_forms():
    assert completion_text('{"x": 1, "y": 2}') == '{"x": 1, "y": 2}'
    message = [{"role": "assistant", "content": '{"x": 1, "y": 2}'}]
    assert completion_text(message) == '{"x": 1, "y": 2}'
    blocks = [{"role": "assistant", "content": [{"type": "text", "text": '{"x": 1, "y": 2}'}]}]
    assert completion_text(blocks) == '{"x": 1, "y": 2}'
    assert parse_click(message) == (1, 2)


def test_format_reward():
    completions = [
        [{"role": "assistant", "content": '{"x": 3, "y": 4}'}],
        [{"role": "assistant", "content": "I cannot see it"}],
    ]
    assert format_reward(completions) == [1.0, 0.0]


def test_target_geometry_grid_conversion():
    record = {"image_wh": [2000, 1000], "bbox_xyxy": [200, 100, 400, 300], "point": None}
    assert target_geometry(record) == {"target_box": [100.0, 100.0, 200.0, 300.0], "target_point": None}
    record = {"image_wh": [2000, 1000], "bbox_xyxy": None, "point": [1000, 500]}
    assert target_geometry(record) == {"target_box": None, "target_point": [500.0, 500.0]}
    assert target_geometry({"image_wh": [10, 10]}) is None


def test_keep_mask_drops_all_hit_and_all_miss():
    hits = [True, True, True, True, False, False, False, False, True, False, True, False]
    assert keep_mask(hits, 4) == [False, False, True]


def test_keep_mask_rejects_partial_groups():
    with pytest.raises(ValueError):
        keep_mask([True, False, True], 2)


def test_zero_dropped_advantages():
    advantages = torch.arange(1.0, 9.0)
    masked = zero_dropped_advantages(advantages, [True, False], 4)
    assert masked.tolist() == [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]
    assert advantages.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]  # input untouched
    with pytest.raises(ValueError):
        zero_dropped_advantages(advantages, [True], 4)


def test_click_reward_updates_tracker_and_logs_kept_share():
    tracker = DynamicSamplingTracker(num_generations=2)
    metrics = {}
    click_reward = make_click_reward(ClickRewardConfig(mode="binary"), tracker)
    completions = [
        [{"role": "assistant", "content": '{"x": 500, "y": 500}'}],  # hit
        [{"role": "assistant", "content": '{"x": 500, "y": 500}'}],  # hit: prompt 1 dropped
        [{"role": "assistant", "content": '{"x": 900, "y": 900}'}],  # miss
        [{"role": "assistant", "content": "junk"}],  # miss: prompt 2 dropped
        [{"role": "assistant", "content": '{"x": 500, "y": 500}'}],  # hit
        [{"role": "assistant", "content": "junk"}],  # miss: prompt 3 kept
    ]
    rewards = click_reward(
        completions,
        target_box=[BOX] * 6,
        target_point=[None] * 6,
        log_metric=lambda name, value: metrics.__setitem__(name, value),
    )
    assert rewards[0] == 1.0 and rewards[2] == 0.0 and rewards[3] == 0.0
    assert tracker.last_mask == [False, False, True]
    assert tracker.last_hits == [True, True, False, False, True, False]
    assert metrics == {
        "dynamic_sampling/kept_share": pytest.approx(1 / 3),
        "click/hit_rate": pytest.approx(3 / 6),
    }
    assert tracker.pop_mask() == [False, False, True]
    assert tracker.pop_mask() is None
    assert (tracker.kept, tracker.total) == (1, 3)


def test_continuous_rewards_key_the_mask_on_reward_variance():
    """R-12b: shaped and gauss drop only all-equal groups, not all-hit or all-miss ones."""
    tracker = DynamicSamplingTracker(num_generations=2)
    click_reward = make_click_reward(CONFIG, tracker)  # shaped
    completions = [
        [{"role": "assistant", "content": '{"x": 500, "y": 500}'}],  # hit
        [{"role": "assistant", "content": '{"x": 500, "y": 500}'}],  # identical hit: dropped
        [{"role": "assistant", "content": '{"x": 620, "y": 500}'}],  # miss near the box
        [{"role": "assistant", "content": '{"x": 900, "y": 900}'}],  # miss far away: kept
        [{"role": "assistant", "content": "junk"}],
        [{"role": "assistant", "content": "junk"}],  # both unparseable, 0.0: dropped
    ]
    click_reward(completions, target_box=[BOX] * 6, target_point=[None] * 6)
    assert tracker.last_mask == [False, True, False]
    assert tracker.last_hits == [True, True, False, False, False, False]

    tracker = DynamicSamplingTracker(num_generations=2)
    click_reward = make_click_reward(GAUSS, tracker)
    completions = [
        [{"role": "assistant", "content": '{"x": 500, "y": 500}'}],  # hit at the centre
        [{"role": "assistant", "content": '{"x": 600, "y": 500}'}],  # hit at the edge: kept
        [{"role": "assistant", "content": '{"x": 700, "y": 500}'}],
        [{"role": "assistant", "content": '{"x": 700, "y": 500}'}],  # identical miss: dropped
    ]
    click_reward(completions, target_box=[BOX] * 4, target_point=[None] * 4)
    assert tracker.last_mask == [True, False]


def test_reward_keep_mask():
    assert reward_keep_mask([1.0, 1.0, 0.0, 0.3, 0.2, 0.25], 2) == [False, True, True]
    assert reward_keep_mask([0.2, 0.2], 2) == [False]  # all-equal, even nonzero
    with pytest.raises(ValueError):
        reward_keep_mask([1.0, 0.0, 0.5], 2)


GAUSS = ClickRewardConfig(mode="gauss")


def test_gauss_is_one_at_the_centre_and_decays_to_the_edges():
    assert click_score(click(500, 500), target_box=BOX, config=GAUSS) == (pytest.approx(1.0), True)
    # One sigma (half the side) from the centre: the edge of the box is still a hit.
    reward, hit = click_score(click(600, 500), target_box=BOX, config=GAUSS)
    assert (reward, hit) == (pytest.approx(math.exp(-0.5)), True)
    reward, hit = click_score(click(600, 600), target_box=BOX, config=GAUSS)
    assert (reward, hit) == (pytest.approx(math.exp(-1.0)), True)  # two sigmas: the corner


def test_gauss_outside_the_box_is_a_miss_that_still_scores():
    # One sigma beyond the edge: two sigmas from the centre, no hit.
    reward, hit = click_score(click(700, 500), target_box=BOX, config=GAUSS)
    assert (reward, hit) == (pytest.approx(math.exp(-2.0)), False)
    near, _ = click_score(click(650, 500), target_box=BOX, config=GAUSS)
    far, _ = click_score(click(900, 500), target_box=BOX, config=GAUSS)
    assert near > far > 0.0
    assert click_score(parse_click("junk"), target_box=BOX, config=GAUSS) == (0.0, False)


def test_gauss_sigma_floor():
    # Sides of 1 grid unit give sigma 0.5, floored to 1 grid unit: one unit
    # from the centre then scores exp(-0.5), not exp(-2).
    tiny = [499.5, 499.5, 500.5, 500.5]
    reward, hit = click_score(click(501, 500), target_box=tiny, config=GAUSS)
    assert (reward, hit) == (pytest.approx(math.exp(-0.5)), False)
    assert math.exp(-0.5) > math.exp(-2.0)


def test_gauss_point_target_uses_the_radius_as_sigma():
    point = [500.0, 500.0]
    reward, hit = click_score(click(525, 500), target_point=point, config=GAUSS)
    assert (reward, hit) == (pytest.approx(math.exp(-0.5)), True)  # at the radius
    reward, hit = click_score(click(550, 500), target_point=point, config=GAUSS)
    assert (reward, hit) == (pytest.approx(math.exp(-2.0)), False)  # two radii


def test_binary_reward_has_no_shaped_term():
    binary = ClickRewardConfig(mode="binary")
    assert click_score(click(500, 500), target_box=BOX, config=binary) == (1.0, True)
    assert click_score(click(700, 500), target_box=BOX, config=binary) == (0.0, False)
    assert click_score(click(530, 500), target_point=[500.0, 500.0], config=binary) == (0.0, False)
    assert click_score(parse_click("junk"), target_box=BOX, config=binary) == (0.0, False)


def test_default_mode_is_the_shaped_reward():
    assert ClickRewardConfig().mode == "shaped"
    binary = ClickRewardConfig(mode="binary")
    assert click_score(click(700, 500), target_box=BOX, config=binary)[0] == 0.0
    assert click_score(click(700, 500), target_box=BOX, config=CONFIG)[0] == pytest.approx(
        0.5 * math.exp(-100.0 / DIAGONAL)
    )


def test_parse_output_click_refusal_or_invalid():
    refusal = [{"role": "assistant", "content": '{"not_found": true}'}]
    assert parse_output(refusal) == NOT_FOUND
    assert parse_output('sure: {"not_found": true}') == NOT_FOUND
    assert parse_output('{"x": 1200, "y": 5}') is None
    assert parse_output('{"not_found": false}') is None
    assert parse_output([{"role": "assistant", "content": "junk"}]) is None
    # A click stays a click and a refusal is not one.
    assert parse_output('{"x": 3, "y": 4}') == (3, 4)
    assert parse_click(refusal) is None
    assert format_reward([refusal[0], [{"role": "assistant", "content": '{"x": 3, "y": 4}'}]]) == [0.0, 1.0]


def answer(text):
    return [{"role": "assistant", "content": text}]


def test_refusal_reward_table():
    tracker = DynamicSamplingTracker(num_generations=4)
    metrics = {}
    reward = make_refusal_reward(CONFIG, tracker)
    completions = [
        answer('{"x": 500, "y": 500}'),  # present: hit
        answer('{"x": 900, "y": 900}'),  # present: miss
        answer('{"not_found": true}'),  # present: false refusal
        answer("junk"),  # present: miss
        answer('{"not_found": true}'),  # absent: correct refusal
        answer('{"x": 500, "y": 500}'),  # absent: wrong click
        answer("junk"),  # absent: unparseable, scored like a click
        answer('{"not_found": true}'),  # absent: correct refusal
    ]
    rewards = reward(
        completions,
        target_box=[BOX, BOX, BOX, BOX, None, None, None, None],
        target_point=[None] * 8,
        target_absent=[False, False, False, False, True, True, True, True],
        log_metric=lambda name, value: metrics.__setitem__(name, value),
    )
    assert rewards == [1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    # A correct refusal counts as a hit for the dynamic sampling tracker.
    assert tracker.last_hits == [True, False, False, False, True, False, False, True]
    assert tracker.last_mask == [True, True]
    assert metrics == {
        "dynamic_sampling/kept_share": 1.0,
        "click/hit_rate": pytest.approx(1 / 4),  # accuracy on present items
        "refusal/false_refusal_rate": pytest.approx(1 / 4),
        "refusal/unparseable_rate": pytest.approx(2 / 8),
        "refusal/absent_refusal_rate": pytest.approx(2 / 4),
    }


def test_refusal_reward_handles_batches_without_absent_or_present_rows():
    reward = make_refusal_reward(CONFIG, DynamicSamplingTracker(num_generations=1))
    assert reward(
        [answer('{"x": 500, "y": 500}')],
        target_box=[BOX],
        target_point=[None],
        target_absent=[False],
        log_metric=lambda name, value: None,
    ) == [1.0]
    assert reward(
        [answer('{"x": 500, "y": 500}')],
        target_box=[None],
        target_point=[None],
        target_absent=[True],
        log_metric=lambda name, value: None,
    ) == [0.0]


def test_refusal_reward_default_click_mode_is_binary():
    # The config mode (shaped here, gauss below) does not leak into the default.
    for config in (CONFIG, GAUSS):
        reward = make_refusal_reward(config, DynamicSamplingTracker(num_generations=5))
        rewards = reward(
            [
                answer('{"x": 500, "y": 500}'),  # present: hit
                answer('{"x": 610, "y": 500}'),  # present: near miss
                answer('{"not_found": true}'),  # present: false refusal
                answer('{"not_found": true}'),  # absent: correct refusal
                answer('{"x": 500, "y": 500}'),  # absent: wrong click
            ],
            target_box=[BOX, BOX, BOX, None, None],
            target_point=[None] * 5,
            target_absent=[False, False, False, True, True],
        )
        assert rewards == [1.0, 0.0, -1.0, 1.0, 0.0]


def test_refusal_reward_gauss_click_mode():
    tracker = DynamicSamplingTracker(num_generations=4)
    metrics = {}
    reward = make_refusal_reward(CONFIG, tracker, click_mode="gauss")
    completions = [
        answer('{"x": 500, "y": 500}'),  # present: box centre
        answer('{"x": 610, "y": 500}'),  # present: near miss
        answer('{"x": 990, "y": 990}'),  # present: far miss
        answer('{"not_found": true}'),  # present: false refusal
        answer('{"not_found": true}'),  # absent: correct refusal
        answer('{"x": 500, "y": 500}'),  # absent: wrong click
        answer("junk"),  # absent: unparseable
        answer('{"not_found": true}'),  # absent: correct refusal
    ]
    rewards = reward(
        completions,
        target_box=[BOX, BOX, BOX, BOX, None, None, None, None],
        target_point=[None] * 8,
        target_absent=[False, False, False, False, True, True, True, True],
        log_metric=lambda name, value: metrics.__setitem__(name, value),
    )
    assert rewards[0] == pytest.approx(1.0)
    assert rewards[1] == pytest.approx(math.exp(-0.5 * 1.1**2))
    assert 0.0 < rewards[1] < 1.0
    assert 0.0 <= rewards[2] < 1e-6
    assert rewards[3] == -1.0
    assert rewards[4:] == [1.0, 0.0, 0.0, 1.0]
    # Hits stay the hit flag: the near miss is outside the box.
    assert tracker.last_hits == [True, False, False, False, True, False, False, True]
    assert metrics["click/hit_rate"] == pytest.approx(1 / 4)


def test_refusal_reward_gauss_feeds_rewards_to_the_tracker():
    # Two misses at different distances: no hit variance, but reward variance.
    completions = [answer('{"x": 610, "y": 500}'), answer('{"x": 700, "y": 500}')]
    kwargs = {'target_box': [BOX, BOX], 'target_point': [None, None], 'target_absent': [False, False]}

    tracker = DynamicSamplingTracker(num_generations=2)
    make_refusal_reward(CONFIG, tracker, click_mode="gauss")(completions, **kwargs)
    assert tracker.last_hits == [False, False]
    assert tracker.last_mask == [True]

    tracker = DynamicSamplingTracker(num_generations=2)
    assert make_refusal_reward(CONFIG, tracker)(completions, **kwargs) == [0.0, 0.0]
    assert tracker.last_mask == [False]


def test_scale_negative_advantages_on_absent_rows():
    advantages = torch.tensor([0.5, -0.5, -0.25, 0.75, 0.0, -1.0])
    scaled = scale_negative_advantages(advantages, [True, True, False, False, True, True])
    assert scaled.tolist() == [0.5, -0.25, -0.25, 0.75, 0.0, -0.5]
    assert advantages.tolist() == [0.5, -0.5, -0.25, 0.75, 0.0, -1.0]  # input untouched
    with pytest.raises(ValueError):
        scale_negative_advantages(advantages, [True])
