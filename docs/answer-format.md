# Answer format and scoring

This is the public reference for the JSON answers used by the evaluation harness,
training formatter and DeixisBench scorer. The implementations are
[`harness/eval_screenspot_pro.py`](../harness/eval_screenspot_pro.py),
[`train/format.py`](../train/format.py), [`train/rewards.py`](../train/rewards.py)
and [`bench/score.py`](../bench/score.py).

## Coordinates and JSON

Coordinates are integers on the inclusive **0 to 1,000** grid, relative to the
whole image. To recover pixels, multiply `x / 1000` by the image width and
`y / 1000` by its height. The training formatter converts pixels with `round`
and clamps each result to this range. Ground-truth boxes and drag targets are
stored in pixels; the scorers convert the prediction before comparing them.

Use one JSON object in the shape for the requested task. The parsers require
integer coordinates: booleans, strings, floats and out-of-range values do not
count as valid coordinates. They can recover an object from surrounding text,
but the canonical answer is the object itself.

### Click

```json
{"x": 250, "y": 750}
```

A click hits when the predicted point is inside the target rectangle, including
its edges. OSWorld-G uses its polygon protocol; see the
[benchmark-specific rules](../harness/README.md#osworld-g-protocol).

### Box

```json
{"box": [100, 200, 400, 500]}
```

The four values are `[x1, y1, x2, y2]`. A box answer hits at an intersection over
union (IoU) of **at least 0.5** with the ground-truth box. `box_iou50` is the hit
rate on present targets. The harness also reports `box_centre_hit`, the fraction
whose predicted box centre lies inside the target; it does not replace the IoU
criterion. The parser checks the array length, integer types and range; it does
not require a particular box area before passing the box to the scorer.

### Drag

```json
{"start": {"x": 100, "y": 200}, "end": {"x": 800, "y": 700}}
```

Both endpoints must hit their corresponding targets. For a rectangular endpoint
target, the inclusive point-in-box rule applies. For a point target, the pixel
distance must be at most **2% of the image width**, for either endpoint.
`drag_hit` reports the both-endpoints rate; `drag_start_hit` and `drag_end_hit`
report the individual rates. These summaries use present targets only.

### Refusal

```json
{"not_found": true}
```

Use this when the requested target is absent. The marker is the JSON boolean
`true`, not a string. It applies to click, box and drag tasks. Do not combine it
with coordinates: within an object, the parsers check valid geometry before the
refusal marker.

The default `plain` prompt requests the task's geometry. `refusal` prompt mode
adds the refusal alternative to that task's schema and tells the model to use it
when the target is not visible. In training records, a truthy `negative_kind`
produces the refusal answer; otherwise `action` selects `box` or `drag`, and any
other action uses the click format.

## Present and absent targets

The harness uses `target_present` (default `true`). DeixisBench marks erased
copies in the `pair` track with `present: false`.

| Target | Geometry answer | Refusal | Unparseable answer |
| --- | --- | --- | --- |
| Present | Correct only if the task's hit rule passes | Miss and false refusal | Miss |
| Absent | Wrong click/attempt | Correct | Miss |

The harness reports present-target accuracy, absent-target refusal accuracy,
the false-refusal rate among present targets, and unparseable counts. Absent
targets have no geometry and are excluded from geometry-only and near-miss
summaries. DeixisBench counts missing predictions as wrong; a pair is correct
only when every copy is correct.

The training refusal reward follows the same distinction: on absent targets,
refusal scores 1 and every other answer scores 0. On present targets, refusal
scores -1 and unparseable output scores 0; geometry uses the selected click reward mode
(`binary` by default). Shaped and Gaussian modes change that geometry reward,
not the absent-target refusal rule.

## Outside baseline models

Outside models can have their own prompt and output syntax. Their adapters
convert answers into the common point, box, drag or refusal representation before
scoring. The supported models, adapter selection, decoding constraints and fixed
evaluation subset are documented in the
[baseline protocol](../harness/README.md#outside-baseline-models).
