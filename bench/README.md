# Deixis in-page app screen generator

Renders the six self-contained Deixis demo apps (email, shop, settings,
calendar, editor, sheet) in headless Chromium via Playwright and emits
screenshots with exact element boxes in English, Turkish, German, Japanese,
Korean, Simplified Chinese and Russian. The
screens are dense: every desktop screen carries 60 to 150 interactive
elements and at least a third of them are icon-only buttons (inline SVG, no
visible text) whose `data-deixis-id` and `aria-label` give the ground truth.

Every interactive element carries `data-deixis-id` and `data-role`; all
visible strings come from `apps/locales/<locale>.json`. `apps/common.css`
and `apps/common.js` hold the shared layout, the icon set, the i18n code and
the row fitting (rows, cards, tree items and grid cells are generated to fill
the measured viewport, so nothing overflows at any viewport). Boxes come from
`getBoundingClientRect` multiplied by the device scale factor, so they are
exact screenshot pixels.

The ja, ko and zh screens use local Noto Sans JP, KR and SC web fonts
(`apps/fonts/`, WOFF2, Regular and Bold, 25.8 MB, OFL, licence next to them).
`common.js` waits for the locale's font before the layout is measured, so
Japanese never falls back to Chinese glyph forms. Rebuild the files with
`uv run --no-project --with "fonttools[woff]" python bench/build_fonts.py`.
The en, tr, de and ru screens render in the system UI font; a test fails when
a character of `ru` comes from another font or is drawn as a missing-glyph box.

The Russian strings (`apps/locales/ru.json`, `templates/ru.yaml` and the ru
phrases of `drag.py`) were machine-written and have been reviewed by a native
Russian speaker. Four UI strings in `apps/locales/ru.json` were corrected; the
templates and drag phrases were checked and left unchanged. They follow one convention so that no inserted name is ever declined:
names from the screen stand in «…», and every `{pos}` and `{target}` phrase is
in the accusative, the case each template takes.

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/playwright install chromium   # only if no cached build launches
```

## Run

```bash
.venv/bin/python render.py                 # 6 apps x 7 locales x 3 viewports x 2 themes
.venv/bin/python pairs.py --sample 2       # here / not here pairs, 2 targets per app
.venv/bin/python which_one.py              # groups of same-text same-role elements
.venv/bin/python validate.py               # bbox, clip, cover and pair-integrity checks
.venv/bin/python -m pytest -q              # density, clip, text-fit, glyph and locale checks for every app
```

`render.py` accepts `--apps`, `--locales`, `--viewports`, `--themes`, and
`--out`. `pairs.py` accepts a single target with `--app shop --id shop_cart`
or picks targets deterministically with `--sample N`; it renders the target
removed (`display:none`) and hidden (`visibility:hidden`, layout preserved).

## Output

Everything lands under `out/` and `out-*/` (gitignored):

- `screens/<screen_id>.png` screenshots; `<screen_id>` is
  `app__locale__viewport__theme`, variants append `__target__removed|hidden`.
- `screens.jsonl` one record per screen: app, locale, viewport, theme,
  device scale factor, image path and size, and `elements` with id, role,
  visible text, `aria_label`, and bbox `[x1, y1, x2, y2]` in screenshot pixels.
  Three flags are written only when true: `icon_only` (button with an inline
  SVG and no visible text), `clipped` (partly cut by the viewport or a scroll
  container) and `covered` (another element is on top at the bbox center,
  from `document.elementFromPoint`). A clean screen has neither of the last two.
- `pairs.jsonl` one record per here / not here pair: target id, role, text,
  and bbox plus the full base, removed, and hidden screen records.
- `which_one.jsonl` one record per ambiguous group (same role and visible
  text, two or more members) with member ids and boxes; icon-only buttons
  are grouped by `aria_label` with an empty `text`.

`validate.py` prints one summary row per app and viewport (screens, element
count, icon-only share, clipped and covered counts, pooled over locales and
themes) and fails when any dumped element is clipped or covered.

## Synth v2, DeixisBench test v2 and the Russian runs

DeixisBench test v2 and the synth v2 training data come from twelve runs of
`synth.py` (six locales by light and dark, all apps and viewports):

```bash
.venv/bin/python synth.py --out out-v2/en-light --locales en --themes light --seeds 30 --test-seeds 5
.venv/bin/python validate.py --out out-v2/en-light
.venv/bin/python bench_items.py --root out-v2
```

One run directory holds `screens/`, `screens.jsonl`, `test/items.jsonl` (the
bench items of editor and sheet), `train/*.parquet` (records, negatives and
images of email, shop, settings and calendar) and `report.json`: 1,170 screens,
8,040 records, 720 negatives and 895 test items. Per language that is 810
click, 810 box, 50 drag and 120 not_found items. Train apps use seeds 0 to 29
and test apps seeds 0 to 4; the seed key holds the app, so no screen is shared.

`bench_items.py --root <folder>` writes `items-all.jsonl` (every run's test
items in run order, image paths prefixed by the run directory) and
`items-nf.jsonl` (half of each run's not_found items, one shuffle with seed 7
over the items sorted by id) next to the run directories. On the twelve runs
of test v2 it reproduces both files byte for byte.

`pack_hub.py --synth-root <folder> --out <folder> --source <name>` turns the
`train/` shards of every run under the root into the hub dataset layout under
`<out>/data/<name>` and `<out>/data/<name>_neg`: WebP images keyed by pixel
sha256 and records ordered by image shard. It needs Pillow, so it runs with
the data venv. Synth v2 was packed as `deixis_synth2`.

Russian is the seventh locale and was added the same way: two runs, `ru-light`
and `ru-dark`, with the same seeds and settings, packed as `deixis_synth2_ru`.
