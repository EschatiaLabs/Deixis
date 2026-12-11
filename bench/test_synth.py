"""Synth data tests: app split, schema match, drag boxes, templates, seeds.

The schema checks need data/hf_job.py from the shared venv and the rendering
checks need Playwright from bench/.venv; each group skips where its dependency
is missing.
"""

import json
import random
import re
import struct
import zlib

import drag
import pyarrow.parquet as pq
import pytest
import render
import synth

TEMPLATES = {locale: synth.load_templates(locale) for locale in render.LOCALES}
DRAG_KINDS = {
    "email": "message_to_folder",
    "shop": "product_to_cart",
    "settings": "slider_to_value",
    "calendar": "event_to_day",
    "editor": "list_reorder",
    "sheet": "column_resize",
}
# CSS rows of a slider box above its 4 px track (rows 6 to 10): only the thumb is painted there.
THUMB_ROWS = (2, 6)
# Whether each point lies on the element with the id at the same index (the
# element itself or a descendant), so a drag point is not hidden by another element.
HIT_SCRIPT = """
([points, ids]) => points.map(([x, y], index) => {
  const el = document.elementFromPoint(x, y);
  const target = document.querySelector('[data-deixis-id="' + ids[index] + '"]');
  return !!el && !!target && (el === target || target.contains(el));
})
"""
# Locale families (Latin, German, CJK font, Cyrillic) x two seeds: a seed moves rows, sliders and states.
DRAG_CASES = [(locale, seed) for locale in ("en", "de", "ja", "ru") for seed in (0, 1)]


@pytest.fixture(scope="module")
def browser():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as instance:
        yield render.launch_browser(instance)


def fake_screen(app, elements, locale="en", image_size=(1280, 800)):
    return {
        "screen_id": f"{app}__{locale}__desktop__light__s0",
        "app": app,
        "locale": locale,
        "viewport": "desktop",
        "theme": "light",
        "image": f"screens/{app}.png",
        "image_size": list(image_size),
        "elements": elements,
    }


def fake_element(element_id, text="", label="", bbox=(0, 0, 28, 28), icon_only=False, role="button", handle=None):
    return {
        "id": element_id,
        "role": role,
        "text": text,
        "aria_label": label,
        "bbox": list(bbox),
        **({"icon_only": True} if icon_only else {}),
        **({"handle": list(handle)} if handle else {}),
    }


def test_split_apps_never_leak():
    assert set(synth.TRAIN_APPS) == {"email", "shop", "settings", "calendar"}
    assert set(synth.TEST_APPS) == {"editor", "sheet"}
    assert set(synth.TRAIN_APPS).isdisjoint(synth.TEST_APPS)
    assert set(synth.TRAIN_APPS) | set(synth.TEST_APPS) == set(render.APPS)

    elements = [
        fake_element("x1", text="Alpha", bbox=(10, 10, 60, 40)),
        fake_element("x2", text="Beta", bbox=(10, 60, 60, 90)),
        fake_element("x3", label="Delete", icon_only=True, bbox=(100, 10, 128, 38)),
        fake_element("x4", label="Delete", icon_only=True, bbox=(100, 50, 128, 78)),
    ]
    for app in render.APPS:
        screen = fake_screen(app, elements)
        strings = render.load_strings("en")[app]
        if app in synth.TRAIN_APPS:
            train_rows, _ = synth.build_tasks(
                app, screen, strings, TEMPLATES["en"], "en",
                random.Random("leak-a"), emit_train=True,
            )
            assert train_rows
            assert all(row["app"] == app for row in train_rows)
            assert all(row["app"] in synth.TRAIN_APPS for row in train_rows)
            assert all(set(row) <= set(synth.SCHEMA.names) for row in train_rows)
            assert all("task" not in row for row in train_rows)
        else:
            test_items, _ = synth.build_tasks(
                app, screen, strings, TEMPLATES["en"], "en",
                random.Random("leak-b"), emit_train=False,
            )
            assert test_items
            assert all(item["app"] == app for item in test_items)
            assert all(item["app"] in synth.TEST_APPS for item in test_items)
            assert all(
                {"task", "absent", "lang", "viewport", "theme"} <= set(item)
                for item in test_items
            )
            assert all("bbox_xyxy" not in item for item in test_items)


def test_schema_equals_hf_job():
    hf_job = pytest.importorskip(
        "data.hf_job", reason="data/hf_job.py needs the shared venv"
    )
    assert synth.SCHEMA.equals(hf_job.SCHEMA)
    assert synth.IMAGE_SCHEMA.equals(hf_job.IMAGE_SCHEMA)
    assert synth.NEGATIVE_SCHEMA.names == [*synth.SCHEMA.names, "negative_kind"]


def test_train_records_match_schema(tmp_path):
    screen = fake_screen("shop", [fake_element("x1", text="Cart (2)", bbox=(10, 10, 80, 40))])
    click = synth.train_record(screen, "Click Cart (2)", "click", bbox=[10.0, 10.0, 80.0, 40.0])
    box = synth.train_record(screen, "Box Cart (2)", "box", bbox=[10.0, 10.0, 80.0, 40.0])
    moved = synth.train_record(
        screen, "Drag the mouse to the cart", "drag",
        drag_start=[45.0, 25.0], drag_end=[700.0, 30.0],
    )
    removed = synth.train_record(screen, "Click Cart (2)", "click", negative_kind="removed")
    hidden = synth.train_record(screen, "Click Cart (2)", "click", negative_kind="hidden")

    for record in (click, box, moved):
        assert set(synth.SCHEMA.names) <= set(record)
        assert record["source"] == synth.SOURCE
        assert record["lang"] == "en"
        assert record["app"] == "shop"
        assert record["point"] is None
    assert click["bbox_xyxy"] == [10.0, 10.0, 80.0, 40.0]
    assert click["drag_start"] is None and click["drag_end"] is None
    assert box["action"] == "box"
    assert moved["action"] == "drag"
    assert moved["bbox_xyxy"] is None
    assert moved["drag_start"] == [45.0, 25.0] and moved["drag_end"] == [700.0, 30.0]

    for negative in (removed, hidden):
        assert negative["bbox_xyxy"] is None
        assert negative["point"] is None
        assert negative["drag_start"] is None and negative["drag_end"] is None
    assert removed["negative_kind"] == "removed"
    assert hidden["negative_kind"] == "hidden"

    positives = synth.write_parquet(tmp_path / "records.parquet", [click, box, moved], synth.SCHEMA)
    assert positives is None
    table = pq.read_table(tmp_path / "records.parquet")
    assert table.schema.equals(synth.SCHEMA)
    assert table.num_rows == 3

    synth.write_parquet(tmp_path / "negatives.parquet", [removed, hidden], synth.NEGATIVE_SCHEMA)
    negative_table = pq.read_table(tmp_path / "negatives.parquet")
    assert negative_table.schema.equals(synth.NEGATIVE_SCHEMA)
    assert set(negative_table["negative_kind"].to_pylist()) == {"removed", "hidden"}


def _box_valid(box, image_size):
    x1, y1, x2, y2 = box
    width, height = image_size
    assert 0 <= x1 < x2 <= width, f"box {box} outside {image_size}"
    assert 0 <= y1 < y2 <= height, f"box {box} outside {image_size}"


def _centre_inside(box):
    cx, cy = drag.center(box)
    x1, y1, x2, y2 = box
    assert x1 <= cx <= x2 and y1 <= cy <= y2


def _drag_elements(app):
    if app == "email":
        return [
            fake_element("email_row_1", text="Sender Subject 09:00", bbox=(300, 120, 900, 154)),
            fake_element("email_folder_trash", text="Trash", bbox=(10, 400, 200, 430), role="link"),
        ]
    if app == "shop":
        return [
            fake_element("shop_product_1", text="Wireless Mouse", bbox=(300, 200, 500, 230)),
            fake_element("shop_cart", text="Cart (2)", bbox=(1100, 10, 1180, 40)),
        ]
    if app == "calendar":
        return [
            fake_element("calendar_event_1", text="09:30 Team standup", bbox=(200, 200, 300, 218)),
            fake_element("calendar_day_5", text="5", bbox=(400, 300, 500, 400)),
            fake_element("calendar_day_6", text="6", bbox=(520, 300, 620, 400)),
        ]
    if app == "settings":
        return [
            # A 140 x 16 slider whose 14 px thumb sits at 10 % of its 126 px travel.
            fake_element(
                "settings_brightness", label="Brightness", bbox=(600, 300, 740, 316),
                handle=[613, 301, 627, 315],
            ),
        ]
    if app == "editor":
        return [
            fake_element("editor_tree_1", text="app.py", bbox=(20, 120, 200, 144)),
            fake_element("editor_tree_2", text="utils.py", bbox=(20, 144, 200, 168)),
        ]
    if app == "sheet":
        return [
            fake_element("sheet_col_B", text="B", bbox=(128, 100, 212, 124)),
            fake_element("sheet_col_D", text="D", bbox=(296, 100, 380, 124)),
        ]
    raise ValueError(app)


@pytest.mark.parametrize("locale", render.LOCALES)
@pytest.mark.parametrize("app", render.APPS)
def test_drag_pairs_have_valid_boxes(app, locale):
    image_size = (1280, 800)
    strings = render.load_strings(locale)[app]
    screen = fake_screen(app, _drag_elements(app), locale=locale, image_size=image_size)
    pairs = drag.pairs_for_app(
        app, screen["elements"], strings, locale, random.Random(f"drag-{app}-{locale}"),
        2, image_size,
    )
    for pair in pairs:
        assert pair["source"] and pair["target"]
        assert pair["start_bbox"] != pair["end_bbox"]
        _box_valid(pair["start_bbox"], image_size)
        _box_valid(pair["end_bbox"], image_size)
        _centre_inside(pair["start_bbox"])
        _centre_inside(pair["end_bbox"])
        start_id = pair["start_id"]
        assert start_id is None or any(
            element["id"] == start_id for element in screen["elements"]
        )


def test_slider_boxes_follow_the_thumb():
    """Start: the rendered thumb box. End: the thumb box moved to the target value.
    A target within a thumb of the current position (20 % here) is left out."""
    image_size = (1280, 800)
    strings = render.load_strings("en")["settings"]
    slider = _drag_elements("settings")[0]
    pairs = {}
    for seed in range(40):
        pair = drag.settings_pairs(
            _drag_elements("settings"), strings, "en", random.Random(seed), image_size
        )[0]
        pairs.setdefault(pair["percent"], pair)
    assert set(pairs) == {40, 60, 80}

    x1, _, x2, _ = slider["bbox"]
    thumb = slider["handle"][2] - slider["handle"][0]
    travel = (x2 - x1) - thumb
    handle_x = (slider["handle"][0] + slider["handle"][2]) / 2
    for percent, pair in pairs.items():
        assert pair["start_bbox"] == slider["handle"]
        assert abs(drag.center(pair["end_bbox"])[0] - handle_x) >= thumb
        ex1, ey1, ex2, ey2 = pair["end_bbox"]
        assert x1 <= ex1 < ex2 <= x2, "end box must sit on the track"
        assert (ey1, ey2) == (slider["handle"][1], slider["handle"][3])
        assert abs(drag.center(pair["end_bbox"])[0] - (x1 + thumb / 2 + travel * percent / 100)) <= 1
        assert f"{percent}" in pair["target"]


def test_rect_to_bbox_drops_non_finite_boxes():
    inf, nan = float("inf"), float("nan")
    for rect in (
        {"x": inf, "y": 10.0, "width": 14.0, "height": 14.0},
        {"x": 10.0, "y": -inf, "width": 14.0, "height": 14.0},
        {"x": 10.0, "y": 10.0, "width": nan, "height": 14.0},
        {"x": 10.0, "y": 10.0, "width": 14.0, "height": nan},
    ):
        assert render.rect_to_bbox(rect, 1, 1280, 800) is None
    finite = {"x": 10.0, "y": 10.0, "width": 14.0, "height": 14.0}
    assert render.rect_to_bbox(finite, 1, 1280, 800) == [10, 10, 24, 24]


def test_slider_drag_skipped_without_a_handle():
    """A slider element whose thumb box was dropped (no "handle" key) offers no drag."""
    elements = [
        fake_element("settings_brightness", label="Brightness", role="slider", bbox=(600, 300, 740, 316))
    ]
    strings = render.load_strings("en")["settings"]
    for seed in range(10):
        assert drag.settings_pairs(elements, strings, "en", random.Random(seed), (1280, 800)) == []


@pytest.mark.parametrize("viewport_name", ["desktop", "fullhd"])
def test_shop_price_slider_renders_a_finite_handle(browser, tmp_path, viewport_name):
    """Regression: the shop price slider had no min/max attributes, so its thumb
    rect was Infinity and rendering crashed (the shop en desktop light s29 run).
    The slider is clipped out of the desktop sidebar but visible on fullhd."""
    viewport = render.VIEWPORTS_BY_NAME[viewport_name]
    screen, *_ = synth.seeded_screen(
        browser, out_dir=tmp_path, app="shop", locale="en", viewport=viewport,
        theme="light", seed=29, strings=render.load_strings("en")["shop"],
    )
    sliders = [element for element in screen["elements"] if element["role"] == "slider"]
    if viewport_name == "fullhd":
        assert [slider["id"] for slider in sliders] == ["shop_price_range"]
    for slider in sliders:
        assert "handle" in slider, slider["id"]
        _box_valid(slider["bbox"], screen["image_size"])
        _box_valid(slider["handle"], screen["image_size"])
        x1, _, x2, _ = slider["bbox"]
        hx1, _, hx2, _ = slider["handle"]
        assert x1 <= hx1 < hx2 <= x2


def inside(point, box):
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def open_seeded(browser, app, locale, viewport, varied, knobs, theme="light"):
    """A page of one app with the seed's strings and state applied, kept open."""
    context = browser.new_context(
        viewport={"width": viewport["width"], "height": viewport["height"]},
        device_scale_factor=viewport["dpr"],
        color_scheme=theme,
        locale=render.LOCALE_TAGS[locale],
    )
    context.add_init_script(
        f"window.DEIXIS_LOCALE={json.dumps(render.LOCALE_TAGS[locale])};window.DEIXIS_STRINGS={json.dumps(varied)};"
    )
    page = context.new_page()
    page.set_default_timeout(15000)
    page.goto((render.APPS_DIR / f"{app}.html").as_uri())
    page.wait_for_selector("body[data-deixis-ready='1']")
    page.evaluate(knobs)
    return context, page


def png_rows(png):
    """Unfiltered rows of a non-interlaced 8-bit RGB or RGBA PNG."""
    idat = b""
    pos = 8
    while pos < len(png):
        length, kind = struct.unpack(">I4s", png[pos:pos + 8])
        body = png[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, depth, color = struct.unpack(">IIBB", body[:10])
        elif kind == b"IDAT":
            idat += body
        pos += length + 12
    assert depth == 8 and color in (2, 6), (depth, color)
    bpp = 3 if color == 2 else 4
    raw = zlib.decompress(idat)
    stride = width * bpp
    rows = []
    previous = bytearray(stride)
    for start in range(0, len(raw), stride + 1):
        kind = raw[start]
        line = bytearray(raw[start + 1:start + 1 + stride])
        for i in range(stride):
            left = line[i - bpp] if i >= bpp else 0
            up = previous[i]
            corner = previous[i - bpp] if i >= bpp else 0
            if kind == 1:
                value = left
            elif kind == 2:
                value = up
            elif kind == 3:
                value = (left + up) // 2
            elif kind == 4:
                gap = left + up - corner
                distances = abs(gap - left), abs(gap - up), abs(gap - corner)
                value = (left, up, corner)[distances.index(min(distances))]
            else:
                value = 0
            line[i] = (line[i] + value) & 255
        rows.append(line)
        previous = line
    assert len(rows) == height
    return width, height, bpp, rows


def thumb_centre_x(slider_png, dpr):
    """x centre of the painted thumb in a screenshot of one slider box, in pixels."""
    width, _, bpp, rows = png_rows(slider_png)
    background = rows[0][:bpp]

    def painted(x, y):
        return any(
            abs(rows[y][x * bpp + channel] - background[channel]) > 48
            for channel in range(3)
        )

    columns = [
        x for x in range(width)
        if any(painted(x, y) for y in range(THUMB_ROWS[0] * dpr, THUMB_ROWS[1] * dpr))
    ]
    assert columns, "no thumb painted above the track"
    return (columns[0] + columns[-1] + 1) / 2


@pytest.mark.parametrize("viewport_name", ["desktop", "mobile"])
@pytest.mark.parametrize("app", render.APPS)
def test_drag_points_sit_on_their_rendered_boxes(browser, tmp_path, app, viewport_name):
    """Every drag kind, on rendered screens: the start lies inside the box that is
    grabbed (the element, the slider thumb, the column's right border) and the end
    inside the drop target (the element, or the track at the target value), and
    each point lands on that element in the page."""
    viewport = render.VIEWPORTS_BY_NAME[viewport_name]
    for locale, seed in DRAG_CASES:
        name = f"{app} {locale} {viewport_name} s{seed}"
        screen, varied, knobs, rng = synth.seeded_screen(
            browser, out_dir=tmp_path, app=app, locale=locale, viewport=viewport,
            theme="light", seed=seed, strings=render.load_strings(locale)[app],
        )
        by_id = {element["id"]: element for element in screen["elements"]}
        points, ids = [], []
        for _ in range(3):
            pairs = drag.pairs_for_app(
                app, screen["elements"], varied, locale, rng, 2, screen["image_size"]
            )
            if app == "editor" and viewport_name == "mobile":
                # The file tree is hidden on mobile, so the editor has nothing to reorder.
                assert not pairs, name
                break
            assert pairs, f"{name}: no drag pair"
            for pair in pairs:
                assert pair["kind"] == DRAG_KINDS[app], name
                start, end = synth.drag_points(pair)
                start_element = by_id[pair["start_id"]]
                if pair["kind"] == "slider_to_value":
                    assert pair["start_bbox"] == start_element["handle"], name
                    assert inside(start, start_element["handle"]), name
                    assert inside(end, start_element["bbox"]), name
                else:
                    assert inside(start, start_element["bbox"]), f"{name} start {start}"
                    assert inside(end, by_id[pair["end_id"]]["bbox"]), f"{name} end {end}"
                    if pair["kind"] == "column_resize":
                        border = pair["start_bbox"]
                        assert border[2] == start_element["bbox"][2], name
                        assert 0 < border[2] - border[0] <= 4, name
                points += [start, end]
                ids += [pair["start_id"], pair["end_id"] or pair["start_id"]]
        context, page = open_seeded(browser, app, locale, viewport, varied, knobs)
        try:
            hits = page.evaluate(
                HIT_SCRIPT,
                [[[x / viewport["dpr"], y / viewport["dpr"]] for x, y in points], ids],
            )
        finally:
            context.close()
        missed = [(point, element_id) for point, element_id, hit in zip(points, ids, hits) if not hit]
        assert not missed, f"{name}: points off their element {missed}"


@pytest.mark.parametrize("viewport_name", ["desktop", "mobile"])
def test_slider_drag_starts_on_the_rendered_thumb_and_ends_at_the_value(
    browser, tmp_path, viewport_name
):
    """The lead's check: the drag start is the painted thumb centre and the end
    is where the thumb centre sits at the target value, pixel for pixel."""
    viewport = render.VIEWPORTS_BY_NAME[viewport_name]
    dpr = viewport["dpr"]
    cases = [(locale, 0, "light") for locale in render.LOCALES]
    cases += [("de", seed, "dark") for seed in (0, 3)]
    for locale, seed, theme in cases:
        name = f"settings {locale} {viewport_name} {theme} s{seed}"
        screen, varied, knobs, rng = synth.seeded_screen(
            browser, out_dir=tmp_path, app="settings", locale=locale, viewport=viewport,
            theme=theme, seed=seed, strings=render.load_strings(locale)["settings"],
        )
        rows, _ = synth.build_tasks(
            "settings", screen, varied, TEMPLATES[locale], locale, rng, emit_train=True
        )
        drags = [row for row in rows if row["action"] == "drag"]
        assert len(drags) == 1, name
        row = drags[0]
        slider_id, slider = next(
            (element["id"], element)
            for element in screen["elements"]
            if element["role"] == "slider" and inside(row["drag_start"], element["bbox"])
        )
        # The geometry lies on the slider the instruction names.
        assert varied[slider_id[len("settings_"):]] in row["instruction"], name

        selector = f'[data-deixis-id="{slider_id}"]'
        context, page = open_seeded(
            browser, "settings", locale, viewport, varied, knobs, theme
        )
        try:
            thumb = float(page.eval_on_selector(
                selector, "el => parseFloat(getComputedStyle(el).getPropertyValue('--thumb'))"
            )) * dpr
            value = int(page.eval_on_selector(selector, "el => el.value"))
            before = page.locator(selector).screenshot()
            # The target value as printed in the instruction: "80 %" or, in Turkish, "%80".
            percent = int(re.sub(r"\D", "", re.search(r"\d+\s*%|%\s*\d+", row["instruction"]).group(0)))
            page.eval_on_selector(selector, f"el => {{ el.value = {percent}; }}")
            after = page.locator(selector).screenshot()
        finally:
            context.close()

        x1, _, x2, _ = slider["bbox"]

        def track_x(at, x1=x1, thumb=thumb, x2=x2):
            return x1 + thumb / 2 + ((x2 - x1) - thumb) * at / 100

        assert thumb == slider["handle"][2] - slider["handle"][0], name
        assert abs(row["drag_start"][0] - track_x(value)) <= 2, name
        assert abs(row["drag_end"][0] - track_x(percent)) <= 2, name
        assert abs(x1 + thumb_centre_x(before, dpr) - row["drag_start"][0]) <= 2, (
            f"{name}: drag_start {row['drag_start']} is not on the painted thumb"
        )
        assert abs(x1 + thumb_centre_x(after, dpr) - row["drag_end"][0]) <= 2, (
            f"{name}: drag_end {row['drag_end']} is not where the thumb lands"
        )
        assert slider["handle"][1] <= row["drag_start"][1] <= slider["handle"][3], name


OWN_LANGUAGE = {
    "en": "English", "tr": "Türkçe", "de": "Deutsch",
    "ja": "日本語", "ko": "한국어", "zh": "简体中文", "ru": "Русский",
}


def test_language_lists_start_with_the_locale_language():
    """The picker offers the locale on screen first, so that one is selected."""
    for locale, own in OWN_LANGUAGE.items():
        data = render.load_strings(locale)
        for app, key in (("shop", "languages"), ("settings", "language_options")):
            options = data[app][key]
            assert options[0] == own, f"{locale} {key}: {options}"
            assert len(set(options)) == len(options) == 3, f"{locale} {key}: {options}"


@pytest.mark.parametrize("viewport_name", ["desktop", "mobile"])
def test_language_picker_shows_the_locale_language(browser, tmp_path, viewport_name):
    """Every locale and seed: the picker shows its own language, never English by default."""
    viewport = render.VIEWPORTS_BY_NAME[viewport_name]
    pickers = [("settings", "settings_language", seed) for seed in (0, 3)]
    pickers.append(("shop", "shop_language", 0))
    for locale, own in OWN_LANGUAGE.items():
        for app, picker, seed in pickers:
            if app == "shop" and viewport_name == "mobile":
                continue  # the shop picker is a desktop control
            screen, *_ = synth.seeded_screen(
                browser, out_dir=tmp_path, app=app, locale=locale, viewport=viewport,
                theme="light", seed=seed, strings=render.load_strings(locale)[app],
            )
            shown = next(element["text"] for element in screen["elements"] if element["id"] == picker)
            assert shown == own, f"{app} {locale} {viewport_name} s{seed}: picker shows {shown}"


def test_templates_cover_tasks_and_locales():
    for locale in render.LOCALES:
        templates = TEMPLATES[locale]
        for key in synth.TEMPLATE_TASKS:
            phrasings = templates[key]
            assert len(phrasings) >= 15, f"{locale} {key}: only {len(phrasings)} phrasings"
            assert all(phrase.strip() for phrase in phrasings)
        for key in ("click_text", "box_text"):
            assert all("{text}" in phrase for phrase in templates[key])
        for key in ("click_icon", "box_icon"):
            assert all("{label}" in phrase for phrase in templates[key])
        for key in ("click_rolepos", "box_rolepos"):
            assert all("{pos}" in phrase for phrase in templates[key])
        assert all("{target}" in phrase for phrase in templates["not_found"])
        assert all(
            "{source}" in phrase and "{target}" in phrase
            for phrase in templates["drag"]
        )
        # The "open" phrasings and the drop-and-let-go phrasings are add-ons.
        assert len(templates["click_text_open"]) >= 4
        assert all("{text}" in phrase for phrase in templates["click_text_open"])
        assert len(templates["not_found_open"]) >= 4
        assert all("{target}" in phrase for phrase in templates["not_found_open"])
        assert all(
            "{source}" in phrase and "{target}" in phrase
            for phrase in templates.get("drag_object", [])
        )
        assert len(templates["ordinals"]) >= 12
        for key in ("positions_button", "positions_other"):
            assert len(templates[key]) >= 8, f"{locale} {key}: only {len(templates[key])} phrasings"
            assert all(
                "{ord}" in phrase and "{label}" in phrase
                for phrase in templates[key]
            )
            # Ordinal and position phrasing must survive a real format call.
            for ordinal in templates["ordinals"][:3]:
                assert "{ord}" not in synth.fill(
                    templates[key][0], ord=ordinal, label="Star"
                )


# The "open" wording of each locale, which suits only what opens something.
OPEN_VERB = {
    "en": re.compile(r"\bopen\b|\bgo to\b|\btake me to\b", re.IGNORECASE),
    "de": re.compile(r"öffn|geh zu|mach\b.*\bauf\b", re.IGNORECASE),
    "tr": re.compile(r"\baç", re.IGNORECASE),
    "ja": re.compile(r"開い"),
    "ko": re.compile(r"열어"),
    "zh": re.compile(r"打开|点开"),
    "ru": re.compile(r"откр|перей", re.IGNORECASE),
}
# The words that name a button or icon; positions_button uses them, positions_other does not.
BUTTON_NOUN = {
    "en": re.compile(r"\bbutton\b|\bicon\b", re.IGNORECASE),
    "de": re.compile(r"Button|Symbol|Schaltfläche"),
    "tr": re.compile(r"buton|düğme|simgesi"),
    "ja": re.compile(r"ボタン|アイコン"),
    "ko": re.compile(r"버튼|아이콘"),
    "zh": re.compile(r"按钮|图标"),
    "ru": re.compile(r"кнопк|значок"),
}
# Roles that are not buttons and are named by their own noun when they have no text.
CONTROL_ROLES = ("switch", "slider", "textbox", "checkbox", "radio")
CLICKED_ROLES = ("button", "cell", "combobox", *CONTROL_ROLES)


@pytest.mark.parametrize("locale", render.LOCALES)
def test_no_template_pairs_an_open_verb_with_a_clicked_role(locale):
    """The lead's check: "open" only for what opens (rows, folders, files, tabs,
    links); buttons, icons and controls get click or tap wording, and a
    repeated button is named a button, never an entry."""
    templates = TEMPLATES[locale]
    for key in synth.TEMPLATE_TASKS:
        for phrase in templates[key]:
            assert not OPEN_VERB[locale].search(phrase), f"{locale} {key}: {phrase}"
    for key in ("click_text_open", "not_found_open"):
        assert all(OPEN_VERB[locale].search(phrase) for phrase in templates[key]), key
    assert all(BUTTON_NOUN[locale].search(phrase) for phrase in templates["positions_button"])
    assert not any(BUTTON_NOUN[locale].search(phrase) for phrase in templates["positions_other"])

    for role in CLICKED_ROLES:
        element = fake_element("c1", text="Alpha", label="Beta", role=role)
        for task in ("click_text", "not_found"):
            phrasings = synth.template_lists(templates, task, element)
            assert phrasings == templates[task], f"{locale} {task} {role}: extra phrasings for a clicked role"
            assert not any(OPEN_VERB[locale].search(phrase) for phrase in phrasings), f"{locale} {task} {role}"
        position = synth.position_phrase(templates, element, 2, "Beta", random.Random(0))
        if role == "button":
            assert BUTTON_NOUN[locale].search(position), f"{locale}: {position}"
        else:
            assert not BUTTON_NOUN[locale].search(position), f"{locale} {role}: {position}"
        for phrase in templates["click_rolepos"] + templates["box_rolepos"]:
            sentence = synth.fill(phrase, pos=position)
            assert not OPEN_VERB[locale].search(sentence), f"{locale} {role}: {sentence}"
        assert position.count("Beta") == 1 and "{" not in position

    for role in synth.OPEN_ROLES:
        opener = fake_element("o1", text="Alpha", role=role)
        assert synth.opens(opener)
        for task in ("click_text", "not_found"):
            phrasings = synth.template_lists(templates, task, opener)
            assert len(phrasings) > len(templates[task]), f"{locale} {task} {role}"
            assert sum(bool(OPEN_VERB[locale].search(phrase)) for phrase in phrasings) >= 4
    assert not synth.opens(fake_element("c1", text="Alpha", role="switch"))


@pytest.mark.parametrize("locale", render.LOCALES)
def test_generated_instructions_follow_the_role(locale):
    """End to end on fake screens: a button, an icon or a cell is never asked to
    open, a link, tab, row or folder is, and every placeholder is filled."""
    templates = TEMPLATES[locale]
    markers, elements = {}, []
    for role in ("button", "cell", "link", "row", "folder", "tab"):
        # One element with a text of its own, and three that share a text and form a position group.
        markers[f"txt{role}"] = role
        markers[f"grp{role}"] = role
        elements.append(fake_element(f"txt-{role}", text=f"txt{role}", role=role))
        elements += [
            fake_element(f"grp-{role}-{index}", text=f"grp{role}", role=role)
            for index in (1, 2, 3)
        ]
    markers["icnbutton"] = "button"
    elements += [
        fake_element(f"icn-{index}", label="icnbutton", icon_only=True) for index in (1, 2, 3)
    ]
    strings = render.load_strings(locale)["email"]
    opened, clicked = set(), set()
    for seed in range(80):
        rows, _ = synth.build_tasks(
            "email", fake_screen("email", elements, locale=locale), strings, templates,
            locale, random.Random(seed), emit_train=True,
        )
        assert rows
        for row in rows:
            sentence = row["instruction"]
            assert "{" not in sentence and "}" not in sentence, sentence
            found = {markers[marker] for marker in markers if marker in sentence}
            assert found, sentence
            if OPEN_VERB[locale].search(sentence):
                assert found <= set(synth.OPEN_ROLES), f"{locale}: {sentence} names {found}"
                opened |= found
            else:
                clicked |= found
    assert set(synth.OPEN_ROLES) <= opened, (
        f"{locale}: open wording never used for {set(synth.OPEN_ROLES) - opened}"
    )
    assert {"button", "cell"} <= clicked


def test_drop_wording_only_for_things_that_are_held():
    """A slider thumb and a column border are dragged or moved, never dropped or
    let go of; a message, product, event or entry also gets that wording."""
    templates = {**TEMPLATES["en"], "drag": ["Move {source} {target}"], "drag_object": ["Drop {source} {target}"]}
    strings = render.load_strings("en")
    for app in render.APPS:
        used = set()
        for seed in range(25):
            elements = [fake_element("x1", text="Alpha"), *_drag_elements(app)]
            rows, _ = synth.build_tasks(
                app, fake_screen(app, elements), strings[app], templates,
                "en", random.Random(seed), emit_train=False,
            )
            used |= {row["instruction"].split()[0] for row in rows if row["task"] == "drag"}
        expected = {"Move"} if app in ("settings", "sheet") else {"Move", "Drop"}
        assert used == expected, f"{app}: {used}"


# Each German source with the pronoun that must stand in for it.
# app -> (source opening, pronoun, whether the phrase quotes an inserted name).
GERMAN_SOURCE = {
    "email": ("die Nachricht", "sie", False),
    "shop": ("das Produkt", "es", True),
    "calendar": ("den Termin", "ihn", True),
    "editor": ("den Eintrag", "ihn", True),
    "settings": ("den Regler", "ihn", False),
    "sheet": ("den Rand", "ihn", False),
}


def test_german_labels_are_quoted_and_pronouns_agree():
    """The lead's check: inserted labels sit in „…“ and a pronoun that refers to
    the dragged thing agrees with it (die Nachricht ... lass sie los)."""
    templates = TEMPLATES["de"]
    for key in ("click_text", "click_text_open", "click_icon", "box_text", "box_icon", "positions_button", "positions_other"):
        for phrase in templates[key]:
            for label in re.findall(r"\{(?:text|label)\}", phrase):
                before, after = phrase.split(label)
                assert before.endswith("„") and after.startswith("“"), f"{key}: {phrase}"
    # A removed element is quoted by the phrase itself, so {target} needs no quotes.
    draft = fake_element("x1", text="Entwürfe")
    assert synth.not_found_target_phrase(draft, "de") == "„Entwürfe“"
    assert synth.not_found_target_phrase(draft, "en") == "Entwürfe"
    # Only the object phrasings refer back to the thing with a pronoun.
    assert not any("{pron}" in phrase for phrase in templates["drag"])
    assert any("{pron}" in phrase for phrase in templates["drag_object"])

    strings = render.load_strings("de")
    for app, (start, pronoun, quoted) in GERMAN_SOURCE.items():
        pairs = drag.pairs_for_app(
            app, _drag_elements(app), strings[app], "de", random.Random(0), 2, (1280, 800)
        )
        assert pairs, app
        for pair in pairs:
            assert pair["source"].startswith(start) and pair["pron"] == pronoun, pair
            # A product, event or entry name is quoted; senders, settings and columns are not.
            assert ("„" in pair["source"]) == quoted, pair["source"]
            for key in ("drag", "drag_object"):
                for phrase in templates[key]:
                    sentence = synth.fill(phrase, source=pair["source"], target=pair["target"], pron=pair["pron"])
                    assert "{" not in sentence, sentence
                    for other in ("ihn", "sie", "es"):
                        if f" {other} " in f" {sentence} ":
                            assert other == pronoun, f"{app}: {sentence}"
        if app == "editor":
            assert pairs[0]["target"].startswith("über „") and pairs[0]["target"].endswith("“"), pairs[0]


def test_russian_labels_are_quoted_and_undeclined():
    """Russian: an inserted name sits in «…» and reaches the sentence in the
    form shown on screen, a role phrase without text is in the accusative, and
    every drag sentence keeps the dragged name whole (письмо от отправителя «X»)."""
    templates = TEMPLATES["ru"]
    for key in ("click_text", "click_text_open", "click_icon", "box_text", "box_icon", "positions_button", "positions_other"):
        for phrase in templates[key]:
            for label in re.findall(r"\{(?:text|label)\}", phrase):
                before, after = phrase.split(label)
                assert before.endswith("«") and after.startswith("»"), f"{key}: {phrase}"
    draft = fake_element("x1", text="Entwürfe")
    assert synth.not_found_target_phrase(draft, "ru") == "«Entwürfe»"
    assert not any("«" in phrase for phrase in templates["not_found"]), "not_found must not quote {target} twice"

    strings = render.load_strings("ru")
    quoted = {
        "email": strings["email"]["mail_from"],
        "shop": strings["shop"]["products"],
        "calendar": strings["calendar"]["events_title"],
        "editor": [entry.split(":", 1)[1].rstrip("/") for entry in strings["editor"]["tree"]],
        "settings": [strings["settings"][key] for key in ("brightness", "media_volume", "ring_volume", "screen_zoom")],
    }
    for app in render.APPS:
        pair = drag.pairs_for_app(
            app, _drag_elements(app), strings[app], "ru", random.Random(0), 2, (1280, 800)
        )[0]
        names = re.findall(r"«([^»]+)»", pair["source"])
        if app == "sheet":
            assert re.fullmatch(r"правую границу столбца [A-Z]", pair["source"]), pair["source"]
        else:
            assert names and all(name in quoted[app] for name in names), pair["source"]
        for key in ("drag", "drag_object"):
            for phrase in templates[key]:
                sentence = synth.fill(phrase, source=pair["source"], target=pair["target"], pron=pair["pron"])
                assert "{" not in sentence and pair["source"] in sentence, sentence


# Words naming a control without text; a not_found phrasing must not repeat the
# one the target phrase already carries ("Click the the Delete button button").
ROLE_NOUN = {
    "en": r"\bbutton\b|\bswitch\b|\bslider\b|\btext box\b|\bcheck box\b|\bdrop-down\b",
    "de": r"Button|Schalter|Regler|Eingabefeld|Kontrollkästchen|Optionsfeld|Auswahlfeld",
    "tr": r"buton|anahtar|kaydırıcı|kutusu|düğmesi|listesi",
    "ja": r"ボタン|スイッチ|スライダー|入力欄|チェックボックス|プルダウン",
    "ko": r"버튼|스위치|슬라이더|입력란|체크박스|드롭다운",
    "zh": r"按钮|开关|滑块|输入框|复选框|单选按钮|下拉框",
    "ru": r"кнопк|переключател|ползунок|поле|флажок|список",
}


@pytest.mark.parametrize("locale", render.LOCALES)
def test_not_found_phrasings_name_the_role_once(locale):
    """An element without text is named by its role, and the phrasing around it
    adds no second role noun (the lead's "vierten Eintrag 'Löschen'" case)."""
    templates = TEMPLATES[locale]
    button = synth.not_found_target_phrase(fake_element("x1", label="Löschen", icon_only=True), locale)
    assert "Löschen" in button and not OPEN_VERB[locale].search(button)
    for role in ("button", *CONTROL_ROLES):
        phrase = synth.not_found_target_phrase(fake_element("x1", label="Löschen", role=role), locale)
        assert "Löschen" in phrase
        assert (phrase != button) == (role != "button"), f"{locale} {role}: {phrase}"
        element = fake_element("x1", label="Löschen", role=role)
        for task_phrase in synth.template_lists(templates, "not_found", element):
            sentence = synth.fill(task_phrase, target=phrase)
            assert sentence.count(phrase) == 1, f"{locale} {role}: {sentence}"
            counted = len(re.findall(ROLE_NOUN[locale], sentence, re.IGNORECASE))
            assert counted == len(re.findall(ROLE_NOUN[locale], phrase, re.IGNORECASE)), f"{locale} {role}: {sentence}"
    for task_phrase in templates["not_found_open"]:
        sentence = synth.fill(task_phrase, target="Entwürfe")
        assert sentence.count("Entwürfe") == 1 and "{" not in sentence


@pytest.mark.parametrize("locale", render.LOCALES)
def test_seeds_change_content(locale):
    for app in render.APPS:
        strings = render.load_strings(locale)[app]
        first = synth.vary_strings(app, strings, random.Random(f"seed-{app}-1"))
        second = synth.vary_strings(app, strings, random.Random(f"seed-{app}-2"))
        assert first != second, f"{app}: seeds produced identical content"
        again = synth.vary_strings(app, strings, random.Random(f"seed-{app}-1"))
        assert again == first, f"{app}: same seed must be deterministic"

    elements = [fake_element(f"r{i}", text=f"Row {i}", bbox=(10, i * 34, 600, i * 34 + 34)) for i in range(1, 13)]
    picked = synth.text_targets(elements, random.Random("targets-1"), 3)
    assert synth.text_targets(elements, random.Random("targets-1"), 3) == picked
    assert synth.text_targets(elements, random.Random("targets-2"), 3) != picked


@pytest.mark.parametrize("locale", render.LOCALES)
def test_seed_variation_keeps_local_text(locale):
    """The cart count and version number change, the wording around them stays."""
    strings = render.load_strings(locale)
    cart = synth.vary_strings("shop", strings["shop"], random.Random("cart"))["cart"]
    version = synth.vary_strings("settings", strings["settings"], random.Random("version"))["version"]
    assert re.fullmatch(re.escape(re.sub(r"\(\d+\)", "", strings["shop"]["cart"])) + r"\([1-5]\)", cart)
    assert re.sub(r"\d+(?:\.\d+)+", "", version) == re.sub(r"\d+(?:\.\d+)+", "", strings["settings"]["version"])


@pytest.mark.parametrize("locale", render.LOCALES)
def test_instructions_fill_in_every_locale(locale):
    """No template of any task leaves a placeholder, on sample values or on real tasks."""
    templates = TEMPLATES[locale]
    icon = fake_element("x3", label="Delete", icon_only=True, bbox=(100, 10, 128, 38))
    values = {
        "text": "Alpha", "label": "Delete", "source": "Beta", "target": "Gamma", "pron": "es",
        "pos": synth.position_phrase(
            templates, fake_element("p1", role="button"), 0, "Delete", random.Random(0)
        ),
    }
    for key in (*synth.TEMPLATE_TASKS, "click_text_open", "not_found_open", "drag_object", "click_rolepos", "box_rolepos"):
        for template in templates.get(key, []):
            filled = synth.fill(template, **values)
            assert filled.strip() and "{" not in filled and "}" not in filled, f"{locale} {key}: {template}"

    for app in render.APPS:
        elements = [
            fake_element("x1", text="Alpha", bbox=(10, 10, 60, 40)),
            fake_element("x2", text="Beta", bbox=(10, 60, 60, 90)),
            icon,
            fake_element("x4", label="Delete", icon_only=True, bbox=(100, 50, 128, 78)),
            *_drag_elements(app),
        ]
        items, counts = synth.build_tasks(
            app, fake_screen(app, elements, locale=locale), render.load_strings(locale)[app],
            templates, locale, random.Random(f"fill-{app}-{locale}"), emit_train=False,
        )
        assert {"click", "box", "drag"} <= set(counts), f"{app} {locale}: {dict(counts)}"
        for item in items:
            instruction = item["instruction"]
            assert instruction.strip() and "{" not in instruction and "}" not in instruction
            assert item["lang"] == locale

    phrase = synth.not_found_target_phrase(icon, locale)
    assert "Delete" in phrase
    for template in synth.template_lists(templates, "not_found", icon):
        filled = synth.fill(template, target=phrase)
        assert phrase in filled and "{" not in filled


def test_bench_item_shape():
    screen = fake_screen("editor", [fake_element("x1", text="app.py", bbox=(10, 10, 80, 40))])
    click_item = synth.bench_item(screen, "Click app.py", "click", target=[10, 10, 80, 40])
    assert click_item == {
        "id": click_item["id"],
        "image": "screens/editor.png",
        "image_size": [1280, 800],
        "instruction": "Click app.py",
        "task": "click",
        "target": [10, 10, 80, 40],
        "drag_start": None,
        "drag_end": None,
        "absent": False,
        "lang": "en",
        "app": "editor",
        "viewport": "desktop",
        "theme": "light",
    }
    drag_item = synth.bench_item(
        screen, "Move app.py above utils.py", "drag",
        drag_start=[10, 10, 80, 40], drag_end=[10, 50, 80, 80],
    )
    assert drag_item["task"] == "drag"
    assert drag_item["target"] is None
    assert drag_item["drag_start"] == [10, 10, 80, 40]
    assert drag_item["drag_end"] == [10, 50, 80, 80]
    absent_item = synth.bench_item(screen, "Click app.py", "not_found", absent=True)
    assert absent_item["absent"] is True
    assert absent_item["target"] is None


def test_samples_list_task_and_role(tmp_path):
    """samples.md: every instruction (up to 30 per locale) with task, the role
    of the element it refers to, app and viewport; a not_found record is
    resolved on the base screen that its erased variant names."""
    elements = [
        fake_element("b1", text="Alpha", bbox=(10, 10, 60, 40)),
        fake_element("x3", label="Delete", icon_only=True, bbox=(100, 10, 128, 38)),
        fake_element("s1", label="WLAN", role="switch", bbox=(100, 50, 140, 72)),
        *_drag_elements("email"),
    ]
    base = fake_screen("email", elements)
    base["image"] = "screens/email__en__desktop__light__s0.png"
    rows, _ = synth.build_tasks(
        "email", base, render.load_strings("en")["email"], TEMPLATES["en"], "en",
        random.Random(0), emit_train=True,
    )
    roles = {"b1": ("Open Alpha", "removed", "button"), "x3": ("Show Delete", "hidden", "button"), "s1": ("Tap WLAN", "removed", "switch")}
    for erased, (sentence, mode, _) in roles.items():
        variant = {**base, "image": f"screens/email__en__desktop__light__s0__{erased}__{mode}.png"}
        rows.append(synth.train_record(variant, sentence, "click", negative_kind=mode))
    test_items = [
        synth.bench_item(base, "Box Alpha", "box", target=[10, 10, 60, 40]),
        synth.bench_item(
            base, "Drag it", "drag", drag_start=[300, 120, 900, 154], drag_end=[10, 400, 200, 430]
        ),
    ]
    path = tmp_path / "samples.md"
    synth.write_samples(path, rows, test_items, [base], ["en"])
    table = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("| ")]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in table[1:]]
    assert len(cells) == min(synth.SAMPLES_PER_LOCALE, len(rows) + len(test_items))
    assert {cell[0] for cell in cells} == {"email"} and {cell[1] for cell in cells} == {"desktop"}
    listed = {cell[4]: (cell[2], cell[3]) for cell in cells}
    for erased, (sentence, mode, role) in roles.items():
        assert listed[sentence] == ("not_found", role)
    assert listed["Box Alpha"] == ("box", "button")
    assert listed["Drag it"] == ("drag", "button to link")


def test_record_ids_are_stable_and_distinct():
    screen = fake_screen("shop", [fake_element("x1", text="Cart (2)", bbox=(10, 10, 80, 40))])
    one = synth.train_record(screen, "Click Cart (2)", "click", bbox=[10, 10, 80, 40])
    two = synth.train_record(screen, "Click Cart (2)", "click", bbox=[10, 10, 80, 40])
    assert one["id"] == two["id"]
    other = synth.train_record(screen, "Click Cart (3)", "click", bbox=[10, 10, 80, 40])
    assert other["id"] != one["id"]


def test_knob_scripts_are_valid_js_expressions():
    for app in render.APPS:
        script = synth.knob_script(app, random.Random(f"knob-{app}"))
        assert script.startswith("() => {") and script.endswith("}")
