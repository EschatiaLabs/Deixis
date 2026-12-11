"""Render tests: density and clipping for every app, plus locale file checks."""

import json
import re

import pairs
import pytest
import render
import validate
import which_one

DESKTOP = render.VIEWPORTS_BY_NAME["desktop"]
MOBILE = render.VIEWPORTS_BY_NAME["mobile"]
# Parallel lists that must have the same length inside one app.
ALIGNED_LISTS = {
    "email": [("mail_from", "mail_subject", "mail_time")],
    "calendar": [("events_day", "events_time", "events_title")],
    "editor": [("problem_file", "problem_line", "problem_msg")],
}
BLANK_OK = {("editor", "code")}
# Locales rendered with a bundled web font under apps/fonts/.
CJK_LOCALES = ("ja", "ko", "zh")
# Locales whose text must fit no worse than English in every app: the three
# bundled-font locales and Russian, which renders in the system UI font.
FIT_LOCALES = (*CJK_LOCALES, "ru")
# Locales that render in the system UI font without a bundled web font.
SYSTEM_FONT_LOCALES = ("ru",)
FONT_LIMIT_BYTES = 40 * 1024 * 1024
FACE_PATTERN = re.compile(
    r'@font-face \{ font-family: "([^"]+)"; font-weight: (\d+); src: url\("([^"]+)"\)'
)
LANG_FONT_PATTERN = re.compile(r'body:lang\((\w+)\) \{ font-family: "([^"]+)"')

# A locale character drawn by the page font in the same ink as this unassigned
# character is the font's missing-glyph box.
MISSING_GLYPH = "\u0378"
GLYPH_SCRIPT = r"""
async ([chars, missing]) => {
  await document.fonts.ready;
  const family = getComputedStyle(document.body).fontFamily;
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  const signature = (font, text) => {
    canvas.width = 48;
    canvas.height = 48;
    context.font = font;
    context.fillStyle = "#000";
    context.fillText(text, 4, 36);
    const data = context.getImageData(0, 0, 48, 48).data;
    let hash = 2166136261;
    for (let i = 3; i < data.length; i += 4) hash = Math.imul(hash ^ data[i], 16777619) >>> 0;
    return hash + ":" + Math.round(context.measureText(text).width * 100);
  };
  const boxes = [];
  for (const weight of [400, 700]) {
    const font = weight + " 13px " + family;
    const box = signature(font, missing);
    for (const char of chars) if (signature(font, char) === box) boxes.push(weight + ":" + char);
  }
  return boxes;
}
"""

# A character the bundled font lacks falls back to a system font in both
# measurements, so equal widths mean the character is not covered.
FONT_COVERAGE_SCRIPT = r"""
async ([family, url, chars]) => {
  const probe = new FontFace(family + " probe", "url(" + url + ")", { sizeAdjust: "50%" });
  await probe.load();
  document.fonts.add(probe);
  await Promise.all([document.fonts.load('13px "' + family + '"'), document.fonts.load('700 13px "' + family + '"')]);
  const context = document.createElement("canvas").getContext("2d");
  const width = (font, text) => { context.font = font; return context.measureText(text).width; };
  return chars.filter((char) => width('13px "' + family + '"', char) === width('13px "' + family + ' probe"', char));
}
"""

# Elements whose text is wider than the box that clips it (cut, ellipsized
# or spilling over), plus selects with an option wider than their text area.
# Height is not compared: the glyph box of a 13px CJK font is taller than the
# 18px line by design.
TEXT_FIT_SCRIPT = r"""
() => {
  const cut = new Set();
  const boxOf = (el) => {
    for (let p = el; p; p = p.parentElement) {
      if (/(hidden|clip)/.test(getComputedStyle(p).overflow) || p.hasAttribute("data-deixis-id") || p === document.body) return p;
    }
    return el;
  };
  const keyOf = (el) => {
    const own = el.closest("[data-deixis-id]");
    return own ? own.getAttribute("data-deixis-id") : el.tagName + "." + (typeof el.className === "string" ? el.className.split(" ")[0] : "");
  };
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const el = node.parentElement;
    const box = el.getBoundingClientRect();
    if (!node.textContent.trim() || !box.width) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    const text = range.getBoundingClientRect();
    const limit = boxOf(el).getBoundingClientRect();
    if (!text.width) continue;
    if (text.left < limit.left - 0.75 || text.right > limit.right + 0.75) cut.add(keyOf(el));
  }
  for (const select of document.querySelectorAll("select[data-deixis-id]")) {
    if (!select.getBoundingClientRect().width) continue;
    const style = getComputedStyle(select);
    const context = document.createElement("canvas").getContext("2d");
    context.font = style.fontWeight + " " + style.fontSize + " " + style.fontFamily;
    const room = select.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - 20;
    for (const option of select.options) {
      if (context.measureText(option.text).width > room) cut.add(select.getAttribute("data-deixis-id"));
    }
  }
  return Array.from(cut);
}"""


def locale_data():
    return {locale: render.load_strings(locale) for locale in render.LOCALES}


def locale_chars(locale):
    data = render.load_strings(locale)
    return sorted({
        char
        for app in data.values()
        for value in app.values()
        for text in (value if isinstance(value, list) else [value])
        for char in text
        if char.strip()
    })


def test_locale_key_parity():
    data = locale_data()
    for app in render.APPS:
        for locale in render.LOCALES:
            assert set(data["en"][app]) == set(data[locale][app]), f"{app} {locale} keys differ"
        for locale in render.LOCALES:
            for key, value in data[locale][app].items():
                if isinstance(value, list):
                    # Blank lines are allowed only inside the editor's code buffer.
                    blank_ok = (app, key) in BLANK_OK
                    assert all(isinstance(v, str) for v in value), (
                        f"{app}.{key} has a non-string entry in {locale}"
                    )
                    assert blank_ok or all(v.strip() for v in value), (
                        f"{app}.{key} has an empty entry in {locale}"
                    )
                    assert len(value) == len(data["en"][app][key]), (
                        f"{app}.{key} has a different length in {locale}"
                    )
                else:
                    assert isinstance(value, str) and value.strip(), (
                        f"{app}.{key} is empty in {locale}"
                    )
            for group in ALIGNED_LISTS.get(app, []):
                lengths = {len(data[locale][app][key]) for key in group}
                assert len(lengths) == 1, f"{app} lists {group} differ in length"
    for locale in render.LOCALES:
        assert len(data[locale]["calendar"]["days"]) == 31
        assert len(data[locale]["sheet"]["cells"]) == 36


def test_static_i18n_keys_exist():
    strings = render.load_strings("en")
    pattern = re.compile(r"data-i18n(?:-attr)?=(\"[^\"]+\"|[^\s>]+)")
    for app in render.APPS:
        html = (render.APPS_DIR / f"{app}.html").read_text(encoding="utf-8")
        keys = set()
        for match in pattern.findall(html):
            value = match.strip('"')
            keys.update(
                part.split(":")[1] if ":" in part else part
                for part in value.split(";")
            )
        missing = sorted(key for key in keys if key not in strings[app])
        assert not missing, f"{app} uses unknown locale keys {missing}"


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        instance = render.launch_browser(playwright)
        yield instance
        instance.close()


def render_app(browser, tmp_path, app, locale="en", viewport=DESKTOP):
    return render.render_screen(
        browser,
        app=app,
        locale=locale,
        viewport=viewport,
        theme="light",
        out_dir=tmp_path,
        app_strings=render.load_strings(locale)[app],
    )


def assert_clean(record):
    """Every dumped element is inside the image, unclipped and not covered."""
    width, height = record["image_size"]
    assert record["elements"], "no elements dumped"
    for element in record["elements"]:
        x1, y1, x2, y2 = element["bbox"]
        assert 0 <= x1 < x2 <= width, f"{element['id']} bbox {element['bbox']}"
        assert 0 <= y1 < y2 <= height, f"{element['id']} bbox {element['bbox']}"
        assert not element.get("clipped"), f"{element['id']} is clipped"
        assert not element.get("covered"), f"{element['id']} is covered"
        if element.get("icon_only"):
            assert element["aria_label"], f"{element['id']} has no aria-label"


def open_app(browser, app, locale, viewport):
    """A page of one rendered app, kept open for in-page measurements."""
    init_script = f"window.DEIXIS_LOCALE={json.dumps(render.LOCALE_TAGS[locale])};window.DEIXIS_STRINGS={json.dumps(render.load_strings(locale)[app])};"
    context = browser.new_context(
        viewport={"width": viewport["width"], "height": viewport["height"]},
        device_scale_factor=viewport["dpr"],
        color_scheme="light",
        locale=render.LOCALE_TAGS[locale],
    )
    context.add_init_script(init_script)
    page = context.new_page()
    page.goto((render.APPS_DIR / f"{app}.html").as_uri())
    page.wait_for_selector("body[data-deixis-ready='1']")
    return context, page


SHOP_TEXTS = {"en": ("Cart (2)", "Add to cart"), "ru": ("Корзина (2)", "В корзину")}


@pytest.mark.parametrize("locale", sorted(SHOP_TEXTS))
def test_render_shop_desktop(browser, tmp_path, locale):
    record = render_app(browser, tmp_path, "shop", locale=locale)
    assert render.png_size(tmp_path / record["image"]) == (1280, 800)
    assert record["image_size"] == [1280, 800]
    assert_clean(record)

    ids = {element["id"] for element in record["elements"]}
    expected = {
        "shop_search",
        "shop_cart",
        "shop_cat_all",
        "shop_cat_audio",
        "shop_cat_home",
        "shop_cat_office",
        "shop_add_1",
        "shop_add_2",
        "shop_add_3",
        "shop_add_4",
    }
    assert expected <= ids
    texts = {element["id"]: element["text"] for element in record["elements"]}
    assert texts["shop_cart"] == SHOP_TEXTS[locale][0]
    assert texts["shop_add_1"] == SHOP_TEXTS[locale][1]


def test_render_shop_mobile_device_scale(browser, tmp_path):
    record = render_app(browser, tmp_path, "shop", viewport=MOBILE)
    assert render.png_size(tmp_path / record["image"]) == (780, 1688)
    assert record["image_size"] == [780, 1688]
    assert_clean(record)


@pytest.mark.parametrize("locale", render.LOCALES)
@pytest.mark.parametrize("app", render.APPS)
def test_desktop_density(browser, tmp_path, app, locale):
    """Desktop screens carry 60 to 150 elements, at least a third icon-only, in every locale."""
    record = render_app(browser, tmp_path, app, locale=locale)
    elements = record["elements"]
    assert 60 <= len(elements) <= 150, f"{app} {locale} has {len(elements)} elements"
    icons = sum(bool(element.get("icon_only")) for element in elements)
    assert icons * 3 >= len(elements), f"{app} {locale} has only {icons} icon-only elements"


@pytest.mark.parametrize("app", render.APPS)
def test_mobile_nothing_clipped(browser, tmp_path, app):
    record = render_app(browser, tmp_path, app, viewport=MOBILE)
    assert_clean(record)


def test_email_de_mobile_trash_tab_inside(browser, tmp_path):
    """Round 1 defect: the wrapped folder row clipped 'Papierkorb' at 390x844."""
    record = render_app(browser, tmp_path, "email", locale="de", viewport=MOBILE)
    assert_clean(record)
    trash = next(e for e in record["elements"] if e["id"] == "email_folder_trash")
    assert trash["text"] == "Papierkorb"
    assert trash["bbox"][2] <= 390 * 2


def test_pairs_removal(browser, tmp_path):
    pair = pairs.build_pair(
        browser,
        app="shop",
        target_id="shop_cart",
        locale="en",
        viewport=DESKTOP,
        theme="light",
        out_dir=tmp_path,
        app_strings=render.load_strings("en")["shop"],
    )
    base_ids = {element["id"] for element in pair["base"]["elements"]}
    removed_ids = {element["id"] for element in pair["removed"]["elements"]}
    hidden_ids = {element["id"] for element in pair["hidden"]["elements"]}
    assert "shop_cart" in base_ids
    assert "shop_cart" not in removed_ids
    assert "shop_cart" not in hidden_ids
    assert pair["target_bbox"] == next(
        element["bbox"]
        for element in pair["base"]["elements"]
        if element["id"] == "shop_cart"
    )
    for variant in ("base", "removed", "hidden"):
        assert (tmp_path / pair[variant]["image"]).is_file()
        assert_clean(pair[variant])


def test_which_one_finds_add_to_cart_group(browser, tmp_path):
    record = render_app(browser, tmp_path, "shop")
    groups = which_one.find_groups(record)
    matching = [
        group
        for group in groups
        if group["role"] == "button" and group["text"] == "Add to cart"
    ]
    add_ids = {e["id"] for e in record["elements"] if e["id"].startswith("shop_add_")}
    assert len(matching) == 1
    assert matching[0]["count"] == len(add_ids)
    assert {member["id"] for member in matching[0]["members"]} == add_ids


def test_which_one_groups_icon_only_buttons(browser, tmp_path):
    record = render_app(browser, tmp_path, "email")
    groups = [
        group
        for group in which_one.find_groups(record)
        if group["text"] == "" and group["aria_label"] == "Star"
    ]
    assert len(groups) == 1
    assert all(member["id"].startswith("email_star_") for member in groups[0]["members"])


def test_validate_fails_on_clipped_and_covered(browser, tmp_path):
    record = render_app(browser, tmp_path, "shop")
    elements = record["elements"]
    assert len(elements) >= 3
    elements[0].pop("clipped", None), elements[0].pop("covered", None)
    elements[1]["clipped"] = True
    elements[2]["covered"] = True
    errors = []
    validate.check_record(record, tmp_path, errors)
    name = record["screen_id"]
    assert f"{name}: {elements[1]['id']} is clipped" in [e.rsplit(" [", 1)[0] for e in errors]
    assert f"{name}: {elements[2]['id']} is covered" in [e.rsplit(" [", 1)[0] for e in errors]
    assert not any(error.startswith(f"{record['screen_id']}: {elements[0]['id']}") for error in errors)

    row = validate.summarize([record])[0]
    assert row[3] == str(len(elements))
    assert int(row[5]) == sum(bool(e.get("clipped")) for e in elements)
    assert int(row[6]) == sum(bool(e.get("covered")) for e in elements)


def test_sheet_brand_and_saved_status_are_neutral(browser):
    """Round 3 defects: the footer named a real brand and the Turkish brand lost its umlaut."""
    data = locale_data()
    for locale in render.LOCALES:
        assert "drive" not in data[locale]["sheet"]["saved_note"].casefold()
    assert data["tr"]["sheet"]["app_name"] == "Hücre"

    context = browser.new_context(locale=render.LOCALE_TAGS["tr"])
    context.add_init_script(
        "window.DEIXIS_LOCALE={};window.DEIXIS_STRINGS={};".format(
            json.dumps(render.LOCALE_TAGS["tr"]), json.dumps(data["tr"]["sheet"])
        )
    )
    try:
        page = context.new_page()
        page.goto((render.APPS_DIR / "sheet.html").as_uri())
        page.wait_for_selector("body[data-deixis-ready='1']")
        assert page.title() == "Hücre"
        assert page.inner_text(".brand") == "Hücre"
        assert page.inner_text(".status-text") == "Kaydedildi"
    finally:
        context.close()


def bundled_fonts():
    """Family -> weight -> url, plus lang -> family, from the rules of common.css."""
    css = (render.APPS_DIR / "common.css").read_text(encoding="utf-8")
    faces = {}
    for family, weight, url in FACE_PATTERN.findall(css):
        faces.setdefault(family, {})[int(weight)] = url
    return faces, dict(LANG_FONT_PATTERN.findall(css))


def test_bundled_fonts_are_licensed_and_under_40_mb():
    faces, lang_fonts = bundled_fonts()
    assert set(lang_fonts) == set(CJK_LOCALES)
    total = 0
    for locale in CJK_LOCALES:
        urls = faces[lang_fonts[locale]]
        assert set(urls) == {400, 700}, f"{locale} needs a Regular and a Bold face"
        for url in urls.values():
            path = render.APPS_DIR / url
            assert path.is_file(), f"missing font file {url}"
            total += path.stat().st_size
    assert total < FONT_LIMIT_BYTES, f"bundled fonts use {total} bytes"
    licence = (render.APPS_DIR / "fonts" / "LICENSE").read_text(encoding="utf-8")
    assert "SIL OPEN FONT LICENSE Version 1.1" in licence
    assert "Copyright" in licence


@pytest.mark.parametrize("locale", CJK_LOCALES)
def test_cjk_locale_renders_with_its_bundled_font(browser, locale):
    """Every locale character comes from the bundled font, so nothing falls back."""
    faces, lang_fonts = bundled_fonts()
    family = lang_fonts[locale]
    context, page = open_app(browser, "email", locale, DESKTOP)
    try:
        assert page.evaluate("getComputedStyle(document.body).fontFamily") == (
            f'"{family}", system-ui, sans-serif'
        )
        loaded = page.evaluate(
            "Array.from(document.fonts, (f) => f.family + ':' + f.weight + ':' + f.status)"
        )
        assert f"{family}:400:loaded" in loaded and f"{family}:700:loaded" in loaded
        missing = page.evaluate(
            FONT_COVERAGE_SCRIPT, [family, faces[family][400], locale_chars(locale)]
        )
    finally:
        context.close()
    assert not missing, f"{locale}: {missing} not covered by {family}"


@pytest.mark.parametrize("locale", SYSTEM_FONT_LOCALES)
def test_locale_glyphs_come_from_the_page_font(browser, locale):
    """A locale without a bundled font: every character comes from the font that
    draws the Latin text (no fallback family) and none is the missing-glyph box."""
    chars = locale_chars(locale)
    context, page = open_app(browser, "email", locale, DESKTOP)
    try:
        page.evaluate(
            """([chars]) => {
              for (const [id, weight, text] of [
                ["latin", 400, "Deixis"], ["latin-bold", 700, "Deixis"],
                ["locale", 400, chars.join("")], ["locale-bold", 700, chars.join("")],
              ]) {
                const span = document.createElement("span");
                span.id = "deixis-" + id;
                span.style.fontWeight = weight;
                span.textContent = text;
                document.body.appendChild(span);
              }
            }""",
            [chars],
        )
        client = context.new_cdp_session(page)
        client.send("DOM.enable")
        client.send("CSS.enable")
        root = client.send("DOM.getDocument")["root"]["nodeId"]

        def fonts(suffix):
            node = client.send("DOM.querySelector", {"nodeId": root, "selector": "#deixis-" + suffix})["nodeId"]
            return client.send("CSS.getPlatformFontsForNode", {"nodeId": node})["fonts"]

        boxes = page.evaluate(GLYPH_SCRIPT, [chars, MISSING_GLYPH])
        used_fonts = {name: (fonts(latin), fonts(probe)) for name, latin, probe in (
            ("regular", "latin", "locale"), ("bold", "latin-bold", "locale-bold")
        )}
    finally:
        context.close()
    for name, (base, used) in used_fonts.items():
        assert len(base) == 1, (name, base)
        assert [(f["familyName"], f["postScriptName"], f["isCustomFont"]) for f in used] == [
            (f["familyName"], f["postScriptName"], f["isCustomFont"]) for f in base
        ], f"{locale} {name}: {used} does not all come from {base}"
        assert sum(f["glyphCount"] for f in used) == len(chars), f"{locale} {name}: {used}"
    assert not boxes, f"{locale}: drawn as a missing-glyph box: {boxes}"


def cut_text(browser, app, locale, viewport):
    """Elements of one app screen whose text does not fit its box."""
    context, page = open_app(browser, app, locale, viewport)
    try:
        return set(page.evaluate(TEXT_FIT_SCRIPT))
    finally:
        context.close()


@pytest.mark.parametrize("locale", FIT_LOCALES)
def test_locale_render_fits_and_validates(browser, tmp_path, locale):
    """Every app of a bundled-font locale and of ru: no text is cut that English
    leaves intact, and validate.py passes."""
    out_dir = tmp_path / locale
    records = []
    for app in render.APPS:
        for viewport in (DESKTOP, MOBILE):
            records.append(
                render.render_screen(
                    browser,
                    app=app,
                    locale=locale,
                    viewport=viewport,
                    theme="light",
                    out_dir=out_dir,
                    app_strings=render.load_strings(locale)[app],
                )
            )
            english = cut_text(browser, app, "en", viewport)
            cut = cut_text(browser, app, locale, viewport)
            name = f"{app} {locale} {viewport['name']}"
            assert cut <= english, f"{name}: text cut {sorted(cut - english)}"
    render.write_jsonl(out_dir / "screens.jsonl", records)
    assert validate.main(["--out", str(out_dir)]) == 0
