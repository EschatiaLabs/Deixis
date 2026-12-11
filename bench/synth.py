"""Synthesize Deixis training data and a held-out test set from the in-page apps.

For every app x locale x viewport x theme x seed this renders one base screen,
two target-erased variants (removed and hidden) for the not_found task, and
emits per-screen instructions from bench/templates/<locale>.yaml:

- click / box targets by visible text, by icon meaning (aria-label), and by
  role and position inside repeated groups;
- not_found records whose instruction names the erased element, stored without
  geometry plus negative_kind;
- drag records from bench/drag.py (message to folder, product to cart, event
  to a day, slider to a value, column resize, list reorder), with drag_start
  and drag_end set to the centres of the start and end boxes: the grabbed
  element (a slider's rendered thumb, a column's right border strip) and the
  drop target (the thumb box moved to the target value).

Train apps (email, shop, settings, calendar) write parquet shards in the
data/hf_job.py SCHEMA and IMAGE_SCHEMA plus a negatives shard with an extra
negative_kind column. Test apps (editor, sheet) write bench items as JSONL
plus the PNGs. report.json carries the per-task and per-locale counts, and
samples.md lists random instructions per locale with task and element role.

Templates come from bench/templates/<locale>.yaml. Elements with a role in
OPEN_ROLES (rows, folders, files, tabs, links) also take the "open" phrasings
of the *_open lists; every other element gets click or tap wording only.

A seed changes the app content (shuffled names, subjects, products, dates,
counts, switch and slider states, unread rows, selected options) and, where
the layout allows, the scroll offset of the message list. Apps are never
mixed between the train and test sets.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import drag
import pyarrow as pa
import pyarrow.parquet as pq
import render
import yaml

TRAIN_APPS = ("email", "shop", "settings", "calendar")
TEST_APPS = ("editor", "sheet")
APPS = (*TRAIN_APPS, *TEST_APPS)
SOURCE = "deixis_synth"
TASKS = ("click", "box", "drag", "not_found")

# Mirrors data/hf_job.py SCHEMA and IMAGE_SCHEMA so this module stays
# independent of the data pipeline dependencies.
SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("image_ref", pa.string()),
        ("image_sha", pa.string()),
        ("image_wh", pa.list_(pa.int64())),
        ("instruction", pa.string()),
        ("bbox_xyxy", pa.list_(pa.float64())),
        ("point", pa.list_(pa.float64())),
        ("drag_start", pa.list_(pa.float64())),
        ("drag_end", pa.list_(pa.float64())),
        ("action", pa.string()),
        ("app", pa.string()),
        ("platform", pa.string()),
        ("lang", pa.string()),
    ]
)
IMAGE_SCHEMA = pa.schema([("image_sha", pa.string()), ("image", pa.binary())])
NEGATIVE_SCHEMA = pa.schema(
    list(SCHEMA) + [("negative_kind", pa.string())]
)

CLICK_TEXT = 5
CLICK_ICON = 5
CLICK_ROLEPOS = 5
DRAG_PAIRS = 2
SAMPLES_PER_LOCALE = 30
SHARD_SIZE = 10_000

# Roles of elements that open something (a row, a folder, a file, a tab, a
# link). Only they get "open" wording; every other element is clicked or tapped.
OPEN_ROLES = ("link", "tab", "row", "folder")

# How an element without visible text is named, by role. Any other labelled
# element without text is a button.
LABEL_NOUN = {
    "en": {
        "button": "the {label} button",
        "switch": "the {label} switch",
        "slider": "the {label} slider",
        "textbox": "the {label} text box",
        "checkbox": "the {label} check box",
        "radio": "the {label} radio button",
        "combobox": "the {label} drop-down",
    },
    "tr": {
        "button": "{label} butonu",
        "switch": "{label} anahtarı",
        "slider": "{label} kaydırıcısı",
        "textbox": "{label} metin kutusu",
        "checkbox": "{label} onay kutusu",
        "radio": "{label} radyo düğmesi",
        "combobox": "{label} açılır listesi",
    },
    "de": {
        "button": "den „{label}“-Button",
        "switch": "den „{label}“-Schalter",
        "slider": "den „{label}“-Regler",
        "textbox": "das Eingabefeld „{label}“",
        "checkbox": "das Kontrollkästchen „{label}“",
        "radio": "das Optionsfeld „{label}“",
        "combobox": "das Auswahlfeld „{label}“",
    },
    "ja": {
        "button": "{label}ボタン",
        "switch": "{label}スイッチ",
        "slider": "{label}スライダー",
        "textbox": "{label}の入力欄",
        "checkbox": "{label}チェックボックス",
        "radio": "{label}ラジオボタン",
        "combobox": "{label}のプルダウン",
    },
    "ko": {
        "button": "{label} 버튼",
        "switch": "{label} 스위치",
        "slider": "{label} 슬라이더",
        "textbox": "{label} 입력란",
        "checkbox": "{label} 체크박스",
        "radio": "{label} 라디오 버튼",
        "combobox": "{label} 드롭다운",
    },
    "zh": {
        "button": "{label}按钮",
        "switch": "{label}开关",
        "slider": "{label}滑块",
        "textbox": "{label}输入框",
        "checkbox": "{label}复选框",
        "radio": "{label}单选按钮",
        "combobox": "{label}下拉框",
    },
    # Russian phrases are in the accusative, the case every not_found phrasing
    # of bench/templates/ru.yaml takes, and set the label in «…».
    "ru": {
        "button": "кнопку «{label}»",
        "switch": "переключатель «{label}»",
        "slider": "ползунок «{label}»",
        "textbox": "текстовое поле «{label}»",
        "checkbox": "флажок «{label}»",
        "radio": "радиокнопку «{label}»",
        "combobox": "выпадающий список «{label}»",
    },
}

# Locales whose templates set an inserted name in quotes, and their marks. A
# not_found target phrase carries the quotes itself, so {target} adds none.
LABEL_QUOTES = {"de": ("„", "“"), "ru": ("«", "»")}

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

TEMPLATE_TASKS = (
    "click_text",
    "click_icon",
    "click_rolepos",
    "box_text",
    "box_icon",
    "box_rolepos",
    "not_found",
    "drag",
)

SETTINGS_SWITCHES = (
    "wifi", "bluetooth", "airplane", "mobile_data", "data_saver", "vpn",
    "hotspot", "dark_mode", "night_light", "auto_rotate", "do_not_disturb",
    "silent_mode", "vibrate", "touch_sounds", "dock_audio", "notifications",
    "badges", "banners", "sound_alerts", "digest", "missed_calls", "backups",
    "auto_update", "analytics", "restore", "storage_saving", "location",
    "camera_access", "microphone_access", "contacts_access", "usage_data",
    "ad_personalization", "clipboard",
)
SETTINGS_SLIDERS = ("brightness", "screen_zoom", "media_volume", "ring_volume")


def load_templates(locale: str) -> dict[str, Any]:
    with (TEMPLATE_DIR / f"{locale}.yaml").open(encoding="utf-8") as source:
        return yaml.safe_load(source)


class SafeFormat(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def fill(template: str, **values: Any) -> str:
    return template.format_map(SafeFormat(values))


def permute_indices(length: int, rng: random.Random) -> list[int]:
    return rng.sample(range(length), length)


def aligned_permute(lists: Sequence[Sequence[str]], rng: random.Random) -> list[list[str]]:
    order = permute_indices(len(lists[0]), rng)
    return [[values[index] for index in order] for values in lists]


def vary_strings(app: str, strings: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    varied = copy.deepcopy(strings)
    if app == "email":
        varied["mail_from"], varied["mail_subject"], varied["mail_time"] = aligned_permute(
            (varied["mail_from"], varied["mail_subject"], varied["mail_time"]), rng
        )
        varied["mail_unread"] = sorted(
            rng.sample(range(1, len(varied["mail_from"]) + 1), rng.randint(4, 9))
        )
        varied["mail_extra"] = rng.randint(0, 5)
        varied["folder_inbox_count"] = str(rng.randint(0, 12))
        varied["folder_drafts_count"] = str(rng.randint(0, 6))
    elif app == "shop":
        varied["products"], varied["prices"] = aligned_permute(
            (varied["products"], varied["prices"]), rng
        )
        varied["cart"] = re.sub(r"\(\d+\)", f"({rng.randint(1, 5)})", varied["cart"])
        varied["sale_items"] = sorted(rng.sample(range(1, len(varied["products"]) + 1), 5))
    elif app == "calendar":
        varied["events_day"], varied["events_time"], varied["events_title"] = aligned_permute(
            (varied["events_day"], varied["events_time"], varied["events_title"]), rng
        )
        varied["today_day"] = rng.randint(1, 31)
    elif app == "settings":
        states = {key: rng.randint(0, 1) for key in SETTINGS_SWITCHES}
        states.update({key: rng.randint(0, 100) for key in SETTINGS_SLIDERS})
        varied["control_states"] = states
        varied["version"] = re.sub(
            r"\d+(?:\.\d+)+",
            f"{rng.randint(2, 5)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}",
            varied["version"],
        )
    elif app == "editor":
        rng.shuffle(varied["tab_files"])
        rng.shuffle(varied["tree"])
        varied["problem_file"], varied["problem_line"], varied["problem_msg"] = aligned_permute(
            (varied["problem_file"], varied["problem_line"], varied["problem_msg"]), rng
        )
        varied["active_tab"] = rng.randint(1, len(varied["tab_files"]))
    elif app == "sheet":
        rows = [varied["cells"][start:start + 6] for start in range(6, len(varied["cells"]), 6)]
        rng.shuffle(rows)
        flattened = varied["cells"][:6]
        for row in rows:
            flattened.extend(row)
        varied["cells"] = flattened
        varied["selection_cell"] = rng.choice(("A1", "B4", "C3", "D7", "E2"))
    return varied


def knob_script(app: str, rng: random.Random) -> str:
    """A JS function expression that applies seed-driven interactions."""
    if app == "email":
        scroll = rng.randint(0, 5)
        return (
            "() => {"
            "const size = document.getElementById('email_page_size');"
            f"if (size) size.selectedIndex = {rng.randint(0, 2)};"
            "const body = document.getElementById('mailbody');"
            "const extra = window.DEIXIS_STRINGS ? (window.DEIXIS_STRINGS.mail_extra || 0) : 0;"
            "if (body && extra > 0) {"
            "const rows = Math.floor(body.clientHeight / 34);"
            "body.style.flex = '0 0 ' + (rows * 34) + 'px';"
            "body.style.marginBottom = 'auto';"
            "body.style.overflow = 'auto';"
            f"body.scrollTop = Math.min({scroll}, extra) * 34;"
            "}"
            "}"
        )
    if app == "shop":
        return (
            "() => {"
            "const sort = document.getElementById('shop_sort');"
            f"if (sort) sort.selectedIndex = {rng.randint(0, 3)};"
            "const price = document.getElementById('shop_price_range');"
            f"if (price) price.value = {rng.randint(0, 100)};"
            "}"
        )
    if app == "settings":
        # The language picker is left alone: it always shows the locale on screen.
        return (
            "() => {"
            "['settings_font_size', 'settings_sleep', 'settings_lock_screen',"
            "'settings_region'].forEach((id) => {"
            "const el = document.getElementById(id);"
            f"if (el) el.selectedIndex = ({rng.randint(0, 9)} + el.selectedIndex) % el.options.length;"
            "});"
            "}"
        )
    if app == "calendar":
        tabs = ("calendar_view_day", "calendar_view_week", "calendar_view_month",
                "calendar_view_year", "calendar_view_schedule")
        index = rng.randint(0, len(tabs) - 1)
        return (
            "() => {"
            f"const target = document.getElementById('{tabs[index]}');"
            "if (target) {"
            "document.querySelectorAll('.tabs .tab').forEach((t) => t.classList.remove('active'));"
            "target.classList.add('active');"
            "}"
            "}"
        )
    if app == "editor":
        return (
            "() => {"
            "const tabs = document.querySelectorAll('.ptab');"
            f"const index = {rng.randint(0, 4)} % Math.max(1, tabs.length);"
            "tabs.forEach((t, i) => t.classList.toggle('active', i === index));"
            "}"
        )
    if app == "sheet":
        return (
            "() => {"
            "const box = document.getElementById('sheet_name_box');"
            f"if (box) box.selectedIndex = {rng.randint(0, 1)};"
            "}"
        )
    return "() => {}"


def seed_rng(app: str, locale: str, viewport: dict[str, Any], theme: str, seed: int) -> random.Random:
    return random.Random(f"{SOURCE}|{app}|{locale}|{viewport['name']}|{theme}|{seed}")


def seeded_screen(
    browser: Any,
    *,
    out_dir: Path,
    app: str,
    locale: str,
    viewport: dict[str, Any],
    theme: str,
    seed: int,
    strings: dict[str, Any],
    screen_id: str | None = None,
    hide: tuple[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str, random.Random]:
    """Render one screen of a seed with its content and state applied.

    Returns the screen record, the seed's varied strings, its knob script and
    its rng, so a caller continues on the same random stream.
    """
    rng = seed_rng(app, locale, viewport, theme, seed)
    varied = vary_strings(app, strings, rng)
    knobs = knob_script(app, rng)
    if screen_id is None:
        screen_id = f"{app}__{locale}__{viewport['name']}__{theme}__s{seed}"
    screen = render.render_screen(
        browser,
        app=app,
        locale=locale,
        viewport=viewport,
        theme=theme,
        out_dir=out_dir,
        app_strings=varied,
        screen_id=screen_id,
        hide=hide,
        page_script=knobs,
    )
    return screen, varied, knobs, rng


def center(box: Sequence[float]) -> list[float]:
    x1, y1, x2, y2 = [float(value) for value in box]
    return [(x1 + x2) / 2, (y1 + y2) / 2]


def drag_points(pair: dict[str, Any]) -> tuple[list[float], list[float]]:
    """The drag start and end points of a pair: the centres of its boxes."""
    return center(pair["start_bbox"]), center(pair["end_bbox"])


def label_of(element: dict[str, Any]) -> str:
    text = " ".join(element["text"].split())
    if text:
        return text
    return " ".join(element.get("aria_label", "").split())


def text_targets(elements: Sequence[dict[str, Any]], rng: random.Random, count: int) -> list[dict[str, Any]]:
    candidates = [
        element for element in elements if " ".join(element["text"].split())
    ]
    rng.shuffle(candidates)
    seen: set[str] = set()
    picked = []
    for element in candidates:
        label = label_of(element)
        if label in seen:
            continue
        seen.add(label)
        picked.append(element)
        if len(picked) >= count:
            break
    return picked


def icon_targets(elements: Sequence[dict[str, Any]], rng: random.Random, count: int) -> list[dict[str, Any]]:
    candidates = [
        element
        for element in elements
        if element.get("icon_only") and " ".join(element.get("aria_label", "").split())
    ]
    rng.shuffle(candidates)
    seen: set[str] = set()
    picked = []
    for element in candidates:
        label = label_of(element)
        if label in seen:
            continue
        seen.add(label)
        picked.append(element)
        if len(picked) >= count:
            break
    return picked


def rolepos_groups(elements: Sequence[dict[str, Any]]) -> list[tuple[str, str, list[dict[str, Any]]]]:
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for element in elements:
        text = " ".join(element["text"].split())
        label = " ".join(element.get("aria_label", "").split())
        if not text and not label:
            continue
        key = (element["role"], text) if text else (element["role"], "aria:" + label)
        by_key.setdefault(key, []).append(element)
    groups = []
    for (role, _), members in by_key.items():
        if len(members) < 2 or len(members) > 12:
            continue
        members = sorted(members, key=lambda element: (element["bbox"][1], element["bbox"][0]))
        groups.append((role, label_of(members[0]), members))
    return groups


def rolepos_targets(elements: Sequence[dict[str, Any]], rng: random.Random, count: int) -> list[tuple[dict[str, Any], int, str]]:
    groups = rolepos_groups(elements)
    rng.shuffle(groups)
    picked = []
    seen: set[str] = set()
    for role, label, members in groups:
        if label in seen:
            continue
        seen.add(label)
        member = rng.choice(members)
        picked.append((member, members.index(member), label))
        if len(picked) >= count:
            break
    return picked


def opens(element: dict[str, Any]) -> bool:
    return element["role"] in OPEN_ROLES


def template_lists(templates: dict[str, Any], task: str, element: dict[str, Any]) -> list[str]:
    """The phrasings of a task that fit the element's role.

    The list <task>_open holds the "open" phrasings, which suit only elements
    that open something; every other element gets the plain list.
    """
    phrasings = list(templates[task])
    if opens(element):
        phrasings += templates.get(f"{task}_open", [])
    return phrasings


def position_phrase(
    templates: dict[str, Any], element: dict[str, Any], ordinal_index: int, label: str, rng: random.Random
) -> str:
    """A repeated element named by role and position, worded for its role."""
    key = "positions_button" if element["role"] == "button" else "positions_other"
    return fill(rng.choice(templates[key]), ord=templates["ordinals"][ordinal_index], label=label)


def not_found_target_phrase(element: dict[str, Any], locale: str) -> str:
    text = " ".join(element["text"].split())
    if text:
        quotes = LABEL_QUOTES.get(locale)
        return f"{quotes[0]}{text}{quotes[1]}" if quotes else text
    nouns = LABEL_NOUN[locale]
    label = " ".join(element.get("aria_label", "").split())
    return nouns.get(element["role"], nouns["button"]).format(label=label)


def drag_templates(templates: dict[str, Any], pair: dict[str, Any]) -> list[str]:
    """Drag phrasings that fit the pair: dropping and letting go suits a thing
    that is held, not a slider thumb or a column border."""
    if pair["kind"] in drag.OBJECT_KINDS:
        return templates["drag"] + templates.get("drag_object", [])
    return templates["drag"]


def instruction_for(phrasings: Sequence[str], rng: random.Random, **values: Any) -> str:
    return fill(rng.choice(phrasings), **values)


def screen_image_ref(screen: dict[str, Any]) -> str:
    return f"{SOURCE}/{screen['image']}"


def record_id(instruction: str, image_ref: str, geometry: Any) -> str:
    identity = json.dumps([SOURCE, image_ref, instruction, geometry], ensure_ascii=False)
    return hashlib.sha256(identity.encode()).hexdigest()


def train_record(
    screen: dict[str, Any],
    instruction: str,
    action: str,
    *,
    bbox: Sequence[float] | None = None,
    drag_start: Sequence[float] | None = None,
    drag_end: Sequence[float] | None = None,
    negative_kind: str | None = None,
) -> dict[str, Any]:
    image_ref = screen_image_ref(screen)
    geometry: Any
    if bbox is not None:
        geometry = [float(value) for value in bbox]
    elif drag_start is not None:
        geometry = [float(value) for value in (*drag_start, *drag_end)]
    else:
        geometry = None
    record = {
        "id": record_id(instruction, image_ref, geometry),
        "source": SOURCE,
        "image_ref": image_ref,
        "image_sha": None,
        "image_wh": [int(value) for value in screen["image_size"]],
        "instruction": instruction,
        "bbox_xyxy": [float(value) for value in bbox] if bbox is not None else None,
        "point": None,
        "drag_start": [float(value) for value in drag_start] if drag_start is not None else None,
        "drag_end": [float(value) for value in drag_end] if drag_end is not None else None,
        "action": action,
        "app": screen["app"],
        "platform": "web",
        "lang": screen["locale"],
    }
    if negative_kind is not None:
        record["negative_kind"] = negative_kind
    return record


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_parquet(path: Path, rows: Sequence[dict[str, Any]], schema: pa.Schema) -> None:
    pq.write_table(pa.Table.from_pylist([dict(row) for row in rows], schema=schema), path, compression="zstd")


def collect_images(out_dir: Path, screens: Sequence[dict[str, Any]]) -> dict[str, bytes]:
    images: dict[str, bytes] = {}
    for screen in screens:
        path = out_dir / screen["image"]
        data = path.read_bytes()
        sha = sha256_of(data)
        images.setdefault(sha, data)
        screen["_image_sha"] = sha
    return images


def build_tasks(
    app: str,
    base: dict[str, Any],
    strings: dict[str, Any],
    templates: dict[str, Any],
    locale: str,
    rng: random.Random,
    *,
    emit_train: bool,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Positive click, box and drag tasks for one screen.

    Returns train records (emit_train=True) or bench items (False) plus the
    per-task counts. not_found is built separately because it renders its own
    erased screens.
    """
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    elements = base["elements"]

    def emit(element: dict[str, Any], action: str, instruction: str) -> None:
        if emit_train:
            rows.append(train_record(base, instruction, action, bbox=element["bbox"]))
        else:
            rows.append(bench_item(base, instruction, action, target=element["bbox"]))
        counts[action] += 1

    for element in text_targets(elements, rng, CLICK_TEXT):
        label = label_of(element)
        click = template_lists(templates, "click_text", element)
        emit(element, "click", instruction_for(click, rng, text=label))
        emit(element, "box", instruction_for(templates["box_text"], rng, text=label))
    for element in icon_targets(elements, rng, CLICK_ICON):
        label = label_of(element)
        emit(element, "click", instruction_for(templates["click_icon"], rng, label=label))
        emit(element, "box", instruction_for(templates["box_icon"], rng, label=label))
    for element, ordinal_index, label in rolepos_targets(elements, rng, CLICK_ROLEPOS):
        pos = position_phrase(templates, element, ordinal_index, label, rng)
        emit(element, "click", instruction_for(templates["click_rolepos"], rng, pos=pos))
        emit(element, "box", instruction_for(templates["box_rolepos"], rng, pos=pos))

    for pair in drag.pairs_for_app(
        app, elements, strings, locale, rng, DRAG_PAIRS, base["image_size"]
    ):
        sentence = instruction_for(
            drag_templates(templates, pair),
            rng,
            source=pair["source"],
            target=pair["target"],
            pron=pair.get("pron", ""),
        )
        start, end = drag_points(pair)
        if emit_train:
            rows.append(
                train_record(base, sentence, "drag", drag_start=start, drag_end=end)
            )
        else:
            rows.append(
                bench_item(
                    base,
                    sentence,
                    "drag",
                    drag_start=pair["start_bbox"],
                    drag_end=pair["end_bbox"],
                )
            )
        counts["drag"] += 1
    return rows, counts


def run(
    *,
    out_dir: Path,
    seeds: int,
    test_seeds: int | None,
    apps: Sequence[str],
    locales: Sequence[str],
    viewport_names: Sequence[str],
    themes: Sequence[str],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_apps = [app for app in apps if app in TRAIN_APPS]
    test_apps = [app for app in apps if app in TEST_APPS]
    if test_seeds is None:
        test_seeds = seeds
    viewports = [render.VIEWPORTS_BY_NAME[name] for name in viewport_names]

    from playwright.sync_api import sync_playwright

    screens: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)

    with sync_playwright() as playwright:
        browser = render.launch_browser(playwright)
        try:
            for app in apps:
                for locale in locales:
                    templates = load_templates(locale)
                    base_strings = render.load_strings(locale)[app]
                    seed_count = seeds if app in TRAIN_APPS else test_seeds
                    for viewport in viewports:
                        for theme in themes:
                            for seed in range(seed_count):
                                screen_id = (
                                    f"{app}__{locale}__{viewport['name']}__{theme}__s{seed}"
                                )
                                base, varied, knobs, rng = seeded_screen(
                                    browser,
                                    out_dir=out_dir,
                                    app=app,
                                    locale=locale,
                                    viewport=viewport,
                                    theme=theme,
                                    seed=seed,
                                    strings=base_strings,
                                    screen_id=screen_id,
                                )
                                screens.append(base)
                                rows, part_counts = build_tasks(
                                    app,
                                    base,
                                    varied,
                                    templates,
                                    locale,
                                    rng,
                                    emit_train=app in TRAIN_APPS,
                                )
                                if app in TRAIN_APPS:
                                    train_rows.extend(rows)
                                else:
                                    test_items.extend(rows)
                                for task, value in part_counts.items():
                                    counts[task][locale] += value

                                not_found_candidates = [
                                    element
                                    for element in base["elements"]
                                    if label_of(element) and not element.get("icon_only")
                                ] or [element for element in base["elements"] if label_of(element)]
                                if not_found_candidates:
                                    erased = rng.choice(not_found_candidates)
                                    phrase = not_found_target_phrase(erased, locale)
                                    for mode in ("removed", "hidden"):
                                        variant = render.render_screen(
                                            browser,
                                            app=app,
                                            locale=locale,
                                            viewport=viewport,
                                            theme=theme,
                                            out_dir=out_dir,
                                            app_strings=varied,
                                            screen_id=f"{screen_id}__{erased['id']}__{mode}",
                                            hide=(erased["id"], mode),
                                            page_script=knobs,
                                        )
                                        screens.append(variant)
                                        sentence = instruction_for(
                                            template_lists(templates, "not_found", erased),
                                            rng,
                                            target=phrase,
                                        )
                                        if app in TRAIN_APPS:
                                            train_rows.append(
                                                train_record(
                                                    variant, sentence, "click",
                                                    negative_kind=mode,
                                                )
                                            )
                                        else:
                                            test_items.append(
                                                bench_item(variant, sentence, "not_found", absent=True)
                                            )
                                        counts["not_found"][locale] += 1
                                print(f"synth {screen_id}", flush=True)
        finally:
            browser.close()

    render.write_jsonl(out_dir / "screens.jsonl", screens)

    images = collect_images(out_dir, screens)
    by_ref = {screen_image_ref(screen): screen for screen in screens}
    for row in train_rows:
        row["image_sha"] = by_ref[row["image_ref"]]["_image_sha"]

    train_dir = out_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    positives = [row for row in train_rows if row.get("negative_kind") is None]
    negatives = [row for row in train_rows if row.get("negative_kind") is not None]
    write_parquet(train_dir / "records-00000.parquet", positives, SCHEMA)
    write_parquet(train_dir / "negatives-00000.parquet", negatives, NEGATIVE_SCHEMA)
    write_parquet(
        train_dir / "images-00000.parquet",
        [{"image_sha": sha, "image": data} for sha, data in images.items()],
        IMAGE_SCHEMA,
    )

    test_dir = out_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    render.write_jsonl(test_dir / "items.jsonl", test_items)

    disk_bytes = sum(path.stat().st_size for path in out_dir.rglob("*") if path.is_file())
    report = {
        "source": SOURCE,
        "seeds": seeds,
        "test_seeds": test_seeds,
        "train_apps": list(train_apps),
        "test_apps": list(test_apps),
        "screens": len(screens),
        "train": {
            "records": len(positives),
            "negatives": len(negatives),
            "images": len(images),
        },
        "test": {"items": len(test_items)},
        "counts_by_task_locale": {
            task: {locale: counts[task].get(locale, 0) for locale in locales}
            for task in TASKS
        },
        "disk_bytes": disk_bytes,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_samples(out_dir / "samples.md", train_rows, test_items, screens, locales)
    return report


def smallest_holder(elements: Sequence[dict[str, Any]], point: Sequence[float]) -> dict[str, Any] | None:
    """The smallest rendered element box that holds a point."""
    x, y = point
    holders = [
        element for element in elements
        if element["bbox"][0] <= x <= element["bbox"][2] and element["bbox"][1] <= y <= element["bbox"][3]
    ]
    if not holders:
        return None
    return min(
        holders,
        key=lambda element: (element["bbox"][2] - element["bbox"][0]) * (element["bbox"][3] - element["bbox"][1]),
    )


def target_role(screen: dict[str, Any], item: dict[str, Any]) -> str:
    """The role of the element an instruction refers to, read back from its geometry."""
    elements = screen["elements"]
    if item["task"] == "not_found":
        # The erased element's id is part of the variant's image name.
        erased = item["image"].rsplit("__", 2)[1]
        return next(element["role"] for element in elements if element["id"] == erased)
    if item["task"] == "drag":
        start = smallest_holder(elements, item["start"])
        end = smallest_holder(elements, item["end"]) or start
        return f"{start['role']} to {end['role']}"
    return next(element["role"] for element in elements if element["bbox"] == item["box"])


def sample_rows(train_rows: Sequence[dict[str, Any]], test_items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every instruction of a run in one shape, with what the sample list needs."""
    rows = []
    for row in train_rows:
        rows.append({
            "lang": row["lang"],
            "app": row["app"],
            "image": row["image_ref"].split("/", 1)[1],
            "task": "not_found" if row.get("negative_kind") else row["action"],
            "instruction": row["instruction"],
            "box": row["bbox_xyxy"],
            "start": row["drag_start"],
            "end": row["drag_end"],
        })
    for item in test_items:
        rows.append({
            "lang": item["lang"],
            "app": item["app"],
            "image": item["image"],
            "task": item["task"],
            "instruction": item["instruction"],
            "box": item["target"],
            "start": center(item["drag_start"]) if item["drag_start"] else None,
            "end": center(item["drag_end"]) if item["drag_end"] else None,
        })
    return rows


def write_samples(
    path: Path,
    train_rows: Sequence[dict[str, Any]],
    test_items: Sequence[dict[str, Any]],
    screens: Sequence[dict[str, Any]],
    locales: Sequence[str],
) -> None:
    """samples.md: SAMPLES_PER_LOCALE random instructions per locale with task and role."""
    by_image = {screen["image"]: screen for screen in screens}
    by_locale: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in sample_rows(train_rows, test_items):
        image = item["image"]
        if item["task"] == "not_found":
            # An erased variant names its base screen in its image name.
            image = image.rsplit("__", 2)[0] + ".png"
        item["role"] = target_role(by_image[image], item)
        item["viewport"] = item["image"].split("__")[2]
        by_locale[item["lang"]].append(item)

    lines = [
        "# Synth samples",
        "",
        (
            f"{SAMPLES_PER_LOCALE} random instructions per locale from this run, each with the task "
            "and the role of the element it refers to. Roles are read back from the element boxes "
            f"of the rendered screens; a drag shows the role of its start and end element. "
            f"Train apps: {', '.join(TRAIN_APPS)}. Test apps: {', '.join(TEST_APPS)}."
        ),
        "",
    ]
    for locale in locales:
        picked = random.Random(f"{SOURCE}|samples|{locale}").sample(
            by_locale[locale], min(SAMPLES_PER_LOCALE, len(by_locale[locale]))
        )
        picked.sort(key=lambda item: (item["task"], item["app"]))
        lines += [f"## {locale}", "", "| app | viewport | task | role | instruction |", "|---|---|---|---|---|"]
        lines += [
            f"| {item['app']} | {item['viewport']} | {item['task']} | {item['role']} | "
            f"{item['instruction'].replace('|', '&#124;')} |"
            for item in picked
        ]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def bench_item(
    screen: dict[str, Any],
    instruction: str,
    task: str,
    *,
    target: Sequence[float] | None = None,
    drag_start: Sequence[float] | None = None,
    drag_end: Sequence[float] | None = None,
    absent: bool = False,
) -> dict[str, Any]:
    item = {
        "id": record_id(instruction, screen_image_ref(screen), target or (drag_start, drag_end)),
        "image": screen["image"],
        "image_size": screen["image_size"],
        "instruction": instruction,
        "task": task,
        "target": [int(value) for value in target] if target is not None else None,
        "drag_start": [int(value) for value in drag_start] if drag_start is not None else None,
        "drag_end": [int(value) for value in drag_end] if drag_end is not None else None,
        "absent": absent,
        "lang": screen["locale"],
        "app": screen["app"],
        "viewport": screen["viewport"],
        "theme": screen["theme"],
    }
    return item


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=render.BASE_DIR / "out")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument(
        "--test-seeds", type=int, default=None,
        help="Seed count for the test apps; defaults to --seeds.",
    )
    parser.add_argument("--apps", nargs="*", choices=APPS, default=list(APPS))
    parser.add_argument("--locales", nargs="*", choices=render.LOCALES, default=list(render.LOCALES))
    parser.add_argument(
        "--viewports",
        nargs="*",
        choices=list(render.VIEWPORTS_BY_NAME),
        default=list(render.VIEWPORTS_BY_NAME),
    )
    parser.add_argument("--themes", nargs="*", choices=render.THEMES, default=list(render.THEMES))
    args = parser.parse_args(argv)

    report = run(
        out_dir=args.out,
        seeds=args.seeds,
        test_seeds=args.test_seeds,
        apps=args.apps,
        locales=args.locales,
        viewport_names=args.viewports,
        themes=args.themes,
    )
    print(
        f"wrote train={report['train']['records']} negatives={report['train']['negatives']} "
        f"images={report['train']['images']} test_items={report['test']['items']} "
        f"screens={report['screens']} disk={report['disk_bytes']} bytes",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
