"""Natural drag pairs per app: element ids plus localized source/target phrases.

Each pair names a start element and an end element (or, for sliders, a point
on the track) and provides {source} and {target} phrases that fit the drag
templates of bench/templates/<locale>.yaml. start_bbox is what is grabbed: the
element box, the rendered thumb box of a slider, or the strip along a column's
right border. end_bbox is the drop target: the element box, or the thumb box
moved to the target value. The drag points are the centres of both boxes.
The phrases follow the template convention per locale: English and Turkish
targets carry no preposition (templates add "to" / the Turkish case suffix
comes from the phrase), German targets include their preposition and the
templates add none, Japanese and Korean targets carry their particle and
Chinese templates add the preposition. Korean sources carry their object
particle (eul or reul). German phrases set inserted names in „…“, and every
pair carries pron, the German pronoun that stands in for its source. Russian
sources stand in the accusative, which the drag templates of ru.yaml take,
and set inserted names in «…» without declining them; targets carry their
preposition (в, на, к) or the comparative выше.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

FOLDER_IDS = ("email_folder_trash", "email_folder_archive", "email_folder_spam")
SLIDER_IDS = (
    "settings_brightness",
    "settings_media_volume",
    "settings_ring_volume",
    "settings_screen_zoom",
)
# Drag kinds that move a thing one holds and lets go of (not a slider thumb or
# a column border): they also take the "drop" and "let go" phrasings.
OBJECT_KINDS = ("message_to_folder", "product_to_cart", "event_to_day", "list_reorder")
# German accusative pronoun that stands in for the dragged thing where a
# template refers back to it: die Nachricht -> sie, das Produkt -> es, der
# Termin, der Eintrag, der Regler and der Rand -> ihn.
GERMAN_PRONOUN = {
    "message_to_folder": "sie",
    "product_to_cart": "es",
    "event_to_day": "ihn",
    "list_reorder": "ihn",
    "slider_to_value": "ihn",
    "column_resize": "ihn",
}

_FOLDER_TARGETS = {
    "en": {
        "email_folder_trash": "the Trash folder",
        "email_folder_archive": "the Archive folder",
        "email_folder_spam": "the Spam folder",
    },
    "tr": {
        "email_folder_trash": "Çöp Kutusu klasörüne",
        "email_folder_archive": "Arşiv klasörüne",
        "email_folder_spam": "İstenmeyen klasörüne",
    },
    "de": {
        "email_folder_trash": "in den Papierkorb",
        "email_folder_archive": "in das Archiv",
        "email_folder_spam": "in den Spam-Ordner",
    },
    "ja": {
        "email_folder_trash": "ゴミ箱フォルダに",
        "email_folder_archive": "アーカイブフォルダに",
        "email_folder_spam": "迷惑メールフォルダに",
    },
    "ko": {
        "email_folder_trash": "휴지통 폴더에",
        "email_folder_archive": "보관함 폴더에",
        "email_folder_spam": "스팸 폴더에",
    },
    "zh": {
        "email_folder_trash": "已删除文件夹",
        "email_folder_archive": "归档文件夹",
        "email_folder_spam": "垃圾邮件文件夹",
    },
    "ru": {
        "email_folder_trash": "в папку «Корзина»",
        "email_folder_archive": "в папку «Архив»",
        "email_folder_spam": "в папку «Спам»",
    },
}

_SOURCES = {
    "message": {
        "en": "the message from {sender}",
        "tr": "{sender} adlı kişiden gelen mesaj",
        "de": "die Nachricht von {sender}",
        "ja": "{sender}からのメール",
        "ko": "{sender} 님이 보낸 메일",
        "zh": "{sender}发来的邮件",
        "ru": "письмо от отправителя «{sender}»",
    },
    "product": {
        "en": "the {name}",
        "tr": "{name} ürünü",
        "de": "das Produkt „{name}“",
        "ja": "「{name}」",
        "ko": "'{name}' 상품",
        "zh": "“{name}”",
        "ru": "товар «{name}»",
    },
    "event": {
        "en": "the event '{title}'",
        "tr": "'{title}' etkinliği",
        "de": "den Termin „{title}“",
        "ja": "「{title}」",
        "ko": "'{title}' 일정",
        "zh": "“{title}”",
        "ru": "событие «{title}»",
    },
    "entry": {
        "en": "the entry '{name}'",
        "tr": "'{name}' girişi",
        "de": "den Eintrag „{name}“",
        "ja": "「{name}」",
        "ko": "'{name}' 항목",
        "zh": "“{name}”",
        "ru": "элемент «{name}»",
    },
    "slider": {
        "en": "the {name} slider",
        "tr": "{name} kaydırıcısı",
        "de": "den Regler für {name}",
        "ja": "{name}のスライダー",
        "ko": "{name} 슬라이더",
        "zh": "{name}的滑块",
        "ru": "ползунок «{name}»",
    },
    "column": {
        "en": "the border of column {letter}",
        "tr": "{letter} sütununun kenarlığı",
        "de": "den Rand von Spalte {letter}",
        "ja": "{letter}列の境界線",
        "ko": "{letter}열 경계선",
        "zh": "{letter}列的边线",
        "ru": "правую границу столбца {letter}",
    },
}

_TARGETS = {
    "cart": {
        "en": "the cart",
        "tr": "sepete",
        "de": "in den Warenkorb",
        "ja": "カートに",
        "ko": "장바구니에",
        "zh": "购物车",
        "ru": "в корзину",
    },
    "day": {
        "en": "day {number}",
        "tr": "{number}. güne",
        "de": "auf den {number}.",
        "ja": "{number}日に",
        "ko": "{number}일로",
        "zh": "{number}号",
        "ru": "на {number}-е число",
    },
    "percent": {
        "en": "the {percent}% mark",
        "tr": "%{percent} seviyesine",
        "de": "auf {percent} %",
        "ja": "{percent}%の位置まで",
        "ko": "{percent}% 지점으로",
        "zh": "{percent}%的位置",
        "ru": "на отметку {percent} %",
    },
    "above": {
        "en": "the space above '{name}'",
        "tr": "'{name}' girişinin üstüne",
        "de": "über „{name}“",
        "ja": "「{name}」の上に",
        "ko": "'{name}' 위로",
        "zh": "'{name}'上方",
        "ru": "выше «{name}»",
    },
    "column": {
        "en": "column {letter}",
        "tr": "{letter} sütununa",
        "de": "bis Spalte {letter}",
        "ja": "{letter}列まで",
        "ko": "{letter}열까지",
        "zh": "{letter}列",
        "ru": "к столбцу {letter}",
    },
}


def center(box: Sequence[float]) -> list[float]:
    x1, y1, x2, y2 = [float(value) for value in box]
    return [(x1 + x2) / 2, (y1 + y2) / 2]


def clamp_box(box: Sequence[float], image_size: Sequence[int]) -> list[float]:
    x1, y1, x2, y2 = [round(float(value)) for value in box]
    width, height = image_size
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)
    return [x1, y1, x2, y2]


def right_border_box(box: Sequence[float], width: float = 4) -> list[float]:
    """A strip along the right border of a box, where a resize border is grabbed."""
    x1, y1, x2, y2 = [float(value) for value in box]
    return [max(x1, x2 - width), y1, x2, y2]


def _phrase(kind: str, locale: str, **values: str) -> str:
    return _SOURCES[kind][locale].format(**values)


def _korean_object(phrase: str) -> str:
    """Add the Korean object particle, eul after a final consonant, else reul."""
    code = ord(phrase[-1]) - 0xAC00
    return phrase + ("을" if 0 <= code < 11172 and code % 28 else "를")


def _message_source(sender: str, locale: str) -> str:
    return _phrase("message", locale, sender=sender)


def _product_source(name: str, locale: str) -> str:
    return _phrase("product", locale, name=name)


def _event_source(title: str, locale: str) -> str:
    return _phrase("event", locale, title=title)


def _entry_source(name: str, locale: str) -> str:
    return _phrase("entry", locale, name=name)


def _slider_source(name: str, locale: str) -> str:
    return _phrase("slider", locale, name=name)


def _source(phrase: str, locale: str) -> str:
    return _korean_object(phrase) if locale == "ko" else phrase


def _target(kind: str, locale: str, **values: Any) -> str:
    return _TARGETS[kind][locale].format(**values)


def _id_index(element_id: str, prefix: str) -> int | None:
    if not element_id.startswith(prefix + "_"):
        return None
    try:
        return int(element_id[len(prefix) + 1:])
    except ValueError:
        return None


def _tree_name(tree_entry: str) -> str:
    parts = tree_entry.split(":", 1)
    name = parts[1] if len(parts) == 2 else tree_entry
    return name.removesuffix("/")


def email_pairs(elements: Sequence[dict[str, Any]], strings: dict[str, Any], locale: str, rng: random.Random, image_size: Sequence[int] | None = None) -> list[dict[str, Any]]:
    by_id = {element["id"]: element for element in elements}
    rows = [
        (element, _id_index(element["id"], "email_row"))
        for element in elements
        if element["id"].startswith("email_row_") and _id_index(element["id"], "email_row") is not None
    ]
    folders = [folder for folder in FOLDER_IDS if folder in by_id]
    if not rows or not folders:
        return []
    row, index = rng.choice(rows)
    folder = rng.choice(folders)
    sender = strings["mail_from"][index - 1]
    return [
        {
            "kind": "message_to_folder",
            "pron": GERMAN_PRONOUN["message_to_folder"],
            "start_id": row["id"],
            "end_id": folder,
            "start_bbox": row["bbox"],
            "end_bbox": by_id[folder]["bbox"],
            "source": _source(_message_source(sender, locale), locale),
            "target": _FOLDER_TARGETS[locale][folder],
        }
    ]


def shop_pairs(elements: Sequence[dict[str, Any]], strings: dict[str, Any], locale: str, rng: random.Random, image_size: Sequence[int] | None = None) -> list[dict[str, Any]]:
    by_id = {element["id"]: element for element in elements}
    products = [
        (element, _id_index(element["id"], "shop_product"))
        for element in elements
        if element["id"].startswith("shop_product_") and _id_index(element["id"], "shop_product") is not None
    ]
    if not products or "shop_cart" not in by_id:
        return []
    product, index = rng.choice(products)
    name = strings["products"][index - 1]
    return [
        {
            "kind": "product_to_cart",
            "pron": GERMAN_PRONOUN["product_to_cart"],
            "start_id": product["id"],
            "end_id": "shop_cart",
            "start_bbox": product["bbox"],
            "end_bbox": by_id["shop_cart"]["bbox"],
            "source": _source(_product_source(name, locale), locale),
            "target": _target("cart", locale),
        }
    ]


def calendar_pairs(elements: Sequence[dict[str, Any]], strings: dict[str, Any], locale: str, rng: random.Random, image_size: Sequence[int] | None = None) -> list[dict[str, Any]]:
    chips = [
        (element, _id_index(element["id"], "calendar_event"))
        for element in elements
        if element["id"].startswith("calendar_event_") and _id_index(element["id"], "calendar_event") is not None
    ]
    days = [
        (element, _id_index(element["id"], "calendar_day"))
        for element in elements
        if element["id"].startswith("calendar_day_") and _id_index(element["id"], "calendar_day") is not None
    ]
    if not chips or not days:
        return []
    chip, index = rng.choice(chips)
    chip_day = int(strings["events_day"][index - 1])
    other_days = [(element, number) for element, number in days if number != chip_day]
    if not other_days:
        return []
    day, number = rng.choice(other_days)
    title = strings["events_title"][index - 1]
    return [
        {
            "kind": "event_to_day",
            "pron": GERMAN_PRONOUN["event_to_day"],
            "start_id": chip["id"],
            "end_id": day["id"],
            "start_bbox": chip["bbox"],
            "end_bbox": day["bbox"],
            "source": _source(_event_source(title, locale), locale),
            "target": _target("day", locale, number=number),
        }
    ]


def settings_pairs(elements: Sequence[dict[str, Any]], strings: dict[str, Any], locale: str, rng: random.Random, image_size: Sequence[int]) -> list[dict[str, Any]]:
    by_id = {element["id"]: element for element in elements}
    # A slider without a handle box (a thumb that rendered no finite rect)
    # cannot start a drag, so it is skipped here.
    sliders = [
        slider for slider in SLIDER_IDS if slider in by_id and "handle" in by_id[slider]
    ]
    if not sliders:
        return []
    slider = rng.choice(sliders)
    key = slider[len("settings_"):]
    x1, _, x2, _ = by_id[slider]["bbox"]
    handle = by_id[slider]["handle"]
    thumb = handle[2] - handle[0]
    # The thumb travels from half a thumb inside the left end of the track to
    # half a thumb inside the right end, so the end point is where the thumb
    # centre sits at the target value. Targets within a thumb of the current
    # position are left out: the drag would barely move.
    travel = (x2 - x1) - thumb
    left = x1 + thumb / 2
    handle_x = (handle[0] + handle[2]) / 2
    options = [
        percent for percent in (20, 40, 60, 80)
        if abs(left + travel * percent / 100 - handle_x) >= thumb
    ]
    percent = rng.choice(options)
    target_x = left + travel * percent / 100
    end_box = clamp_box(
        [target_x - thumb / 2, handle[1], target_x + thumb / 2, handle[3]], image_size
    )
    return [
        {
            "kind": "slider_to_value",
            "pron": GERMAN_PRONOUN["slider_to_value"],
            "start_id": slider,
            "end_id": None,
            "start_bbox": handle,
            "end_bbox": end_box,
            "percent": percent,
            "source": _source(_slider_source(strings[key], locale), locale),
            "target": _target("percent", locale, percent=percent),
        }
    ]


def editor_pairs(elements: Sequence[dict[str, Any]], strings: dict[str, Any], locale: str, rng: random.Random, image_size: Sequence[int] | None = None) -> list[dict[str, Any]]:
    entries = [
        (element, _id_index(element["id"], "editor_tree"))
        for element in elements
        if element["id"].startswith("editor_tree_") and _id_index(element["id"], "editor_tree") is not None
    ]
    if len(entries) < 2:
        return []
    source_entry, source_index = rng.choice(entries)
    others = [
        (element, _tree_name(strings["tree"][index - 1]))
        for element, index in entries
        if index != source_index and _tree_name(strings["tree"][index - 1]) != _tree_name(strings["tree"][source_index - 1])
    ]
    if not others:
        return []
    target_entry, target_name = rng.choice(others)
    return [
        {
            "kind": "list_reorder",
            "pron": GERMAN_PRONOUN["list_reorder"],
            "start_id": source_entry["id"],
            "end_id": target_entry["id"],
            "start_bbox": source_entry["bbox"],
            "end_bbox": target_entry["bbox"],
            "source": _source(_entry_source(_tree_name(strings["tree"][source_index - 1]), locale), locale),
            "target": _target("above", locale, name=target_name),
        }
    ]


def sheet_pairs(elements: Sequence[dict[str, Any]], strings: dict[str, Any], locale: str, rng: random.Random, image_size: Sequence[int] | None = None) -> list[dict[str, Any]]:
    columns = [
        element
        for element in elements
        if element["id"].startswith("sheet_col_") and len(element["id"]) == len("sheet_col_") + 1
    ]
    if len(columns) < 2:
        return []
    source = rng.choice(columns)
    letter = source["id"][-1]
    others = [element for element in columns if element["id"] != source["id"]]
    target_element = rng.choice(others)
    target_letter = target_element["id"][-1]
    return [
        {
            "kind": "column_resize",
            "pron": GERMAN_PRONOUN["column_resize"],
            "start_id": source["id"],
            "end_id": target_element["id"],
            "start_bbox": right_border_box(source["bbox"]),
            "end_bbox": target_element["bbox"],
            "source": _source(_phrase("column", locale, letter=letter), locale),
            "target": _target("column", locale, letter=target_letter),
        }
    ]


BUILDERS = {
    "email": email_pairs,
    "shop": shop_pairs,
    "settings": settings_pairs,
    "calendar": calendar_pairs,
    "editor": editor_pairs,
    "sheet": sheet_pairs,
}


def pairs_for_app(
    app: str,
    elements: Sequence[dict[str, Any]],
    strings: dict[str, Any],
    locale: str,
    rng: random.Random,
    count: int,
    image_size: Sequence[int],
) -> list[dict[str, Any]]:
    builder = BUILDERS[app]
    pairs = []
    for _ in range(count * 3):
        if len(pairs) >= count:
            break
        candidates = builder(elements, strings, locale, rng, image_size)
        if not candidates:
            break
        pair = candidates[0]
        if any(existing["kind"] == pair["kind"] for existing in pairs):
            continue
        pairs.append(pair)
    return pairs
