"""Validation and independent resolution checks for generated instructions."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from typing import Any

LANGUAGES = {"en": "English", "tr": "Turkish", "de": "German"}

ABSENCE_PATTERNS = {
    "en": (
        r"\bnot (?:here|present|visible|available|on this screen)\b",
        r"\b(?:missing|absent|removed|deleted|hidden|invisible|unavailable)\b",
        (
            r"\b(?:no longer|does not exist|doesn't exist|cannot find|can't find|"
            r"could not find|couldn't find|there is no|there's no)\b"
        ),
    ),
    "tr": (
        (
            r"\b(?:yok|eksik|kayıp|kaldırıldı|kaldırılmış|silindi|silinmiş|gizli|"
            r"gizlenmiş|görünmüyor|görünmez|bulunmuyor|bulunamıyor)\b"
        ),
        r"\b(?:burada değil|mevcut değil|artık yok|yer almıyor)\b",
    ),
    "de": (
        (
            r"\b(?:fehlt|fehlen|fehlend\w*|entfernt\w*|gelöscht\w*|versteckt\w*|"
            r"unsichtbar|abwesend|existiert nicht|nicht vorhanden|nicht verfügbar|"
            r"nicht sichtbar|nicht mehr da|nicht zu finden|nicht hier)\b"
        ),
    ),
}

POSITIONAL_CONTEXT_PATTERNS = {
    "en": r"\b(?:first|second|third|fourth|fifth|left|right|leftmost|rightmost|top|bottom|upper|lower)\b",
    "tr": r"\b(?:ilk|ikinci|üçüncü|dördüncü|beşinci|sol|sağ|en soldaki|en sağdaki|üst|alt)\b",
    "de": r"\b(?:erste|ersten|zweite|zweiten|dritte|dritten|vierte|vierten|fünfte|fünften|links|rechts|oben|unten|oberste|unterste)\b",
}

CONTEXT_ANCHORS = {
    "en": (
        r"\b(?:row|section|column|from|near|next to|beside|under|above|below|"
        r"right of|left of|labeled|titled)\b"
    ),
    "tr": (
        r"\b(?:satır\w*|bölüm\w*|sütun\w*|yakın|yanında|adlı|gönderen|"
        r"altında|üstünde|sağında|solunda)\b"
    ),
    "de": (
        r"\b(?:zeile|abschnitt|spalte|neben|von|mit|beschriftet|unter|über|"
        r"rechts von|links von)\b"
    ),
}

QUOTED_LABEL_PATTERN = re.compile(
    r"\"([^\"\n]+)\"|(?<!\w)'([^'\n]+)'|“([^”\n]+)”|„([^“\n]+)“"
)
BADGE_PATTERN = re.compile(r"^.+?[^\W\d_]\s+(?:\(\d{1,3}\)|\d{1,3})$")
CLOCK_PATTERN = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")
LABELING_VERB_PATTERNS = {
    "en": r"\b(?:labeled|labelled|says|titled|named|called)\b",
    "tr": r"\b(?:etiketli\w*|yazan|yazılı|adlı)\b",
    "de": r"\b(?:beschriftet\w*|aufschrift|mit dem text|namens)\b",
}

RESOLUTION_SCHEMA = {
    "type": "object",
    "properties": {"element_index": {"type": "integer"}},
    "required": ["element_index"],
    "additionalProperties": False,
}


def element_view(screen: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep only public visual metadata. Array positions identify elements."""
    return [
        {
            "role": element.get("role", ""),
            "text": element.get("text", ""),
            "aria-label": element.get("aria-label", element.get("aria_label", "")),
            "bbox": element.get("bbox", []),
            "section": element.get("section", ""),
        }
        for element in screen.get("elements", [])
    ]


def text_problem(
    text: Any,
    *,
    track: str,
    lang: str,
    element_ids: list[str],
) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return "empty"

    normalized = unicodedata.normalize("NFKC", text).casefold()
    if "data-deixis-id" in normalized or "data deixis id" in normalized:
        return "id_leak"
    for element_id in element_ids:
        folded_id = unicodedata.normalize("NFKC", element_id).casefold()
        if folded_id and re.search(
            rf"(?<![\w]){re.escape(folded_id)}(?![\w])", normalized
        ):
            return "id_leak"

    if track == "not_here":
        for pattern in ABSENCE_PATTERNS.get(lang, ()):
            if re.search(pattern, normalized, flags=re.IGNORECASE):
                return "absence_hint"
    return None


def fold(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def quoted_spans(text: str) -> list[str]:
    return [
        next(value for value in match.groups() if value is not None)
        for match in QUOTED_LABEL_PATTERN.finditer(text)
    ]


def joined_texts(screen: dict[str, Any]) -> list[str]:
    """Folded texts of elements that hold other elements and join several fields.

    A mail row or a calendar day with events carries the text of every field it
    contains; a person names one field, never the whole string.
    """
    elements = screen.get("elements", [])
    joined = []
    for outer in elements:
        text = str(outer.get("text", ""))
        if len(text.split()) < 2:
            continue
        x1, y1, x2, y2 = outer.get("bbox", [])
        holds = False
        for other in elements:
            if other is outer:
                continue
            ox1, oy1, ox2, oy2 = other.get("bbox", [])
            if x1 <= (ox1 + ox2) / 2 <= x2 and y1 <= (oy1 + oy2) / 2 <= y2:
                holds = True
                break
        if holds:
            joined.append(fold(text))
    return joined


def phrasing_problem(
    text: str, screen: dict[str, Any], index: int, lang: str
) -> str | None:
    """Rules for instruction text that reads like a person pointing at a screen."""
    folded = fold(text)
    if any(unicodedata.category(char) == "So" for char in text):
        return "glyph"

    elements = screen.get("elements", [])
    for element in elements:
        element_text = str(element.get("text", ""))
        if BADGE_PATTERN.match(element_text) and fold(element_text) in folded:
            return "badge_count"

    target = elements[index] if 0 <= index < len(elements) else {}
    label = fold(target.get("aria-label", target.get("aria_label", "")))
    if label and not str(target.get("text", "")).strip():
        spans = [fold(span) for span in quoted_spans(text)]
        quoted = any(
            span == label or (len(span) >= 4 and (span in label or label in span))
            for span in spans
        )
        labeled = label in folded and re.search(
            LABELING_VERB_PATTERNS[lang], folded
        )
        if quoted or labeled:
            return "aria_label_quoted"

    joined = joined_texts(screen)
    if any(other in folded for other in joined):
        return "row_text"
    target_text = fold(target.get("text", ""))
    for clock in CLOCK_PATTERN.findall(folded):
        if clock not in target_text or target_text in joined:
            return "clock_time"
    return None


def context_problem(context: Any, lang: str) -> str | None:
    if not isinstance(context, str) or not context.strip():
        return "missing_context"
    normalized = unicodedata.normalize("NFKC", context).casefold()
    positional = re.search(POSITIONAL_CONTEXT_PATTERNS[lang], normalized)
    anchored = re.search(CONTEXT_ANCHORS[lang], normalized)
    if positional and not anchored:
        return "position_only"
    return None


def record_problem(record: dict[str, Any], screen: dict[str, Any]) -> str | None:
    if record.get("track") != "mixed" and record.get("lang") != screen.get("locale"):
        return "language_mismatch"

    elements = screen.get("elements", [])
    ids = [element["id"] for element in elements]
    index = ids.index(record["target_id"]) if record["target_id"] in ids else -1
    problem = phrasing_problem(str(record.get("text", "")), screen, index, record["lang"])
    if problem is not None or record.get("style") != "label":
        return problem

    element_texts = [str(element.get("text", "")) for element in elements]
    for label in quoted_spans(str(record.get("text", ""))):
        if not any(label in text for text in element_texts):
            return "quoted_label_mismatch"
    return None


def resolve_element(
    client: Any,
    *,
    model: str,
    lang: str,
    screen: dict[str, Any],
    text: str,
    candidate_indices: list[int] | None = None,
) -> int | None:
    """Resolve an instruction without exposing its expected element."""
    messages = [
        {
            "role": "system",
            "content": (
                "Resolve UI references using only the supplied element list and "
                "instruction. Return only the requested JSON object."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Instruction language: {LANGUAGES[lang]}\n"
                f"Instruction: {text}\n"
                + (
                    f"Eligible target element indices: {candidate_indices}. "
                    "Every other element is context only, including container rows.\n"
                    if candidate_indices is not None
                    else ""
                )
                + "Elements are a zero-based JSON array. Select the single element "
                "that the instruction describes. Return -1 if it is ambiguous or "
                "has no match. Return exactly {\"element_index\": N}, with no other "
                "keys. Use only this list and the instruction.\n"
                + json.dumps(element_view(screen), ensure_ascii=False)
            ),
        },
    ]
    try:
        response = client.chat(
            model=model,
            messages=messages,
            schema=RESOLUTION_SCHEMA,
            temperature=0.0,
        )
    except ValueError:
        return None
    if not isinstance(response, dict):
        return None
    index = response.get(
        "element_index", response.get("index", response.get("id"))
    )
    return index if isinstance(index, int) and not isinstance(index, bool) else None


class DropReport:
    def __init__(self) -> None:
        self.totals: Counter[str] = Counter()
        self.reasons: Counter[tuple[str, str]] = Counter()

    def add(self, track: str, reason: str | None = None) -> None:
        self.totals[track] += 1
        if reason is not None:
            self.reasons[(track, reason)] += 1

    def lines(self) -> list[str]:
        lines = []
        for track in sorted(self.totals):
            total = self.totals[track]
            dropped = sum(
                count for (name, _), count in self.reasons.items() if name == track
            )
            kept = total - dropped
            rate = 100.0 * dropped / total if total else 0.0
            reasons = ", ".join(
                f"{reason}={count}"
                for (name, reason), count in sorted(self.reasons.items())
                if name == track
            )
            line = (
                f"{track}: kept={kept}/{total}, dropped={dropped} "
                f"({rate:.1f}%)"
            )
            lines.append(f"{line}; {reasons}" if reasons else line)
        return lines
