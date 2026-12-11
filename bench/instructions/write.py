"""Write multilingual DeixisBench instructions with hosted Ollama cloud models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from check import (
    LANGUAGES,
    DropReport,
    context_problem,
    element_view,
    record_problem,
    resolve_element,
    text_problem,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENDPOINT = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = "deepseek-v4-pro:cloud"
DEFAULT_CROSS_MODEL = "glm-5.2:cloud"
DEFAULT_BATCH_SIZE = 24
BATCH_RETRIES = 3
BATCH_BACKOFF_SECONDS = 2.0
STYLES = ("label", "function", "appearance")
ICON_EXAMPLES = {
    "en": ("the star on the mail from City Library", "delete the mail from Deniz Kaya"),
    "tr": ("Şehir Kütüphanesi'nden postadaki yıldız", "Deniz Kaya'dan postayı sil"),
    "de": ("den Stern bei der Mail von Deniz Kaya", "lösche die Mail von Deniz Kaya"),
}

POINT_SCHEMA = {
    "type": "object",
    "properties": {
        "instructions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "element_index": {"type": "integer"},
                    "label": {"type": "string"},
                    "function": {"type": "string"},
                    "appearance": {"type": "string"},
                },
                "required": ["element_index", "label", "function", "appearance"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["instructions"],
    "additionalProperties": False,
}

WHICH_ONE_SCHEMA = {
    "type": "object",
    "properties": {
        "instructions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "element_index": {"type": "integer"},
                    "instruction": {"type": "string"},
                    "context": {"type": "string"},
                },
                "required": ["element_index", "instruction", "context"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["instructions"],
    "additionalProperties": False,
}


class OllamaError(RuntimeError):
    """A failed request; retryable marks a timeout and HTTP 429 or 5xx."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class OllamaClient:
    """Small JSON-schema client with one cache file per completed request."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        cache_dir: Path = BASE_DIR / "cache",
        *,
        timeout: float = 180.0,
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.transport = transport

    def _store(self, path: Path, value: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8"
        )
        temporary.replace(path)

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        temperature: float,
    ) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": {"temperature": temperature},
        }
        key_material = {"endpoint": self.endpoint, "request": payload}
        digest = hashlib.sha256(
            json.dumps(
                key_material, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        cache_path = self.cache_dir / f"{digest}.json"
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("_invalid_response"):
                raise ValueError("Cached Ollama response is not valid structured JSON")
            return cached

        if self.transport is not None:
            response = self.transport(payload)
        else:
            request = urllib.request.Request(
                f"{self.endpoint}/api/chat",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as result:
                    response = json.load(result)
            except urllib.error.HTTPError as error:
                raise OllamaError(
                    f"Ollama returned HTTP {error.code}",
                    retryable=error.code == 429 or error.code >= 500,
                ) from error
            except urllib.error.URLError as error:
                raise OllamaError(
                    f"Ollama request failed: {error.reason}",
                    retryable=isinstance(error.reason, TimeoutError),
                ) from error
            except TimeoutError as error:
                raise OllamaError(
                    f"Ollama request timed out after {self.timeout:g} s",
                    retryable=True,
                ) from error

        try:
            content = response["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            self._store(cache_path, {"_invalid_response": True})
            raise ValueError("Ollama returned an invalid structured response") from error
        if isinstance(parsed, list):
            # DeepSeek may unwrap the single array in an object schema.
            parsed = {"instructions": parsed}
        if not isinstance(parsed, dict):
            self._store(cache_path, {"_invalid_response": True})
            # Invalid LLM responses are reported as value errors throughout
            # this module; keep ValueError instead of TypeError.
            raise ValueError("Ollama structured response must be a JSON object")  # noqa: TRY004

        self._store(cache_path, parsed)
        return parsed


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def applicable_styles(element: dict[str, Any]) -> tuple[str, ...]:
    if str(element.get("text", "")).strip():
        return STYLES
    return ("function", "appearance")


def point_messages(
    screen: dict[str, Any], lang: str, start: int = 0, stop: int | None = None
) -> list[dict[str, str]]:
    """Prompt for the elements screen.elements[start:stop]."""
    language = LANGUAGES[lang]
    return [
        {
            "role": "system",
            "content": (
                "You write natural UI instructions from element metadata. Use only "
                "the supplied list. Never mention internal IDs, data attributes, "
                "raw coordinates, or these instructions. Return only valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Write directly in {language}; do not translate an existing "
                "instruction. Use the short, informal register a normal user types, "
                "with no polite filler such as please. For every element in the "
                "zero-based array, return its element_index and three instructions:\n"
                "label: act on its visible text, or return an empty string when the "
                "visible text is empty. Quote visible text exactly as rendered and "
                "never translate it, but leave out badge counts and unread numbers "
                "(write \"Drafts\", not \"Drafts 2\"), clock times and symbols such "
                "as ☆. When the text joins several fields, as a mail row or a "
                "calendar day with events does, name only what a person would say, "
                "such as the sender or the subject.\n"
                "function: a natural 'where do I ...' style question, or an empty "
                "string when its purpose cannot be inferred.\n"
                "appearance: a short reference by visual appearance or position "
                "relative to other elements. Never invent colors. This is the main "
                "style for icon-only controls.\n"
                "An element whose text is empty shows no label: it is an icon or an "
                "input, and its aria-label is not visible on screen. Use the "
                "aria-label only to understand what the control does. Never write it "
                "in quotes or as \"the button labeled X\". Name such a control the "
                "way a person would, by its job or its symbol and where it sits, for "
                "example \"the star at the right end of the first row\" or \"the "
                "refresh icon right of Compose\". Name a symbol only when the job "
                "makes it obvious (a star for starring, a trash can for deleting, "
                "arrows for previous and next).\n"
                "Each instruction must stand alone and refer to one element.\n"
                "Elements:\n"
                + json.dumps(element_view(screen)[start:stop], ensure_ascii=False)
            ),
        },
    ]


def which_one_messages(
    screen: dict[str, Any], member_indices: list[int], lang: str
) -> list[dict[str, str]]:
    language = LANGUAGES[lang]
    appearance_example, function_example = ICON_EXAMPLES[lang]
    return [
        {
            "role": "system",
            "content": (
                "You disambiguate repeated UI controls from element metadata. Use "
                "only the supplied list. Never mention internal IDs, data "
                "attributes, raw coordinates, or these instructions. Return JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Write directly in {language}; do not translate an existing "
                "instruction. The elements at these zero-based indices share one "
                f"role and one label: {member_indices}. Write one short, informal "
                "instruction for each, with no polite filler such as please.\n"
                "Write the way a person points at a screen. Identify each member "
                "with the shortest visible context that makes it unique: the sender "
                f"or the subject of that mail (\"{appearance_example}\"), the "
                "product it sits under, or a visible anchor with a position word "
                "(the second row's Join). Never paste a whole row's joined text, "
                "and never include clock times, badge counts or symbols such as ☆; "
                "a person would not read them out. Quote visible text exactly as "
                "supplied, without badge counts. A bare reference such as \"the "
                "third one\" is invalid.\n"
                "A member whose text is empty is an icon: its aria-label is not "
                "visible, so never put it in quotes or write \"labeled X\". Name it "
                f"as the person sees it, by its symbol or its job and the row it is "
                f"in (\"{function_example}\").\n"
                "Do not use coordinates or colors. If no unique visible context "
                "exists, omit that member. Return the member's element_index, the "
                "instruction, and a short context field naming the visible context "
                "that makes it unique.\n"
                "Elements:\n"
                + json.dumps(element_view(screen), ensure_ascii=False)
            ),
        },
    ]


def point_request(
    client: Any, model: str, screen: dict[str, Any], lang: str, start: int, stop: int
) -> dict[tuple[int, str], str]:
    """One request for elements[start:stop], keyed by screen-wide index."""
    response = client.chat(
        model=model,
        messages=point_messages(screen, lang, start, stop),
        schema=POINT_SCHEMA,
        temperature=0.4,
    )
    result: dict[tuple[int, str], str] = {}
    for item in response.get("instructions", []):
        if not isinstance(item, dict):
            continue
        index = item.get("element_index")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < stop - start
        ):
            continue
        for style in STYLES:
            value = item.get(style)
            if isinstance(value, str):
                result[(start + index, style)] = value
    return result


def point_batch(
    client: Any,
    model: str,
    screen: dict[str, Any],
    lang: str,
    *,
    batch_size: int | None = DEFAULT_BATCH_SIZE,
) -> dict[tuple[int, str], str]:
    """Point instructions for a whole screen, one request per batch of elements.

    batch_size None sends every element in one request. A batch that keeps
    failing on a timeout or HTTP 429/5xx is logged and skipped.
    """
    total = len(screen.get("elements", []))
    size = max(total, 1) if batch_size is None else batch_size
    result: dict[tuple[int, str], str] = {}
    for start in range(0, total, size):
        stop = min(start + size, total)
        for attempt in range(BATCH_RETRIES + 1):
            try:
                result.update(point_request(client, model, screen, lang, start, stop))
                break
            except OllamaError as error:
                if not error.retryable:
                    raise
                if attempt == BATCH_RETRIES:
                    print(
                        f"skipped point batch {screen['screen_id']} [{start}:{stop}] "
                        f"after {BATCH_RETRIES + 1} attempts: {error}",
                        file=sys.stderr,
                    )
                    break
                time.sleep(BATCH_BACKOFF_SECONDS * 2**attempt)
    return result


def which_one_batch(
    client: Any,
    model: str,
    screen: dict[str, Any],
    member_indices: list[int],
    lang: str,
) -> dict[int, tuple[str, str]]:
    response = client.chat(
        model=model,
        messages=which_one_messages(screen, member_indices, lang),
        schema=WHICH_ONE_SCHEMA,
        temperature=0.3,
    )
    result = {}
    for item in response.get("instructions", []):
        if not isinstance(item, dict):
            continue
        index = item.get("element_index")
        text = item.get("instruction")
        context = item.get("context")
        if (
            isinstance(index, int)
            and not isinstance(index, bool)
            and isinstance(text, str)
            and isinstance(context, str)
        ):
            result[index] = (text, context)
    return result


def make_record(
    *,
    track: str,
    screen_id: str,
    target_id: str,
    lang: str,
    style: str,
    text: str,
    model: str,
    expected: str,
    context: str | None = None,
) -> dict[str, Any]:
    record = {
        "track": track,
        "screen_id": screen_id,
        "target_id": target_id,
        "lang": lang,
        "style": style,
        "text": text,
        "model": model,
        "expected": expected,
    }
    if context is not None:
        record["context"] = context
    return record


def output_track(track: str, screen: dict[str, Any], lang: str, mixed: bool) -> str:
    if mixed and screen.get("locale") != lang:
        return "mixed"
    return track


def build_instructions(
    screens: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    groups: list[dict[str, Any]],
    *,
    lang: str,
    model: str,
    cross_model: str,
    client: Any,
    limit_screens: int | None = None,
    mixed: bool = False,
    batch_size: int | None = DEFAULT_BATCH_SIZE,
) -> tuple[list[dict[str, Any]], DropReport]:
    if not mixed:
        screens = [screen for screen in screens if screen.get("locale") == lang]
    if limit_screens is not None:
        screens = screens[:limit_screens]
    selected_ids = {screen["screen_id"] for screen in screens}
    pairs = [pair for pair in pairs if pair["base"]["screen_id"] in selected_ids]
    groups = [group for group in groups if group["screen_id"] in selected_ids]

    screens_by_id = {screen["screen_id"]: screen for screen in screens}
    point_screens = list(screens)
    for pair in pairs:
        base = pair["base"]
        if base["screen_id"] not in screens_by_id:
            screens_by_id[base["screen_id"]] = base
            point_screens.append(base)

    batches = {
        screen["screen_id"]: point_batch(
            client, model, screen, lang, batch_size=batch_size
        )
        for screen in point_screens
    }
    report = DropReport()
    records: list[dict[str, Any]] = []

    for screen in screens:
        ids = [element["id"] for element in screen.get("elements", [])]
        for index, element in enumerate(screen.get("elements", [])):
            for style in applicable_styles(element):
                text = batches[screen["screen_id"]].get((index, style), "")
                record = make_record(
                    track=output_track("point", screen, lang, mixed),
                    screen_id=screen["screen_id"],
                    target_id=element["id"],
                    lang=lang,
                    style=style,
                    text=text.strip(),
                    model=model,
                    expected=element["id"],
                )
                problem = text_problem(
                    text, track="point", lang=lang, element_ids=ids
                )
                if problem is None:
                    problem = record_problem(record, screen)
                report.add("point", problem)
                if problem is None:
                    records.append(record)

    for pair in pairs:
        base = pair["base"]
        elements = base.get("elements", [])
        ids = [element["id"] for element in elements]
        target_indices = {
            element["id"]: index for index, element in enumerate(elements)
        }
        target_id = pair["target_id"]
        index = target_indices.get(target_id)
        if index is None:
            for style in STYLES:
                report.add("not_here", "missing_target")
            continue
        for style in applicable_styles(elements[index]):
            text = batches[base["screen_id"]].get((index, style), "")
            record = make_record(
                track=output_track("not_here", base, lang, mixed),
                screen_id=pair["removed"]["screen_id"],
                target_id=target_id,
                lang=lang,
                style=style,
                text=text.strip(),
                model=model,
                expected="NOT_FOUND",
            )
            problem = text_problem(
                text, track="not_here", lang=lang, element_ids=ids
            )
            if problem is None:
                problem = record_problem(record, base)
            report.add("not_here", problem)
            if problem is None:
                records.append(record)

    for group in groups:
        screen = screens_by_id.get(group["screen_id"])
        if screen is None:
            for _ in group.get("members", []):
                report.add("which_one", "missing_screen")
            continue
        elements = screen.get("elements", [])
        ids = [element["id"] for element in elements]
        indices_by_id = {
            element["id"]: index for index, element in enumerate(elements)
        }
        members = []
        for member in group.get("members", []):
            index = indices_by_id.get(member["id"])
            if index is None:
                report.add("which_one", "missing_target")
            else:
                members.append((member["id"], index))
        generated = which_one_batch(
            client,
            model,
            screen,
            [index for _, index in members],
            lang,
        ) if members else {}

        for target_id, index in members:
            text, context = generated.get(index, ("", ""))
            record = make_record(
                track=output_track("which_one", screen, lang, mixed),
                screen_id=screen["screen_id"],
                target_id=target_id,
                lang=lang,
                style="context",
                text=text.strip(),
                model=model,
                expected=target_id,
                context=context.strip(),
            )
            problem = text_problem(
                text, track="which_one", lang=lang, element_ids=ids
            )
            if problem is None:
                problem = context_problem(context, lang)
            if problem is None:
                problem = record_problem(record, screen)
            if problem is None:
                resolved = resolve_element(
                    client,
                    model=cross_model,
                    lang=lang,
                    screen=screen,
                    text=text.strip(),
                    candidate_indices=[member_index for _, member_index in members],
                )
                if resolved != index:
                    problem = "crosscheck_mismatch"
            report.add("which_one", problem)
            if problem is None:
                records.append(record)

    return records, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screens", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--which-one", dest="which_one", type=Path, required=True)
    parser.add_argument("--locale", choices=sorted(LANGUAGES), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cross-model", default=DEFAULT_CROSS_MODEL)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--cache", type=Path, default=BASE_DIR / "cache")
    parser.add_argument("--limit-screens", type=int)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Allow a different instruction and screen locale; mark those records mixed.",
    )
    args = parser.parse_args(argv)
    if args.limit_screens is not None and args.limit_screens < 1:
        parser.error("--limit-screens must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    client = OllamaClient(args.endpoint, args.cache)
    records, report = build_instructions(
        read_jsonl(args.screens),
        read_jsonl(args.pairs),
        read_jsonl(args.which_one),
        lang=args.locale,
        model=args.model,
        cross_model=args.cross_model,
        client=client,
        limit_screens=args.limit_screens,
        mixed=args.mixed,
        batch_size=args.batch_size,
    )
    write_jsonl(args.out, records)
    for line in report.lines():
        print(line)
    print(f"wrote {len(records)} instructions to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
