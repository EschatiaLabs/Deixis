"""Unit tests for the instruction writer using a fake hosted-model client."""

from __future__ import annotations

import io
import json
import string
import urllib.error
from collections import Counter

import check
import pytest
import write


def fixture_inputs():
    screen = {
        "screen_id": "mail__en__desktop__light",
        "locale": "en",
        "elements": [
            {
                "id": "mail_inbox",
                "role": "link",
                "text": "Inbox",
                "aria-label": "Open inbox",
                "bbox": [10, 10, 80, 30],
                "section": "Sidebar",
            },
            {
                "id": "mail_archive_alice",
                "role": "button",
                "text": "Archive",
                "aria-label": "Archive conversation",
                "bbox": [500, 100, 580, 130],
                "section": "Inbox row Alice",
            },
            {
                "id": "mail_archive_bob",
                "role": "button",
                "text": "Archive",
                "aria-label": "Archive conversation",
                "bbox": [500, 150, 580, 180],
                "section": "Inbox row Bob",
            },
        ],
    }
    pair = {
        "target_id": "mail_inbox",
        "base": screen,
        "removed": {"screen_id": "mail__en__desktop__light__mail_inbox__removed"},
    }
    group = {
        "screen_id": screen["screen_id"],
        "members": [
            {"id": "mail_archive_alice", "bbox": [500, 100, 580, 130]},
            {"id": "mail_archive_bob", "bbox": [500, 150, 580, 180]},
        ],
    }
    return [screen], [pair], [group]


class FakeClient:
    def __init__(self, *, wrong_resolution: bool = False) -> None:
        self.calls = []
        self.wrong_resolution = wrong_resolution

    def chat(self, *, model, messages, schema, temperature):
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "schema": schema,
                "temperature": temperature,
            }
        )
        prompt = messages[-1]["content"]
        if schema == write.POINT_SCHEMA:
            texts = [
                ("Inbox", "Where do I find my inbox?", "the first sidebar link"),
                ("Archive", "Where do I archive Alice?", "the upper row button"),
                ("Archive", "Where do I archive Bob?", "the lower row button"),
            ]
            return {
                "instructions": [
                    {
                        "element_index": index,
                        "label": values[0],
                        "function": values[1],
                        "appearance": values[2],
                    }
                    for index, values in enumerate(texts)
                ]
            }
        if schema == write.WHICH_ONE_SCHEMA:
            return {
                "instructions": [
                    {
                        "element_index": 1,
                        "instruction": "Archive in the Inbox row Alice",
                        "context": "Inbox row Alice",
                    },
                    {
                        "element_index": 2,
                        "instruction": "Archive in the Inbox row Bob",
                        "context": "Inbox row Bob",
                    },
                ]
            }
        if schema == check.RESOLUTION_SCHEMA:
            if self.wrong_resolution:
                return {"element_index": 1}
            instruction = next(
                line for line in prompt.splitlines() if line.startswith("Instruction:")
            )
            return {"element_index": 2 if "row Bob" in instruction else 1}
        raise AssertionError("Unexpected schema")


def test_fake_client_builds_all_tracks_and_reuses_negative_text():
    screens, pairs, groups = fixture_inputs()
    client = FakeClient()
    records, report = write.build_instructions(
        screens,
        pairs,
        groups,
        lang="en",
        model="deepseek-v4-pro:cloud",
        cross_model="glm-5.2:cloud",
        client=client,
    )

    assert {record["track"] for record in records} == {
        "point",
        "not_here",
        "which_one",
    }
    point_text = {
        (record["target_id"], record["style"]): record["text"]
        for record in records
        if record["track"] == "point"
    }
    for record in records:
        assert record["lang"] == "en"
        assert "mail_inbox" not in record["text"]
        if record["track"] == "not_here":
            assert record["expected"] == "NOT_FOUND"
            assert record["text"] == point_text[(record["target_id"], record["style"])]
    assert all(
        record["expected"] == record["target_id"]
        for record in records
        if record["track"] != "not_here"
    )
    assert {record["context"] for record in records if record["track"] == "which_one"} == {
        "Inbox row Alice",
        "Inbox row Bob",
    }
    assert not report.reasons

    for call in client.calls:
        prompt = call["messages"][-1]["content"]
        assert "NOT_FOUND" not in prompt
        for element_id in ("mail_inbox", "mail_archive_alice", "mail_archive_bob"):
            assert element_id not in prompt
        if call["schema"] == check.RESOLUTION_SCHEMA:
            assert "Eligible target element indices: [1, 2]" in prompt
        else:
            assert "Write directly in English" in prompt


def test_mixed_track_is_explicit_and_default_rejects_locale_mismatch():
    screens, pairs, groups = fixture_inputs()
    client = FakeClient()
    records, _ = write.build_instructions(
        screens,
        pairs,
        groups,
        lang="tr",
        model="deepseek-v4-pro:cloud",
        cross_model="glm-5.2:cloud",
        client=client,
    )
    assert records == []
    assert client.calls == []

    records, report = write.build_instructions(
        screens,
        pairs,
        groups,
        lang="tr",
        model="deepseek-v4-pro:cloud",
        cross_model="glm-5.2:cloud",
        client=FakeClient(),
        mixed=True,
    )
    assert records
    assert {record["track"] for record in records} == {"mixed"}
    assert {record["lang"] for record in records} == {"tr"}
    assert not report.reasons


def test_record_locale_and_quoted_label_validation():
    screens, _, _ = fixture_inputs()
    screen = screens[0]
    mismatch = write.make_record(
        track="point",
        screen_id=screen["screen_id"],
        target_id="mail_inbox",
        lang="tr",
        style="label",
        text="'Inbox'a tıkla",
        model="fake",
        expected="mail_inbox",
    )
    assert check.record_problem(mismatch, screen) == "language_mismatch"
    assert check.record_problem(dict(mismatch, track="mixed"), screen) is None

    valid = dict(mismatch, lang="en", text="Open 'Inbox'")
    invalid = dict(valid, text="Open 'Mailbox'")
    assert check.record_problem(valid, screen) is None
    assert check.record_problem(dict(valid, text="Öffne „Inbox“"), screen) is None
    assert check.record_problem(invalid, screen) == "quoted_label_mismatch"


def test_crosscheck_mismatch_drops_only_the_wrong_member():
    screens, pairs, groups = fixture_inputs()
    client = FakeClient(wrong_resolution=True)
    records, report = write.build_instructions(
        screens,
        pairs,
        groups,
        lang="en",
        model="deepseek-v4-pro:cloud",
        cross_model="glm-5.2:cloud",
        client=client,
    )

    kept = [record for record in records if record["track"] == "which_one"]
    assert [record["target_id"] for record in kept] == ["mail_archive_alice"]
    assert report.reasons[("which_one", "crosscheck_mismatch")] == 1
    assert report.lines()[-1] == (
        "which_one: kept=1/2, dropped=1 (50.0%); crosscheck_mismatch=1"
    )


def test_id_and_absence_checks():
    ids = ["mail_inbox"]
    assert check.text_problem(
        "Click mail_inbox", track="point", lang="en", element_ids=ids
    ) == "id_leak"
    assert check.text_problem(
        "Use data-deixis-id", track="point", lang="en", element_ids=ids
    ) == "id_leak"
    assert check.text_problem(
        "Open Inbox", track="point", lang="en", element_ids=ids
    ) is None

    for lang, text in (
        ("en", "Open the missing Inbox"),
        ("tr", "Eksik gelen kutusunu aç"),
        ("de", "Öffne den entfernten Posteingang"),
    ):
        assert check.text_problem(
            text, track="not_here", lang=lang, element_ids=ids
        ) == "absence_hint"
        assert check.text_problem(
            text, track="point", lang=lang, element_ids=ids
        ) is None


def test_which_one_context_rejects_position_only():
    assert check.context_problem("leftmost product card", "en") == "position_only"
    assert check.context_problem("the third one", "en") == "position_only"
    assert check.context_problem("the second row's Join", "en") is None
    assert check.context_problem("Add to cart under Desk Lamp", "en") is None
    assert check.context_problem("Inbox row Alice", "en") is None
    assert check.context_problem("en soldaki ürün", "tr") == "position_only"
    assert check.context_problem("ikinci satırdaki Join", "tr") is None
    assert check.context_problem("Alice satırı", "tr") is None
    assert check.context_problem("die erste Karte", "de") == "position_only"
    assert check.context_problem("Zeile von Alice", "de") is None


def test_element_view_has_only_allowed_metadata():
    screens, _, _ = fixture_inputs()
    view = check.element_view(screens[0])
    assert set(view[0]) == {"role", "text", "aria-label", "bbox", "section"}
    assert "mail_inbox" not in json.dumps(view)


def test_resolution_accepts_glm_alias_and_drops_invalid_json():
    screens, _, _ = fixture_inputs()

    class AliasClient:
        def chat(self, **kwargs):
            return {"index": 2}

    class IdClient:
        def chat(self, **kwargs):
            return {"id": 2}

    class InvalidClient:
        def chat(self, **kwargs):
            raise ValueError("invalid JSON")

    assert check.resolve_element(
        AliasClient(), model="glm-5.2:cloud", lang="en", screen=screens[0], text="Bob"
    ) == 2
    assert check.resolve_element(
        IdClient(), model="glm-5.2:cloud", lang="en", screen=screens[0], text="Bob"
    ) == 2
    assert check.resolve_element(
        InvalidClient(), model="glm-5.2:cloud", lang="en", screen=screens[0], text="Bob"
    ) is None


def test_ollama_client_normalizes_hosted_bare_array(tmp_path):
    item = {"element_index": 0, "label": "Inbox", "function": "", "appearance": ""}

    def transport(payload):
        return {"message": {"content": json.dumps([item])}}

    client = write.OllamaClient(
        "http://hosted.example", tmp_path / "cache", transport=transport
    )
    response = client.chat(
        model="deepseek-v4-pro:cloud",
        messages=[{"role": "user", "content": "test"}],
        schema=write.POINT_SCHEMA,
        temperature=0.4,
    )
    assert response == {"instructions": [item]}


def test_ollama_client_caches_invalid_structured_response(tmp_path):
    calls = []

    def transport(payload):
        calls.append(payload)
        return {"message": {"content": "not JSON"}}

    client = write.OllamaClient(
        "http://hosted.example", tmp_path / "cache", transport=transport
    )
    arguments = {
        "model": "glm-5.2:cloud",
        "messages": [{"role": "user", "content": "test"}],
        "schema": check.RESOLUTION_SCHEMA,
        "temperature": 0.0,
    }
    with pytest.raises(ValueError):
        client.chat(**arguments)
    with pytest.raises(ValueError):
        client.chat(**arguments)
    assert len(calls) == 1


def test_ollama_client_caches_every_identical_call(tmp_path):
    calls = []

    def transport(payload):
        calls.append(payload)
        return {"message": {"content": '{"element_index": 1}'}}

    client = write.OllamaClient(
        "http://hosted.example", tmp_path / "cache", transport=transport
    )
    arguments = {
        "model": "deepseek-v4-pro:cloud",
        "messages": [{"role": "user", "content": "test"}],
        "schema": check.RESOLUTION_SCHEMA,
        "temperature": 0.0,
    }
    assert client.chat(**arguments) == {"element_index": 1}
    assert client.chat(**arguments) == {"element_index": 1}
    assert len(calls) == 1
    assert calls[0]["stream"] is False
    assert calls[0]["format"] == check.RESOLUTION_SCHEMA

    changed = dict(arguments, temperature=0.2)
    assert client.chat(**changed) == {"element_index": 1}
    assert len(calls) == 2
    assert len(list((tmp_path / "cache").glob("*.json"))) == 2


def row_fixture():
    """A dense-screen slice: a badge count, joined mail rows and icon-only stars."""
    def row(number, text, top):
        return {
            "id": f"mail_row_{number}",
            "role": "button",
            "text": text,
            "aria_label": "",
            "bbox": [220, top, 1280, top + 34],
        }

    def star(number, top):
        return {
            "id": f"mail_star_{number}",
            "role": "button",
            "text": "",
            "aria_label": "Star",
            "bbox": [1180, top + 2, 1208, top + 30],
            "icon_only": True,
        }

    screen = {
        "screen_id": "mail__en__desktop__light",
        "locale": "en",
        "elements": [
            {
                "id": "mail_folder_drafts",
                "role": "link",
                "text": "Drafts 2",
                "aria_label": "",
                "bbox": [8, 188, 211, 218],
            },
            row(1, "Aylin Demir Q3 budget draft 09:12", 156),
            star(1, 156),
            row(2, "City Library New books this week 06:15", 190),
            star(2, 190),
            {
                "id": "cal_event_yoga",
                "role": "button",
                "text": "09:00 Yoga class",
                "aria_label": "",
                "bbox": [300, 300, 420, 318],
            },
        ],
    }
    group = {
        "screen_id": screen["screen_id"],
        "members": [
            {"id": "mail_star_1", "bbox": [1180, 158, 1208, 186]},
            {"id": "mail_star_2", "bbox": [1180, 192, 1208, 220]},
        ],
    }
    return screen, group


def test_phrasing_strips_glyphs_counts_and_times():
    screen, _ = row_fixture()
    drafts, row, star, event = 0, 1, 2, 5

    def problem(text, index):
        return check.phrasing_problem(text, screen, index, "en")

    assert problem("click Drafts 2", drafts) == "badge_count"
    assert problem("click ☆", star) == "glyph"
    assert problem("the star on the 09:12 mail", star) == "clock_time"
    assert problem("click Drafts", drafts) is None
    assert problem("open the mail from Aylin Demir", row) is None
    assert problem("the star at the right end of the first row", star) is None
    assert problem("the 09:00 yoga class", event) is None


def test_icon_only_never_quotes_the_aria_label():
    screen, _ = row_fixture()
    drafts, star = 0, 2

    def problem(text, index, lang="en"):
        return check.phrasing_problem(text, screen, index, lang)

    for quoted, lang in (
        ("Click 'Star'", "en"),
        ('Klicke auf „Star“', "de"),
        ("the button labeled Star", "en"),
        ("der Button „Star“", "de"),
    ):
        assert problem(quoted, star, lang) == "aria_label_quoted", quoted
    assert problem("'Star' etiketli düğme", star, "tr") == "aria_label_quoted"

    assert problem("where do I star this mail?", star) is None
    assert problem("the star at the right end of the first row", star) is None
    assert problem("Click 'Drafts'", drafts) is None
    assert problem("Taslaklar'a tıkla", drafts, "tr") is None


def test_icon_only_gets_function_or_appearance_and_never_the_count():
    screen, _ = row_fixture()

    class IconClient:
        def chat(self, *, model, messages, schema, temperature):
            assert schema == write.POINT_SCHEMA
            return {
                "instructions": [
                    {
                        "element_index": 2,
                        "label": "Star",
                        "function": "where do I star Aylin Demir's mail?",
                        "appearance": "the button labeled Star",
                    },
                    {
                        "element_index": 0,
                        "label": "click Drafts 2",
                        "function": "where do I see my drafts?",
                        "appearance": "the link under Sent",
                    },
                ]
            }

    records, report = write.build_instructions(
        [screen], [], [], lang="en", model="m", cross_model="c", client=IconClient()
    )
    kept = {
        (record["target_id"], record["style"]): record["text"] for record in records
    }
    assert kept == {
        ("mail_star_1", "function"): "where do I star Aylin Demir's mail?",
        ("mail_folder_drafts", "function"): "where do I see my drafts?",
        ("mail_folder_drafts", "appearance"): "the link under Sent",
    }
    assert report.reasons[("point", "aria_label_quoted")] == 1
    assert report.reasons[("point", "badge_count")] == 1

    prompt = write.point_messages(screen, "en")[1]["content"]
    assert "Never write it in quotes" in prompt
    assert "write \"Drafts\", not \"Drafts 2\"" in prompt


def test_which_one_rejects_pasted_row_text_before_the_crosscheck():
    screen, group = row_fixture()

    class RowClient:
        """Writes one pasted and one person-like instruction, resolves by sender."""

        def __init__(self, pasted):
            self.pasted = pasted
            self.resolutions = []

        def chat(self, *, model, messages, schema, temperature):
            if schema == write.POINT_SCHEMA:
                return {"instructions": []}
            if schema == write.WHICH_ONE_SCHEMA:
                return {
                    "instructions": [
                        {
                            "element_index": 2,
                            "instruction": self.pasted,
                            "context": "Aylin Demir row",
                        },
                        {
                            "element_index": 4,
                            "instruction": human,
                            "context": "City Library row",
                        },
                    ]
                }
            assert schema == check.RESOLUTION_SCHEMA
            prompt = messages[-1]["content"]
            self.resolutions.append(prompt)
            return {"element_index": 4 if "City Library" in prompt else 2}

    human = "the star on the mail from City Library"
    pasted = "Tap the star in the 'Aylin Demir Q3 budget draft 09:12' row."
    for instruction, reason in ((pasted + " ☆", "glyph"), (pasted, "row_text")):
        client = RowClient(instruction)
        records, report = write.build_instructions(
            [screen],
            [],
            [group],
            lang="en",
            model="m",
            cross_model="c",
            client=client,
        )
        which = [record for record in records if record["track"] == "which_one"]
        assert [record["target_id"] for record in which] == ["mail_star_2"]
        assert which[0]["text"] == human
        assert report.reasons[("which_one", reason)] == 1
        assert len(client.resolutions) == 1
        assert "Aylin Demir Q3 budget draft" not in client.resolutions[0].split(
            "Elements are"
        )[0]


def test_which_one_prompt_carries_the_language_examples():
    screen, _ = row_fixture()
    for lang in ("en", "tr", "de"):
        prompt = write.which_one_messages(screen, [2, 4], lang)[1]["content"]
        assert f'"{write.ICON_EXAMPLES[lang][0]}"' in prompt
        assert f'"{write.ICON_EXAMPLES[lang][1]}"' in prompt
        assert "Never paste a whole row's joined text" in prompt


def dense_screen(count=141):
    """A full-HD-sized screen; every third element is an icon-only button."""

    def element(number):
        column, row = number % 12, number // 12
        icon_only = number % 3 == 2
        name = string.ascii_lowercase[column] + string.ascii_lowercase[row]
        return {
            "id": f"sheet_tool_{number}",
            "role": "button",
            "text": "" if icon_only else f"Tool {name}",
            "aria-label": "Star" if icon_only else "",
            "bbox": [column * 100, row * 30, column * 100 + 80, row * 30 + 24],
            "section": f"row {row} column {column}",
        }

    return {
        "screen_id": "sheet__en__desktop__light",
        "locale": "en",
        "elements": [element(number) for number in range(count)],
    }


def prompt_elements(messages):
    return json.loads(messages[-1]["content"].split("Elements:\n", 1)[1])


def kept_texts(records):
    return {
        (record["target_id"], record["style"]): record["text"] for record in records
    }


def expected_point_texts(screen):
    """What DenseClient writes for every element, keyed by (id, style)."""
    texts = {}
    for element in screen["elements"]:
        where = element["section"]
        for style, text in (
            ("label", element["text"]),
            ("function", f"where do I use the {where} tool?"),
            ("appearance", f"the tool at {where}"),
        ):
            if style in write.applicable_styles(element):
                texts[(element["id"], style)] = text
    return texts


class DenseClient:
    """Answers each point request from the elements in its own prompt.

    Every answer also carries one item whose index is out of range. A batch
    whose first section is in failures raises error on its leading attempts.
    """

    def __init__(self, failures=None, error=None):
        self.failures = failures or {}
        self.error = error or write.OllamaError("timed out", retryable=True)
        self.batch_sizes = []
        self.attempts = Counter()

    def chat(self, *, model, messages, schema, temperature):
        assert schema == write.POINT_SCHEMA
        elements = prompt_elements(messages)
        first = elements[0]["section"]
        self.attempts[first] += 1
        self.batch_sizes.append(len(elements))
        if self.attempts[first] <= self.failures.get(first, 0):
            raise self.error
        items = [
            {
                "element_index": index,
                "label": element["text"],
                "function": f"where do I use the {element['section']} tool?",
                "appearance": f"the tool at {element['section']}",
            }
            for index, element in enumerate(elements)
        ]
        items.append(
            {
                "element_index": len(elements),
                "label": "Out of range",
                "function": "Out of range",
                "appearance": "Out of range",
            }
        )
        return {"instructions": items}


@pytest.mark.parametrize(
    "batch_size, sizes",
    (
        (24, [24, 24, 24, 24, 24, 21]),
        (50, [50, 50, 41]),
        (None, [141]),
    ),
)
def test_dense_screen_merges_its_batches_into_one_result(batch_size, sizes):
    screen = dense_screen()
    client = DenseClient()
    every_key = {
        (index, style)
        for index in range(len(screen["elements"]))
        for style in write.STYLES
    }

    merged = write.point_batch(client, "m", screen, "en", batch_size=batch_size)

    assert client.batch_sizes == sizes
    assert set(merged) == every_key
    assert "Out of range" not in merged.values()
    records, report = write.build_instructions(
        [screen],
        [],
        [],
        lang="en",
        model="m",
        cross_model="c",
        client=client,
        batch_size=batch_size,
    )
    assert kept_texts(records) == expected_point_texts(screen)
    assert not report.reasons


def test_small_screen_output_equals_the_single_request_output():
    screens, pairs, groups = fixture_inputs()

    def build(batch_size):
        client = FakeClient()
        records, report = write.build_instructions(
            screens,
            pairs,
            groups,
            lang="en",
            model="deepseek-v4-pro:cloud",
            cross_model="glm-5.2:cloud",
            client=client,
            batch_size=batch_size,
        )
        calls = [call for call in client.calls if call["schema"] == write.POINT_SCHEMA]
        return records, report.lines(), calls

    batched = build(write.DEFAULT_BATCH_SIZE)
    assert batched == build(None)
    assert len(batched[2]) == 1


def test_failing_batch_is_retried_with_backoff_then_skipped(monkeypatch, capsys):
    screen = dense_screen()
    failing = screen["elements"][48]["section"]
    sleeps = []
    monkeypatch.setattr(write.time, "sleep", sleeps.append)
    client = DenseClient(failures={failing: 99})

    records, report = write.build_instructions(
        [screen], [], [], lang="en", model="m", cross_model="c", client=client
    )

    assert len(client.attempts) == 6
    assert client.attempts[failing] == write.BATCH_RETRIES + 1
    assert sum(client.attempts.values()) == 6 + write.BATCH_RETRIES
    assert sleeps == [2.0, 4.0, 8.0]
    skipped = {element["id"] for element in screen["elements"][48:72]}
    assert kept_texts(records) == {
        key: text
        for key, text in expected_point_texts(screen).items()
        if key[0] not in skipped
    }
    assert report.reasons == {("point", "empty"): 64}
    assert (
        f"skipped point batch {screen['screen_id']} [48:72] after 4 attempts: timed out"
        in capsys.readouterr().err
    )


def test_transient_failure_recovers_on_retry(monkeypatch):
    screen = dense_screen()
    failing = screen["elements"][48]["section"]
    monkeypatch.setattr(write.time, "sleep", lambda seconds: None)
    client = DenseClient(failures={failing: 2})

    merged = write.point_batch(client, "m", screen, "en")

    assert client.attempts[failing] == 3
    assert set(merged) == {
        (index, style)
        for index in range(len(screen["elements"]))
        for style in write.STYLES
    }


def test_non_retryable_failure_is_not_retried(monkeypatch):
    screen = dense_screen()
    failing = screen["elements"][48]["section"]
    monkeypatch.setattr(write.time, "sleep", lambda seconds: None)
    client = DenseClient(
        failures={failing: 99}, error=ValueError("invalid structured response")
    )

    with pytest.raises(ValueError, match="invalid structured response"):
        write.point_batch(client, "m", screen, "en")
    assert client.attempts[failing] == 1


def http_error(code):
    return urllib.error.HTTPError(
        "http://hosted.example/api/chat", code, "error", None, None
    )


@pytest.mark.parametrize(
    "failure, retried",
    (
        (TimeoutError("timed out"), True),
        (urllib.error.URLError(TimeoutError("timed out")), True),
        (http_error(429), True),
        (http_error(503), True),
        (http_error(400), False),
        (urllib.error.URLError(ConnectionRefusedError(111, "refused")), False),
    ),
)
def test_only_timeouts_and_http_429_5xx_are_retried(
    tmp_path, monkeypatch, failure, retried
):
    calls = []
    body = json.dumps(
        {
            "message": {
                "content": json.dumps(
                    {
                        "instructions": [
                            {
                                "element_index": 0,
                                "label": "Inbox",
                                "function": "",
                                "appearance": "",
                            }
                        ]
                    }
                )
            }
        }
    ).encode()

    def fake_urlopen(request, timeout):
        calls.append(request)
        if len(calls) <= (1 if retried else 99):
            raise failure
        return io.BytesIO(body)

    monkeypatch.setattr(write.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(write.time, "sleep", lambda seconds: None)
    client = write.OllamaClient("http://hosted.example", tmp_path / "cache")
    screen = fixture_inputs()[0][0]

    if retried:
        assert write.point_batch(client, "m", screen, "en")[(0, "label")] == "Inbox"
        assert len(calls) == 2
    else:
        with pytest.raises(write.OllamaError) as raised:
            write.point_batch(client, "m", screen, "en")
        assert not raised.value.retryable
        assert len(calls) == 1
