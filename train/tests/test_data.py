"""Mix weights, held-out split by app, target filtering, drag records, negatives."""

from __future__ import annotations

import io
import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from train.data import (
    RECORD_COLUMNS,
    ImageStore,
    build_sft_dataset,
    filter_langs,
    has_target,
    iter_records,
    load_mix,
    mix_order,
    split_records,
)
from train.format import REFUSAL_LINE, build_answer
from train.sft import filter_langs_by_source


def record(source, app, rid, with_target=True):
    return {
        "id": rid,
        "source": source,
        "app": app,
        "bbox_xyxy": [0.0, 0.0, 10.0, 10.0] if with_target else None,
        "point": None,
    }


def test_load_mix(tmp_path):
    path = tmp_path / "mix.yaml"
    path.write_text("a: 1.0\nb: 2.5\nc: 0\n")
    assert load_mix(path) == {"a": 1.0, "b": 2.5}
    path.write_text("a: -1\n")
    with pytest.raises(ValueError):
        load_mix(path)
    path.write_text("{}\n")
    with pytest.raises(ValueError):
        load_mix(path)


def lang_record(rid, lang):
    row = record("s1", "app", rid)
    row["lang"] = lang
    return row


def test_filter_langs_empty_keeps_all():
    rows = [lang_record("a", "en"), lang_record("b", "ko"), record("s1", "app", "c")]
    assert filter_langs(rows, []) == rows


def test_filter_langs_en_keeps_missing_lang():
    rows = [
        lang_record("en", "en"),
        lang_record("none", None),
        lang_record("empty", ""),
        lang_record("ko", "ko"),
        record("s1", "app", "missing"),
    ]
    kept = filter_langs(rows, ["en"])
    assert [row["id"] for row in kept] == ["en", "none", "empty", "missing"]


def test_filter_langs_five_languages_drop_the_sixth():
    rows = [lang_record(code, code) for code in ("en", "tr", "de", "ja", "ko", "zh")]
    kept = filter_langs(rows, ["en", "tr", "de", "ja", "zh"])
    assert [row["id"] for row in kept] == ["en", "tr", "de", "ja", "zh"]


def test_filter_langs_case_insensitive():
    rows = [lang_record("a", "EN"), lang_record("b", "ko")]
    assert [row["id"] for row in filter_langs(rows, ["en"])] == ["a"]
    assert [row["id"] for row in filter_langs(rows, ["KO"])] == ["b"]


def test_filter_langs_by_source_drops_emptied_source(capsys):
    records_by_source = {
        "cagui": [lang_record("z1", "zh"), lang_record("z2", "zh")],
        "os_atlas": [lang_record("e1", "en"), record("os_atlas", "app", "e2")],
    }
    kept = filter_langs_by_source(records_by_source, "en")
    assert "cagui" not in kept
    assert [row["id"] for row in kept["os_atlas"]] == ["e1", "e2"]
    out = capsys.readouterr().out
    assert "LANGS cagui kept=0 of 2" in out
    assert "LANGS cagui dropped" in out
    assert "LANGS os_atlas kept=2 of 2" in out
    # Empty --langs keeps the dict untouched and prints nothing.
    assert filter_langs_by_source(records_by_source, "") is records_by_source
    assert capsys.readouterr().out == ""


def test_heldout_split_is_by_app_and_deterministic():
    records = {}
    for source in ("s1", "s2"):
        records[source] = [
            record(source, f"app{i % 5}", f"{source}-{i}") for i in range(40)
        ]
    train1, heldout1 = split_records(records, 0.5, seed=7)
    train2, heldout2 = split_records(records, 0.5, seed=7)
    assert train1 == train2 and heldout1 == heldout2
    assert heldout1  # with 10 apps at 0.5 some apps are held out

    side = {}
    for source, rows in train1.items():
        for row in rows:
            side[(row["source"], row["app"])] = "train"
    for row in heldout1:
        key = (row["source"], row["app"])
        assert side.get(key, "heldout") == "heldout"

    total = sum(len(rows) for rows in train1.values()) + len(heldout1)
    assert total == 80


def test_split_drops_targetless_and_caps():
    records = {"s1": [record("s1", "a", str(i)) for i in range(5)]}
    records["s1"].append(record("s1", "a", "drag", with_target=False))
    train, heldout = split_records(records, 0.0, seed=1, limit_per_source=3)
    assert len(train["s1"]) == 3
    assert not heldout
    assert all(has_target(row) for row in train["s1"])


def drag(source, rid):
    """A gui_drag-style record: action drag and two endpoints, no box or point."""
    return {
        **record(source, "gimp", rid, with_target=False),
        "action": "drag",
        "image_wh": [64, 64],
        "instruction": "Drag the slider",
        "drag_start": [1.0, 2.0],
        "drag_end": [30.0, 40.0],
    }


def test_drag_only_records_reach_train_and_mix_order():
    drag_row = drag("gui_drag", "d0")
    assert has_target(drag_row)
    assert json.loads(build_answer(drag_row)) == {
        "start": {"x": 16, "y": 31},
        "end": {"x": 469, "y": 625},
    }
    records = {"gui_drag": [drag("gui_drag", f"d{i}") for i in range(6)]}
    train, heldout = split_records(records, 0.0, seed=1)
    assert not heldout
    assert len(train["gui_drag"]) == 6
    order = mix_order(train, {"gui_drag": 1.0}, seed=3)
    assert sorted(row["id"] for row in order) == [f"d{i}" for i in range(6)]


def test_limit_per_source_keeps_all_locales():
    # deixis_synth record shards are ordered by locale and theme; a first-N
    # cap kept whole locales only. The limit must sample across all of them.
    records = {
        "deixis_synth": [
            record("deixis_synth", None, f"{locale}-{i}")
            for locale in ("en", "tr", "de")
            for i in range(20)
        ]
    }
    train, heldout = split_records(records, 0.0, seed=5, limit_per_source=9)
    kept = train["deixis_synth"]
    assert not heldout
    assert len(kept) == 9
    assert {row["id"].split("-")[0] for row in kept} == {"en", "tr", "de"}
    # Same seed, same sample.
    train2, _ = split_records(records, 0.0, seed=5, limit_per_source=9)
    assert [row["id"] for row in kept] == [row["id"] for row in train2["deixis_synth"]]


def test_heldout_falls_back_to_record_split_when_app_missing():
    # The first smoke run logged heldout=0: aria_ui, click_100k and agentnet
    # carry no app, so the by-app hash put every record on the train side.
    records = {
        source: [record(source, None, f"{source}-{i}") for i in range(400)]
        for source in ("aria_ui", "click_100k", "agentnet")
    }
    train1, heldout1 = split_records(records, 0.01, seed=42)
    _, heldout2 = split_records(records, 0.01, seed=42)
    assert [r["id"] for r in heldout1] == [r["id"] for r in heldout2]
    per_source = Counter(r["source"] for r in heldout1)
    assert set(per_source) == {"aria_ui", "click_100k", "agentnet"}
    total = sum(len(rows) for rows in train1.values()) + len(heldout1)
    assert total == 1200


def test_heldout_never_empty_when_a_source_has_records():
    # Three app-less records at 1% would usually hash to zero held-out rows.
    records = {"tiny": [record("tiny", None, f"t{i}") for i in range(3)]}
    train, heldout = split_records(records, 0.01, seed=1)
    assert len(heldout) >= 1
    assert len(train["tiny"]) + len(heldout) == 3
    _, heldout2 = split_records(records, 0.01, seed=1)
    assert [r["id"] for r in heldout] == [r["id"] for r in heldout2]

    # Same guarantee when every app of a source lands on the train side.
    records = {"s": [record("s", f"app{i}", f"r{i}") for i in range(5)]}
    train, heldout = split_records(records, 0.01, seed=3)
    assert len(heldout) >= 1
    assert len(train["s"]) + len(heldout) == 5


def test_mix_order_deterministic_and_complete():
    by_source = {
        "a": [record("a", "x", f"a{i}") for i in range(10)],
        "b": [record("b", "y", f"b{i}") for i in range(20)],
        "c": [record("c", "z", "c0")],
    }
    weights = {"a": 1.0, "b": 3.0, "c": 0.0}
    order1 = mix_order(by_source, weights, seed=11)
    order2 = mix_order(by_source, weights, seed=11)
    assert [r["id"] for r in order1] == [r["id"] for r in order2]
    ids = sorted(r["id"] for r in order1)
    assert ids == sorted([f"a{i}" for i in range(10)] + [f"b{i}" for i in range(20)])
    # b is 3x heavier, so it should supply most of the first 12 draws.
    assert sum(1 for r in order1[:12] if r["source"] == "b") >= 6


def negative(source, rid):
    """A data/negatives record as train/data.py reads it: no geometry, negative_kind set."""
    return {
        **record(source, "gimp", rid, with_target=False),
        "image_sha": "sha9",
        "image_wh": [64, 64],
        "instruction": "Click Save",
        "negative_kind": "erased",
        "source_record_id": f"{rid}-origin",
    }


def test_negatives_are_targets_and_take_part_in_the_mix():
    assert has_target(negative("negatives", "n1"))
    assert not has_target(record("src", "app", "drag", with_target=False))
    train, _ = split_records(
        {"os_atlas": [record("os_atlas", "gimp", "p1")], "negatives": [negative("negatives", "n1")]}, 0.0, seed=1
    )
    assert len(train["negatives"]) == 1
    weights = {"os_atlas": 1.0, "negatives": 0.05}
    order = mix_order(train, weights, seed=3)
    assert sorted(row["id"] for row in order) == ["n1", "p1"]


def test_iter_records_reads_negative_kind_only_where_present(tmp_path):
    row = {name: "x" for name in RECORD_COLUMNS}
    pq.write_table(pa.Table.from_pylist([row]), tmp_path / "positive.parquet")
    pq.write_table(
        pa.Table.from_pylist([{**row, "negative_kind": "erased"}]), tmp_path / "negatives.parquet"
    )
    rows = list(iter_records([tmp_path / "positive.parquet", tmp_path / "negatives.parquet"]))
    assert [r["negative_kind"] for r in rows] == [None, "erased"]
    # One key set for every row, as datasets.Dataset.from_list needs.
    assert len({frozenset(r) for r in rows}) == 1


def test_negative_records_build_not_found_examples(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buffer, format="WEBP")
    pq.write_table(
        pa.table({"image_sha": ["sha9"], "image": [buffer.getvalue()]}), tmp_path / "images-00000.parquet"
    )
    stores = {"negatives": ImageStore([tmp_path / "images-00000.parquet"])}
    for mode in ("plain", "refusal"):
        example = build_sft_dataset([negative("negatives", "n1")], stores, prompt_mode=mode)[0]
        # The answer follows the record, the prompt follows the mode.
        assert example["completion"] == [{"role": "assistant", "content": '{"not_found": true}'}]
        assert (REFUSAL_LINE in example["prompt"][0]["content"][1]["text"]) == (mode == "refusal")
    plain = build_sft_dataset([negative("negatives", "n1")], stores)[0]
    assert plain["prompt"] == build_sft_dataset([negative("negatives", "n1")], stores, prompt_mode="plain")[0]["prompt"]
