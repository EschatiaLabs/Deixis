"""The dxb2-baseline subset (build_subset.py) and subset_score.py rescoring."""

import json
from pathlib import Path

import build_subset
import subset_score
from eval_screenspot_pro import load_subset_ids

SUBSET_FILE = Path(__file__).parent / "subsets" / "dxb2-baseline.jsonl"


def write_items(path, items):
    path.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )
    return path


def tiny_source(tmp_path):
    items_all = []
    for lang in ("en", "de"):
        for task, count in (("click", 5), ("box", 4), ("drag", 3)):
            for index in range(count):
                items_all.append(
                    {"id": f"{lang}-{task}-{index}", "lang": lang, "task": task}
                )
    items_nf = [
        {"id": f"{lang}-nf-{index}", "lang": lang, "task": "not_found"}
        for lang in ("en", "de")
        for index in range(2)
    ]
    source = tmp_path / "out-v2"
    source.mkdir()
    write_items(source / "items-all.jsonl", items_all)
    write_items(source / "items-nf.jsonl", items_nf)
    return source


def test_build_subset_quotas_and_determinism(tmp_path):
    source = tiny_source(tmp_path)
    out = tmp_path / "subset.jsonl"
    assert build_subset.main([str(source), str(out)]) == 0
    ids = load_subset_ids(out)
    # Quotas exceed the tiny strata, so everything is taken: per lang 5+4+3+2.
    assert len(ids) == 2 * 14
    assert len(set(ids)) == len(ids)
    again = tmp_path / "again.jsonl"
    build_subset.main([str(source), str(again)])
    assert load_subset_ids(again) == ids


def test_build_subset_samples_with_the_seed(tmp_path, monkeypatch):
    items_all = [
        {"id": f"en-click-{index}", "lang": "en", "task": "click"} for index in range(150)
    ]
    ids = build_subset.build_subset(items_all, [])
    assert len(ids) == 100
    assert set(ids) <= {item["id"] for item in items_all}
    # A different seed picks a different sample.
    monkeypatch.setattr(build_subset, "SEED", 1)
    other = build_subset.build_subset(items_all, [])
    assert other != ids


def test_checked_in_subset_file_has_the_specified_quotas():
    ids = load_subset_ids(SUBSET_FILE)
    assert len(ids) == 1860
    assert len(set(ids)) == 1860
    # One {"id": ...} object per line, ids only.
    first = json.loads(SUBSET_FILE.read_text(encoding="utf-8").splitlines()[0])
    assert set(first.keys()) == {"id"}


def record(item_id, task="click", present=True, correct=True, lang="en"):
    return {
        "id": item_id,
        "task": task,
        "target_present": present,
        "correct": correct,
        "lang": lang,
        "raw_answer": '{"x": 1, "y": 2}',
    }


def test_subset_score_groups_and_missing(tmp_path, capsys):
    subset = tmp_path / "subset.jsonl"
    write_items(
        subset,
        [{"id": name} for name in ("c1", "c2", "b1", "d1", "nf1", "absent")],
    )
    records = [
        record("c1", correct=True),
        record("c2", correct=False),
        record("b1", task="box", correct=True),
        record("d1", task="drag", correct=False),
        record("nf1", present=False, correct=True),
        record("other", correct=True),  # not in the subset
    ]
    jsonl = tmp_path / "out.jsonl"
    write_items(jsonl, records)

    assert subset_score.main([str(jsonl), str(subset)]) == 0
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{"):])
    assert summary["item_count"] == 5
    assert summary["subset_size"] == 6
    assert summary["missing_ids"] == 1
    assert summary["accuracy"] == 0.5
    assert summary["groups"]["click"]["accuracy"] == 0.5
    assert summary["groups"]["box"]["accuracy"] == 1.0
    assert summary["groups"]["drag"]["accuracy"] == 0.0
    assert summary["groups"]["not_found"]["accuracy"] == 1.0
    line = out.splitlines()[0]
    assert line.startswith("DXB2-BASELINE items=5/6 accuracy=50.0%")
    assert "missing=1" in line


def test_subset_accuracy_includes_unanswered_items(tmp_path, capsys):
    subset = write_items(tmp_path / "subset.jsonl", [{"id": "a"}, {"id": "b"}])
    predictions = tmp_path / "predictions.jsonl"
    for found, accuracy in (([record("a")], 0.5), ([record("a"), record("b")], 1.0)):
        write_items(predictions, found)
        assert subset_score.main([str(predictions), str(subset)]) == 0
        line, json_output = capsys.readouterr().out.split("\n", 1)
        summary = json.loads(json_output)
        assert f"items={len(found)}/2 accuracy={accuracy:.1%}" in line
        assert f"missing={2 - len(found)}" in line
        assert summary["accuracy"] == accuracy
        assert summary["missing_ids"] == 2 - len(found)
        assert summary["groups"]["click"]["accuracy"] == 1.0
