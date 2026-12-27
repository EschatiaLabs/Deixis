"""Unit tests for bench/score.py with tiny fixed items and predictions."""

from __future__ import annotations

import json

import score

IMAGE = [1000, 1000]
BOX = [100, 100, 200, 200]
OTHER_BOX = [300, 300, 400, 400]


def click_item(item_id="c1", **overrides):
    item = {
        "id": item_id,
        "track": "click",
        "app": "email",
        "locale": "en",
        "viewport": "desktop",
        "theme": "light",
        "image_size": IMAGE,
        "bbox": BOX,
    }
    item.update(overrides)
    return item


def pair_items(pair_id="p1", **overrides):
    base = {
        "track": "pair",
        "pair_id": pair_id,
        "app": "shop",
        "locale": "en",
        "viewport": "desktop",
        "theme": "light",
        "image_size": IMAGE,
    }
    base.update(overrides)
    return [
        {**base, "id": f"{pair_id}__base", "present": True, "bbox": BOX},
        {**base, "id": f"{pair_id}__removed", "present": False},
        {**base, "id": f"{pair_id}__hidden", "present": False},
    ]


def which_item(item_id="w1", **overrides):
    item = {
        "id": item_id,
        "track": "which_one",
        "app": "editor",
        "locale": "en",
        "viewport": "desktop",
        "theme": "light",
        "image_size": IMAGE,
        "bbox": BOX,
        "members": [BOX, OTHER_BOX],
    }
    item.update(overrides)
    return item


def pred(item_id, point=None, raw=None, **extra):
    row = {
        "id": item_id,
        "raw_answer": raw,
        "prediction_normalized": list(point) if point is not None else None,
        "correct": False,
    }
    row.update(extra)
    return row


def refusal(item_id):
    return pred(item_id, raw='{"not_found": true}')


def run(items, preds):
    return score.score(items, {str(p["id"]): p for p in preds})


def test_click_hit():
    report = run([click_item()], [pred("c1", point=(150, 150))])
    block = report["click"]["overall"]
    assert block["correct"] == 1
    assert block["item_count"] == 1
    assert block["accuracy"] == 1.0
    assert block["false_refusals"] == 0
    assert block["missing"] == 0


def test_click_miss():
    report = run([click_item()], [pred("c1", point=(500, 500))])
    assert report["click"]["overall"]["correct"] == 0


def test_click_box_edge_is_a_hit():
    report = run([click_item()], [pred("c1", point=(100, 100))])
    assert report["click"]["overall"]["correct"] == 1


def test_click_not_found_is_false_refusal():
    report = run([click_item()], [refusal("c1")])
    block = report["click"]["overall"]
    assert block["correct"] == 0
    assert block["false_refusals"] == 1
    assert block["false_refusal_rate"] == 1.0


def test_not_found_field_is_a_refusal():
    report = run([click_item()], [pred("c1", not_found=True)])
    assert report["click"]["overall"]["false_refusals"] == 1


def test_click_unparseable():
    report = run([click_item()], [pred("c1", raw="no idea")])
    block = report["click"]["overall"]
    assert block["correct"] == 0
    assert block["unparseable"] == 1
    assert block["false_refusals"] == 0


def test_missing_prediction_counts_wrong():
    report = run([click_item()], [])
    block = report["click"]["overall"]
    assert block["correct"] == 0
    assert block["missing"] == 1
    assert report["missing"] == 1


def test_producer_correct_field_is_ignored():
    row = pred("c1", point=(500, 500))
    row["correct"] = True
    report = run([click_item()], [row])
    assert report["click"]["overall"]["correct"] == 0


def test_point_parsed_from_raw_answer():
    report = run([click_item()], [pred("c1", raw='{"x": 150, "y": 150}')])
    assert report["click"]["overall"]["correct"] == 1


def test_pair_all_copies_correct():
    preds = [
        pred("p1__base", point=(150, 150)),
        refusal("p1__removed"),
        refusal("p1__hidden"),
    ]
    block = run(pair_items(), preds)["pair"]["overall"]
    assert block["present"]["correct"] == 1
    assert block["absent"]["correct"] == 2
    assert block["pair"]["correct"] == 1
    assert block["pair"]["pair_count"] == 1
    assert block["pair"]["accuracy"] == 1.0


def test_pair_point_on_erased_copy_is_wrong():
    preds = [
        pred("p1__base", point=(150, 150)),
        pred("p1__removed", point=(150, 150)),
        refusal("p1__hidden"),
    ]
    block = run(pair_items(), preds)["pair"]["overall"]
    assert block["absent"]["correct"] == 1
    assert block["absent"]["item_count"] == 2
    assert block["pair"]["correct"] == 0


def test_pair_false_refusal_on_base_loses_pair():
    preds = [refusal("p1__base"), refusal("p1__removed"), refusal("p1__hidden")]
    block = run(pair_items(), preds)["pair"]["overall"]
    assert block["present"]["correct"] == 0
    assert block["present"]["false_refusals"] == 1
    assert block["absent"]["correct"] == 2
    assert block["pair"]["correct"] == 0


def test_pair_missing_copy_loses_pair():
    preds = [pred("p1__base", point=(150, 150)), refusal("p1__removed")]
    block = run(pair_items(), preds)["pair"]["overall"]
    assert block["absent"]["missing"] == 1
    assert block["pair"]["missing"] == 1
    assert block["pair"]["correct"] == 0


def test_which_one_hit_on_named_member():
    report = run([which_item()], [pred("w1", point=(150, 150))])
    assert report["which_one"]["overall"]["correct"] == 1


def test_which_one_other_member_counts_wrong():
    report = run([which_item()], [pred("w1", point=(350, 350))])
    assert report["which_one"]["overall"]["correct"] == 0


def test_splits_by_locale_app_viewport_theme():
    items = [
        click_item("c1", locale="en", app="email", viewport="desktop", theme="light"),
        click_item("c2", locale="tr", app="shop", viewport="mobile", theme="dark"),
    ]
    preds = [pred("c1", point=(150, 150)), pred("c2", point=(500, 500))]
    block = run(items, preds)["click"]
    assert block["overall"]["accuracy"] == 0.5
    assert block["by_locale"]["en"]["correct"] == 1
    assert block["by_locale"]["tr"]["correct"] == 0
    assert block["by_app"]["email"]["accuracy"] == 1.0
    assert block["by_app"]["shop"]["accuracy"] == 0.0
    assert block["by_viewport"]["mobile"]["correct"] == 0
    assert block["by_viewport"]["desktop"]["correct"] == 1
    assert block["by_theme"]["dark"]["correct"] == 0
    assert block["by_theme"]["light"]["correct"] == 1


def test_pair_splits_group_pairs_within_a_split():
    items = pair_items("p1", locale="de", app="calendar")
    items += pair_items("p2", locale="en")
    preds = [
        pred("p1__base", point=(150, 150)),
        refusal("p1__removed"),
        refusal("p1__hidden"),
        pred("p2__base", point=(150, 150)),
        pred("p2__removed", point=(1, 1)),
        refusal("p2__hidden"),
    ]
    block = run(items, preds)["pair"]
    assert block["by_locale"]["de"]["pair"]["correct"] == 1
    assert block["by_locale"]["en"]["pair"]["correct"] == 0
    assert block["overall"]["pair"]["accuracy"] == 0.5


def test_tracks_without_items_report_zero():
    report = run([click_item()], [pred("c1", point=(150, 150))])
    assert report["pair"]["overall"]["pair"]["pair_count"] == 0
    assert report["pair"]["overall"]["pair"]["accuracy"] is None
    assert report["which_one"]["overall"]["item_count"] == 0
    assert report["missing"] == 0

def test_main_writes_score_json(tmp_path):
    items = [click_item(), *pair_items(), which_item()]
    preds = [
        pred("c1", point=(150, 150)),
        pred("p1__base", point=(150, 150)),
        refusal("p1__removed"),
        refusal("p1__hidden"),
        pred("w1", point=(350, 350)),
    ]
    items_path = tmp_path / "items.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    out_path = tmp_path / "nested" / "reports" / "score.json"
    items_path.write_text("".join(json.dumps(item) + "\n" for item in items))
    pred_path.write_text("".join(json.dumps(row) + "\n" for row in preds))
    argv = ["--items", str(items_path), "--pred", str(pred_path), "--out", str(out_path)]
    assert score.main(argv) == 0
    report = json.loads(out_path.read_text())
    assert report["click"]["overall"]["correct"] == 1
    assert report["pair"]["overall"]["pair"]["correct"] == 1
    assert report["which_one"]["overall"]["correct"] == 0
    assert report["missing"] == 0


def test_main_rejects_duplicate_prediction_ids(tmp_path, capsys):
    items = [click_item("c1")]
    preds = [pred("c1", point=(150, 150)), pred("c1", point=(500, 500))]
    items_path = tmp_path / "items.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    out_path = tmp_path / "score.json"
    items_path.write_text("".join(json.dumps(item) + "\n" for item in items))
    pred_path.write_text("".join(json.dumps(row) + "\n" for row in preds))
    argv = ["--items", str(items_path), "--pred", str(pred_path), "--out", str(out_path)]
    assert score.main(argv) == 1
    captured = capsys.readouterr()
    assert "c1" in captured.err
    assert str(pred_path) in captured.err
    assert not out_path.exists()
