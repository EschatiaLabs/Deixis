"""Tests for games training set 2 (make_train2.py).

The artifact tests validate out-train2/ against the bench and the packed
reports; they skip when the data was not generated (fresh checkout). The
train/data.py and train/rewards.py imports come from test_make_train, which
stubs the packages the bench venv lacks.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import make_items
import make_train
import make_train2
import pytest
from test_make_train import fake_item, load_jsonl, train_data, train_rewards

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "out-train2"
HUB_DIR = OUT_DIR / "hub" / "data"
BENCH_DIR = BASE_DIR / "out"
TRAIN_DIR = BASE_DIR.parent.parent / "train"


# ---------------------------------------------------------------- unit tests

def test_seed_base_is_new():
    assert make_train2.TRAIN_SEED not in (make_items.SEED, make_train.TRAIN_SEED)


def test_totals_and_shares():
    per_game = sum(make_train2.PER_GAME.values())
    assert per_game == 6000 and 4 * per_game == 24000
    assert make_train2.PER_GAME["absent"] / per_game == pytest.approx(0.12, abs=0.005)
    assert make_train2.PER_GAME["box"] / per_game == pytest.approx(0.15, abs=0.005)


def test_template_id_finds_the_family_and_index():
    assert make_train2.template_id("fourrow", "en", "Play column 5", "click") == "fourrow.point_col.en.2"
    assert make_train2.template_id("sticks", "de", "Klick den ersten Stab in Reihe 2", "click") == "sticks.point_stick.de.0"
    assert make_train2.template_id("three", "en", "Select the empty top-left cell", "click") == "three.point_cell_empty.en.1"
    # A box record that names one element falls back to the point families.
    assert make_train2.template_id("fourrow", "en", "Play column 5", "box") == "fourrow.point_col.en.2"
    with pytest.raises(ValueError):
        make_train2.template_id("fourrow", "en", "Do something else", "click")


def test_gap_weight_ramp():
    assert make_train2.gap_weight(0.10) == 3.0
    assert make_train2.gap_weight(0.70) == 3.0
    assert make_train2.gap_weight(0.80) == pytest.approx(2.0)
    assert make_train2.gap_weight(0.90) == 1.0
    assert make_train2.gap_weight(1.00) == 1.0


BOTTOM_WORDING = {"en": "from the bottom", "tr": "alttan", "de": "von unten", "ja": "下から", "ko": "아래에서", "zh": "从下往上"}


def test_three_cell_names_are_row_major():
    cells = make_train2.instructions.CELLS
    assert cells["en"] == [
        "top-left", "top-middle", "top-right", "middle-left", "middle", "middle-right",
        "bottom-left", "bottom-middle", "bottom-right",
    ]
    # Position words every locale must carry at the row-major index: top row, centre, left column.
    top = {"en": "top", "tr": "üst", "de": "obere", "ja": "上", "ko": "위", "zh": "上"}
    bottom = {"en": "bottom", "tr": "alt", "de": "untere", "ja": "下", "ko": "아래", "zh": "下"}
    left = {"en": "left", "tr": "sol", "de": "linke", "ja": "左", "ko": "왼쪽", "zh": "左"}
    right = {"en": "right", "tr": "sağ", "de": "rechte", "ja": "右", "ko": "오른쪽", "zh": "右"}
    for lang in make_train2.LOCALES:
        names = cells[lang]
        assert len(names) == len(set(names)) == 9, lang
        assert "가울데" not in "".join(names)
        for index, name in enumerate(names):
            row, col = divmod(index, 3)
            assert (top[lang] in name) == (row == 0), (lang, name)
            assert (bottom[lang] in name) == (row == 2), (lang, name)
            assert (left[lang] in name) == (col == 0), (lang, name)
            assert (right[lang] in name) == (col == 2), (lang, name)


def test_every_fourrow_row_template_says_from_the_bottom():
    count = 0
    for by_lang in make_train2.instructions.TEMPLATES["fourrow"].values():
        for lang, templates in by_lang.items():
            for template in templates:
                if "{row}" in template or "{ord_row}" in template:
                    assert BOTTOM_WORDING[lang] in template, template
                    count += 1
    assert count == 37


def check_wording(items: list[dict], screens: dict[str, dict]) -> tuple[int, int]:
    """Cell names and row wording of generated items; returns how many of each were checked."""
    named = rows = 0
    for item in items:
        if item["task"] not in ("click", "box", "not_found"):
            continue
        try:
            _, fields = make_train2.match_template(item["app"], item["lang"], item["instruction"], item["task"])
        except ValueError:
            continue  # best-move play items carry no template fields
        if item["app"] == "three" and "cell" in fields and item["task"] != "not_found":
            index = make_train2.three_cell_index(screens[item["image"]], item["target"])
            assert fields["cell"] == make_train2.instructions.CELLS[item["lang"]][index], item["id"]
            named += 1
        if item["app"] == "fourrow" and "row" in fields:
            assert BOTTOM_WORDING[item["lang"]] in item["instruction"], item["id"]
            rows += 1
    return named, rows


def test_box_record_matches_the_synth_box_shape():
    record = make_train2.box_record(fake_item(task="box"))
    assert record["action"] == "box"
    assert record["bbox_xyxy"] == [10.0, 20.0, 50.0, 60.0]
    assert record["point"] is None
    assert train_rewards.target_geometry(record)["target_box"] is not None


def test_mix_files_load_with_the_brief_weights():
    assert train_data.load_mix(TRAIN_DIR / "mix.games-sft.yaml") == {
        "deixis_games2": 0.55,
        "deixis_games2_box": 0.12,
        "deixis_games2_neg": 0.10,
        "deixis_games": 0.08,
        "deixis_synth2": 0.10,
        "deixis_synth2_neg": 0.05,
    }
    assert train_data.load_mix(TRAIN_DIR / "mix.games2.yaml") == {
        "deixis_games2": 0.70,
        "deixis_games2_neg": 0.12,
        "deixis_synth2": 0.12,
        "deixis_synth2_neg": 0.06,
    }


# ------------------------------------------------------------ artifact tests

needs_data = pytest.mark.skipif(
    not (OUT_DIR / "items.jsonl").is_file() or not (BENCH_DIR / "screens.jsonl").is_file(),
    reason="out-train2/ or the bench is missing; run make_train2.py render first",
)
needs_pack = pytest.mark.skipif(
    not all((HUB_DIR / source / "_DONE").is_file() for source in make_train2.SOURCES.values()),
    reason="out-train2/hub is missing; run make_train2.py pack first",
)


@pytest.fixture(scope="module")
def items() -> list[dict]:
    return load_jsonl(OUT_DIR / "items.jsonl")


@needs_data
def test_no_training_position_matches_the_bench():
    bench = make_train.bench_position_keys(BENCH_DIR / "screens.jsonl")
    screens = load_jsonl(OUT_DIR / "screens.jsonl")
    overlaps = [s["screen_id"] for s in screens if make_train.canonical(s["position"]) in bench[s["game"]]]
    assert overlaps == []
    first = OUT_DIR.parent / "out-train" / "screens.jsonl"
    if first.is_file():  # the two training sets do not share an image name either
        assert not {s["image"] for s in screens} & {s["image"] for s in load_jsonl(first)}


@needs_data
def test_counts_and_spread(items):
    report = json.loads((OUT_DIR / "report.json").read_text())
    assert len(items) == report["items"] == 24000
    assert len({item["id"] for item in items}) == len(items)
    combos = Counter((item["app"], item["kind"], item["lang"], item["theme"], item["viewport"]) for item in items)
    for game in make_train2.GAMES:
        for kind in make_train2.KINDS:
            values = [n for (g, k, *_rest), n in combos.items() if g == game and k == kind]
            assert len(values) == 24 and max(values) - min(values) <= 1, (game, kind)
            assert sum(values) == make_train2.PER_GAME[kind] == report["counts"][game][kind]
            for locale in make_train2.LOCALES:
                count = sum(n for (g, k, lang, *_rest), n in combos.items() if (g, k, lang) == (game, kind, locale))
                assert count == report["counts"][game]["by_locale"][locale][kind]


@needs_data
def test_targets_lie_inside_the_image_and_wording_is_right(items):
    screens = {screen["image"]: screen for screen in load_jsonl(OUT_DIR / "screens.jsonl")}
    for item in items:
        if item["kind"] == "absent":
            assert item["target"] is None and item["task"] == "not_found"
            continue
        x1, y1, x2, y2 = item["target"]
        width, height = item["image_size"]
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, item["id"]
        assert item["task"] == ("click" if item["kind"] == "point" else "box")
    named, rows = check_wording(items, screens)
    assert named > 500 and rows > 3000
    # The named-cell records reach all nine cells now.
    cells = {
        make_train2.three_cell_index(screens[item["image"]], item["target"])
        for item in items
        if item["app"] == "three" and item["kind"] == "point" and "{cell}" in make_train2._template_text(item["template"])
    }
    assert cells == set(range(9))


@needs_data
def test_every_bench_template_is_in_the_training_set(items):
    trained = {item["template"] for item in items}
    bench = {
        make_train2.template_id(item["app"], item["lang"], item["instruction"], item["task"])
        for item in load_jsonl(BENCH_DIR / "items.jsonl")
    }
    assert len(bench) > 200
    assert sorted(bench - trained) == []


@needs_data
def test_low_templates_get_a_larger_share(items):
    weights = make_train2.load_weights(OUT_DIR.parent / "out-train" / "gaps.csv")
    counts = Counter(item["template"] for item in items if item["kind"] == "point")
    # Inside one family and locale the natural share is equal, so counts follow the weights.
    low = [counts[tid] for tid, w in weights.items() if tid.startswith("sticks.point_stick.") and w == 3.0]
    high = [counts[tid] for tid, w in weights.items() if tid.startswith("sticks.point_stick.") and w == 1.0]
    if low and high:
        assert sum(low) / len(low) > 2 * sum(high) / len(high)


@needs_data
@needs_pack
@pytest.mark.parametrize("kind", make_train2.KINDS)
def test_packed_shards_load_with_train_data(items, kind):
    source = make_train2.SOURCES[kind]
    source_dir = HUB_DIR / source
    report = json.loads((source_dir / "report.json").read_text())
    records = list(train_data.iter_records(sorted(source_dir.glob("train-*.parquet"))))
    expected = [item for item in items if item["kind"] == kind]
    assert len(records) == report["records"] == len(expected) == 4 * make_train2.PER_GAME[kind]
    assert report["by_app"] == dict(Counter(item["app"] for item in expected))
    assert report["by_lang"] == dict(Counter(item["lang"] for item in expected))
    assert {record["id"] for record in records} == {item["id"] for item in expected}
    store = train_data.ImageStore(sorted(source_dir.glob("images-*.parquet")))
    for record in records:
        assert record["source"] == source
        webp = store.get(record["image_sha"])
        assert webp[:4] == b"RIFF" and webp[8:12] == b"WEBP", record["id"]
        geometry = train_rewards.target_geometry(record)
        if kind == "absent":
            assert record["negative_kind"] == "absent" and train_data.is_negative(record)
            assert geometry is None
            continue
        assert record["negative_kind"] is None
        assert record["action"] == ("click" if kind == "point" else "box")
        assert geometry is not None and geometry["target_box"] is not None
        x1, y1, x2, y2 = record["bbox_xyxy"]
        width, height = record["image_wh"]
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, record["id"]
        if kind == "point":
            px, py = record["point"]
            assert x1 <= px <= x2 and y1 <= py <= y2, record["id"]
        else:
            assert record["point"] is None
    assert report["by_action"] == {"click" if kind != "box" else "box": len(records)}


needs_bench_v1 = pytest.mark.skipif(
    not (BENCH_DIR / "items.v1.jsonl").is_file(), reason="the relabelled bench (relabel.py bench) is missing"
)


@needs_bench_v1
@pytest.mark.parametrize("name", ["items", "items-play"])
def test_bench_relabel_changed_instruction_text_only(name):
    old = load_jsonl(BENCH_DIR / f"{name}.v1.jsonl")
    new = load_jsonl(BENCH_DIR / f"{name}.jsonl")
    assert len(old) == len(new)
    changed = 0
    for before, after in zip(old, new):
        differing = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
        assert differing in (set(), {"instruction", "id"}), before["id"]
        changed += bool(differing)
    assert len({item["id"] for item in new}) == len(new)
    report = json.loads((BENCH_DIR / "relabel-report.json").read_text())[f"{name}.jsonl"]
    assert report["changed"] == changed == len(report["old_id_of"])
    assert set(report["games"]) <= {"fourrow", "three"}


@needs_bench_v1
def test_bench_cell_names_and_row_wording():
    screens = {screen["image"]: screen for screen in load_jsonl(BENCH_DIR / "screens.jsonl")}
    named, rows = check_wording(load_jsonl(BENCH_DIR / "items.jsonl"), screens)
    assert named > 30 and rows > 250
