"""Tests for the games GRPO training data (make_train.py).

The artifact tests validate out-train/ against the bench screens and the
packed reports; they skip when the data was not generated (fresh checkout).
The packed shards load through train/data.py and train/rewards.py. Those
modules import torch, datasets, huggingface_hub and PIL at module level,
which the bench venv lacks; iter_records, ImageStore, load_mix and
target_geometry never call them, so a stub stands in when the real package
is not installed.
"""

from __future__ import annotations

import importlib
import json
import random
import sys
import types
from pathlib import Path

import make_items
import make_train
import pytest

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "out-train"
HUB_DIR = OUT_DIR / "hub" / "data"
BENCH_SCREENS = BASE_DIR / "out" / "screens.jsonl"
MIX_PATH = BASE_DIR.parent.parent / "train" / "mix.games.yaml"


def _stub_missing(name: str, **attributes) -> None:
    try:
        importlib.import_module(name)
    except ImportError:
        stub = types.ModuleType(name)
        for key, value in attributes.items():
            setattr(stub, key, value)
        sys.modules[name] = stub


_stub_missing("torch")
_stub_missing("datasets", Dataset=object)
_stub_missing("huggingface_hub", HfApi=object, hf_hub_download=None)
_stub_missing("PIL", Image=types.ModuleType("PIL.Image"))

import train.data as train_data
import train.rewards as train_rewards


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def fake_item(**overrides) -> dict:
    item = {
        "id": "abc123",
        "image": "screens/fourrow__en__desktop__light__t0.png",
        "image_size": [1280, 800],
        "instruction": "Play column 5",
        "task": "click",
        "target": [10, 20, 50, 60],
        "drag_start": None,
        "drag_end": None,
        "absent": False,
        "lang": "en",
        "app": "fourrow",
        "viewport": "desktop",
        "theme": "light",
    }
    item.update(overrides)
    return item


# ---------------------------------------------------------------- unit tests

def test_seed_base_differs_from_the_bench():
    assert make_train.TRAIN_SEED != make_items.SEED


def test_viewports_are_desktop_and_mobile():
    assert [viewport["name"] for viewport in make_train.VIEWPORTS] == ["desktop", "mobile"]
    desktop, mobile = make_train.VIEWPORTS
    assert (desktop["width"], desktop["height"]) == (1280, 800)
    assert (mobile["width"], mobile["height"], mobile["dpr"]) == (390, 844, 2)


def test_locales_are_the_six_bench_locales():
    assert make_train.LOCALES == ("en", "tr", "de", "ja", "ko", "zh")


def test_per_game_totals():
    assert make_train.POINT_PER_GAME + make_train.ABSENT_PER_GAME == 1200
    assert 4 * (make_train.POINT_PER_GAME + make_train.ABSENT_PER_GAME) == 4800
    share = make_train.POINT_PER_GAME / (make_train.POINT_PER_GAME + make_train.ABSENT_PER_GAME)
    assert share == pytest.approx(0.85, abs=0.01)


def test_canonical_key_is_order_independent():
    left = {"rows": [1, 3, 5, 7], "turn": 1, "moves": 2, "winner": 0}
    right = {"winner": 0, "moves": 2, "turn": 1, "rows": [1, 3, 5, 7]}
    assert make_train.canonical(left) == make_train.canonical(right)
    assert make_train.canonical(left) != make_train.canonical({**right, "turn": 2})


def test_bench_position_keys(tmp_path):
    position = {"rows": [1, 3, 5, 7], "turn": 1, "moves": 0, "winner": 0}
    path = tmp_path / "screens.jsonl"
    path.write_text(json.dumps({"game": "sticks", "position": position}) + "\n")
    keys = make_train.bench_position_keys(path)
    assert make_train.canonical(position) in keys["sticks"]
    assert keys["fourrow"] == set()


def test_combo_quotas_spread_evenly():
    quotas = make_items.combo_quotas(make_train.POINT_PER_GAME, 24, random.Random(1))
    assert sum(quotas) == make_train.POINT_PER_GAME
    assert max(quotas) - min(quotas) <= 1


def test_point_record_carries_box_and_centre():
    record = make_train.point_record(fake_item())
    assert record["bbox_xyxy"] == [10.0, 20.0, 50.0, 60.0]
    assert record["point"] == [30.0, 40.0]
    assert record["action"] == "click"
    assert record["app"] == "fourrow"
    assert record["platform"] == "web"
    assert record["lang"] == "en"
    geometry = train_rewards.target_geometry(record)
    assert geometry == {
        "target_box": [1000 * 10 / 1280, 1000 * 20 / 800, 1000 * 50 / 1280, 1000 * 60 / 800],
        "target_point": None,
    }


def test_negative_record_has_no_geometry():
    record = make_train.negative_record(fake_item(task="not_found", target=None, absent=True))
    assert make_train.NEGATIVE_KIND == "absent"
    assert record["negative_kind"] == "absent"
    assert record["bbox_xyxy"] is None
    assert record["point"] is None
    assert train_data.is_negative(record)
    assert train_rewards.target_geometry(record) is None


def test_mix_games_yaml_loads_with_the_brief_weights():
    mix = train_data.load_mix(MIX_PATH)
    assert mix == {
        "deixis_games": 0.70,
        "deixis_games_neg": 0.12,
        "deixis_synth2": 0.12,
        "deixis_synth2_neg": 0.06,
    }


# ------------------------------------------------------------ artifact tests

needs_data = pytest.mark.skipif(
    not (OUT_DIR / "items.jsonl").is_file() or not BENCH_SCREENS.is_file(),
    reason="out-train/ or the bench screens.jsonl is missing; run make_train.py render first",
)

needs_pack = pytest.mark.skipif(
    not (HUB_DIR / "deixis_games" / "report.json").is_file()
    or not (HUB_DIR / "deixis_games_neg" / "report.json").is_file(),
    reason="out-train/hub is missing; run make_train.py pack first",
)


def item_kind(item: dict) -> str:
    return "point" if item["task"] == "click" else "absent"


@needs_data
def test_no_training_position_matches_the_bench():
    bench = make_train.bench_position_keys(BENCH_SCREENS)
    overlaps = [
        screen["screen_id"]
        for screen in load_jsonl(OUT_DIR / "screens.jsonl")
        if make_train.canonical(screen["position"]) in bench[screen["game"]]
    ]
    assert overlaps == []


@needs_data
def test_items_spread_evenly_over_combos():
    counts: dict[tuple, int] = {}
    for item in load_jsonl(OUT_DIR / "items.jsonl"):
        key = (item["app"], item_kind(item), item["lang"], item["theme"], item["viewport"])
        counts[key] = counts.get(key, 0) + 1
    combos = len(make_train.LOCALES) * len(make_train.THEMES) * len(make_train.VIEWPORTS)
    for game in make_train.GAMES:
        for kind in ("point", "absent"):
            values = [n for (g, k, *_rest), n in counts.items() if g == game and k == kind]
            assert len(values) == combos, (game, kind)
            assert max(values) - min(values) <= 1, (game, kind)


@needs_data
@needs_pack
def test_counts_match_the_reports():
    report = json.loads((OUT_DIR / "report.json").read_text())
    items = load_jsonl(OUT_DIR / "items.jsonl")
    recomputed: dict[str, dict] = {
        game: {"point": 0, "absent": 0, "by_locale": {locale: {"point": 0, "absent": 0} for locale in make_train.LOCALES}}
        for game in make_train.GAMES
    }
    for item in items:
        kind = item_kind(item)
        recomputed[item["app"]][kind] += 1
        recomputed[item["app"]]["by_locale"][item["lang"]][kind] += 1
    assert recomputed == report["counts"]
    assert report["items"] == len(items)

    positive = json.loads((HUB_DIR / "deixis_games" / "report.json").read_text())
    negative = json.loads((HUB_DIR / "deixis_games_neg" / "report.json").read_text())
    point_total = sum(report["counts"][game]["point"] for game in make_train.GAMES)
    absent_total = sum(report["counts"][game]["absent"] for game in make_train.GAMES)
    assert positive["records"] == point_total
    assert negative["records"] == absent_total
    assert positive["by_app"] == {game: report["counts"][game]["point"] for game in make_train.GAMES}
    assert negative["by_app"] == {game: report["counts"][game]["absent"] for game in make_train.GAMES}
    for locale in make_train.LOCALES:
        assert positive["by_lang"][locale] == sum(
            report["counts"][game]["by_locale"][locale]["point"] for game in make_train.GAMES
        )
        assert negative["by_lang"][locale] == sum(
            report["counts"][game]["by_locale"][locale]["absent"] for game in make_train.GAMES
        )
    assert negative["by_negative_kind"] == {"absent": absent_total}
    assert positive["by_action"] == {"click": point_total}


@needs_pack
def test_packed_point_shards_load_with_train_data():
    source_dir = HUB_DIR / "deixis_games"
    records = list(train_data.iter_records(sorted(source_dir.glob("train-*.parquet"))))
    report = json.loads((source_dir / "report.json").read_text())
    assert len(records) == report["records"]
    store = train_data.ImageStore(sorted(source_dir.glob("images-*.parquet")))
    for record in records:
        assert record["negative_kind"] is None
        assert record["action"] == "click"
        geometry = train_rewards.target_geometry(record)
        assert geometry is not None and geometry["target_box"] is not None
        x1, y1, x2, y2 = record["bbox_xyxy"]
        px, py = record["point"]
        width, height = record["image_wh"]
        assert x1 <= px <= x2 and y1 <= py <= y2, record["id"]
        assert 0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height, record["id"]
        assert 0 <= px <= width and 0 <= py <= height, record["id"]
        webp = store.get(record["image_sha"])
        assert webp[:4] == b"RIFF" and webp[8:12] == b"WEBP", record["id"]


@needs_pack
def test_packed_negative_shards_load_with_train_data():
    source_dir = HUB_DIR / "deixis_games_neg"
    records = list(train_data.iter_records(sorted(source_dir.glob("train-*.parquet"))))
    report = json.loads((source_dir / "report.json").read_text())
    assert len(records) == report["records"]
    store = train_data.ImageStore(sorted(source_dir.glob("images-*.parquet")))
    for record in records:
        assert record["negative_kind"] == "absent"
        assert train_data.is_negative(record)
        assert train_rewards.target_geometry(record) is None
        assert store.get(record["image_sha"])[:4] == b"RIFF", record["id"]
