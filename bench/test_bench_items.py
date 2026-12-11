"""bench_items.py: the DeixisBench item files; pack_hub.py: the source names."""

import io
import json
import random

import bench_items
import pytest
import render


def item(item_id, task="click", image="screens/a.png"):
    row = {
        "id": item_id,
        "image": image,
        "image_size": [1280, 800],
        "instruction": "Инструкция",
        "task": task,
        "target": [1, 1, 2, 2] if task != "not_found" else None,
        "drag_start": None,
        "drag_end": None,
        "absent": task == "not_found",
        "lang": "ru",
        "app": "editor",
        "viewport": "desktop",
        "theme": "light",
    }
    return row


def write_run(root, name, items):
    render.write_jsonl(root / name / "test" / "items.jsonl", items)


def read_lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_item_files_follow_the_v2_recipe(tmp_path):
    """items-all.jsonl is every run's test items in run order with the image
    path prefixed by the run; items-nf.jsonl keeps the first half of each run's
    not_found items after one seeded shuffle over the items sorted by id."""
    # The dark run lists its six not_found items as f, e, d, c, b, a: sorted by id they are a to f.
    dark = [item(f"{letter}dark", "not_found") for letter in "fedcba"]
    dark += [item(f"dark-box-{k}", "box") for k in (1, 2)]
    light = [item(f"{k}light", "not_found", "screens/b.png") for k in range(5)]
    write_run(tmp_path, "ru-light", light)
    write_run(tmp_path, "ru-dark", dark)

    assert bench_items.main(["--root", str(tmp_path)]) == 0

    lines = read_lines(tmp_path / "items-all.jsonl")
    everything = [json.loads(line) for line in lines]
    assert [row["image"] for row in everything[:2]] == ["ru-dark/screens/a.png"] * 2
    assert everything[7]["task"] == "box" and everything[8]["id"] == "0light"
    assert [row["image"] for row in everything[8:]] == ["ru-light/screens/b.png"] * 5
    assert set(everything[0]) == set(item("x")) and everything[0]["instruction"] == "Инструкция"
    assert '"Инструкция"' in lines[0], "items are written with their characters, not escaped"

    nf_lines = read_lines(tmp_path / "items-nf.jsonl")
    found = [json.loads(line) for line in nf_lines]
    assert len(found) == 3 + 2 and all(row["task"] == "not_found" and row["absent"] for row in found)
    # Every not_found line is the item's own line of items-all.jsonl.
    by_id = {json.loads(line)["id"]: line for line in lines}
    assert all(line == by_id[json.loads(line)["id"]] for line in nf_lines)

    # One run alone gets the documented pick: sort by id, shuffle with seed 7, keep the first half.
    alone = tmp_path / "alone"
    write_run(alone, "ru-dark", dark)
    picked = [row["id"] for row in bench_items.not_found_items(bench_items.run_dirs(alone))]
    order = list(range(6))
    random.Random(7).shuffle(order)
    assert picked == [f"{"abcdef"[index]}dark" for index in order[:3]]
    # The same shuffle stream runs on into the next run, so the first run's picks do not move.
    assert [row["id"] for row in found[:3]] == picked
    assert {row["id"] for row in found[3:]} < {row["id"] for row in light}


def test_item_files_need_a_run(tmp_path):
    with pytest.raises(RuntimeError):
        bench_items.run_dirs(tmp_path)


def test_pack_names_the_pair_of_sources(tmp_path):
    """pack_hub packs <source> and <source>_neg and stamps both on the records."""
    pytest.importorskip("PIL", reason="pack_hub needs Pillow, which the bench venv lacks")
    pytest.importorskip("imagehash", reason="pack_hub needs data/normalizer, which the bench venv lacks")
    import pack_hub
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from data.hf_job import IMAGE_SCHEMA, SCHEMA

    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 30, 30)).save(buffer, "PNG")
    record = {
        "id": "r-click",
        "source": "deixis_synth",
        "image_ref": "screens/a.png",
        "image_sha": None,
        "image_wh": [64, 48],
        "instruction": "Нажмите «Корзина (2)»",
        "bbox_xyxy": [8.0, 8.0, 24.0, 20.0],
        "point": None,
        "drag_start": None,
        "drag_end": None,
        "action": "click",
        "app": "email",
        "platform": "web",
        "lang": "ru",
    }
    negative = {**record, "id": "n-hidden", "bbox_xyxy": None, "negative_kind": "hidden"}
    train = tmp_path / "synth" / "ru-light" / "train"
    train.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{**record, "image_sha": "a" * 64}], schema=SCHEMA), train / "records-00000.parquet")
    pq.write_table(
        pa.Table.from_pylist([{**negative, "image_sha": "a" * 64}], schema=pack_hub.NEGATIVE_SCHEMA),
        train / "negatives-00000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"image_sha": "a" * 64, "image": buffer.getvalue()}], schema=IMAGE_SCHEMA),
        train / "images-00000.parquet",
    )

    reports = pack_hub.pack(
        tmp_path / "synth", tmp_path / "ru", image_shard_bytes=1, shard_size=10, workers=1, source="deixis_synth2_ru"
    )
    assert set(reports) == {"deixis_synth2_ru", "deixis_synth2_ru_neg"}
    for name in reports:
        folder = tmp_path / "ru" / "data" / name
        assert (folder / "_DONE").is_file()
        assert json.loads((folder / "report.json").read_text())["source"] == name
        table = pq.read_table(folder / "train-00000.parquet")
        assert set(table["source"].to_pylist()) == {name}
        assert set(table["lang"].to_pylist()) == {"ru"}
    assert reports["deixis_synth2_ru"]["by_action"] == {"click": 1}
    assert reports["deixis_synth2_ru_neg"]["by_negative_kind"] == {"hidden": 1}

    default = pack_hub.pack(tmp_path / "synth", tmp_path / "default", workers=1)
    assert set(default) == {"deixis_synth", "deixis_synth_neg"}
