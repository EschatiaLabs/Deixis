from __future__ import annotations

import io
import json
import random
import statistics
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from data import negatives
from data.hf_job import IMAGE_SCHEMA, SCHEMA
from data.negatives import (
    ERASED,
    RING,
    SWAPPED,
    box_pixels,
    erase_box,
    run,
    select_negatives,
    touches_border,
)

SIZE = (80, 60)
INSIDE = [10.0, 10.0, 20.0, 20.0]


def record(rid, sha, instruction, box, action="click"):
    return {
        "id": rid,
        "source": "demo",
        "image_ref": f"hf://datasets/demo@rev/{sha}.png",
        "image_sha": sha,
        "image_wh": list(SIZE),
        "instruction": instruction,
        "bbox_xyxy": box,
        "point": None if box else [5.0, 6.0],
        "drag_start": None,
        "drag_end": None,
        "action": action,
        "app": None,
        "platform": "linux",
        "lang": "en",
    }


def noisy_screen(seed: int) -> bytes:
    rng = random.Random(seed)
    image = Image.new("RGB", SIZE)
    image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(SIZE[0] * SIZE[1])])
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", quality=90)
    return buffer.getvalue()


def demo_records():
    """Four screenshots: a clean box, a large box, a border box, a point; two elements with one
    instruction text; and two more screens that give swapped instructions."""
    return [
        record("r0", "s0", "open the menu", INSIDE),
        record("r1", "s0", "the huge panel", [5.0, 5.0, 60.0, 50.0]),
        record("r2", "s0", "the border button", [0.0, 30.0, 8.0, 40.0]),
        record("r3", "s0", "the point", None),
        record("r4", "s1", "close the window", [30.0, 5.0, 45.0, 15.0]),
        record("r5", "s1", "close the window", [30.0, 20.0, 45.0, 30.0]),
        record("r6", "s2", "open the menu", [5.0, 5.0, 15.0, 15.0]),
        record("r7", "s3", "save the file", [20.0, 20.0, 30.0, 30.0]),
    ]


def write_demo(directory: Path) -> dict:
    directory.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(demo_records(), schema=SCHEMA), directory / "train-00000.parquet", compression="zstd"
    )
    images = [{"image_sha": f"s{index}", "image": noisy_screen(index)} for index in range(4)]
    pq.write_table(pa.Table.from_pylist(images, schema=IMAGE_SCHEMA), directory / "images-00000.parquet", compression="zstd")
    return {row["image_sha"]: row["image"] for row in images}


def fetch_local(dataset: Path):
    def fetch(repo_id, source, cache_dir):
        return [dataset / "train-00000.parquet"], [dataset / "images-00000.parquet"], "deadbeef"

    return fetch


def read_output(work_dir: Path) -> tuple[list[dict], dict[str, bytes]]:
    output = work_dir / "output" / "negatives"
    rows = pq.read_table(next(output.glob("train-*.parquet"))).to_pylist()
    images = dict(
        zip(
            pq.read_table(next(output.glob("images-*.parquet"))).column("image_sha").to_pylist(),
            pq.read_table(next(output.glob("images-*.parquet"))).column("image").to_pylist(),
        )
    )
    return rows, images


def outside_unchanged(before: Image.Image, after: Image.Image, box) -> None:
    left, top, right, bottom = box_pixels(box)
    old, new = before.load(), after.load()
    for y in range(SIZE[1]):
        for x in range(SIZE[0]):
            if not (left <= x < right and top <= y < bottom):
                assert new[x, y] == old[x, y], (x, y)


def test_erase_box_changes_only_the_box_and_leaves_a_flat_fill():
    before = Image.open(io.BytesIO(noisy_screen(1))).convert("RGB")
    after = erase_box(before.copy(), INSIDE)
    left, top, right, bottom = box_pixels(INSIDE)
    outside_unchanged(before, after, INSIDE)
    # Inside: every pixel is the median colour of the 6 px ring, so only the box and
    # its ring can differ from the screenshot, and the target pixels are gone.
    ring = []
    for y in range(max(0, top - RING), min(SIZE[1], bottom + RING)):
        for x in range(max(0, left - RING), min(SIZE[0], right + RING)):
            if not (left <= x < right and top <= y < bottom):
                ring.append(before.getpixel((x, y)))
    fill = tuple(round(statistics.median(pixel[c] for pixel in ring)) for c in range(3))
    centre = after.getpixel(((left + right) // 2, (top + bottom) // 2))
    assert all(abs(centre[c] - fill[c]) <= 2 for c in range(3))
    assert centre != before.getpixel(((left + right) // 2, (top + bottom) // 2))


def test_erase_box_blurs_the_edge_so_no_hard_rectangle_remains():
    # The left strip of the ring is red; the rest of the ring is grey, so the fill is
    # grey and the box meets red pixels along its left edge.
    grey, red, target = (90, 90, 90), (200, 60, 60), (250, 250, 0)
    box = [20.0, 20.0, 40.0, 40.0]
    before = Image.new("RGB", SIZE, grey)
    for y in range(14, 46):
        for x in range(14, 20):
            before.putpixel((x, y), red)
    before.paste(target, (20, 20, 40, 40))
    after = erase_box(before.copy(), box)
    outside_unchanged(before, after, box)
    row = [after.getpixel((x, 30))[0] for x in range(19, 40)]
    # The target is gone: the fill is the grey ring median.
    assert row[11] == grey[0]
    # A flat fill would jump from 200 to 90 in one pixel. The blur cuts that step and
    # ramps to the fill over the next pixels, so the rectangle has no hard edge.
    jump = red[0] - grey[0]
    assert 0.3 * jump < row[0] - row[1] < 0.7 * jump
    assert row[:10] == sorted(row[:10], reverse=True)


def test_touches_border():
    assert not touches_border(INSIDE, SIZE)
    assert touches_border([0.0, 10.0, 20.0, 20.0], SIZE)
    assert touches_border([10.0, 10.0, 80.0, 20.0], SIZE)
    assert touches_border([10.0, 10.0, 20.0, 60.0], SIZE)


def test_selection_skips_large_border_and_shared_instructions():
    tasks, _, stats = select_negatives(demo_records(), per_source=100, seed=0, source="demo")
    erased = sorted(task["record"]["id"] for task in tasks if task["kind"] == ERASED)
    assert erased == ["r0", "r6", "r7"]
    assert stats == Counter({"shared_instruction": 2, "large_box": 1, "border_box": 1, "no_box": 1, "no_donor": 1})


def test_swapped_instructions_never_match_an_element_on_the_target_screen():
    records = demo_records()
    for seed in (0, 1, 2):
        tasks, screens, _ = select_negatives(records, per_source=100, seed=seed, source="demo")
        swapped = [task for task in tasks if task["kind"] == SWAPPED]
        assert len(swapped) == 6
        seen = set()
        for task in swapped:
            screen, donor = task["record"], task["donor"]
            assert donor["image_sha"] != screen["image_sha"]
            texts = {other["instruction"] for other in screens[screen["image_sha"]]}
            assert donor["instruction"] not in texts
            assert (screen["image_sha"], donor["instruction"]) not in seen
            seen.add((screen["image_sha"], donor["instruction"]))


def test_run_writes_the_source_layout_and_is_deterministic(tmp_path):
    images = write_demo(tmp_path / "dataset")
    first, second, other = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    report = run("demo/repo", ["demo"], 8, first, seed=0, samples=0, fetch=fetch_local(tmp_path / "dataset"))
    run("demo/repo", ["demo"], 8, second, seed=0, samples=0, fetch=fetch_local(tmp_path / "dataset"))
    run("demo/repo", ["demo"], 8, other, seed=1, samples=0, fetch=fetch_local(tmp_path / "dataset"))
    rows, stored = read_output(first)
    assert (rows, stored) == read_output(second)
    assert read_output(other)[0] != rows

    output = first / "output" / "negatives"
    assert pq.read_schema(next(output.glob("train-*.parquet"))).names == SCHEMA.names + [
        "negative_kind",
        "source_record_id",
    ]
    assert (output / "_DONE").is_file()
    assert json.loads((output / "report.json").read_text()) == report
    assert (report["sources"]["demo"]["erased"], report["sources"]["demo"]["swapped"]) == (3, 4)

    assert Counter(row["negative_kind"] for row in rows) == {ERASED: 3, SWAPPED: 4}
    assert len({row["id"] for row in rows}) == len(rows)
    by_id = {record["id"]: record for record in demo_records()}
    for row in rows:
        assert row["source"] == "negatives"
        assert (row["bbox_xyxy"], row["point"], row["drag_start"], row["drag_end"]) == (None, None, None, None)
        assert row["image_wh"] == list(SIZE)
        assert row["image_sha"] in stored
        with Image.open(io.BytesIO(stored[row["image_sha"]])) as image:
            assert image.size == SIZE
        origin = by_id[row["source_record_id"]]
        assert row["instruction"] == origin["instruction"]
        screen = row["image_ref"].rsplit("/", 1)[-1].removesuffix(".png")
        if row["negative_kind"] == ERASED:
            # Same screenshot with the box gone, same instruction as the erased record.
            assert row["source_record_id"] in {"r0", "r6", "r7"}
            assert screen == origin["image_sha"]
            assert stored[row["image_sha"]] != images[screen]
        else:
            # Original screenshot bytes, with an instruction from another screenshot.
            assert screen != origin["image_sha"]
            assert stored[row["image_sha"]] == images[screen]


def test_run_with_a_pool_and_sample_images_matches_the_serial_run(tmp_path, capsys):
    write_demo(tmp_path / "dataset")
    serial = tmp_path / "serial"
    run("demo/repo", ["demo"], 8, serial, seed=0, samples=0, fetch=fetch_local(tmp_path / "dataset"))
    pooled = tmp_path / "pooled"
    run(
        "demo/repo",
        ["demo"],
        8,
        pooled,
        seed=0,
        samples=4,
        sample_dir=tmp_path / "samples",
        workers=2,
        fetch=fetch_local(tmp_path / "dataset"),
    )
    assert read_output(serial) == read_output(pooled)
    files = sorted(path.name for path in (tmp_path / "samples").glob("*.png"))
    index = json.loads((tmp_path / "samples" / "samples.json").read_text())
    assert [entry["file"] for entry in index] == files
    assert Counter(entry["kind"] for entry in index) == {ERASED: 2, SWAPPED: 2}
    for entry in index:
        with Image.open(tmp_path / "samples" / entry["file"]) as image:
            assert image.width > 0

    run("demo/repo", ["demo"], 8, serial, seed=0, samples=0, fetch=fetch_local(tmp_path / "dataset"))
    assert "SKIP negatives" in capsys.readouterr().out


def test_fetch_source_downloads_only_finished_sources(tmp_path, monkeypatch):
    files = ["data/demo/_DONE", "data/demo/train-00000.parquet", "data/demo/images-00000.parquet", "data/other/_DONE"]

    class FakeApi:
        def dataset_info(self, repo_id):
            return type("Info", (), {"sha": "cafe"})()

        def list_repo_files(self, repo_id, repo_type, revision):
            assert revision == "cafe"
            return files

    downloaded = {}
    monkeypatch.setattr(negatives, "HfApi", FakeApi)
    monkeypatch.setattr(negatives, "download_paths", lambda repo, revision, paths, local: downloaded.update(dict.fromkeys(paths)))
    records, images, revision = negatives.fetch_source("demo/repo", "demo", tmp_path)
    assert (records, images, revision) == (
        [tmp_path / "demo" / "data/demo/train-00000.parquet"],
        [tmp_path / "demo" / "data/demo/images-00000.parquet"],
        "cafe",
    )
    assert sorted(downloaded) == ["data/demo/images-00000.parquet", "data/demo/train-00000.parquet"]

    files.remove("data/demo/_DONE")
    with pytest.raises(RuntimeError, match="not finished"):
        negatives.fetch_source("demo/repo", "demo", tmp_path)
