from __future__ import annotations

import json
import zipfile
from collections import Counter
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
import yaml
from huggingface_hub.errors import LocalEntryNotFoundError
from PIL import Image

from data import downloader
from data.adapters.base import Context
from data.decontam import EXCLUDED_BENCHMARKS, build_hashes, decontaminate
from data.dedupe import deduplicate
from data.downloader import (
    UNIT_MARGIN,
    _join_split_files,
    call_with_rate_limit_retry,
    download_entry,
    download_paths,
    extract_archives,
    select_units,
)
from data.filter import filter_records
from data.hf_job import SCHEMA, write_shards
from data.image_cap import ImageCap


def item(source: str, image_ref: str, phash: str, box=None):
    return {
        "id": f"{source}:{image_ref}",
        "source": source,
        "image_ref": image_ref,
        "image_wh": [100, 100],
        "instruction": "Click",
        "bbox_xyxy": box,
        "point": [10.0, 10.0] if box is None else None,
        "drag_start": None,
        "drag_end": None,
        "action": "click",
        "app": None,
        "platform": "desktop",
        "lang": "en",
        "_phash": phash,
    }


def test_manifest_sources_and_all_benchmarks():
    with open("data/sources.yaml") as handle:
        manifest = yaml.safe_load(handle)
    assert len(manifest["sources"]) == 24
    assert {entry["name"] for entry in manifest["benchmarks"]} == EXCLUDED_BENCHMARKS
    android = next(entry for entry in manifest["sources"] if entry["name"] == "android_control")
    assert android["gcs"]["bucket"] == "gs://gresearch/android_control"
    assert android["gcs"]["https_base"] == "https://storage.googleapis.com/gresearch/android_control"
    assert android["gcs"]["file_patterns"]
    assert all(
        entry.get("revision")
        for entry in manifest["sources"]
        if entry.get("status") != "MISSING" and "gcs" not in entry
    )


def test_dedupe_preserves_same_image_annotations_and_drops_cross_source():
    records = [
        item("a", "one", "0000000000000000"),
        item("a", "one", "0000000000000000"),
        item("b", "two", "0000000000000001"),
    ]
    kept, stats = deduplicate(records, threshold=1)
    assert len(list(kept)) == 2
    assert stats["b"]["dropped"] == 1


def test_dedupe_keeps_one_per_same_source_near_duplicate_group():
    records = [
        item("a", "one", "0000000000000000"),
        item("a", "two", "0000000000000001"),
        item("a", "three", "ffffffffffffffff"),
    ]
    kept, stats = deduplicate(records, threshold=1)
    assert [value["image_ref"] for value in kept] == ["one", "three"]
    assert stats["a"]["dropped"] == 1


def test_filter_rejects_malformed_large_boxes_and_caps():
    records = [
        item("a", "bad", "1", [20, 20, 10, 30]),
        item("a", "large", "2", [0, 0, 100, 100]),
        item("a", "good", "3", [0, 0, 10, 10]),
        item("a", "capped", "4", [0, 0, 10, 10]),
    ]
    kept, stats = filter_records(records, cap_per_source=1)
    assert [value["image_ref"] for value in kept] == ["good"]
    assert stats["a"] == {"input": 4, "malformed": 1, "large_box": 1, "kept": 1, "over_cap": 1}


def test_filter_drops_bad_instructions_and_reports_each_reason():
    records = [
        {**item("a", "empty", "1"), "instruction": "  "},
        {**item("a", "long", "2"), "instruction": "click the " + "x" * 300},
        {**item("a", "glitch", "3"), "instruction": "Location and arrangement of this This is a button"},
        {**item("a", "marker", "4"), "instruction": "Click <image> to continue"},
        item("a", "ok", "5"),
    ]
    kept, stats = filter_records(records, cap_per_source=10)
    assert [value["image_ref"] for value in kept] == ["ok"]
    assert stats["a"] == {
        "input": 5,
        "empty_instruction": 1,
        "instruction_too_long": 1,
        "repeated_word": 1,
        "template_marker": 1,
        "kept": 1,
    }


def test_filter_allows_long_instructions_for_non_click_actions():
    record = {**item("a", "long", "1"), "action": "describe_ground", "instruction": "describe " + "y" * 400}
    kept, stats = filter_records([record], cap_per_source=10)
    assert [value["image_ref"] for value in kept] == ["long"]
    assert stats["a"]["kept"] == 1


def test_decontam_drops_near_match_and_requires_every_benchmark():
    hashes = {name: {0} for name in EXCLUDED_BENCHMARKS}
    clean, stats = decontaminate([item("a", "match", "0000000000000001")], hashes, threshold=1)
    assert list(clean) == []
    assert stats["benchmark_match"] == 1
    with pytest.raises(ValueError):
        decontaminate([], {"screenspot_v2": {0}})


def test_build_benchmark_hashes_from_image(tmp_path):
    Image.new("RGB", (32, 32), "white").save(tmp_path / "benchmark.png")
    assert len(build_hashes(tmp_path)) == 1


def test_write_parquet_schema(tmp_path):
    paths = write_shards([item("a", "one", "0"), item("a", "two", "1", [0, 0, 10, 10])], tmp_path, shard_size=10)
    assert len(paths) == 1
    assert pq.read_schema(paths[0]) == SCHEMA
    rows = pq.read_table(paths[0]).to_pylist()
    assert rows[0]["point"] == [10.0, 10.0]
    assert rows[0]["bbox_xyxy"] is None
    assert rows[1]["bbox_xyxy"] == [0.0, 0.0, 10.0, 10.0]
    assert rows[1]["point"] is None


def test_split_archive_join_and_safe_extraction(tmp_path):
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    (split_dir / "images_aa").write_bytes(b"first")
    (split_dir / "images_ab").write_bytes(b"second")
    _join_split_files(split_dir)
    assert (split_dir / "images.zip").read_bytes() == b"firstsecond"

    part_dir = tmp_path / "parts"
    part_dir.mkdir()
    (part_dir / "ubuntu.tar.gz.part-000").write_bytes(b"first")
    (part_dir / "ubuntu.tar.gz.part-001").write_bytes(b"second")
    _join_split_files(part_dir)
    assert (part_dir / "ubuntu.tar.gz").read_bytes() == b"firstsecond"
    assert not (part_dir / "ubuntu.tar.gz.part-000").exists()

    zip_dir = tmp_path / "zip"
    zip_dir.mkdir()
    with zipfile.ZipFile(zip_dir / "valid.zip", "w") as archive:
        archive.writestr("images/a.txt", "ok")
    extract_archives(zip_dir)
    assert (zip_dir / "images/a.txt").read_text() == "ok"
    assert not (zip_dir / "valid.zip").exists()


def test_benchmark_parquet_screenshot_column_is_hashed(tmp_path):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buffer, format="PNG")
    table = pa.table({"screenshot": [buffer.getvalue()], "label": ["x"]})
    pq.write_table(table, tmp_path / "eval-00000-of-00004.parquet")
    assert len(build_hashes(tmp_path)) == 1


def test_benchmark_parquet_without_images_fails(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"label": ["x"]}), tmp_path / "data.parquet")
    with pytest.raises(ValueError):
        build_hashes(tmp_path)


def _noise_image(seed: int, size: tuple[int, int] = (64, 64)) -> bytes:
    import random

    rng = random.Random(seed)
    data = bytes(rng.randrange(256) for _ in range(size[0] * size[1] * 3))
    return data


def test_benchmark_hash_cache_round_trip_matches_fresh_decisions(tmp_path):
    import json

    from data.decontam import Decontaminator
    from data.hf_job import dump_benchmark_hashes, load_benchmark_hashes

    fixture = tmp_path / "fixture"
    fixture.mkdir()
    for seed in (1, 2, 3):
        Image.frombytes("RGB", (64, 64), _noise_image(seed)).save(fixture / f"bench{seed}.png")
    benchmarks = [{"name": name, "revision": f"rev-{name}"} for name in sorted(EXCLUDED_BENCHMARKS)]
    fresh = {entry["name"]: build_hashes(fixture) for entry in benchmarks}

    payload = json.loads(json.dumps(dump_benchmark_hashes(benchmarks, fresh)))
    loaded = load_benchmark_hashes(payload, benchmarks)
    assert loaded == fresh
    assert load_benchmark_hashes(payload, [{**entry, "revision": "other"} for entry in benchmarks]) is None
    assert load_benchmark_hashes(payload, benchmarks[:-1]) is None

    match = f"{next(iter(fresh['screenspot_v2'])):016x}"
    probes = [item("a", "match", match), item("a", "clean", "ffffffffffffffff"), item("a", "unhashed", "")]
    fresh_decisions = [Decontaminator(fresh).keep(dict(probe)) for probe in probes]
    loaded_decisions = [Decontaminator(loaded).keep(dict(probe)) for probe in probes]
    assert fresh_decisions == [False, True, False]
    assert loaded_decisions == fresh_decisions


def test_benchmark_hash_cache_skips_downloads_and_rebuilds_on_mismatch(tmp_path, monkeypatch):
    import json
    import shutil

    from huggingface_hub.utils import EntryNotFoundError

    from data import hf_job

    fixture = tmp_path / "fixture"
    fixture.mkdir()
    Image.frombytes("RGB", (64, 64), _noise_image(1)).save(fixture / "bench.png")
    benchmarks = [
        {"name": name, "repo_id": "x/y", "revision": f"rev-{name}", "file_patterns": ["*"]}
        for name in sorted(EXCLUDED_BENCHMARKS)
    ]
    manifest = {"sources": [], "benchmarks": benchmarks}
    fresh = {entry["name"]: build_hashes(fixture) for entry in benchmarks}

    class FakeApi:
        def __init__(self):
            self.files = {}
            self.uploads = []

        def hf_hub_download(self, repo_id, repo_type, filename):
            if filename not in self.files:
                raise EntryNotFoundError(filename)
            cached = tmp_path / "cached.json"
            cached.write_bytes(self.files[filename])
            return str(cached)

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
            self.uploads.append(path_in_repo)
            self.files[path_in_repo] = bytes(path_or_fileobj)

    def fake_download(entry, destination):
        root = destination / entry["name"]
        shutil.copytree(fixture, root, dirs_exist_ok=True)
        return root

    def forbidden_download(entry, destination):
        raise AssertionError(f"benchmark download attempted for {entry['name']}")

    api = FakeApi()
    downloads = tmp_path / "downloads"

    # First run: no cache in the repo, so build from downloads and upload the cache.
    monkeypatch.setattr(hf_job, "download_entry", fake_download)
    assert hf_job.resolve_benchmark_hashes(manifest, downloads, api, "unused/repo") == fresh
    assert api.uploads == [hf_job.BENCHMARK_HASHES_FILE]
    uploaded = json.loads(api.files[hf_job.BENCHMARK_HASHES_FILE])
    assert uploaded["algorithm"] == hf_job.HASH_ALGORITHM
    assert uploaded["benchmarks"]["screenspot_v2"]["revision"] == "rev-screenspot_v2"

    # Second run: names and revisions match, so no benchmark is downloaded again.
    monkeypatch.setattr(hf_job, "download_entry", forbidden_download)
    assert hf_job.resolve_benchmark_hashes(manifest, downloads, api, "unused/repo") == fresh
    assert api.uploads == [hf_job.BENCHMARK_HASHES_FILE]

    # A revision change in sources.yaml rebuilds and re-uploads.
    benchmarks[0]["revision"] = "rev-new"
    monkeypatch.setattr(hf_job, "download_entry", fake_download)
    assert hf_job.resolve_benchmark_hashes(manifest, downloads, api, "unused/repo") == fresh
    assert api.uploads == [hf_job.BENCHMARK_HASHES_FILE, hf_job.BENCHMARK_HASHES_FILE]
    uploaded = json.loads(api.files[hf_job.BENCHMARK_HASHES_FILE])
    assert uploaded["benchmarks"][benchmarks[0]["name"]]["revision"] == "rev-new"

    # The rebuild flag ignores a matching cache.
    assert hf_job.resolve_benchmark_hashes(manifest, tmp_path / "downloads-forced", api, "unused/repo", rebuild=True) == fresh
    assert len(api.uploads) == 3

    # Without an api (local --no-upload runs) the job builds hashes without touching the repo.
    monkeypatch.setattr(hf_job, "download_entry", fake_download)
    assert hf_job.resolve_benchmark_hashes(manifest, tmp_path / "downloads-local", None, "unused/repo") == fresh


def test_hf_job_run_end_to_end_local(tmp_path, monkeypatch):
    import json

    import pyarrow.parquet as pq
    from PIL import Image

    from data import hf_job
    from data.decontam import EXCLUDED_BENCHMARKS

    source_root = tmp_path / "source_root"
    source_root.mkdir()
    for index, seed in enumerate((1, 2)):
        Image.frombytes("RGB", (64, 64), _noise_image(seed)).save(source_root / f"screen{index}.png")
    entries = [
        {"img_filename": "screen0.png", "elements": [{"instruction": "Click A", "bbox": [1, 1, 10, 10]}]},
        {"img_filename": "screen0.png", "elements": [{"instruction": "Click B", "bbox": [20, 20, 30, 30]}]},
        {"img_filename": "screen1.png", "elements": [{"instruction": "Click C", "bbox": [5, 5, 15, 15]}]},
    ]
    (source_root / "linux_splited.json").write_text(json.dumps(entries))

    benchmark_root = tmp_path / "benchmark_root"
    benchmark_root.mkdir()
    Image.frombytes("RGB", (64, 64), _noise_image(99)).save(benchmark_root / "bench.png")

    manifest = tmp_path / "sources.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "sources": [
                    {
                        "name": "os_atlas",
                        "repo_id": "OS-Copilot/OS-Atlas-data",
                        "revision": "e3a4c90c5f6129c25efdaa0671b08a11f7cb8f3f",
                        "file_patterns": ["desktop_domain/linux_splited.json"],
                        "license": "Apache-2.0",
                        "roles": ["boxes"],
                        "adapter": "os_atlas",
                    }
                ],
                "benchmarks": [
                    {"name": name, "repo_id": "x/y", "revision": "z", "file_patterns": ["*"]}
                    for name in sorted(EXCLUDED_BENCHMARKS)
                ],
            }
        )
    )
    def fake_download(entry, destination):
        import shutil

        root = destination / entry["name"]
        shutil.copytree(benchmark_root, root, dirs_exist_ok=True)
        return root

    monkeypatch.setattr(hf_job, "download_entry", fake_download)
    limits = []
    per_image = []

    def fake_roots(entry, destination, candidate_limit=None, chosen=None, max_records_per_image=8):
        limits.append(candidate_limit)
        per_image.append(max_records_per_image)
        chosen.update({"units": 1, "files": {"OS-Copilot/OS-Atlas-data": ["desktop_domain/linux_splited.json"]}})
        return iter([source_root])

    monkeypatch.setattr(hf_job, "iter_source_roots", fake_roots)

    report = hf_job.run(manifest, tmp_path / "work", "unused/repo", upload=False, only="os_atlas")
    source_report = report["sources"]["os_atlas"]
    assert source_report["records"] == 3
    assert source_report["unique_images"] == 2
    assert source_report["stored_bytes"] > 0
    assert source_report["records_per_image"] == {"max": 2, "mean": 1.5}
    assert source_report["image_cap"] == {
        "image_ref": {"before": 3, "after": 3},
        "image_sha": {"before": 3, "after": 3},
    }
    assert source_report["download"] == {
        "units": 1,
        "files": {"OS-Copilot/OS-Atlas-data": ["desktop_domain/linux_splited.json"]},
    }
    assert limits == [50_000]
    assert per_image == [8]

    out = tmp_path / "work/output/os_atlas"
    records = pq.read_table(out / "train-00000.parquet").to_pylist()
    assert len(records) == 3
    assert all(record["image_sha"] and record["image_wh"] == [64, 64] for record in records)
    images = pq.read_table(out / "images-00000.parquet").to_pylist()
    assert len(images) == 2
    assert {image["image_sha"] for image in images} == {record["image_sha"] for record in records}
    with Image.open(__import__("io").BytesIO(images[0]["image"])) as decoded:
        assert decoded.format == "WEBP"
        assert decoded.size == (64, 64)

    def instructions(work: str) -> list[str]:
        table = pq.read_table(tmp_path / work / "output/os_atlas/train-00000.parquet")
        return [row["instruction"] for row in table.to_pylist()]

    # screen0 has two records and keeps one; the kept record is the same in every run.
    capped = hf_job.run(
        manifest, tmp_path / "work3", "unused/repo", upload=False, only="os_atlas", max_records_per_image=1
    )
    assert capped["sources"]["os_atlas"]["records"] == 2
    assert capped["sources"]["os_atlas"]["unique_images"] == 2
    assert capped["sources"]["os_atlas"]["image_cap"] == {
        "image_ref": {"before": 3, "after": 2},
        "image_sha": {"before": 2, "after": 2},
    }
    hf_job.run(manifest, tmp_path / "work4", "unused/repo", upload=False, only="os_atlas", max_records_per_image=1)
    assert instructions("work3") == instructions("work4")
    assert instructions("work3") != instructions("work")

    limited = hf_job.run(manifest, tmp_path / "work2", "unused/repo", upload=False, only="os_atlas", limit=2)
    assert limited["sources"]["os_atlas"]["records"] == 2
    assert limits == [50_000, 50_000, 50_000, 2]
    assert per_image == [8, 1, 1, 8]

    reprocessed = hf_job.run(manifest, tmp_path / "work2", "unused/repo", upload=False, only="os_atlas")
    assert reprocessed["sources"]["os_atlas"]["records"] == 3

    skipped = hf_job.run(manifest, tmp_path / "work", "unused/repo", upload=False, only="os_atlas")
    assert "os_atlas" not in skipped["sources"]


def boxed(image: str, boxes: list[list[float]]) -> list[dict]:
    return [item("a", image, f"{index:016x}", box) for index, box in enumerate(boxes)]


def test_image_cap_is_seeded_and_deterministic():
    records = boxed("one", [[index, 0, index + 1, 1] for index in range(20)])
    first = list(ImageCap(maximum=8).apply(records))
    assert len(first) == 8
    assert first == list(ImageCap(maximum=8).apply(records))
    assert [value["bbox_xyxy"][0] for value in first] == sorted(value["bbox_xyxy"][0] for value in first)
    reseeded = list(ImageCap(maximum=8, seed=1).apply(records))
    assert {tuple(value["bbox_xyxy"]) for value in reseeded} != {tuple(value["bbox_xyxy"]) for value in first}
    # A screenshot's sample does not depend on what precedes it in the stream.
    prefixed = boxed("other", [[index, 0, index + 1, 1] for index in range(20)]) + records
    assert [value for value in ImageCap(maximum=8).apply(prefixed) if value["image_ref"] == "one"] == first
    # A screenshot within the budget keeps every record, near-duplicates included.
    sparse = boxed("small", [[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]])
    assert len(list(ImageCap(maximum=8).apply(sparse))) == 3


def test_image_cap_keeps_distinct_boxes_and_drops_near_duplicates_first():
    elements = [[0, 0, 100, 100], [200, 0, 300, 100], [0, 200, 100, 300], [200, 200, 300, 300]]
    # Each element is boxed three times: once exactly and twice shifted by two pixels (IoU 0.92).
    shifted = [[value + 2 for value in element] for element in elements]
    records = [record for element, box in zip(elements, shifted) for record in boxed("dense", [element, box, box])]

    def element_of(record: dict) -> int:
        return next(index for index in range(4) if record["bbox_xyxy"] in (elements[index], shifted[index]))

    # Every element gets a record before any element gets a second one.
    for maximum in (5, 8):
        kept = list(ImageCap(maximum=maximum).apply(records))
        assert len(kept) == maximum
        assert min(Counter(element_of(value) for value in kept).values()) == 1
    tight = list(ImageCap(maximum=3).apply(records))
    assert len({element_of(value) for value in tight}) == 3
    # A point next to boxes is its own element, and equal points are one element.
    assert len(list(ImageCap(maximum=5).apply(records + [item("a", "dense", "ff")]))) == 5
    points = [item("a", "points", "1"), item("a", "points", "2"), {**item("a", "points", "3"), "point": [50, 50]}]
    assert len({tuple(value["point"]) for value in ImageCap(maximum=1).apply(points)}) == 1


def test_image_cap_represents_each_element_with_a_seeded_record():
    # Twelve elements, each with a click record and a describe record on the same box.
    records = [item("a", "twins", "1", [index, 0, index + 1, 1]) for index in range(12) for _ in range(2)]
    for record, action in zip(records, ["click", "describe_ground"] * 12):
        record["action"] = action
    kept = list(ImageCap(maximum=12).apply(records))
    assert len(kept) == len({tuple(value["bbox_xyxy"]) for value in kept}) == 12
    assert Counter(value["action"] for value in kept) == {"click": 5, "describe_ground": 7}
    assert kept == list(ImageCap(maximum=12).apply(records))


def test_image_cap_budget_is_per_screenshot_across_the_stream():
    records = boxed("one", [[0, 0, 1, 1]] * 5) + boxed("two", [[0, 0, 1, 1]]) + boxed("one", [[0, 0, 1, 1]] * 5)
    cap = ImageCap(maximum=8)
    kept = list(cap.apply(records))
    assert sorted(value["image_ref"] for value in kept) == ["one"] * 8 + ["two"]
    assert cap.stats == {"before": 11, "after": 9}


def test_image_cap_on_image_sha_shares_one_budget_across_raw_keys():
    def records(raw_key: str, boxes: list[list[float]], image_sha: str = "same") -> list[dict]:
        return [dict(record, image_sha=image_sha) for record in boxed(raw_key, boxes)]

    # Two raw keys carry the same image bytes, five distinct elements each, and the
    # first key returns later, each run separated by an unrelated image.
    stream = records("key-a", [[index, 0, index + 1, 1] for index in range(5)])
    stream += records("unrelated", [[40, 0, 41, 1]], image_sha="other")
    stream += records("key-b", [[10 + index, 0, 11 + index, 1] for index in range(5)])
    stream += records("unrelated", [[41, 0, 42, 1]], image_sha="other")
    stream += records("key-a", [[30 + index, 0, 31 + index, 1] for index in range(5)])
    cap = ImageCap(maximum=8, key="image_sha")
    kept = list(cap.apply(stream))
    assert len(kept) == 10
    assert Counter(value["image_ref"] for value in kept) == {"key-a": 5, "key-b": 3, "unrelated": 2}
    assert len({tuple(value["bbox_xyxy"]) for value in kept}) == 10
    assert cap.stats == {"before": 17, "after": 10}
    assert kept == list(ImageCap(maximum=8, key="image_sha").apply(stream))
    # Under the default key each raw key spends a budget of its own.
    assert len(list(ImageCap(maximum=8).apply(stream))) == 15


def test_hf_job_caps_one_budget_per_image_sha_and_fails_a_source_without_done(tmp_path, monkeypatch):
    import shutil

    import pyarrow.parquet as pq

    from data import hf_job
    from data.decontam import EXCLUDED_BENCHMARKS

    def elements(verb: str, y: int) -> list[dict]:
        return [{"instruction": f"{verb} {index}", "bbox": [index * 4, y, index * 4 + 2, y + 2]} for index in range(5)]

    source_root = tmp_path / "source_root"
    source_root.mkdir()
    Image.frombytes("RGB", (64, 64), _noise_image(1)).save(source_root / "screen.png")
    shutil.copyfile(source_root / "screen.png", source_root / "copy.png")
    Image.frombytes("RGB", (64, 64), _noise_image(2)).save(source_root / "other.png")
    # copy.png is the same image bytes as screen.png under another raw key, with five elements of its own.
    entries = [
        {"img_filename": "screen.png", "elements": elements("Click", 0)},
        {"img_filename": "other.png", "elements": [{"instruction": "Click other", "bbox": [20, 20, 30, 30]}]},
        {"img_filename": "copy.png", "elements": elements("Open", 10)},
    ]
    (source_root / "linux_splited.json").write_text(json.dumps(entries))

    benchmark_root = tmp_path / "benchmark_root"
    benchmark_root.mkdir()
    Image.frombytes("RGB", (64, 64), _noise_image(99)).save(benchmark_root / "bench.png")
    manifest = tmp_path / "sources.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "sources": [{"name": "os_atlas", "file_patterns": ["**"], "adapter": "os_atlas"}],
                "benchmarks": [
                    {"name": name, "repo_id": "x/y", "revision": "z", "file_patterns": ["*"]}
                    for name in sorted(EXCLUDED_BENCHMARKS)
                ],
            }
        )
    )

    def fake_download(entry, destination):
        root = destination / entry["name"]
        shutil.copytree(benchmark_root, root, dirs_exist_ok=True)
        return root

    monkeypatch.setattr(hf_job, "download_entry", fake_download)
    monkeypatch.setattr(hf_job, "iter_source_roots", lambda entry, destination, *args: iter([source_root]))

    report = hf_job.run(manifest, tmp_path / "work", "unused/repo", upload=False, only="os_atlas")
    source_report = report["sources"]["os_atlas"]
    assert source_report["records"] == 9
    assert source_report["unique_images"] == 2
    assert source_report["records_per_image"] == {"max": 8, "mean": 4.5}
    assert source_report["image_cap"] == {
        "image_ref": {"before": 11, "after": 11},
        "image_sha": {"before": 11, "after": 9},
    }
    rows = pq.read_table(tmp_path / "work/output/os_atlas/train-00000.parquet").to_pylist()
    assert Counter(row["image_sha"] for row in rows).most_common()[0][1] == 8
    assert len(pq.read_table(tmp_path / "work/output/os_atlas/images-00000.parquet")) == 2
    assert (tmp_path / "work/output/os_atlas/_DONE").exists()
    again = hf_job.run(manifest, tmp_path / "work-again", "unused/repo", upload=False, only="os_atlas")
    assert again["sources"]["os_atlas"]["records_per_image"] == {"max": 8, "mean": 4.5}
    rerun_rows = pq.read_table(tmp_path / "work-again/output/os_atlas/train-00000.parquet").to_pylist()
    assert [row["instruction"] for row in rerun_rows] == [row["instruction"] for row in rows]

    # A source that breaks the cap is failed: its shards stay, but it gets no _DONE marker.
    monkeypatch.setattr(hf_job.ImageCap, "apply", lambda self, records: iter(records))
    broken = hf_job.run(manifest, tmp_path / "work-broken", "unused/repo", upload=False, only="os_atlas")
    assert broken["sources"]["os_atlas"]["records"] == 11
    assert broken["sources"]["os_atlas"]["records_per_image"] == {"max": 10, "mean": 5.5}
    assert (tmp_path / "work-broken/output/os_atlas/train-00000.parquet").exists()
    assert not (tmp_path / "work-broken/output/os_atlas/_DONE").exists()


GROUND_SPEC = {
    "annotation": r"data/(?P<unit>.+)\.json",
    "image": r"images/(?P<unit>.+)\.png",
    "records_per_image": 10,
}


def unit_listing(count: int) -> tuple[list[str], list[str]]:
    """A GroundCUA-shaped listing: one JSON and one PNG per unit, plus files the patterns skip."""
    data = [f"data/App{index % 3}/unit{index:03d}.json" for index in range(count)]
    images = [f"images/App{index % 3}/unit{index:03d}.png" for index in range(count)]
    return data + ["README.md", "instruction_tuning.tar.gz", "data/notes.jsonl"], images + ["assets/logo.png"]


def unit_ids(paths: list[str]) -> set[str]:
    return {path.split("/")[2].removesuffix(".json") for path in paths}


class FakeHub:
    """Lists fake repo files and records every download instead of touching the network."""

    def __init__(self, listings: dict[str, list[str]]):
        self.listings = listings
        self.calls: list[tuple[str, str, list[str], Path]] = []

    def list_repo_files(self, repo_id, repo_type, revision):
        return list(self.listings[repo_id])

    def download_paths(self, repo_id, revision, paths, local_dir):
        paths = sorted(set(paths))
        self.calls.append((repo_id, revision, paths, local_dir))
        for path in paths:
            target = local_dir / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()


def use_fake_hub(monkeypatch, listings: dict[str, list[str]]) -> FakeHub:
    hub = FakeHub(listings)
    monkeypatch.setattr(downloader, "HfApi", lambda: hub)
    monkeypatch.setattr(downloader, "download_paths", hub.download_paths)
    monkeypatch.setattr(downloader, "snapshot_download", lambda **kwargs: pytest.fail("snapshot_download called"))
    return hub


def test_select_units_is_seeded_and_deterministic(monkeypatch):
    data, images = unit_listing(40)
    picked = select_units(data, images, GROUND_SPEC, target=40)
    assert picked == select_units(list(reversed(data)), list(reversed(images)), GROUND_SPEC, target=40)
    annotations, picked_images = picked
    assert sorted(unit_ids(annotations)) == ["unit000", "unit002", "unit008", "unit022", "unit036"]
    assert annotations != sorted(data)[:5]
    assert picked_images == sorted(f"images/App{int(name[-3:]) % 3}/{name}.png" for name in unit_ids(annotations))
    monkeypatch.setattr(downloader, "UNIT_SEED", 1)
    assert unit_ids(select_units(data, images, GROUND_SPEC, target=40)[0]) != unit_ids(annotations)


def test_select_units_keeps_each_screenshot_with_its_annotation():
    data, images = unit_listing(40)
    annotations, picked_images = select_units(data, images, GROUND_SPEC, target=25)
    assert len(annotations) == 4
    assert picked_images == sorted(f"images/App{int(name[-3:]) % 3}/{name}.png" for name in unit_ids(annotations))

    annotations = [f"annotations/e{index}.json" for index in range(12)]
    screenshots = [f"screenshots/data_0/e{index}_{step}.png" for index in range(12) for step in range(index + 1)]
    spec = {
        "annotation": r"annotations/(?P<unit>[^/]+)\.json",
        "image": r"screenshots/[^/]+/(?P<unit>[^_]+)_\d+\.png",
        "records_per_image": 0.5,
    }
    picked, picked_images = select_units(annotations, screenshots, spec, target=10)
    names = {path.rsplit("/", 1)[1].removesuffix(".json") for path in picked}
    assert 2 <= len(picked) <= 8
    assert picked_images == sorted(path for path in screenshots if path.rsplit("/", 1)[1].split("_")[0] in names)


def test_select_units_respects_the_margin():
    listing, images = unit_listing(100)
    units = listing[:100]
    assert len(select_units(listing, images, GROUND_SPEC, target=128)[0]) == 16
    assert len(select_units(listing, images, GROUND_SPEC, target=129)[0]) == 17
    assert select_units(listing, images, GROUND_SPEC, target=10_000)[0] == sorted(units)
    assert select_units(listing, images, GROUND_SPEC, target=0) == ([], [])
    # an annotation without a screenshot yields no record and is never picked
    orphans = listing + ["data/App0/orphan.json"]
    assert "data/App0/orphan.json" not in select_units(orphans, images, GROUND_SPEC, target=10_000)[0]
    allowed = {f"App{index % 3}/unit{index:03d}" for index in range(10)}
    assert select_units(listing, images, GROUND_SPEC, target=10_000, allowed=allowed)[0] == sorted(units[:10])


def test_select_units_estimates_with_the_capped_records_per_image():
    data, images = unit_listing(10_000)
    dense = {**GROUND_SPEC, "records_per_image": 62}
    assert len(select_units(data, images, dense, target=65_000, max_records_per_image=62)[0]) == 1_049
    assert len(select_units(data, images, dense, target=65_000)[0]) == 8_125
    sparse = {**GROUND_SPEC, "records_per_image": 0.745}
    assert select_units(data, images, sparse, target=65_000, max_records_per_image=1) == select_units(
        data, images, sparse, target=65_000, max_records_per_image=8
    )


def test_download_entry_with_a_candidate_limit_downloads_only_selected_units(tmp_path, monkeypatch):
    data, images = unit_listing(50)
    hub = use_fake_hub(monkeypatch, {"o/r": data + images})
    entry = {
        "name": "ground",
        "repo_id": "o/r",
        "revision": "rev",
        "file_patterns": ["data/**/*.json", "README.md"],
        "units": GROUND_SPEC,
    }
    chosen = {}
    root = download_entry(entry, tmp_path, candidate_limit=10, chosen=chosen)
    expected = select_units(sorted(data), images, GROUND_SPEC, target=ceil(10 * UNIT_MARGIN))
    assert len(expected[0]) == 2
    assert hub.calls == [
        ("o/r", "rev", ["README.md"], root),
        ("o/r", "rev", expected[0], root),
        ("o/r", "rev", expected[1], root),
    ]
    assert chosen == {"units": 2, "files": {"o/r": ["README.md"] + expected[0] + expected[1]}}
    assert all((root / path).is_file() for path in chosen["files"]["o/r"])
    assert not (root / "instruction_tuning.tar.gz").exists()

    # Fewer records per screenshot take more units to reach the same candidate limit.
    chosen = {}
    download_entry(entry, tmp_path / "dense", candidate_limit=100, chosen=chosen, max_records_per_image=20)
    assert chosen["units"] == 13
    download_entry(entry, tmp_path / "capped", candidate_limit=100, chosen=chosen)
    assert chosen["units"] == 17


def test_download_entry_reads_the_train_split_before_selecting_units(tmp_path, monkeypatch):
    annotations = [f"annotations/e{index}.json" for index in range(20)]
    screenshots = [f"screenshots/data_0/e{index}_{step}.png" for index in range(20) for step in range(index + 1)]
    hub = use_fake_hub(
        monkeypatch,
        {
            "o/r": annotations + ["splits/app_split.json", "README.md", "all_annot.json"],
            "mirror": screenshots + ["annotations/e0.json"],
        },
    )
    split = tmp_path / "odyssey/splits/app_split.json"
    split.parent.mkdir(parents=True)
    split.write_text(json.dumps({"train": [f"e{index}.json" for index in range(10, 20)], "test": ["e0.json"]}))
    entry = {
        "name": "odyssey",
        "repo_id": "o/r",
        "revision": "rev",
        "file_patterns": ["annotations/*.json", "splits/app_split.json", "README.md"],
        "units": {
            "annotation": r"annotations/(?P<unit>[^/]+)\.json",
            "image": r"screenshots/[^/]+/(?P<unit>[^_]+)_\d+\.png",
            "records_per_image": 0.5,
            "train_split": "splits/app_split.json",
        },
        "image_repo_id": "mirror",
        "image_revision": "mirror-rev",
    }
    chosen = {}
    root = download_entry(entry, tmp_path, candidate_limit=12, chosen=chosen)
    assert hub.calls[0] == ("o/r", "rev", ["README.md", "splits/app_split.json"], root)
    picked = chosen["files"]["o/r"][2:]
    assert picked and set(picked) <= set(annotations[10:])
    names = {path.rsplit("/", 1)[1].removesuffix(".json") for path in picked}
    assert chosen["files"]["mirror"] == sorted(
        path for path in screenshots if path.rsplit("/", 1)[1].split("_")[0] in names
    )
    assert hub.calls[2] == ("mirror", "mirror-rev", chosen["files"]["mirror"], root)
    assert chosen["units"] == len(picked)


def test_download_paths_fetches_each_exact_path_once_with_sixteen_workers(tmp_path, monkeypatch):
    calls = []

    def fake_thread_map(fn, paths, **kwargs):
        calls.append(kwargs["max_workers"])
        return [fn(path) for path in paths]

    monkeypatch.setattr(downloader, "thread_map", fake_thread_map)
    results = []

    def fake_download(**kwargs):
        if kwargs.get("local_files_only"):
            raise LocalEntryNotFoundError(kwargs["filename"])
        results.append(kwargs)

    monkeypatch.setattr(downloader, "hf_hub_download", fake_download)
    download_paths("o/r", "rev", ["b.json", "a.json", "b.json"], tmp_path)
    assert calls == [16]
    assert [(call["repo_id"], call["revision"], call["local_dir"]) for call in results] == [("o/r", "rev", tmp_path)] * 2
    assert sorted(call["filename"] for call in results) == ["a.json", "b.json"]
    assert all(call["repo_type"] == "dataset" for call in results)


def test_rate_limiter_spaces_calls(monkeypatch):
    sleeps = []
    monkeypatch.setattr(downloader.time, "sleep", sleeps.append)
    monkeypatch.setattr(downloader.time, "monotonic", lambda: 0.0)
    limiter = downloader.RateLimiter(16)
    for _ in range(3):
        limiter.wait()
    assert sleeps == [1 / 16, 2 / 16]


def test_download_paths_throttles_uncached_files_and_skips_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(
        downloader, "thread_map", lambda fn, paths, **kwargs: [fn(path) for path in paths]
    )
    fetched = []

    def fake_download(**kwargs):
        if kwargs.get("local_files_only"):
            if kwargs["filename"] == "cached.json":
                return str(tmp_path / "cached.json")
            raise LocalEntryNotFoundError(kwargs["filename"])
        fetched.append(kwargs["filename"])

    monkeypatch.setattr(downloader, "hf_hub_download", fake_download)
    waits = []
    monkeypatch.setattr(downloader, "_RESOLVER_LIMITER", SimpleNamespace(wait=lambda: waits.append(1)))
    download_paths("o/r", "rev", ["b.json", "cached.json", "a.json"], tmp_path)
    assert sorted(fetched) == ["a.json", "b.json"]
    assert len(waits) == 2


def test_snapshot_downloads_use_sixteen_workers(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot(**kwargs):
        calls.append(kwargs["max_workers"])

    monkeypatch.setattr(downloader, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(downloader, "extract_archives", lambda root: None)
    listing = SimpleNamespace(list_repo_files=lambda *args, **kwargs: ["data/data_20250101/ubuntu.tar.gz.part-000"])
    monkeypatch.setattr(downloader, "HfApi", lambda: listing)
    entry = {
        "name": "plain",
        "repo_id": "o/r",
        "revision": "rev",
        "file_patterns": ["**"],
        "supplemental": {"repo_id": "o/s", "revision": "rev2", "file_patterns": ["*.parquet"]},
    }
    assert downloader.MAX_WORKERS == 16
    download_entry(entry, tmp_path)
    download_entry(entry, tmp_path / "again", candidate_limit=10)
    entry["archive_group_pattern"] = r"data/(data_\d+)/ubuntu\.tar\.gz\.part-\d+"
    list(downloader.iter_source_roots(entry, tmp_path / "groups", candidate_limit=10))
    assert calls == [16] * 5


def test_bulk_fetch_downloads_exact_paths_through_the_shared_helper(tmp_path, monkeypatch):
    from data.adapters import base

    calls = []
    monkeypatch.setattr(base, "download_paths", lambda *args: calls.append(args))
    context = Context("odyssey", "o/r", "rev", root=tmp_path, image_repo_id="mirror", image_revision="mirror-rev")
    context.bulk_fetch(["screenshots/data_0/e1_0.png"])
    Context("trajectories", "o/r", "rev", root=tmp_path).bulk_fetch(["img/a/image_000.webp"])
    assert calls == [
        ("mirror", "mirror-rev", ["screenshots/data_0/e1_0.png"], tmp_path),
        ("o/r", "rev", ["img/a/image_000.webp"], tmp_path),
    ]
    Context("x", "o/r", "rev").bulk_fetch(["missing.png"])
    assert len(calls) == 2


def hub_error(status: int, headers: dict | None = None) -> Exception:
    from huggingface_hub.errors import HfHubHTTPError
    from huggingface_hub.utils import httpx

    request = httpx.Request("GET", "https://huggingface.co/api/resolve-cache/datasets/o/r/rev/f.json")
    return HfHubHTTPError(f"{status}", response=httpx.Response(status, headers=headers or {}, request=request))


def test_rate_limit_retry_waits_retry_after_then_the_default(monkeypatch):
    waits = []
    monkeypatch.setattr(downloader.time, "sleep", waits.append)
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise hub_error(429, {"Retry-After": "5"})
        if len(attempts) == 2:
            raise hub_error(429)
        return "done"

    assert call_with_rate_limit_retry(flaky) == "done"
    assert len(attempts) == 3
    assert waits == [5.0, 65.0]


def test_rate_limit_retry_gives_up_after_eight_retries(monkeypatch):
    from huggingface_hub.errors import HfHubHTTPError

    monkeypatch.setattr(downloader.time, "sleep", lambda seconds: None)
    attempts = []

    def always_limited():
        attempts.append(1)
        raise hub_error(429)

    with pytest.raises(HfHubHTTPError):
        call_with_rate_limit_retry(always_limited)
    assert len(attempts) == 9


def test_rate_limit_retry_reraises_other_hub_errors_without_waiting(monkeypatch):
    from huggingface_hub.errors import HfHubHTTPError

    monkeypatch.setattr(downloader.time, "sleep", lambda seconds: pytest.fail("slept on a non-429 error"))

    def missing():
        raise hub_error(404)

    with pytest.raises(HfHubHTTPError):
        call_with_rate_limit_retry(missing)


def test_download_paths_lowers_workers_above_two_thousand_files(tmp_path, monkeypatch):
    sizes = []

    def fake_thread_map(fn, paths, **kwargs):
        sizes.append((len(paths), kwargs["max_workers"]))
        return [fn(path) for path in paths]

    monkeypatch.setattr(downloader, "thread_map", fake_thread_map)
    monkeypatch.setattr(downloader, "hf_hub_download", lambda **kwargs: None)
    download_paths("o/r", "rev", [f"data/{index}.json" for index in range(2001)], tmp_path)
    download_paths("o/r", "rev", ["a.json", "b.json"], tmp_path)
    assert sizes == [(2001, 4), (2, 16)]


def test_snapshot_download_lowers_workers_for_sources_with_many_files(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(downloader, "snapshot_download", lambda **kwargs: calls.append(kwargs["max_workers"]))
    monkeypatch.setattr(downloader, "extract_archives", lambda root: None)
    listing = SimpleNamespace(
        list_repo_files=lambda *args, **kwargs: [f"images/{index}.png" for index in range(2001)]
    )
    monkeypatch.setattr(downloader, "HfApi", lambda: listing)
    entry = {"name": "big", "repo_id": "o/big", "revision": "rev", "file_patterns": ["images/**"]}
    download_entry(entry, tmp_path)
    assert calls == [4]


def test_archive_groups_download_each_platform_tar_with_its_grounding_annotations(tmp_path, monkeypatch):
    listing = [
        "data/data_20250616/windows_pure_paste.tar.gz.part-000",
        "data/data_20250630/windows.tar.gz.part-000",
        "data/data_20250630/windows_augment.tar.gz.part-000",
        "data/data_20250630/windows_augment.tar.gz.part-001",
        "data/data_20250630/windows_data_20250630.tar.gz.part-000",
        "annotations/data_20250616_windows_paste_action_grounding_20250510_paste.jsonl",
        "annotations/data_20250616_windows_pure_paste_action_grounding_20250510_paste.jsonl",
        "annotations/data_20250630_windows_action_grounding_20250627.jsonl",
        "annotations/data_20250630_windows_crop_action_grounding_20250627.jsonl",
        "annotations/data_20250630_windows_augment_action_grounding_20250627_concat.jsonl",
        "annotations/data_20250630_windows_augment_data_20250630_action_grounding_20250630_concat.jsonl",
        "annotations/data_20250630_windows_data_20250630_crop_action_grounding_20250630.jsonl",
        "annotations/data_20250630_windows_navigation_20250720_boost_instruction.jsonl",
        "annotations/data_20250630_android_action_grounding_20250627.jsonl",
        "README.md",
    ]
    calls = []
    monkeypatch.setattr(
        downloader, "snapshot_download", lambda **kwargs: calls.append(sorted(kwargs["allow_patterns"]))
    )
    monkeypatch.setattr(downloader, "extract_archives", lambda root: None)
    listing_ns = SimpleNamespace(list_repo_files=lambda *args, **kwargs: listing)
    monkeypatch.setattr(downloader, "HfApi", lambda: listing_ns)
    entry = {
        "name": "scalecua",
        "repo_id": "o/scalecua",
        "revision": "rev",
        "archive_group_pattern": r"data/(data_\d+/[^/]+)\.tar\.gz\.part-\d+",
    }
    roots = list(downloader.iter_source_roots(entry, tmp_path))
    assert len(roots) == 4
    import random

    by_group = {
        "data_20250616/windows_pure_paste": [
            "annotations/data_20250616_windows_pure_paste_action_grounding_20250510_paste.jsonl",
            "data/data_20250616/windows_pure_paste.tar.gz.part-000",
        ],
        "data_20250630/windows": [
            "annotations/data_20250630_windows_action_grounding_20250627.jsonl",
            "annotations/data_20250630_windows_crop_action_grounding_20250627.jsonl",
            "data/data_20250630/windows.tar.gz.part-000",
        ],
        "data_20250630/windows_augment": [
            "annotations/data_20250630_windows_augment_action_grounding_20250627_concat.jsonl",
            "data/data_20250630/windows_augment.tar.gz.part-000",
            "data/data_20250630/windows_augment.tar.gz.part-001",
        ],
        "data_20250630/windows_data_20250630": [
            "annotations/data_20250630_windows_data_20250630_crop_action_grounding_20250630.jsonl",
            "data/data_20250630/windows_data_20250630.tar.gz.part-000",
        ],
    }
    order = sorted(by_group)
    random.Random(downloader.UNIT_SEED).shuffle(order)
    assert calls == [by_group[group] for group in order]


def test_hf_job_logs_a_failed_source_and_finishes_the_rest(tmp_path, monkeypatch, capsys):
    import shutil

    from data import hf_job
    from data.decontam import EXCLUDED_BENCHMARKS

    source_root = tmp_path / "source_root"
    source_root.mkdir()
    Image.frombytes("RGB", (64, 64), _noise_image(1)).save(source_root / "screen.png")
    entries = [{"img_filename": "screen.png", "elements": [{"instruction": "Click A", "bbox": [1, 1, 10, 10]}]}]
    (source_root / "linux_splited.json").write_text(json.dumps(entries))

    benchmark_root = tmp_path / "benchmark_root"
    benchmark_root.mkdir()
    Image.frombytes("RGB", (64, 64), _noise_image(99)).save(benchmark_root / "bench.png")

    manifest = tmp_path / "sources.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "sources": [
                    {"name": "broken", "file_patterns": ["**"], "adapter": "os_atlas"},
                    {"name": "os_atlas", "file_patterns": ["**"], "adapter": "os_atlas"},
                ],
                "benchmarks": [
                    {"name": name, "repo_id": "x/y", "revision": "z", "file_patterns": ["*"]}
                    for name in sorted(EXCLUDED_BENCHMARKS)
                ],
            }
        )
    )

    def fake_download(entry, destination):
        root = destination / entry["name"]
        shutil.copytree(benchmark_root, root, dirs_exist_ok=True)
        return root

    def fake_roots(entry, destination, *args, **kwargs):
        if entry["name"] == "broken":
            raise RuntimeError("429 Too Many Requests")
        return iter([source_root])

    monkeypatch.setattr(hf_job, "download_entry", fake_download)
    monkeypatch.setattr(hf_job, "iter_source_roots", fake_roots)

    report = hf_job.run(manifest, tmp_path / "work", "unused/repo", upload=False)
    assert report["failed_sources"] == ["broken"]
    assert report["sources"]["broken"] == {"error": "RuntimeError: 429 Too Many Requests"}
    assert report["sources"]["os_atlas"]["records"] == 1
    assert (tmp_path / "work/output/os_atlas/_DONE").exists()
    assert "FAIL broken: RuntimeError: 429 Too Many Requests" in capsys.readouterr().out


def test_hf_job_main_exits_one_when_a_source_failed(monkeypatch):
    import sys

    from data import hf_job

    monkeypatch.setattr(sys, "argv", ["hf_job", "--repo-id", "x/y"])
    monkeypatch.setattr(hf_job, "run", lambda *args, **kwargs: {"failed_sources": ["groundcua"], "sources": {}})
    with pytest.raises(SystemExit) as excinfo:
        hf_job.main()
    assert excinfo.value.code == 1

    monkeypatch.setattr(hf_job, "run", lambda *args, **kwargs: {"failed_sources": [], "sources": {}})
    hf_job.main()
