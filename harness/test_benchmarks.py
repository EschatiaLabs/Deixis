"""Loader tests for the OSWorld-G and VenusBench-GD benchmark adapters.

The pinned dataset files are downloaded once into harness/.cache (gitignored)
and reused across runs; the total stays under 200 MB, dominated by the 127 MB
OSWorld-G parquet with embedded screenshots.
"""

import json
from collections import Counter
from pathlib import Path

import eval_screenspot_pro as harness
import pytest
from PIL import Image

# Every test in this module depends on pinned remote benchmark data.
# Keep the integration tests runnable locally, but leave them out of CPU CI.
pytestmark = pytest.mark.network

CACHE = Path(__file__).parent / ".cache"


@pytest.fixture(scope="module")
def osworld_paths():
    return harness.osworld_g_paths(CACHE)


@pytest.fixture(scope="module")
def venus_paths():
    return harness.venusbench_paths(CACHE)


@pytest.fixture(scope="module")
def osworld_examples(osworld_paths):
    return harness.load_osworld_g_examples(
        osworld_paths["parquet"],
        osworld_paths["annotations"],
        osworld_paths["classification"],
    )


@pytest.fixture(scope="module")
def venus_examples(venus_paths):
    return harness.load_venusbench_examples(
        CACHE / "venusbench_gd" / "instruction", venus_paths["meta"]
    )


def test_osworld_g_loader_maps_present_and_refusal_rows(osworld_examples):
    present = [e for e in osworld_examples if e["target_present"]]
    absent = [e for e in osworld_examples if not e["target_present"]]

    assert len(osworld_examples) == 564
    assert len(present) == 510
    assert len(absent) == 54
    assert len({e["id"] for e in osworld_examples}) == 564
    assert all(e["bbox"] is None for e in absent)
    assert all("refusal" in e["group"] for e in absent)
    assert all(e["bbox"] and len(e["bbox"]) == 4 for e in present)
    assert all(e["platform"] == "desktop" for e in osworld_examples)

    first = present[0]
    assert first["id"] == "0FOB4CLBT2-0"
    assert first["img_filename"] == "0FOB4CLBT2.png"
    assert first["instruction"] == "Open the filter function for search settings."
    assert first["img_size"] == [1920, 1080]
    # mimo_bbox xyxy floats straight from the parquet
    assert first["bbox"] == [1422.9, 326.4, 1449.58, 354.8]
    assert first["group"] == ["text_matching", "element_recognition"]
    assert first["ui_type"] == ["Label", "Button", "Icon"]

    refusal = absent[0]
    assert refusal["id"] == "DF6iNtXc3T-3"
    assert refusal["instruction"] == "Click on the email address of Cindy Williams."
    assert refusal["img_size"] == [1280, 720]
    assert refusal["group"] == ["text_matching", "layout_understanding", "refusal"]


def test_osworld_g_box_conversion_and_hit_rule(osworld_examples):
    example = osworld_examples[0]

    record = harness.make_record(example, '{"x": 742, "y": 315}')

    # int() truncation of the float mimo box, as for every benchmark record
    assert record["bbox_xyxy_pixels"] == [1422, 326, 1449, 354]
    # grid (742, 315) -> pixel (1424.6, 340.2), inside the box
    assert record["correct"] is True

    miss = harness.make_record(example, '{"x": 100, "y": 100}')
    assert miss["correct"] is False


def test_osworld_g_image_extraction_from_parquet_and_github_fallback(
    osworld_examples, osworld_paths, tmp_path
):
    by_id = {e["id"]: e for e in osworld_examples}
    # 2su9HTmO8V.png is the one screenshot missing from the HF parquet
    fallback = by_id["2su9HTmO8V-1"]
    subset = [by_id["0FOB4CLBT2-0"], fallback]

    harness.extract_osworld_g_images(subset, osworld_paths["parquet"], tmp_path)

    for example in subset:
        with Image.open(example["image_path"]) as image:
            assert list(image.size) == example["img_size"]


def test_venusbench_loader_counts_per_subset(venus_examples):
    counts = Counter(e["group"] for e in venus_examples)

    assert len(venus_examples) == 6165
    assert counts == {
        "element_grounding": 1591,
        "functional_grounding": 700,
        "reason_grounding": 1107,
        "refusal_grounding": 899,
        "spatial_grounding": 1029,
        "visual_grounding": 839,
    }
    assert len({e["id"] for e in venus_examples}) == 6165

    absent = [e for e in venus_examples if not e["target_present"]]
    present = [e for e in venus_examples if e["target_present"]]
    assert len(absent) == 899
    assert all(e["group"] == "refusal_grounding" for e in absent)
    assert all(e["bbox"] is None for e in absent)
    assert all(e["bbox"] and len(e["bbox"]) == 4 for e in present)
    assert {e["platform"] for e in venus_examples} == {"desktop", "web", "mobile"}


def test_venusbench_loader_sample_rows(venus_examples):
    first = venus_examples[0]
    assert first == {
        "id": "element_grounding-0",
        "img_filename": "mobile/excel/Snipaste_2025-05-16_12-46-16.png",
        "instruction": "Locate the text input box in cell A1.",
        "application": "excel",
        "group": "element_grounding",
        "platform": "mobile",
        "ui_type": "text input",
        "bbox": [44, 388, 175, 418],
        "img_size": None,
        "target_present": True,
        "benchmark": "venusbench_gd",
    }

    refusal = next(e for e in venus_examples if e["group"] == "refusal_grounding")
    assert refusal == {
        "id": "refusal_grounding-0",
        "img_filename": "mobile/windy/windy_6e46ab9c-6482-4ba4-9c05-d0eee47eea33.png",
        "instruction": "Find the yellow circular icon next to 2:46 AM in the top-left corner of the screen.",
        "application": "windy",
        "group": "refusal_grounding",
        "platform": "mobile",
        "ui_type": "unknown",
        "bbox": None,
        "img_size": None,
        "target_present": False,
        "benchmark": "venusbench_gd",
    }


def test_venusbench_image_download_fills_img_size(venus_examples, monkeypatch):
    img_filename = "mobile/excel/Snipaste_2025-05-16_12-46-16.png"
    # Write a local stand-in image: the test covers the size fill, not the
    # download, so it must not need the network.
    image_path = CACHE / "venusbench_gd" / "images" / img_filename
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (3840, 2160)).save(image_path)
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda **kwargs: str(image_path)
    )
    example = next(e for e in venus_examples if e["img_filename"] == img_filename)
    assert example["img_size"] is None

    path = harness.load_dataset_image(example)

    assert path == str(image_path)
    assert example["img_size"] == [3840, 2160]

    record = harness.make_record(example, '{"x": 26, "y": 185}')
    assert record["bbox_xyxy_pixels"] == [44, 388, 175, 418]
    # grid (26, 185) -> pixel (99.8, 399.6), inside the box
    assert record["correct"] is True


def test_venusbench_non_ascii_image_path_downloads():
    img_filename = "desktop/Adobe_Illustrator_zh_Mac/图层.png"
    image_path = harness.download_file(
        f"https://huggingface.co/datasets/{harness.VENUSBENCH_DATASET_ID}"
        f"/resolve/{harness.VENUSBENCH_REVISION}/images/{img_filename}",
        CACHE / "venusbench_gd" / "images" / img_filename,
    )

    with Image.open(image_path) as image:
        assert image.size[0] > 0


def test_load_benchmark_examples_dispatches_and_rejects_unknown(venus_examples):
    assert (
        harness.load_benchmark_examples("venusbench_gd", CACHE)[0]["id"]
        == venus_examples[0]["id"]
    )
    with pytest.raises(ValueError, match="Unknown benchmark"):
        harness.load_benchmark_examples("nope", CACHE)


def test_osworld_g_polygon_rows_carry_the_official_outline(osworld_examples, osworld_paths):
    polygons = [e for e in osworld_examples if "polygon" in e]
    assert len(polygons) == 40
    annotations = {
        str(row["id"]): row
        for row in json.loads(osworld_paths["annotations"].read_text(encoding="utf-8"))
    }
    for example in polygons:
        expected = [float(v) for v in annotations[example["id"]]["box_coordinates"]]
        assert example["polygon"] == expected
        assert len(example["polygon"]) > 4
        # The bounding box stays the polygon envelope from the parquet.
        xs = example["polygon"][0::2]
        ys = example["polygon"][1::2]
        assert example["bbox"] == pytest.approx(
            [min(xs), min(ys), max(xs), max(ys)], abs=1e-6
        )
    # bbox rows and refusal rows carry no outline.
    assert all("polygon" not in e for e in osworld_examples if e["bbox"] is None)


def test_osworld_g_bbox_hit_rule_loads_no_outlines(osworld_paths):
    examples = harness.load_osworld_g_examples(
        osworld_paths["parquet"],
        osworld_paths["annotations"],
        osworld_paths["classification"],
        hit="bbox",
    )
    assert len(examples) == 564
    assert all("polygon" not in e for e in examples)


def test_osworld_g_refined_instructions_swap_the_text_only(osworld_examples, osworld_paths):
    refined = harness.load_osworld_g_examples(
        osworld_paths["parquet"],
        osworld_paths["annotations"],
        osworld_paths["classification"],
        refined_path=osworld_paths["refined"],
        instructions="refined",
    )

    assert [e["id"] for e in refined] == [e["id"] for e in osworld_examples]
    assert sum(1 for e in refined if not e["target_present"]) == 54
    first = refined[0]
    assert first["id"] == "0FOB4CLBT2-0"
    assert first["instruction"] == (
        'Click the button that including an icon of funnel on the right of the '
        '"search settings" bar'
    )
    assert first["bbox"] == osworld_examples[0]["bbox"]
    changed = sum(
        1
        for original, updated in zip(osworld_examples, refined)
        if original["instruction"] != updated["instruction"]
    )
    assert changed == 564 - 57

    with pytest.raises(ValueError, match="refined"):
        harness.load_osworld_g_examples(
            osworld_paths["parquet"],
            osworld_paths["annotations"],
            osworld_paths["classification"],
            instructions="refined",
        )
