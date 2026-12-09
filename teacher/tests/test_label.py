import math
import os
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub.errors import EntryNotFoundError
from PIL import Image

from teacher.label import LabelConfig, run_labeling

RECORD_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("image_sha", pa.string()),
        ("image_wh", pa.list_(pa.int64())),
        ("instruction", pa.string()),
        ("bbox_xyxy", pa.list_(pa.float64())),
        ("point", pa.list_(pa.float64())),
        ("drag_start", pa.list_(pa.float64())),
        ("drag_end", pa.list_(pa.float64())),
        ("action", pa.string()),
        ("lang", pa.string()),
    ]
)
IMAGE_SCHEMA = pa.schema([("image_sha", pa.string()), ("image", pa.binary())])

RED = (200, 0, 0)
GREEN = (0, 200, 0)
BLUE = (0, 0, 200)
YELLOW = (200, 200, 0)

ANSWERS = {
    "click the red save button": ['{"x": 375, "y": 500}'],
    "click the green cancel icon": ['{"x": 900, "y": 900}'],
    "open the red menu": ['{"x": 250, "y": 500}'],
    "tap the blue link": ['{"x": 125, "y": 200}'],
    "press the red ok": ['{"x": 0, "y": 0}'],
    "choose the yellow tab": ['{"x": 100, "y": 100}'],
}


class FakeLogprob:
    def __init__(self, logprob):
        self.logprob = logprob


class FakeCompletion:
    def __init__(self, text):
        self.text = text
        self.token_ids = [10, 11, 12]
        self.logprobs = [
            {10: FakeLogprob(-0.1), 99: FakeLogprob(-1.0)},
            {11: FakeLogprob(-0.2), 97: FakeLogprob(-0.9)},
            {12: FakeLogprob(-0.05), 96: FakeLogprob(-1.1)},
        ]


class FakeLLM:
    """vLLM stub: answers keyed by instruction, records every chat call."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def chat(self, conversations, sampling_params=None, **kwargs):
        n = getattr(sampling_params, "n", 1) or 1
        self.calls.append({"conversations": conversations, "n": n, "kwargs": kwargs})
        outputs = []
        for conversation in conversations:
            content = conversation[0]["content"]
            # read a pixel so the fake fails like vLLM would if the image were not a PIL image
            content[0]["image_pil"].getpixel((0, 0))
            instruction = content[1]["text"].split("\n")[-1]
            texts = self.answers[instruction]
            candidates = [FakeCompletion(texts[i % len(texts)]) for i in range(n)]
            outputs.append(SimpleNamespace(outputs=candidates))
        return outputs

    def instructions(self):
        return [
            conversation[0]["content"][1]["text"].split("\n")[-1]
            for call in self.calls
            for conversation in call["conversations"]
        ]

    def colors(self):
        return [
            conversation[0]["content"][0]["image_pil"].getpixel((0, 0))
            for call in self.calls
            for conversation in call["conversations"]
        ]


class FakeApi:
    """HfApi stub: keeps uploaded files in memory, serves them back."""

    def __init__(self):
        self.files = {}

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        self.files[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def hf_hub_download(self, repo_id, filename, repo_type):
        if filename not in self.files:
            raise EntryNotFoundError(f"{filename} is absent")
        cache = Path(self._cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        target = cache / filename.replace("/", "__")
        target.write_bytes(self.files[filename])
        return str(target)


def png_bytes(color, size=(40, 30)):
    import io

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def record(id, source, sha, instruction, wh, bbox=None, point=None, drag=None):
    return {
        "id": id,
        "source": source,
        "image_sha": sha,
        "image_wh": list(wh),
        "instruction": instruction,
        "bbox_xyxy": bbox,
        "point": point,
        "drag_start": drag[0] if drag else None,
        "drag_end": drag[1] if drag else None,
        "action": "drag" if drag else "click",
        "lang": "en",
    }


def write_source(root, name, records, images):
    source_dir = root / "data" / name
    source_dir.mkdir(parents=True)
    table = pa.Table.from_pylist(records, schema=RECORD_SCHEMA)
    pq.write_table(table, source_dir / "train-00000.parquet")
    image_rows = [{"image_sha": sha, "image": png_bytes(color)} for sha, color in images]
    pq.write_table(
        pa.Table.from_pylist(image_rows, schema=IMAGE_SCHEMA),
        source_dir / "images-00000.parquet",
    )


def make_dataset(root):
    """Two tiny sources; record order interleaves images, image order differs."""
    write_source(
        root,
        "src_a",
        [
            record("a1", "src_a", "sha_a", "click the red save button", (400, 300),
                   bbox=[100.0, 100.0, 200.0, 200.0]),
            record("a2", "src_a", "sha_b", "click the green cancel icon", (400, 300),
                   bbox=[0.0, 0.0, 100.0, 100.0]),
            record("a3", "src_a", "sha_a", "open the red menu", (400, 300),
                   bbox=[100.0, 100.0, 200.0, 200.0]),
            record("a4", "src_a", "sha_c", "tap the blue link", (400, 300),
                   point=[50.0, 60.0]),
            record("a5", "src_a", "sha_a", "press the red ok", (400, 300),
                   bbox=[100.0, 100.0, 200.0, 200.0]),
            record("a6", "src_a", "sha_b", "drag the green slider", (400, 300),
                   drag=([10.0, 10.0], [90.0, 90.0])),
        ],
        images=[("sha_b", GREEN), ("sha_a", RED), ("sha_c", BLUE)],
    )
    write_source(
        root,
        "src_b",
        [
            record("b1", "src_b", "sha_d", "choose the yellow tab", (200, 200),
                   point=[20.0, 20.0]),
            record("b2", "src_b", "sha_missing", "ghost record", (200, 200),
                   bbox=[0.0, 0.0, 10.0, 10.0]),
        ],
        images=[("sha_d", YELLOW)],
    )


def make_config(tmp_path, **overrides):
    params = {
        "tag": "testtag",
        "dataset": "org/fake",
        "dataset_root": tmp_path / "ds",
        "model": "org/model",
        "revision": "rev123",
        "out": tmp_path / "out",
        "batch_size": 10,
    }
    params.update(overrides)
    return LabelConfig(**params)


def run(config, answers=ANSWERS, api=None):
    llm = FakeLLM(answers)
    summary = run_labeling(config, llm, SimpleNamespace(n=config.samples), api)
    return llm, summary


def read_rows(out_dir, source):
    rows = []
    for part in sorted((out_dir / "labels" / "testtag" / source).glob("part-*.parquet")):
        rows.extend(pq.read_table(part).to_pylist())
    return {row["id"]: row for row in rows}


def test_conversations_group_records_of_one_image(tmp_path):
    make_dataset(tmp_path / "ds")
    config = make_config(tmp_path, sources=["src_a"])
    llm, _summary = run(config)

    assert llm.instructions() == [
        "click the green cancel icon",
        "click the red save button",
        "open the red menu",
        "press the red ok",
        "tap the blue link",
    ]
    assert llm.colors() == [GREEN, RED, RED, RED, BLUE]
    # Consecutive compression keeps each image once: no group is split.
    compressed = [color for index, color in enumerate(llm.colors())
                  if index == 0 or color != llm.colors()[index - 1]]
    assert compressed == [GREEN, RED, BLUE]
    assert len(llm.calls) == 1


def test_batches_never_split_an_image_group(tmp_path):
    make_dataset(tmp_path / "ds")
    config = make_config(tmp_path, sources=["src_a"], batch_size=2)
    llm, _summary = run(config)

    assert [len(call["conversations"]) for call in llm.calls] == [1, 3, 1]
    assert llm.colors() == [GREEN, RED, RED, RED, BLUE]


def test_end_to_end_rows_and_done_marker(tmp_path):
    make_dataset(tmp_path / "ds")
    config = make_config(tmp_path, sources=["src_a"], max_pixels=1000000)
    _llm, summary = run(config)

    rows = read_rows(config.out, "src_a")
    assert set(rows) == {"a1", "a2", "a3", "a4", "a5"}

    a1 = rows["a1"]
    assert a1["hit"] is True
    assert a1["distance_px"] == 0.0
    assert a1["pred_grid"] == [375, 500]
    assert a1["pred_px"] == [150.0, 150.0]
    assert a1["target_kind"] == "bbox"
    assert a1["bbox_xyxy"] == [100.0, 100.0, 200.0, 200.0]
    assert a1["image_wh"] == [400, 300]
    assert a1["answer_token_ids"] == [10, 11, 12]
    assert len(a1["topk_token_ids"]) == 3
    assert a1["topk_token_ids"][0] == [10, 99]
    assert a1["topk_logprobs"][0] == pytest.approx([-0.1, -1.0])
    assert a1["n_samples"] == 1
    assert a1["sample_hits"] == [True]
    assert a1["pass_at_k"] is True
    assert a1["hit_share"] == 1.0
    assert a1["model"] == "org/model"
    assert a1["model_revision"] == "rev123"
    assert a1["max_pixels"] == 1000000

    a2 = rows["a2"]
    assert a2["hit"] is False
    assert a2["distance_px"] == math.hypot(260.0, 170.0)

    a3 = rows["a3"]
    assert a3["hit"] is True  # left edge of the box, inclusive

    a4 = rows["a4"]
    assert a4["target_kind"] == "point"
    assert a4["point"] == [50.0, 60.0]
    assert a4["hit"] is True

    source_summary = summary["sources"][0]
    assert source_summary["records_labeled"] == 5
    assert source_summary["skipped_no_target"] == 1
    assert source_summary["accuracy"] == 0.6
    assert source_summary["complete"] is True
    done = config.out / "labels" / "testtag" / "src_a" / "_DONE"
    assert done.is_file()

    chat_kwargs = _llm.calls[0]["kwargs"]
    assert chat_kwargs["mm_processor_kwargs"] == {"max_pixels": 1000000}
    assert chat_kwargs["chat_template_kwargs"] == {"enable_thinking": False}


def test_point_tolerance_override_per_source(tmp_path):
    make_dataset(tmp_path / "ds")
    # pixel (30, 20), 10 px from the target point
    answers = {"choose the yellow tab": ['{"x": 150, "y": 100}']}

    config = make_config(tmp_path, sources=["src_b"])
    _llm, summary = run(config, answers=answers)
    assert summary["sources"][0]["accuracy"] == 1.0

    strict = make_config(
        tmp_path,
        sources=["src_b"],
        out=tmp_path / "out-strict",
        point_tolerance_by_source={"src_b": 5.0},
    )
    _llm, summary = run(strict, answers=answers)
    assert summary["sources"][0]["accuracy"] == 0.0
    row = read_rows(strict.out, "src_b")["b1"]
    assert row["hit"] is False
    assert row["distance_px"] == 10.0


def test_resume_after_limited_run_and_done_skip(tmp_path):
    make_dataset(tmp_path / "ds")
    limited = make_config(tmp_path, sources=["src_a"], limit_per_source=4, flush_records=2)
    llm1, summary1 = run(limited)
    assert sorted(llm1.instructions()) == [
        "click the green cancel icon",
        "click the red save button",
        "open the red menu",
        "tap the blue link",
    ]
    assert summary1["sources"][0]["records_labeled"] == 4
    assert "complete" not in summary1["sources"][0]
    out_dir = limited.out / "labels" / "testtag" / "src_a"
    assert not (out_dir / "_DONE").exists()
    assert (out_dir / "_progress.json").is_file()

    full = make_config(tmp_path, sources=["src_a"])
    llm2, summary2 = run(full)
    assert llm2.instructions() == ["press the red ok"]
    assert summary2["sources"][0]["records_resumed"] == 4
    assert summary2["sources"][0]["records_labeled"] == 1
    rows = read_rows(full.out, "src_a")
    assert set(rows) == {"a1", "a2", "a3", "a4", "a5"}
    assert (full.out / "labels" / "testtag" / "src_a" / "_DONE").is_file()

    llm3, summary3 = run(full)
    assert llm3.calls == []
    assert summary3["sources"][0]["skipped"] == "done"


def test_resume_from_remote_progress_after_local_wipe(tmp_path):
    make_dataset(tmp_path / "ds")
    api = FakeApi()
    api._cache_dir = tmp_path / "hf-cache"
    limited = make_config(tmp_path, sources=["src_a"], limit_per_source=4)
    run(limited, api=api)
    assert "labels/testtag/src_a/_progress.json" in api.files

    import shutil

    shutil.rmtree(limited.out)
    full = make_config(tmp_path, sources=["src_a"])
    llm2, summary2 = run(full, api=api)
    assert llm2.instructions() == ["press the red ok"]
    assert summary2["sources"][0]["records_labeled"] == 1
    assert "labels/testtag/src_a/_DONE" in api.files


def test_pass_at_k_counts_with_samples(tmp_path):
    make_dataset(tmp_path / "ds")
    answers = dict(ANSWERS)
    answers["click the red save button"] = [
        '{"x": 375, "y": 500}',
        '{"x": 0, "y": 0}',
        '{"x": 0, "y": 0}',
    ]
    answers["press the red ok"] = [
        '{"x": 0, "y": 0}',
        '{"x": 0, "y": 0}',
        '{"x": 375, "y": 500}',
    ]
    config = make_config(tmp_path, sources=["src_a"], samples=3, temperature=1.0)
    llm, summary = run(config, answers=answers)

    assert all(call["n"] == 3 for call in llm.calls)
    rows = read_rows(config.out, "src_a")
    a1 = rows["a1"]
    assert a1["hit"] is True
    assert a1["sample_hits"] == [True, False, False]
    assert a1["pass_at_k"] is True
    assert a1["hit_share"] == 1 / 3
    assert a1["n_samples"] == 3

    a5 = rows["a5"]
    assert a5["hit"] is False
    assert a5["sample_hits"] == [False, False, True]
    assert a5["pass_at_k"] is True
    assert a5["hit_share"] == 1 / 3

    a2 = rows["a2"]
    assert a2["sample_hits"] == [False, False, False]
    assert a2["pass_at_k"] is False
    assert a2["hit_share"] == 0.0
    assert summary["sources"][0]["pass_at_k_rate"] == 0.8


def test_missing_image_records_are_counted_not_labeled(tmp_path):
    make_dataset(tmp_path / "ds")
    config = make_config(tmp_path, sources=["src_b"])
    llm, summary = run(config)

    assert llm.instructions() == ["choose the yellow tab"]
    source_summary = summary["sources"][0]
    assert source_summary["records_labeled"] == 1
    assert source_summary["missing_image_records"] == 1
    assert source_summary["complete"] is True
    assert set(read_rows(config.out, "src_b")) == {"b1"}


def test_uploads_parts_progress_and_done(tmp_path):
    make_dataset(tmp_path / "ds")
    api = FakeApi()
    api._cache_dir = tmp_path / "hf-cache"
    config = make_config(tmp_path, sources=["src_b"])
    run(config, api=api)

    assert set(api.files) == {
        "labels/testtag/src_b/part-00000.parquet",
        "labels/testtag/src_b/_progress.json",
        "labels/testtag/src_b/_DONE",
    }


def test_parse_args_builds_config_fields(monkeypatch):
    from teacher.label import parse_args

    for name in list(os.environ):
        if name.startswith("TEACHER_"):
            monkeypatch.delenv(name)
    args = parse_args(
        [
            "--tag", "t1",
            "--sources", "src_a,src_b",
            "--samples", "4",
            "--temperature", "1.0",
            "--point-tolerance-source", "src_a=15",
            "--limit-per-source", "50",
        ]
    )
    assert args.tag == "t1"
    assert args.sources == ["src_a", "src_b"]
    assert args.samples == 4
    assert args.temperature == 1.0
    assert args.point_tolerance_by_source == {"src_a": 15.0}
    assert args.limit_per_source == 50
    assert args.batch_size == 64
    assert args.max_pixels is None
