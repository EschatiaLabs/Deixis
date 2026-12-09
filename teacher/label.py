"""Label deixis-data records with a pointer model and cache token logprobs.

Runs a Holo pointer model (teacher or student) with vLLM over the records of
a deixis-data dataset repo and writes per-record results under
labels/<tag>/<source>/ in the same repo. Records of one screenshot are kept
in consecutive requests so vLLM prefix caching encodes the image once.

Run from the repo root: python -m teacher.label --tag <tag> [options]
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from harness.eval_screenspot_pro import (
    SAMPLE_TOP_P,
    build_prompt,
    parse_answer,
    positive_float,
    positive_int,
)
from teacher import dataset as data
from teacher.scoring import (
    DEFAULT_POINT_TOLERANCE_PX,
    TOP_K_LOGPROBS,
    grid_to_pixels,
    logprob_payload,
    sample_stats,
    score_point,
    target_of,
)

DEFAULT_DATASET = "eschatialabs/deixis-data-v1"
DEFAULT_MODEL = "Hcompany/Holo-3.1-4B"
DEFAULT_REVISION = "8c88265a5a159bfd1492db9243733dd2e6e04a6e"
MAX_TOKENS = 128

# Variable-size lists, matching the data lane: fixed-size list columns with
# null entries are unreadable in some pyarrow versions.
OUTPUT_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("image_sha", pa.string()),
        ("instruction", pa.string()),
        ("lang", pa.string()),
        ("action", pa.string()),
        ("image_wh", pa.list_(pa.int64())),
        ("target_kind", pa.string()),
        ("bbox_xyxy", pa.list_(pa.float64())),
        ("point", pa.list_(pa.float64())),
        ("pred_grid", pa.list_(pa.int64())),
        ("pred_px", pa.list_(pa.float64())),
        ("hit", pa.bool_()),
        ("distance_px", pa.float64()),
        ("answer_text", pa.string()),
        ("answer_token_ids", pa.list_(pa.int32())),
        ("topk_token_ids", pa.list_(pa.list_(pa.int32()))),
        ("topk_logprobs", pa.list_(pa.list_(pa.float32()))),
        ("n_samples", pa.int64()),
        ("sample_hits", pa.list_(pa.bool_())),
        ("pass_at_k", pa.bool_()),
        ("hit_share", pa.float64()),
        ("model", pa.string()),
        ("model_revision", pa.string()),
        ("max_pixels", pa.int64()),
    ]
)


@dataclass
class LabelConfig:
    tag: str
    dataset: str = DEFAULT_DATASET
    dataset_revision: str = "main"
    dataset_root: Path | None = None
    model: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    out: Path = Path("labels-out")
    sources: list[str] | None = None
    limit_per_source: int | None = None
    batch_size: int = 64
    flush_records: int = 1000
    max_pixels: int | None = None
    samples: int = 1
    temperature: float = 0.0
    point_tolerance: float = DEFAULT_POINT_TOLERANCE_PX
    point_tolerance_by_source: dict[str, float] = field(default_factory=dict)


def nonnegative_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a nonnegative number") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative number")
    return number


def tolerance_override(value: str) -> tuple[str, float]:
    source, sep, tolerance = value.partition("=")
    if not sep or not source:
        raise argparse.ArgumentTypeError("must be SOURCE=PIXELS")
    try:
        number = float(tolerance)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be SOURCE=PIXELS") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("tolerance must be positive")
    return source, number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=os.environ.get("TEACHER_DATASET", DEFAULT_DATASET))
    parser.add_argument("--dataset-revision", default=os.environ.get("TEACHER_DATASET_REVISION", "main"))
    parser.add_argument("--dataset-root", type=Path, default=os.environ.get("TEACHER_DATASET_ROOT"))
    parser.add_argument("--model", default=os.environ.get("TEACHER_MODEL", DEFAULT_MODEL))
    parser.add_argument("--revision", default=os.environ.get("TEACHER_REVISION", DEFAULT_REVISION))
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", type=Path, default=os.environ.get("TEACHER_OUT", "labels-out"))
    parser.add_argument("--sources", default=os.environ.get("TEACHER_SOURCES"))
    parser.add_argument("--limit-per-source", type=positive_int, default=os.environ.get("TEACHER_LIMIT_PER_SOURCE"))
    parser.add_argument("--batch-size", type=positive_int, default=os.environ.get("TEACHER_BATCH_SIZE") or 64)
    parser.add_argument("--flush-records", type=positive_int, default=os.environ.get("TEACHER_FLUSH_RECORDS") or 1000)
    parser.add_argument("--max-pixels", type=positive_int, default=os.environ.get("TEACHER_MAX_PIXELS"))
    parser.add_argument("--samples", type=positive_int, default=os.environ.get("TEACHER_SAMPLES") or 1)
    parser.add_argument("--temperature", type=nonnegative_float, default=os.environ.get("TEACHER_TEMPERATURE") or 0.0)
    parser.add_argument("--point-tolerance", type=positive_float, default=os.environ.get("TEACHER_POINT_TOLERANCE") or DEFAULT_POINT_TOLERANCE_PX)
    parser.add_argument("--point-tolerance-source", type=tolerance_override, action="append", default=[])
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args(argv)
    args.sources = [item for item in args.sources.split(",") if item] if args.sources else None
    args.point_tolerance_by_source = dict(args.point_tolerance_source)
    del args.point_tolerance_source
    return args


def build_sampling_params(config: LabelConfig) -> Any:
    """Greedy or sampled constrained JSON params with top-k logprobs."""
    from harness.eval_screenspot_pro import constrained_params

    options: dict[str, Any] = {
        "n": config.samples,
        "temperature": config.temperature,
        "max_tokens": MAX_TOKENS,
        "logprobs": TOP_K_LOGPROBS,
    }
    if config.temperature > 0:
        options["top_p"] = SAMPLE_TOP_P
    return constrained_params(**options)


def load_engine(config: LabelConfig) -> Any:
    """Load vLLM with prefix caching so grouped screenshots encode once."""
    from vllm import LLM

    return LLM(
        model=config.model,
        revision=config.revision,
        dtype="bfloat16",
        max_model_len=32768,
        limit_mm_per_prompt={"image": 1},
        enable_prefix_caching=True,
        max_logprobs=TOP_K_LOGPROBS,
    )


def decode_image(blob: bytes) -> Any:
    import io

    from PIL import Image

    with Image.open(io.BytesIO(blob)) as image:
        return image.convert("RGB")


def iter_record_batches(
    image_stream: Iterator[tuple[str, bytes]],
    pending: dict[str, list[dict[str, Any]]],
    batch_size: int,
) -> Iterator[list[tuple[dict[str, Any], Any]]]:
    """Yield (record, image) batches with every image group kept together.

    Groups are never split, so all requests of one screenshot stay
    consecutive and vLLM prefix caching reuses its image tokens.
    """
    batch: list[tuple[dict[str, Any], Any]] = []
    for sha, blob in image_stream:
        records = pending.pop(sha, None)
        if records is None:
            continue
        image = decode_image(blob)
        if batch and len(batch) + len(records) > batch_size:
            yield batch
            batch = []
        batch.extend((record, image) for record in records)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def label_batch(
    items: list[tuple[dict[str, Any], Any]],
    llm: Any,
    sampling_params: Any,
    config: LabelConfig,
    tolerance: float,
) -> list[dict[str, Any]]:
    """Send one chat request for the batch and build one output row per record."""
    conversations = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_pil", "image_pil": image},
                    {"type": "text", "text": build_prompt(record["instruction"])},
                ],
            }
        ]
        for record, image in items
    ]
    chat_kwargs: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
    if config.max_pixels is not None:
        chat_kwargs["mm_processor_kwargs"] = {"max_pixels": config.max_pixels}
    outputs = llm.chat(conversations, sampling_params=sampling_params, **chat_kwargs)
    if len(outputs) != len(items):
        raise RuntimeError(
            f"vLLM returned {len(outputs)} outputs for {len(items)} conversations."
        )

    rows = []
    for (record, _image), output in zip(items, outputs):
        candidates = output.outputs
        if len(candidates) != config.samples:
            raise RuntimeError(
                f"vLLM returned {len(candidates)} samples for record {record['id']} "
                f"instead of {config.samples}."
            )
        target = target_of(record)
        answer_text = candidates[0].text
        grid = parse_answer(answer_text)
        hit, distance = score_point(grid, target, record["image_wh"], tolerance)
        sample_hits = [
            score_point(parse_answer(candidate.text), target, record["image_wh"], tolerance)[0]
            for candidate in candidates
        ]
        pass_at_k, hit_share = sample_stats(sample_hits)
        pred_px = grid_to_pixels(grid, record["image_wh"]) if grid is not None else None
        rows.append(
            {
                "id": str(record["id"]),
                "source": str(record["source"]),
                "image_sha": str(record["image_sha"]),
                "instruction": str(record["instruction"]),
                "lang": record.get("lang"),
                "action": record.get("action"),
                "image_wh": [int(value) for value in record["image_wh"]],
                "target_kind": target[0],
                "bbox_xyxy": [float(value) for value in record["bbox_xyxy"]]
                if record.get("bbox_xyxy")
                else None,
                "point": [float(value) for value in record["point"]]
                if record.get("point")
                else None,
                "pred_grid": [int(grid[0]), int(grid[1])] if grid is not None else None,
                "pred_px": [pred_px[0], pred_px[1]] if pred_px is not None else None,
                "hit": hit,
                "distance_px": distance,
                "answer_text": answer_text,
                **logprob_payload(candidates[0]),
                "n_samples": len(candidates),
                "sample_hits": sample_hits,
                "pass_at_k": pass_at_k,
                "hit_share": hit_share,
                "model": config.model,
                "model_revision": config.revision,
                "max_pixels": config.max_pixels,
            }
        )
    return rows


def flush_part(
    out_dir: Path,
    progress: dict[str, Any],
    rows: list[dict[str, Any]],
    api: Any,
    repo_id: str,
    path_prefix: str,
) -> None:
    """Write one parquet part, then update the resume manifest and upload."""
    part_name = f"part-{len(progress['parts']):05d}.parquet"
    part_path = out_dir / part_name
    table = pa.Table.from_pylist(rows, schema=OUTPUT_SCHEMA)
    pq.write_table(table, part_path)
    progress["parts"].append(
        {"file": part_name, "records": len(rows), "ids": [row["id"] for row in rows]}
    )
    data.write_progress(out_dir / data.PROGRESS_FILE, progress)
    if api is not None:
        data.upload_file(api, repo_id, part_path, f"{path_prefix}/{part_name}")
        data.upload_file(
            api, repo_id, out_dir / data.PROGRESS_FILE, f"{path_prefix}/{data.PROGRESS_FILE}"
        )


def label_source(
    config: LabelConfig,
    root: Path,
    source: str,
    llm: Any,
    sampling_params: Any,
    api: Any,
) -> dict[str, Any]:
    out_dir = data.source_out_dir(config.out, config.tag, source)
    path_prefix = f"{data.LABELS_DIR}/{config.tag}/{source}"
    if (out_dir / data.DONE_FILE).is_file() or data.fetch_remote_json(
        api, config.dataset, f"{path_prefix}/{data.DONE_FILE}"
    ):
        return {"source": source, "skipped": "done"}
    out_dir.mkdir(parents=True, exist_ok=True)

    records = data.load_records(root, source, config.limit_per_source)
    groups = data.group_by_image(records)
    labelable: dict[str, list[dict[str, Any]]] = {}
    skipped_no_target = 0
    for sha, group in groups.items():
        with_target = [record for record in group if target_of(record) is not None]
        skipped_no_target += len(group) - len(with_target)
        if with_target:
            labelable[sha] = with_target

    progress = data.read_progress(out_dir / data.PROGRESS_FILE) or data.fetch_remote_json(
        api, config.dataset, f"{path_prefix}/{data.PROGRESS_FILE}"
    ) or {"source": source, "tag": config.tag, "parts": []}
    done_ids = {record_id for part in progress["parts"] for record_id in part["ids"]}
    pending = {
        sha: [record for record in group if str(record["id"]) not in done_ids]
        for sha, group in labelable.items()
    }
    pending = {sha: group for sha, group in pending.items() if group}

    labeled = 0
    hits = 0
    pass_at_k_sum = 0
    hit_share_sum = 0.0
    buffer: list[dict[str, Any]] = []
    tolerance = config.point_tolerance_by_source.get(source, config.point_tolerance)
    if pending:
        stream = data.iter_images(root, source, set(pending))
        for items in iter_record_batches(stream, pending, config.batch_size):
            rows = label_batch(items, llm, sampling_params, config, tolerance)
            buffer.extend(rows)
            labeled += len(rows)
            hits += sum(int(row["hit"]) for row in rows)
            pass_at_k_sum += sum(int(row["pass_at_k"]) for row in rows)
            hit_share_sum += sum(row["hit_share"] for row in rows)
            if len(buffer) >= config.flush_records:
                flush_part(out_dir, progress, buffer, api, config.dataset, path_prefix)
                buffer = []
    if buffer:
        flush_part(out_dir, progress, buffer, api, config.dataset, path_prefix)

    missing_records = sum(len(group) for group in pending.values())
    summary: dict[str, Any] = {
        "source": source,
        "records_labeled": labeled,
        "records_resumed": len(done_ids),
        "skipped_no_target": skipped_no_target,
        "missing_image_records": missing_records,
        "parts": len(progress["parts"]),
        "accuracy": hits / labeled if labeled else None,
        "pass_at_k_rate": pass_at_k_sum / labeled if labeled else None,
        "hit_share_mean": hit_share_sum / labeled if labeled else None,
    }
    if config.limit_per_source is None:
        done_marker = {
            **summary,
            "complete": True,
            "records_total": len(done_ids) + labeled,
            "model": config.model,
            "model_revision": config.revision,
            "dataset": config.dataset,
            "dataset_revision": config.dataset_revision,
            "args": {
                "max_pixels": config.max_pixels,
                "samples": config.samples,
                "temperature": config.temperature,
                "point_tolerance": config.point_tolerance,
                "point_tolerance_by_source": config.point_tolerance_by_source,
            },
        }
        done_path = out_dir / data.DONE_FILE
        data.write_progress(done_path, done_marker)
        if api is not None:
            data.upload_file(api, config.dataset, done_path, f"{path_prefix}/{data.DONE_FILE}")
        summary["complete"] = True
    return summary


def run_labeling(
    config: LabelConfig, llm: Any, sampling_params: Any, api: Any = None
) -> dict[str, Any]:
    root = config.dataset_root or data.download_dataset(
        config.dataset, config.dataset_revision, config.out / ".cache"
    )
    sources = config.sources or data.list_sources(root)
    results = [
        label_source(config, root, source, llm, sampling_params, api)
        for source in sources
    ]
    return {
        "tag": config.tag,
        "model": config.model,
        "model_revision": config.revision,
        "dataset": config.dataset,
        "dataset_revision": config.dataset_revision,
        "samples": config.samples,
        "temperature": config.temperature,
        "max_pixels": config.max_pixels,
        "sources": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    options = vars(args)
    no_upload = options.pop("no_upload")
    config = LabelConfig(**options)
    from harness.eval_screenspot_pro import (
        ensure_runtime_packages,
        require_supported_gpu,
    )

    try:
        _torch, gpu_name = require_supported_gpu()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"GPU: {gpu_name}", flush=True)
    ensure_runtime_packages("vllm")

    print(f"Loading {config.model}@{config.revision} with vLLM.", flush=True)
    llm = load_engine(config)
    sampling_params = build_sampling_params(config)

    api = None
    if not no_upload:
        from huggingface_hub import HfApi

        api = HfApi()
    summary = run_labeling(config, llm, sampling_params, api)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
