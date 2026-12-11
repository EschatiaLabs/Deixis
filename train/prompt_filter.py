"""Prompt filter for stage C GRPO (plan R-02, R-12b).

Two subcommands:

- pass8: sample --num-generations answers per record of the mix with the base
  model (offline vLLM, the same max_pixels as the training length filter) and
  write one {"id": ..., "hits": k} JSON line per record. Runs on Colab.
- select: keep the records whose hit count is inside [--min-hits, --max-hits]
  (by default 0 < hits < num_generations, the prompts the start checkpoint
  sometimes solves) and write the --prompt-filter file grpo.py and sft.py read.

The hit rule is the training one (train/rewards.py): a click inside the box,
or not_found on an absent target.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .format import CHAT_TEMPLATE_KWARGS, apply_max_pixels
from .rewards import NOT_FOUND, ClickRewardConfig, click_score, parse_output
from .sft import DEFAULT_DATA_REPO, DEFAULT_MODEL, DEFAULT_REVISION

BINARY = ClickRewardConfig(mode="binary")


def record_hits(example: dict[str, Any], texts: Sequence[str]) -> int:
    """How many of the sampled answers solve the record: a hit, or not_found on an absent target."""
    box, point = example["target_box"], example["target_point"]
    absent = box is None and point is None
    hits = 0
    for text in texts:
        parsed = parse_output(text)
        if absent:
            hits += 1 if parsed == NOT_FOUND else 0
        else:
            hits += 1 if click_score(parsed if isinstance(parsed, tuple) else None, box, point, BINARY)[1] else 0
    return hits


def pass8_rows(
    items: Sequence[tuple[str, dict[str, Any]]],
    generate: Callable[[list[tuple[Any, Any]]], list[list[str]]],
    num_generations: int = 8,
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    """One {"id", "hits"} row per (record_id, example); generate answers the prompts.

    generate takes a batch of (messages, image) pairs and returns one list of
    num_generations completion texts per pair.
    """
    rows = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        answers = generate([(example["prompt"], example["images"][0]) for _, example in chunk])
        if len(answers) != len(chunk):
            raise ValueError(f"generate answered {len(answers)} prompts, expected {len(chunk)}")
        for (record_id, example), texts in zip(chunk, answers, strict=True):
            if len(texts) != num_generations:
                raise ValueError(f"record {record_id}: {len(texts)} answers, expected {num_generations}")
            rows.append({"id": record_id, "hits": record_hits(example, texts)})
    return rows


def write_hits(rows: Sequence[dict[str, Any]], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"PASS8 wrote {len(rows)} records to {path}", flush=True)


def select_ids(
    hits_path: Path,
    out_path: Path,
    num_generations: int = 8,
    min_hits: int | None = None,
    max_hits: int | None = None,
) -> list[str]:
    """Write the --prompt-filter file with the records whose hit count is in [min_hits, max_hits].

    The defaults (1 and num_generations - 1) keep the records the start
    checkpoint sometimes solves; --min-hits 1 --max-hits 3 picks the hard set.
    """
    min_hits = 1 if min_hits is None else min_hits
    max_hits = num_generations - 1 if max_hits is None else max_hits
    if not 0 <= min_hits <= max_hits <= num_generations:
        raise ValueError(f"need 0 <= min_hits <= max_hits <= {num_generations}, got {min_hits}..{max_hits}")
    kept = []
    total = 0
    with Path(hits_path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            total += 1
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{hits_path}:{number} is not JSON") from exc
            if not isinstance(entry, dict) or "id" not in entry or "hits" not in entry:
                raise ValueError(f'{hits_path}:{number} must be {{"id": ..., "hits": k}}')
            hits = entry["hits"]
            if not isinstance(hits, int) or isinstance(hits, bool) or not 0 <= hits <= num_generations:
                raise ValueError(f"{hits_path}:{number} hits must be an integer in [0, {num_generations}]")
            if min_hits <= hits <= max_hits:
                kept.append(str(entry["id"]))
    if not kept:
        raise ValueError(f"{hits_path} has no record with {min_hits} <= hits <= {max_hits}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_path).open("w", encoding="utf-8") as out:
        out.writelines(json.dumps({"id": record_id}) + "\n" for record_id in kept)
    print(f"FILTER kept {len(kept)}/{total} records with {min_hits} <= hits <= {max_hits}", flush=True)
    return kept


def vllm_generator(args, processor) -> Callable[[list[tuple[Any, Any]]], list[list[str]]]:
    """generate(prompts) backed by an offline vLLM engine running the base model.

    The engine renders images with the same max_pixels as the length filter
    (R-11). Imported lazily: vLLM only exists on the GPU boxes.
    """
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        revision=args.revision,
        max_model_len=args.vllm_max_model_length,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        mm_processor_kwargs={"max_pixels": args.max_pixels} if args.max_pixels is not None else None,
        trust_remote_code=False,
    )
    sampling = SamplingParams(
        n=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_completion_length,
        seed=args.seed,
    )

    def generate(prompts: list[tuple[Any, Any]]) -> list[list[str]]:
        requests = []
        for messages, image in prompts:
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS
            )
            requests.append({"prompt": text, "multi_modal_data": {"image": image}})
        outputs = llm.generate(requests, sampling)
        return [[output.text for output in request.outputs] for request in outputs]

    return generate


def run_pass8(args) -> list[dict[str, Any]]:
    """Build the training pool exactly as grpo.py does, sample it, write the hits JSONL."""
    from huggingface_hub import HfApi
    from transformers import AutoProcessor

    from . import grpo  # deferred: pulls trl

    processor = AutoProcessor.from_pretrained(
        args.model, revision=args.revision, token=True, trust_remote_code=False
    )
    apply_max_pixels(processor, args.max_pixels)
    build_args = SimpleNamespace(
        mix=args.mix,
        prompt_filter=None,
        data_repo=args.data_repo,
        data_cache=args.data_cache,
        max_length=args.max_length,
        use_vllm=True,  # the pool is the one training sees, vLLM length cap included
        vllm_max_model_length=args.vllm_max_model_length,
        max_completion_length=args.max_completion_length,
        seed=args.seed,
        limit_per_source=args.limit_per_source,
        prompt_mode=args.prompt_mode,
        refusal_reward=args.refusal_reward,
    )
    dataset = grpo.build_datasets(build_args, HfApi(), processor)
    ids = dataset.data.column("id").to_pylist()
    items = [(ids[index], dataset[index]) for index in range(len(dataset))]
    rows = pass8_rows(items, vllm_generator(args, processor), args.num_generations, args.batch_size)
    write_hits(rows, args.out)
    return rows


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="hits JSONL -> --prompt-filter file")
    select.add_argument("--hits", type=Path, required=True)
    select.add_argument("--out", type=Path, required=True)
    select.add_argument("--num-generations", type=int, default=8)
    select.add_argument("--min-hits", type=int, default=None, help="keep records with at least this many hits (default 1)")
    select.add_argument(
        "--max-hits", type=int, default=None, help="keep records with at most this many hits (default num_generations - 1)"
    )
    pass8 = sub.add_parser("pass8", help="sample the mix with the base model, write the hits JSONL")
    pass8.add_argument("--mix", required=True, help="YAML with data mix weights per source")
    pass8.add_argument("--out", type=Path, required=True)
    pass8.add_argument("--model", default=DEFAULT_MODEL)
    pass8.add_argument("--revision", default=DEFAULT_REVISION)
    pass8.add_argument("--data-repo", default=DEFAULT_DATA_REPO)
    pass8.add_argument("--data-cache", type=Path, default=Path("~/.cache/deixis-train").expanduser())
    pass8.add_argument("--limit-per-source", type=int, default=None, help="cap records per source")
    pass8.add_argument("--max-pixels", type=int, default=None, help="HARNESS_MAX_PIXELS semantics")
    pass8.add_argument("--max-length", type=int, default=16384)
    pass8.add_argument("--prompt-mode", default="plain", choices=["plain", "refusal"])
    pass8.add_argument("--refusal-reward", action="store_true", help="keep negative records in the pool")
    pass8.add_argument("--num-generations", type=int, default=8, help="answers sampled per record")
    pass8.add_argument("--temperature", type=float, default=0.7)
    pass8.add_argument("--top-p", type=float, default=1.0)
    pass8.add_argument("--max-completion-length", type=int, default=128)
    pass8.add_argument("--vllm-max-model-length", type=int, default=8192)
    pass8.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.9)
    pass8.add_argument("--batch-size", type=int, default=64, help="records per vLLM generate call")
    pass8.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "select":
        select_ids(args.hits, args.out, args.num_generations, args.min_hits, args.max_hits)
    else:
        run_pass8(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
