"""Stage A SFT for Holo-3.1 (Qwen3_5ForConditionalGeneration) with TRL + PEFT.

Trains on the private deixis data mix with the harness prompt/answer format,
checkpoints to a private HF model repo every N minutes and once more at the
end of the run, and resumes from the latest checkpoint there. --teacher-labels
distills on the teacher's own answers with the cached top-k (train/kd.py).
See train/NOTES.md for the framework decision.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .callbacks import (
    HubPushCallback,
    ThroughputCallback,
    TimeBasedCheckpointCallback,
    save_final_checkpoint,
)
from .data import (
    ImageStore,
    build_sft_dataset,
    download_files,
    drop_overlength,
    filter_langs,
    iter_records,
    load_mix,
    mix_order,
    shard_files,
    split_records,
)
from .format import PROMPT_MODES, apply_max_pixels
from .hub import fetch_latest_checkpoint

DEFAULT_MODEL = "Hcompany/Holo-3.1-0.8B"
DEFAULT_REVISION = "72da4c53b351eb60e10a7022279019633c479292"
DEFAULT_DATA_REPO = "eschatialabs/deixis-data-v1"
DEFAULT_TARGETS = "q_proj,k_proj,v_proj,o_proj,in_proj,out_proj,gate_proj,up_proj,down_proj"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--data-repo", default=DEFAULT_DATA_REPO)
    parser.add_argument("--mix", required=True, help="YAML with data mix weights per source")
    parser.add_argument("--data-cache", type=Path, default=Path("~/.cache/deixis-train").expanduser())
    parser.add_argument("--output-dir", type=Path, default=Path("/content/deixis-sft"))
    parser.add_argument("--ckpt-repo", required=True, help="private HF model repo for checkpoints")
    parser.add_argument("--ckpt-interval-minutes", type=float, default=20.0)
    parser.add_argument("--heldout-frac", type=float, default=0.01)
    parser.add_argument(
        "--langs",
        default="",
        help="comma-separated language codes to keep (empty = keep all); records without a lang count as en",
    )
    parser.add_argument("--limit-per-source", type=int, default=None, help="cap records per source (smoke runs)")
    parser.add_argument(
        "--include-ids",
        type=Path,
        default=None,
        help='JSONL of record ids to train on, one id or {"id": ...} per line (same format as grpo.py --prompt-filter)',
    )
    parser.add_argument("--max-pixels", type=int, default=None, help="HARNESS_MAX_PIXELS semantics")
    parser.add_argument("--max-length", type=int, default=16384, help="drop samples whose rendered length exceeds this")
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="plain",
        help="refusal adds the not_found option to every prompt (docs/answer-format.md)",
    )
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default=DEFAULT_TARGETS)
    parser.add_argument("--full-ft", action="store_true", help="full fine-tune instead of LoRA")
    parser.add_argument("--train-vision", action="store_true", help="unfreeze the vision tower")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, default=50, help="0 disables held-out eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampling",
        choices=("random", "mix"),
        default="random",
        help="mix reads the mix_order interleave in order (train_sampling_strategy=sequential) so the mix "
        "weights set the source shares; random shuffles the epoch and each source's share is its record count",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--attn-impl", default=None)
    parser.add_argument(
        "--teacher-labels",
        default=None,
        help="tag under labels/ in the data repo: distill on the teacher's own answers (train/kd.py)",
    )
    parser.add_argument(
        "--labels-repo",
        default=None,
        help="dataset repo holding labels/<tag>/ when it is not --data-repo",
    )
    parser.add_argument("--kd-weight", type=float, default=0.5, help="weight of the KL term with --teacher-labels")
    parser.add_argument("--kd-temperature", type=float, default=1.0, help="temperature of the KL term")
    parser.add_argument(
        "--kd-only-hits",
        action="store_true",
        help="distill only where the teacher's point hits the record's target; other labeled records keep the label loss",
    )
    args = parser.parse_args(argv)
    if not 0.0 <= args.kd_weight <= 1.0:
        parser.error("--kd-weight must be in [0, 1]")
    if args.kd_temperature <= 0:
        parser.error("--kd-temperature must be positive")
    if args.kd_only_hits and args.teacher_labels is None:
        parser.error("--kd-only-hits needs --teacher-labels")
    return args


def freeze_vision_tower(model) -> int:
    visual = getattr(getattr(model, "model", model), "visual", None)
    if visual is None:
        raise RuntimeError("cannot find the vision tower (model.visual) to freeze it")
    for parameter in visual.parameters():
        parameter.requires_grad_(False)
    return sum(p.numel() for p in visual.parameters())


def disable_use_cache(model) -> None:
    for config in (model.config, getattr(model.config, "text_config", None)):
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = False


def mix_share_line(ordered: list[dict], mix: dict[str, float], args: argparse.Namespace) -> str:
    """Source shares over the first max_steps x batch x grad_accum examples the Trainer reads."""
    if args.sampling == "random":
        return "MIX sampling=random first_n_share=uniform by record count"
    window = len(ordered)
    if args.max_steps > 0:
        window = min(window, args.max_steps * args.batch_size * args.grad_accum)
    counts = Counter(record["source"] for record in ordered[:window])
    share = ",".join(f"{source}:{counts.get(source, 0) / max(window, 1):.3f}" for source in mix)
    return f"MIX sampling=mix first_n_share={share}"


def filter_langs_by_source(
    records_by_source: dict[str, list[dict]], langs: str
) -> dict[str, list[dict]]:
    """Apply --langs to every source before the held-out split is drawn.

    A source left with 0 records is dropped with a printed note, never an error.
    """
    codes = [code.strip() for code in langs.split(",") if code.strip()]
    if not codes:
        return records_by_source
    kept_by_source = {}
    for source, records in records_by_source.items():
        kept = filter_langs(records, codes)
        print(f"LANGS {source} kept={len(kept)} of {len(records)}", flush=True)
        if not kept:
            print(f"LANGS {source} dropped: no records left after the language filter", flush=True)
            continue
        kept_by_source[source] = kept
    return kept_by_source


def filter_include_ids(
    records_by_source: dict[str, list[dict]], path: Path
) -> dict[str, list[dict]]:
    """Keep only the records --include-ids lists, before the held-out split is drawn."""
    from .grpo import apply_prompt_filter, load_prompt_filter  # deferred: pulls trl

    kept = apply_prompt_filter(records_by_source, load_prompt_filter(path))
    counts = {source: len(records) for source, records in kept.items()}
    print(f"DATA include_ids kept per source: {counts}", flush=True)
    return kept


def build_datasets(args, api, processor):
    mix = load_mix(args.mix)
    if "negatives" in mix and args.prompt_mode == "plain":
        print("WARN negatives in the mix with --prompt-mode plain: the prompt does not offer not_found", flush=True)
    records_by_source = {}
    stores = {}
    for source in mix:
        record_files, image_files = shard_files(api, args.data_repo, source)
        record_paths = download_files(args.data_repo, record_files, args.data_cache / source)
        image_paths = download_files(args.data_repo, image_files, args.data_cache / source)
        records_by_source[source] = list(iter_records(record_paths))
        stores[source] = ImageStore(image_paths)
        print(f"DATA {source}: {len(records_by_source[source])} records", flush=True)
    records_by_source = filter_langs_by_source(records_by_source, args.langs)
    if args.include_ids is not None:
        records_by_source = filter_include_ids(records_by_source, args.include_ids)
    records_by_source = drop_overlength(records_by_source, processor, args.max_length, args.prompt_mode)
    train_by_source, heldout = split_records(
        records_by_source, args.heldout_frac, args.seed, args.limit_per_source
    )
    ordered = mix_order(train_by_source, mix, args.seed)
    heldout_per_source = {source: 0 for source in train_by_source}
    for record in heldout:
        heldout_per_source[record["source"]] += 1
    print(
        f"DATA train={len(ordered)} heldout={len(heldout)} sources={len(train_by_source)} "
        f"heldout_per_source={heldout_per_source} prompt_mode={args.prompt_mode}",
        flush=True,
    )
    print(mix_share_line(ordered, mix, args), flush=True)
    teacher_labels = None
    if args.teacher_labels is not None:
        from .kd import load_teacher_labels, select_distillable

        # Held-out records stay CE only so the eval loss keeps its meaning.
        labels = load_teacher_labels(
            args.labels_repo or args.data_repo, args.teacher_labels, mix, args.data_cache / "labels"
        )
        teacher_labels = select_distillable(
            ordered, labels, processor, args.teacher_labels, args.kd_only_hits
        )
    train_dataset = build_sft_dataset(ordered, stores, teacher_labels, args.prompt_mode)
    eval_dataset = (
        build_sft_dataset(heldout, stores, None, args.prompt_mode) if heldout and args.eval_steps > 0 else None
    )
    return train_dataset, eval_dataset


def main(argv=None) -> int:
    args = parse_args(argv)

    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    api = HfApi()
    processor = AutoProcessor.from_pretrained(
        args.model, revision=args.revision, token=True, trust_remote_code=False
    )
    apply_max_pixels(processor, args.max_pixels)
    train_dataset, eval_dataset = build_datasets(args, api, processor)

    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=torch.bfloat16,
        token=True,
        trust_remote_code=False,
        attn_implementation=args.attn_impl,
    )
    if not args.train_vision:
        frozen = freeze_vision_tower(model)
        print(f"MODEL vision tower frozen ({frozen} parameters)", flush=True)
    disable_use_cache(model)

    peft_config = None
    if not args.full_ft:
        peft_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[name.strip() for name in args.lora_target_modules.split(",") if name.strip()],
        )

    collator = DataCollatorForVisionLanguageModeling(
        processor=processor,
        # Never truncate: cutting input_ids leaves the image features intact
        # and crashes the forward (trl/trainer/sft_trainer.py:499-506 slices
        # input_ids to max_length). Over-length samples are dropped up front.
        max_length=None,
        completion_only_loss=True,
    )

    config = SFTConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        seed=args.seed,
        data_seed=args.seed,
        # mix keeps the mix_order interleave: the Trainer reads the epoch in
        # dataset order instead of shuffling it away.
        train_sampling_strategy="sequential" if args.sampling == "mix" else "random",
        logging_steps=10,
        # Feeds state.num_input_tokens_seen (unmasked tokens per micro-batch),
        # which ThroughputCallback reports as tokens/s.
        include_num_input_tokens_seen="non_padding",
        save_strategy="no",  # checkpoints come from TimeBasedCheckpointCallback
        save_total_limit=args.save_total_limit,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps if eval_dataset is not None else None,
        # None disables every TRL-side truncation (sft_config.py:202-208); the
        # vision prepare path is skipped anyway (sft_trainer.py:1113-1117) and
        # --max-length is enforced by drop_overlength before training.
        max_length=None,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=args.workers,
        remove_unused_columns=False,
        report_to=[],
    )

    trainer_cls, trainer_options = SFTTrainer, {}
    if args.teacher_labels is not None:
        from .kd import DistillCollator, DistillSFTTrainer

        collator = DistillCollator(collator)
        trainer_cls = DistillSFTTrainer
        trainer_options = {"kd_weight": args.kd_weight, "kd_temperature": args.kd_temperature}

    trainer = trainer_cls(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        processing_class=processor,
        data_collator=collator,
        callbacks=[
            TimeBasedCheckpointCallback(args.ckpt_interval_minutes),
            HubPushCallback(args.ckpt_repo),
            ThroughputCallback(),
        ],
        **trainer_options,
    )

    resume_from = fetch_latest_checkpoint(args.ckpt_repo, Path(args.output_dir) / "hub-resume")
    if resume_from is not None:
        print(f"RESUME from {resume_from}", flush=True)
    trainer.train(resume_from_checkpoint=resume_from)
    # Runs shorter than the checkpoint interval still push their last state.
    save_final_checkpoint(trainer)
    print(f"TRAIN_DONE step={trainer.state.global_step}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
