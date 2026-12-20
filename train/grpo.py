"""Stage C GRPO for Holo-3.1 (Qwen3_5ForConditionalGeneration) with TRL + PEFT.

Samples num_generations clicks per prompt on the harness prompt format and
scores them with the click rewards in train/rewards.py: --reward binary,
shaped (the original reward) or gauss, or --refusal-reward for
docs/answer-format.md. Groups with no signal are dropped (DAPO dynamic
sampling: all-hit or all-miss for the binary reward, all-equal rewards for
the continuous ones), --prompt-filter keeps the records of a pass@8
selection, and --vista-views builds each group from crop views of one screen
(train/vista.py). Every optimizer step prints a Q4 line with the group
statistics of paper question Q4, including the all-equal group share and
rl/zero_grad_step (1 when every group of the step was dropped). The trainer
checkpoints to a private HF model repo every N minutes and once more at the
end of the run, and resumes from the latest checkpoint there. Starts from the
base model (--model/--revision, the defaults pin Holo-3.1-0.8B) or from an
SFT export (--model <ckpt-repo> --revision <export-tag>). See train/NOTES.md
for the framework decision.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from datasets import Dataset
from PIL import Image
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from .callbacks import (
    HubPushCallback,
    TimeBasedCheckpointCallback,
    save_final_checkpoint,
)
from .data import (
    ImageStore,
    download_files,
    drop_overlength,
    iter_records,
    load_mix,
    mix_order,
    shard_files,
    split_records,
)
from .format import (
    CHAT_TEMPLATE_KWARGS,
    NOT_FOUND_ANSWER,
    apply_max_pixels,
    build_answer,
    build_messages,
    is_negative,
)
from .hub import fetch_latest_checkpoint
from .rewards import (
    ClickRewardConfig,
    DynamicSamplingTracker,
    format_reward,
    make_click_reward,
    make_refusal_reward,
    scale_negative_advantages,
    target_geometry,
    zero_dropped_advantages,
)
from .sft import (
    DEFAULT_DATA_REPO,
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    DEFAULT_TARGETS,
    disable_use_cache,
    freeze_vision_tower,
)


# The refusal prompt and schema of docs/answer-format.md live in train/format.py,
# shared with sft.py; every GRPO prompt is built through format.build_messages.
def is_absent_target(record: dict[str, Any]) -> bool:
    """An absent target (docs/answer-format.md): a negative record or a not_found answer."""
    return is_negative(record) or build_answer(record) == NOT_FOUND_ANSWER


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--data-repo", default=DEFAULT_DATA_REPO)
    parser.add_argument("--mix", required=True, help="YAML with data mix weights per source")
    parser.add_argument(
        "--prompt-filter", type=Path, default=None, help='JSONL of record ids to keep, one id or {"id": ...} per line'
    )
    parser.add_argument("--data-cache", type=Path, default=Path("~/.cache/deixis-train").expanduser())
    parser.add_argument("--output-dir", type=Path, default=Path("/content/deixis-grpo"))
    parser.add_argument("--ckpt-repo", required=True, help="private HF model repo for checkpoints")
    parser.add_argument("--ckpt-interval-minutes", type=float, default=20.0)
    parser.add_argument("--limit-per-source", type=int, default=None, help="cap records per source (smoke runs)")
    parser.add_argument("--max-pixels", type=int, default=None, help="HARNESS_MAX_PIXELS semantics")
    parser.add_argument("--max-length", type=int, default=16384, help="drop samples whose rendered length exceeds this")
    parser.add_argument("--num-generations", type=int, default=8, help="samples per prompt (k)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--point-radius", type=float, default=25.0, help="hit radius for point targets, grid units")
    parser.add_argument(
        "--reward",
        default="shaped",
        choices=["binary", "shaped", "gauss"],
        help="click reward: binary hit or miss, shaped (hit plus distance term, the original one) or Gaussian",
    )
    parser.add_argument(
        "--refusal-reward", action="store_true", help="docs/answer-format.md reward; replaces the click and format rewards"
    )
    parser.add_argument(
        "--refusal-click-mode",
        default="binary",
        choices=["binary", "shaped", "gauss"],
        help="how --refusal-reward scores a click on a present target",
    )
    parser.add_argument(
        "--prompt-mode", default="plain", choices=["plain", "refusal"], help="refusal adds the not_found option to the prompt"
    )
    parser.add_argument(
        "--vista-views", type=int, default=0, help="VISTA crop views per prompt (0: off); must equal --num-generations"
    )
    parser.add_argument(
        "--vista-anchor", action="store_true", help="VISTA: train the oracle answer of one view once a group hits the target"
    )
    parser.add_argument("--shaped-max", type=float, default=0.5, help="cap of the distance-shaped reward")
    parser.add_argument("--shaped-tau", type=float, default=1.0, help="decay in units of the box diagonal")
    parser.add_argument("--w-click", type=float, default=1.0, help="weight of the click reward")
    parser.add_argument(
        "--w-format", type=float, default=None, help="weight of the format reward (default 0.2, 0.1 with --reward gauss)"
    )
    parser.add_argument("--beta", type=float, default=0.0, help="KL coefficient (0 skips the reference model)")
    parser.add_argument("--use-vllm", action="store_true", help="generate with vLLM inside training")
    parser.add_argument("--vllm-mode", default="colocate", choices=["colocate", "server"])
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--vllm-max-model-length", type=int, default=8192)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default=DEFAULT_TARGETS)
    parser.add_argument("--full-ft", action="store_true", help="full fine-tune instead of LoRA")
    parser.add_argument("--train-vision", action="store_true", help="unfreeze the vision tower")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    # R-12a: one prompt per step left 80-90% of steps without an informative
    # group in R-01. Prompts per optimizer step =
    # batch_size * grad_accum / num_generations = 8 * 8 / 8 = 8 by default.
    # The micro-batch stays at the R-01-proven 8 rows; accumulation multiplies it.
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument(
        "--steps-per-generation",
        type=int,
        default=None,
        help="accumulation steps one generation call covers; must divide --grad-accum and --batch-size times it must "
        "be divisible by --num-generations (default: TRL's, one call generates the whole optimizer-step batch)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--attn-impl", default=None)
    args = parser.parse_args(argv)
    # Single-GPU lanes: the effective batch is batch_size * grad_accum and must
    # split into whole prompt groups (GRPOConfig enforces the same rule).
    if (args.batch_size * args.grad_accum) % args.num_generations != 0:
        parser.error("--batch-size * --grad-accum must be divisible by --num-generations")
    if args.steps_per_generation is not None:
        if args.steps_per_generation < 1:
            parser.error("--steps-per-generation must be at least 1")
        if args.grad_accum % args.steps_per_generation != 0:
            parser.error("--steps-per-generation must divide --grad-accum")
        if (args.batch_size * args.steps_per_generation) % args.num_generations != 0:
            parser.error(
                f"--batch-size * --steps-per-generation ({args.batch_size * args.steps_per_generation}) must be "
                f"divisible by --num-generations ({args.num_generations}): one generation call needs whole groups"
            )
    # One rollout per view: the views of a prompt are its group.
    if args.vista_views not in (0, args.num_generations):
        parser.error("--vista-views must be 0 or equal to --num-generations (one rollout per view)")
    if args.vista_anchor and not args.vista_views:
        parser.error("--vista-anchor needs --vista-views")
    if args.vista_views and args.use_vllm and args.vllm_mode == "server":
        parser.error("--vista-views needs --vllm-mode colocate: the server generates one view per group")
    if args.w_format is None:
        args.w_format = 0.1 if args.reward == "gauss" else 0.2
    return args


class GRPOExampleTransform:
    """Batch transform for datasets.Dataset.set_transform: records -> GRPO examples.

    Same lazy-image contract as SFTExampleTransform in train/data.py: the
    arrow table carries the record columns, images load when a batch is pulled.
    With refusal on, every example also carries target_absent and an absent
    target has no box and no point.
    """

    def __init__(self, stores: dict[str, ImageStore], prompt_mode: str = "plain", refusal: bool = False) -> None:
        self.stores = stores
        self.prompt_mode = prompt_mode
        self.refusal = refusal

    def __call__(self, batch: dict[str, list]) -> dict[str, list]:
        out: dict[str, list] = {"prompt": [], "images": [], "target_box": [], "target_point": []}
        if self.refusal:
            out["target_absent"] = []
        for index in range(len(batch["id"])):
            record = {key: values[index] for key, values in batch.items()}
            webp = self.stores[record["source"]].get(record["image_sha"])
            image = Image.open(io.BytesIO(webp)).convert("RGB")
            absent = self.refusal and is_absent_target(record)
            target = {"target_box": None, "target_point": None} if absent else target_geometry(record)
            if target is None:
                raise ValueError(f"record {record.get('id')} has no click target")
            out["prompt"].append(build_messages(record["instruction"], self.prompt_mode))
            out["images"].append([image])
            out["target_box"].append(target["target_box"])
            out["target_point"].append(target["target_point"])
            if self.refusal:
                out["target_absent"].append(absent)
        return out


def build_grpo_dataset(
    records: list[dict], stores: dict[str, ImageStore], prompt_mode: str = "plain", refusal: bool = False
) -> Dataset:
    """Map-style datasets.Dataset of GRPO prompt examples with grid-space targets.

    TRL 1.19 rejects torch datasets, so the records go into a real
    datasets.Dataset and the example building rides set_transform; the
    RepeatSampler keeps indexing rows, so resume restore is unchanged.
    """
    dataset = Dataset.from_list(list(records))
    dataset.set_transform(GRPOExampleTransform(stores, prompt_mode, refusal))
    return dataset


def load_prompt_filter(path: Path) -> set[str]:
    """Record ids to keep, one JSON value per line: an object with an id, or the id itself."""
    keep = set()
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number} is not JSON") from exc
            if isinstance(entry, dict):
                if "id" not in entry:
                    raise ValueError(f"{path}:{number} has no id")
                entry = entry["id"]
            if not isinstance(entry, (str, int)) or isinstance(entry, bool):
                raise ValueError(f"{path}:{number} is not a record id")  # noqa: TRY004 - every malformed line here is a ValueError
            keep.add(str(entry))
    if not keep:
        raise ValueError(f"{path} lists no record ids")
    return keep


def apply_prompt_filter(
    records_by_source: dict[str, list[dict[str, Any]]], keep: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Keep only the records whose id is listed, and report the listed ids not found."""
    kept = {}
    missing = set(keep)
    for source, records in records_by_source.items():
        kept[source] = [record for record in records if str(record["id"]) in keep]
        missing.difference_update(str(record["id"]) for record in kept[source])
    total = sum(len(records) for records in kept.values())
    print(f"DATA prompt_filter: kept {total} records, {len(missing)} listed ids not in the mix", flush=True)
    if total == 0:
        raise ValueError("the prompt filter kept no records")
    return kept


def drop_without_click_target(
    records_by_source: dict[str, list[dict[str, Any]]], refusal: bool
) -> dict[str, list[dict[str, Any]]]:
    """Drop the records the click rewards cannot score: no target_geometry and no absent target.

    Drag records (deixis_synth2) carry a start and an end point, no bbox_xyxy
    and no point, so rewards.target_geometry returns None for them; has_target
    counts them and they reach the example transform, which raises. The rule
    is the transform's own, applied before the run; the raise stays as a guard.
    """

    def scorable(record: dict[str, Any]) -> bool:
        return (refusal and is_absent_target(record)) or target_geometry(record) is not None

    counts = {
        source: sum(1 for record in records if not scorable(record)) for source, records in records_by_source.items()
    }
    dropped = sum(counts.values())
    if dropped:
        per_source = ", ".join(f"{source}: {count}" for source, count in counts.items() if count)
        print(f"DATA dropped {dropped} records without a click target ({per_source})", flush=True)
    return {
        source: [record for record in records if scorable(record)] for source, records in records_by_source.items()
    }


def align_processor_padding(processor) -> None:
    """Left-pad the trainer's processor so mm_token_type_ids match TRL's prompt ids.

    TRL's GRPO trainer left-pads prompt_ids for generation but builds
    mm_token_type_ids with a second processor call that follows the tokenizer's
    padding side (right for Holo). In a generation batch whose prompts differ
    in length, a shorter prompt's attention mask then selects a window of the
    right-padded mm row that cuts its image run, and Qwen3_5's get_rope_index
    crashes (value tensor cannot be broadcast to the indexing result) or
    silently drops the image when the run falls fully outside the window.
    Left padding puts the mm row in the same layout as the prompt ids, so the
    mask selects exactly the real tokens. Only the trainer's loss-side
    processor call pads text; generation and the length filter are unaffected.
    """
    processor.tokenizer.padding_side = "left"


def patch_vllm_max_pixels(max_pixels: int | None) -> None:
    """Give TRL's colocate vLLM engine the pixel cap the length filter budgets (R-11).

    TRL 1.19 builds the engine through trl.generation.vllm_generation.LLM with
    no processor kwargs, so vLLM renders images at the checkpoint's default
    max_pixels while drop_overlength measures ours: in the R-01 smoke a sample
    the filter passed at 8,064 tokens reached vLLM as 10,267. Wrapping that LLM
    symbol injects mm_processor_kwargs into the one engine TRL builds. With no
    --max-pixels both sides keep the checkpoint default and nothing changes.
    """
    if max_pixels is None:
        return
    from trl.generation import vllm_generation

    # Bound at import time only when vLLM is installed.
    original = getattr(vllm_generation, "LLM", None)
    if original is None:
        raise ImportError("--use-vllm needs vLLM installed (pip install trl[vllm])")

    def llm_with_max_pixels(*args, **kwargs):
        kwargs.setdefault("mm_processor_kwargs", {"max_pixels": max_pixels})
        return original(*args, **kwargs)

    vllm_generation.LLM = llm_with_max_pixels


def build_datasets(args, api, processor) -> Dataset:
    mix = load_mix(args.mix)
    keep = load_prompt_filter(args.prompt_filter) if args.prompt_filter is not None else None
    records_by_source = {}
    stores = {}
    for source in mix:
        record_files, image_files = shard_files(api, args.data_repo, source)
        record_paths = download_files(args.data_repo, record_files, args.data_cache / source)
        image_paths = download_files(args.data_repo, image_files, args.data_cache / source)
        records_by_source[source] = list(iter_records(record_paths))
        stores[source] = ImageStore(image_paths)
        print(f"DATA {source}: {len(records_by_source[source])} records", flush=True)
    if keep is not None:
        records_by_source = apply_prompt_filter(records_by_source, keep)
    if not args.refusal_reward:
        # Negatives have no click target: only the refusal arm scores them.
        # Without this they would survive split_records (has_target counts
        # them since lane/neg) and crash the example transform mid-run.
        dropped = sum(1 for records in records_by_source.values() for record in records if is_negative(record))
        if dropped:
            print(f"DATA dropped {dropped} negative records (no --refusal-reward)", flush=True)
            records_by_source = {
                source: [record for record in records if not is_negative(record)]
                for source, records in records_by_source.items()
            }
    records_by_source = drop_without_click_target(records_by_source, args.refusal_reward)
    # Same over-length drop as stage A. With vLLM generation the prompt plus
    # the completion must also fit vllm_max_model_length, so the cap tightens.
    max_length = args.max_length
    if args.use_vllm:
        max_length = min(max_length, args.vllm_max_model_length - args.max_completion_length)
    records_by_source = drop_overlength(records_by_source, processor, max_length, args.prompt_mode)
    # No held-out split: stage C quality is measured by the eval harness.
    train_by_source, _ = split_records(records_by_source, 0.0, args.seed, args.limit_per_source)
    ordered = mix_order(train_by_source, mix, args.seed)
    print(f"DATA train={len(ordered)} sources={len(train_by_source)}", flush=True)
    return build_grpo_dataset(ordered, stores, args.prompt_mode, args.refusal_reward)


class StepMetricsLog:
    """The Q4 metrics (paper question Q4) of one optimizer step.

    TRL averages its metrics only every logging_steps. The trainer feeds this
    log the values it appends, and StepMetricsCallback prints and clears it at
    the end of every optimizer step.
    """

    # Q4 line label -> TRL metric, appended once per generation batch. With
    # scale_rewards="group" (TRL's default) frac_reward_zero_std is the share
    # of groups whose rewards are all equal.
    BATCH_FIELDS = (
        ("all_equal_groups", "frac_reward_zero_std"),
        ("completion_len", "completions/mean_length"),
        ("hit_rate", "click/hit_rate"),
        ("kept_share", "dynamic_sampling/kept_share"),
        ("anchor_share", "vista/anchor_share"),
        ("false_refusal", "refusal/false_refusal_rate"),
        ("absent_refusal", "refusal/absent_refusal_rate"),
        ("unparseable", "refusal/unparseable_rate"),
    )

    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.weights: dict[str, float] = {}

    def add(self, name: str, value: float, weight: float = 1.0) -> None:
        self.sums[name] = self.sums.get(name, 0.0) + value * weight
        self.weights[name] = self.weights.get(name, 0.0) + weight

    def take(self, metrics: dict[str, list[float]]) -> None:
        """Record the latest value of every batch field TRL is holding."""
        for name, key in self.BATCH_FIELDS:
            if metrics.get(key):
                self.add(name, metrics[key][-1])

    def means(self) -> dict[str, float]:
        out = {name: self.sums[name] / weight for name, weight in self.weights.items() if weight}
        if "kept_share" in out:
            # R-12d: 1 when every group of the step was dropped, so the policy
            # gradient of the step is zero (R-01 logged grad_norm 0 on such steps).
            out["rl/zero_grad_step"] = 1.0 if out["kept_share"] == 0.0 else 0.0
        return out

    def reset(self) -> None:
        self.sums.clear()
        self.weights.clear()


class StepMetricsCallback(TrainerCallback):
    """Prints the Q4 line at the end of every optimizer step."""

    def __init__(self, log: StepMetricsLog) -> None:
        self.log = log

    def on_step_end(self, args, state, control, **kwargs):
        fields = " ".join(f"{name}={value:.4f}" for name, value in self.log.means().items())
        print(f"Q4 step={state.global_step} {fields}", flush=True)
        self.log.reset()
        return control


class DynamicSamplingGRPOTrainer(GRPOTrainer):
    """Drops all-hit and all-miss prompt groups by zeroing their advantages.

    The click reward fills the tracker with one keep flag per prompt of the
    generation batch; with beta=0 a zeroed group contributes nothing to the
    loss. TRL has no hook to resample replacements, so dropped rows still cost
    their generation compute (see train/NOTES.md). Rows that carry a
    target_absent flag (--refusal-reward) get their negative advantages
    scaled by ABSENT_NEGATIVE_ADVANTAGE_SCALE (plan R-03).
    """

    def __init__(self, *args, tracker: DynamicSamplingTracker, step_log: StepMetricsLog | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._dynamic_sampling = tracker
        self._step_log = step_log

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        self._after_scoring(inputs, output)
        if self._step_log is not None and self.model.training:
            self._step_log.take(self._metrics["train"])
        return output

    def _after_scoring(self, inputs, output) -> None:
        """Adjusts the advantages of a scored generation batch (rows in inputs order)."""
        mask = self._dynamic_sampling.pop_mask()
        if mask is not None:
            num_generations = self.num_generations if self.model.training else self.num_generations_eval
            output["advantages"] = zero_dropped_advantages(output["advantages"], mask, num_generations)
        if "target_absent" in inputs[0]:
            absent = [bool(row["target_absent"]) for row in inputs]
            output["advantages"] = scale_negative_advantages(output["advantages"], absent)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if self._step_log is not None and self.model.training:
            # TRL's entropy is the token mean of this micro-batch; its token
            # count as weight makes the step mean a token mean as well.
            tokens = int(inputs["completion_mask"].sum())
            self._step_log.add("entropy", self._metrics["train"]["entropy"][-1], tokens)
        return loss


def build_trainer(run: argparse.Namespace, **kwargs) -> DynamicSamplingGRPOTrainer:
    """The plain trainer, or the VISTA one when --vista-views is on (`run` holds the CLI args)."""
    if run.vista_views > 0:
        from .vista import (
            VistaGRPOTrainer,  # imported here: vista.py imports this module
        )

        return VistaGRPOTrainer(vista_views=run.vista_views, vista_anchor=run.vista_anchor, seed=run.seed, **kwargs)
    return DynamicSamplingGRPOTrainer(**kwargs)


def main(argv=None) -> int:
    args = parse_args(argv)

    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    api = HfApi()
    processor = AutoProcessor.from_pretrained(
        args.model, revision=args.revision, token=True, trust_remote_code=False
    )
    apply_max_pixels(processor, args.max_pixels)
    align_processor_padding(processor)
    if args.use_vllm:
        if args.vllm_mode == "colocate":
            patch_vllm_max_pixels(args.max_pixels)
        elif args.max_pixels is not None:
            print(
                "WARN vLLM server mode: start the server with the same max_pixels "
                "(mm_processor_kwargs) or its image token count differs from the length filter",
                flush=True,
            )
    train_dataset = build_datasets(args, api, processor)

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

    reward_config = ClickRewardConfig(
        shaped_max=args.shaped_max,
        shaped_tau=args.shaped_tau,
        point_radius=args.point_radius,
        mode=args.reward,
    )
    tracker = DynamicSamplingTracker(args.num_generations)
    if args.refusal_reward:
        reward_funcs = [make_refusal_reward(reward_config, tracker, click_mode=args.refusal_click_mode)]
        reward_weights = [1.0]
    else:
        reward_funcs = [make_click_reward(reward_config, tracker), format_reward]
        reward_weights = [args.w_click, args.w_format]
    step_log = StepMetricsLog()

    config = GRPOConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        steps_per_generation=args.steps_per_generation,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        seed=args.seed,
        data_seed=args.seed,
        logging_steps=10,
        save_strategy="no",  # checkpoints come from TimeBasedCheckpointCallback
        save_total_limit=args.save_total_limit,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=args.workers,
        report_to=[],
        num_generations=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_length=args.max_completion_length,
        beta=args.beta,
        reward_weights=reward_weights,
        chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS),
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_length=args.vllm_max_model_length,
    )

    trainer = build_trainer(
        args,
        model=model,
        args=config,
        train_dataset=train_dataset,
        peft_config=peft_config,
        processing_class=processor,
        reward_funcs=reward_funcs,
        tracker=tracker,
        step_log=step_log,
        callbacks=[
            TimeBasedCheckpointCallback(args.ckpt_interval_minutes),
            HubPushCallback(args.ckpt_repo),
            StepMetricsCallback(step_log),
        ],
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
