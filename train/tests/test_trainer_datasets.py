"""Real TRL trainers on the real dataset objects, tiny random model, CPU.

Regression tests for the first smoke run: TRL 1.19 rejects torch datasets
(`train_dataset must be a Dataset or IterableDataset`), so sft.py and grpo.py
now hand over a datasets.Dataset with the example building in set_transform.
These tests construct the real SFTTrainer and DynamicSamplingGRPOTrainer (no
TRL class is patched) and run 2 steps on CPU. The HF token tests cover the
unauthenticated-requests warning: from_pretrained must pass the env token
through instead of token=False.
"""

from __future__ import annotations

import io
import re
import sys
from types import SimpleNamespace
from typing import ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from datasets import Dataset
from peft import LoraConfig
from PIL import Image
from transformers import (
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)
from trl import GRPOConfig, SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

from train import export, grpo, sft
from train.callbacks import ThroughputCallback, TimeBasedCheckpointCallback
from train.data import ImageStore, SFTExampleTransform, build_sft_dataset
from train.rewards import (
    ClickRewardConfig,
    DynamicSamplingTracker,
    format_reward,
    make_click_reward,
    make_refusal_reward,
)

IMAGE_TOKEN_ID = 100
GRID = (1, 2, 2)  # t, h, w: 4 patches, 1 vision token after the 2x2 merge
PATCH_DIM = 3 * 2 * 16 * 16  # channels * temporal_patch * patch^2


def tiny_model() -> Qwen3_5ForConditionalGeneration:
    """Same architecture as the resume test's tiny model, larger vocab."""
    text = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "vocab_size": 512,
        "max_position_embeddings": 512,
    }
    vision = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "depth": 1,
        "num_heads": 2,
        "out_hidden_size": 64,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "num_position_embeddings": 64,
    }
    config = Qwen3_5Config(
        text_config=text,
        vision_config=vision,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=101,
        vision_start_token_id=102,
        vision_end_token_id=103,
        tie_word_embeddings=True,
    )
    return Qwen3_5ForConditionalGeneration(config)


class TinyTokenizer(PreTrainedTokenizerBase):
    """Word-id tokenizer stub; ProcessorMixin requires a real tokenizer class."""

    def __init__(self):
        super().__init__(pad_token="<pad>", eos_token="<|end|>", unk_token="<unk>")

    @property
    def pad_token_id(self):
        return 0

    @property
    def eos_token_id(self):
        return 1

    @property
    def unk_token_id(self):
        return 2

    @property
    def bos_token_id(self):
        return None

    @property
    def added_tokens_decoder(self):
        return {}

    @property
    def added_tokens_encoder(self):
        return {}

    def convert_tokens_to_ids(self, token):
        return self.unk_token_id

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return ()

    def batch_decode(self, rows, skip_special_tokens=True, **kwargs):
        return [" ".join(f"t{token_id}" for token_id in row if token_id >= 10) for row in rows]


class TinyProcessor(ProcessorMixin):
    """ProcessorMixin fake with the surface the TRL SFT/GRPO paths touch.

    Renders the harness message shape to text, tokenizes by word, and emits
    one image token per image with a fixed grid that matches the tiny model's
    vision config, so the real Qwen3_5 forward and generate accept the batch.
    """

    attributes: ClassVar[list[str]] = ["tokenizer"]

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.vocab = {}
        self.template_kwargs = []

    def _ids(self, text):
        ids = []
        for token in re.findall(r"\w+|[^\w\s]", text):
            if token not in self.vocab:
                self.vocab[token] = 10 + len(self.vocab)
            ids.append(self.vocab[token])
        return ids

    @staticmethod
    def _render(messages):
        out = ""
        for message in messages:
            out += f"<|{message['role']}|>"
            for block in message["content"]:
                out += "<|img|>" if block["type"] == "image" else block["text"]
            out += "<|end|>"
        return out

    def _encode(self, text):
        ids, mm = [], []
        parts = text.split("<|img|>")
        for index, part in enumerate(parts):
            part_ids = self._ids(part)
            ids.extend(part_ids)
            mm.extend([0] * len(part_ids))
            if index < len(parts) - 1:
                ids.append(IMAGE_TOKEN_ID)
                mm.append(1)
        return ids, mm

    def apply_chat_template(
        self,
        messages=None,
        *,
        conversation=None,
        tools=None,
        chat_template=None,
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=False,
        return_dict=False,
        **kwargs,
    ):
        self.template_kwargs.append(kwargs)
        messages = messages if messages is not None else conversation
        if not tokenize:
            text = self._render(messages)
            if continue_final_message:
                text = text[: -len("<|end|>")]
            if add_generation_prompt:
                text += "<|assistant|>"
            return text
        rows, mms, grids, pixels = [], [], [], []
        for conv in messages:
            text = self._render(conv)
            if add_generation_prompt:
                text += "<|assistant|>"
            ids, mm = self._encode(text)
            rows.append(ids)
            mms.append(mm)
            n_images = sum(1 for m in conv for b in m["content"] if b["type"] == "image")
            grids.extend([list(GRID)] * n_images)
            pixels.append(torch.ones(n_images * GRID[0] * GRID[1] * GRID[2], PATCH_DIM))
        out = {"input_ids": rows, "mm_token_type_ids": mms}
        if grids:
            out["image_grid_thw"] = torch.tensor(grids, dtype=torch.long)
            out["pixel_values"] = torch.cat(pixels)
        return out

    def __call__(
        self,
        images=None,
        text=None,
        return_tensors=None,
        padding=None,
        padding_side="right",
        add_special_tokens=True,
        **kwargs,
    ):
        assert return_tensors == "pt"
        rows, mms = [], []
        for prompt_text in text:
            ids, mm = self._encode(prompt_text)
            rows.append(ids)
            mms.append(mm)
        width = max(len(row) for row in rows)
        input_ids, attention_mask, mm_out = [], [], []
        for ids, mm in zip(rows, mms):
            pad = [0] * (width - len(ids))
            if padding_side == "left":
                input_ids.append(pad + ids)
                attention_mask.append([0] * len(pad) + [1] * len(ids))
                mm_out.append(pad + mm)
            else:
                input_ids.append(ids + pad)
                attention_mask.append([1] * len(ids) + [0] * len(pad))
                mm_out.append(mm + pad)
        batch = {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
        }
        if images is not None:
            grids, pixels = [], []
            for group in images:
                grids.extend([list(GRID)] * len(group))
                pixels.append(torch.ones(len(group) * GRID[0] * GRID[1] * GRID[2], PATCH_DIM))
            batch["pixel_values"] = torch.cat(pixels)
            batch["image_grid_thw"] = torch.tensor(grids, dtype=torch.long)
            batch["mm_token_type_ids"] = torch.tensor(mm_out)
        return batch


def make_records(tmp_path, count=4, source="src"):
    image_paths = []
    records = []
    for index in range(count):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (index * 40 % 255, 0, 0)).save(buffer, format="WEBP")
        sha = f"sha{index}"
        path = tmp_path / f"images-{index}.parquet"
        pq.write_table(pa.table({"image_sha": [sha], "image": [buffer.getvalue()]}), path)
        image_paths.append(path)
        records.append(
            {
                "id": f"r{index}",
                "source": source,
                "image_sha": sha,
                "image_wh": [64, 64],
                "instruction": f"click the button number {index}",
                "bbox_xyxy": [16.0, 16.0, 32.0, 32.0],
                "point": None,
                "drag_start": None,
                "drag_end": None,
                "action": "click",
                "app": None,
                "platform": "web",
                "lang": "en",
            }
        )
    return records, {source: ImageStore(image_paths)}


HIT = '{"x": 375, "y": 375}'  # inside [250, 250, 500, 500]: the box of make_records on the grid
MISS = '{"x": 0, "y": 0}'
REFUSAL = '{"not_found": true}'


def scripted_generate(trainer, processor, answer):
    """A stand-in for GRPOTrainer._generate that answers from a script.

    `answer` is a list of texts cycled over the rows, or a function of
    (row index, prompt) returning the text of that row. Keeps the completion
    length metric TRL's own generation records.
    """

    def generate(prompts):
        texts = [
            answer(index, prompt) if callable(answer) else answer[index % len(answer)]
            for index, prompt in enumerate(prompts)
        ]
        messages = [[{"role": "assistant", "content": text}] for text in texts]
        prompt_ids = [processor._encode(processor._render(prompt) + "<|assistant|>")[0] for prompt in prompts]
        completion_ids = [processor._ids(text) + [processor.tokenizer.eos_token_id] for text in texts]
        images = [
            [part["image"] for message in prompt for part in message["content"] if part["type"] == "image"]
            for prompt in prompts
        ]
        mode = "train" if trainer.model.training else "eval"
        trainer._metrics[mode]["completions/mean_length"].append(
            sum(len(ids) for ids in completion_ids) / len(completion_ids)
        )
        return prompt_ids, completion_ids, None, messages, None, None, {}, images, []

    return generate


def make_grpo_trainer(
    tmp_path, dataset, processor, reward_funcs, tracker, name, step_log=None, reward_weights=None,
    trainer_class=None, config=None, **options
):
    """A two-step CPU GRPO trainer on the tiny model; options go to the trainer class."""
    settings = {
        "output_dir": str(tmp_path / name),
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "learning_rate": 1e-6,
        "max_steps": 2,
        "bf16": False,
        "seed": 13,
        "data_seed": 13,
        "logging_steps": 100,
        "save_strategy": "no",
        "gradient_checkpointing": False,
        "dataloader_num_workers": 0,
        "report_to": [],
        "disable_tqdm": True,
        "num_generations": 2,
        "temperature": 1.0,
        "max_completion_length": 16,
        "beta": 0.0,
        "reward_weights": reward_weights or [1.0, 0.2],
        "chat_template_kwargs": {"enable_thinking": False},
        "use_vllm": False,
    }
    settings.update(config or {})
    model = tiny_model()
    grpo.freeze_vision_tower(model)
    grpo.disable_use_cache(model)
    return (trainer_class or grpo.DynamicSamplingGRPOTrainer)(
        model=model,
        args=GRPOConfig(**settings),
        train_dataset=dataset,
        processing_class=processor,
        reward_funcs=reward_funcs,
        tracker=tracker,
        step_log=step_log,
        callbacks=[grpo.StepMetricsCallback(step_log)] if step_log is not None else [],
        **options,
    )


def q4_lines(captured):
    return [line for line in captured.out.splitlines() if line.startswith("Q4 ")]


def test_grpo_logs_q4_metrics_per_step(tmp_path, capsys, monkeypatch):
    """One Q4 line per optimizer step with the group statistics of paper question Q4."""
    records, stores = make_records(tmp_path, count=4)
    processor = TinyProcessor(TinyTokenizer())
    tracker = DynamicSamplingTracker(2)
    step_log = grpo.StepMetricsLog()
    trainer = make_grpo_trainer(
        tmp_path,
        grpo.build_grpo_dataset(records, stores),
        processor,
        [make_click_reward(ClickRewardConfig(), tracker), format_reward],
        tracker,
        "q4",
        step_log=step_log,
    )
    # Every group gets one hit and one miss.
    monkeypatch.setattr(trainer, "_generate", scripted_generate(trainer, processor, [HIT, MISS]))
    trainer.train()
    assert trainer.state.global_step == 2
    lines = q4_lines(capsys.readouterr())
    assert len(lines) == 2
    for step, line in enumerate(lines, start=1):
        assert line.startswith(f"Q4 step={step} ")
        fields = dict(piece.split("=") for piece in line.split()[2:])
        assert fields["all_equal_groups"] == "0.0000"
        assert fields["hit_rate"] == "0.5000"
        assert fields["kept_share"] == "1.0000"
        assert 0 < float(fields["completion_len"]) <= 16
        assert float(fields["entropy"]) > 0
        assert "anchor_share" not in fields and "false_refusal" not in fields


def refusal_records(tmp_path):
    records, stores = make_records(tmp_path, count=4)
    for record in records:
        record["negative_kind"] = None
    for record in records[2:]:
        record.update(negative_kind="erased", bbox_xyxy=None, instruction=f"click the missing button {record['id']}")
    return records, stores


def test_grpo_refusal_arm_scales_absent_negatives_and_runs(tmp_path, capsys, monkeypatch):
    records, stores = refusal_records(tmp_path)
    dataset = grpo.build_grpo_dataset(records, stores, "refusal", refusal=True)
    assert [dataset[index]["target_absent"] for index in range(4)] == [False, False, True, True]
    processor = TinyProcessor(TinyTokenizer())
    tracker = DynamicSamplingTracker(2)
    step_log = grpo.StepMetricsLog()
    trainer = make_grpo_trainer(
        tmp_path,
        dataset,
        processor,
        [make_refusal_reward(ClickRewardConfig(), tracker)],
        tracker,
        "refusal",
        step_log=step_log,
        reward_weights=[1.0],
    )
    trainer.model.train()
    # Present group: hit and false refusal. Absent group: correct refusal and wrong click.
    monkeypatch.setattr(trainer, "_generate", scripted_generate(trainer, processor, [HIT, REFUSAL, REFUSAL, HIT]))
    inputs = [dataset[0], dataset[0], dataset[2], dataset[2]]
    advantages = trainer._generate_and_score_completions(inputs)["advantages"].tolist()
    assert advantages[0] == pytest.approx(-advantages[1], abs=1e-3)
    # Plan R-03: the wrong click on the absent item keeps half of its negative advantage.
    assert advantages[2] > 0
    assert advantages[3] == pytest.approx(-0.5 * advantages[2], abs=1e-3)

    def answer(index, prompt):
        absent = "missing" in prompt[0]["content"][1]["text"]
        if absent:
            return REFUSAL if index % 2 == 0 else HIT
        return HIT if index % 2 == 0 else REFUSAL

    step_log.reset()
    monkeypatch.setattr(trainer, "_generate", scripted_generate(trainer, processor, answer))
    trainer.train()
    assert trainer.state.global_step == 2
    lines = q4_lines(capsys.readouterr())
    assert len(lines) == 2
    # Two present and two absent records, two prompts per step: every field shows up once at least.
    fields = dict(piece.split("=") for line in lines for piece in line.split()[2:])
    assert fields["hit_rate"] == "0.5000"  # accuracy on present items
    assert fields["false_refusal"] == "0.5000"
    assert fields["absent_refusal"] == "0.5000"  # refusal accuracy on absent items
    assert fields["unparseable"] == "0.0000"


def test_sft_trainer_runs_two_steps_with_real_dataset(tmp_path):
    records, stores = make_records(tmp_path)
    dataset = build_sft_dataset(records, stores)
    # The smoke failure: TRL 1.19 rejects anything but datasets.Dataset here.
    assert isinstance(dataset, Dataset)
    example = dataset[0]
    assert set(example) == {"prompt", "completion", "images", "chat_template_kwargs"}
    assert example["images"][0].size == (64, 64)

    processor = TinyProcessor(TinyTokenizer())
    model = tiny_model()
    sft.freeze_vision_tower(model)
    sft.disable_use_cache(model)
    collator = DataCollatorForVisionLanguageModeling(
        processor=processor, max_length=512, completion_only_loss=True
    )
    config = SFTConfig(
        output_dir=str(tmp_path / "sft"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        max_steps=2,
        bf16=False,
        seed=13,
        data_seed=13,
        logging_steps=100,
        save_strategy="no",
        max_length=512,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to=[],
        disable_tqdm=True,
    )
    peft_config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[name.strip() for name in sft.DEFAULT_TARGETS.split(",")],
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=processor,
        data_collator=collator,
    )
    trainer.train()
    assert trainer.state.global_step == 2
    # The harness format flag reaches the chat template through the dataset rows.
    assert processor.template_kwargs
    assert all(kwargs.get("enable_thinking") is False for kwargs in processor.template_kwargs)


def test_sft_throughput_counts_come_from_the_real_trainer(tmp_path, capsys):
    """The THROUGHPUT line reports nonzero samples/s and tokens/s on a real run.

    Regression for the smoke run: the collator-side tracker stayed zero because
    collate runs in the dataloader worker processes (num_workers=2 here, the
    sft.py default), so the counters must come from the Trainer's own state.
    """
    records, stores = make_records(tmp_path)
    dataset = build_sft_dataset(records, stores)
    processor = TinyProcessor(TinyTokenizer())
    model = tiny_model()
    sft.freeze_vision_tower(model)
    sft.disable_use_cache(model)
    collator = DataCollatorForVisionLanguageModeling(
        processor=processor, max_length=512, completion_only_loss=True
    )
    config = SFTConfig(
        output_dir=str(tmp_path / "sft-throughput"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        max_steps=2,
        bf16=False,
        seed=13,
        data_seed=13,
        logging_steps=1,
        save_strategy="no",
        max_length=512,
        completion_only_loss=True,
        include_num_input_tokens_seen="non_padding",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to=[],
        disable_tqdm=True,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=processor,
        data_collator=collator,
        callbacks=[ThroughputCallback()],
    )
    trainer.train()
    assert trainer.state.global_step == 2
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("THROUGHPUT")]
    assert len(lines) == 2
    for line in lines:
        assert float(re.search(r"samples_per_s=([\d.]+)", line).group(1)) > 0
        assert float(re.search(r"tokens_per_s=([\d.]+)", line).group(1)) > 0


def test_grpo_trainer_runs_two_steps_with_real_dataset(tmp_path):
    records, stores = make_records(tmp_path)
    dataset = grpo.build_grpo_dataset(records, stores)
    assert isinstance(dataset, Dataset)
    example = dataset[0]
    assert set(example) == {"prompt", "images", "target_box", "target_point"}
    assert example["target_box"] == [250.0, 250.0, 500.0, 500.0]

    processor = TinyProcessor(TinyTokenizer())
    model = tiny_model()
    grpo.freeze_vision_tower(model)
    grpo.disable_use_cache(model)
    tracker = DynamicSamplingTracker(2)
    config = GRPOConfig(
        output_dir=str(tmp_path / "grpo"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-6,
        max_steps=2,
        bf16=False,
        seed=13,
        data_seed=13,
        logging_steps=100,
        save_strategy="no",
        gradient_checkpointing=False,
        dataloader_num_workers=0,
        report_to=[],
        disable_tqdm=True,
        num_generations=2,
        temperature=1.0,
        max_completion_length=8,
        beta=0.0,
        reward_weights=[1.0, 0.2],
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=False,
    )
    trainer = grpo.DynamicSamplingGRPOTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=processor,
        reward_funcs=[make_click_reward(ClickRewardConfig(), tracker), format_reward],
        tracker=tracker,
    )
    trainer.train()
    assert trainer.state.global_step == 2
    assert processor.template_kwargs
    assert all(kwargs.get("enable_thinking") is False for kwargs in processor.template_kwargs)


class RecordingTransform(SFTExampleTransform):
    """SFTExampleTransform that logs the record ids each batch pulls."""

    def __init__(self, stores, seen):
        super().__init__(stores)
        self.seen = seen

    def __call__(self, batch):
        self.seen.extend(batch["id"])
        return super().__call__(batch)


def test_sft_resume_restores_data_position_with_real_dataset(tmp_path):
    records, stores = make_records(tmp_path, count=8)

    def build(seen, name, max_steps):
        dataset = Dataset.from_list(records)
        dataset.set_transform(RecordingTransform(stores, seen))
        processor = TinyProcessor(TinyTokenizer())
        config = SFTConfig(
            output_dir=str(tmp_path / name),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=max_steps,
            bf16=False,
            seed=13,
            data_seed=13,
            logging_steps=100,
            save_strategy="no",
            max_length=512,
            completion_only_loss=True,
            dataloader_num_workers=0,
            remove_unused_columns=False,
            report_to=[],
            disable_tqdm=True,
        )
        return SFTTrainer(
            model=tiny_model(),
            args=config,
            train_dataset=dataset,
            processing_class=processor,
            data_collator=DataCollatorForVisionLanguageModeling(
                processor=processor, max_length=512, completion_only_loss=True
            ),
            callbacks=[TimeBasedCheckpointCallback(interval_minutes=0.0)],
        )

    seen_first: list[str] = []
    first = build(seen_first, "first", max_steps=2)
    first.train()
    assert first.state.global_step == 2
    checkpoint = tmp_path / "first" / "checkpoint-2"
    assert checkpoint.is_dir()

    seen_fresh: list[str] = []
    fresh = build(seen_fresh, "fresh", max_steps=4)
    fresh.train()
    assert fresh.state.global_step == 4

    # SFTTrainer reads one sample at init (next(iter(train_dataset))); drop
    # that row so both lists hold only the batches pulled during training.
    first_samples = seen_first[1:]
    fresh_samples = seen_fresh[1:]
    # The Trainer prefetches one batch past max_steps, so compare windows.
    assert first_samples == fresh_samples[: len(first_samples)]

    seen_resumed: list[str] = []
    resumed = build(seen_resumed, "resumed", max_steps=4)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 4
    # The resume skips the first 2 batches (4 samples) at the sampler level,
    # then pulls exactly the fresh run's samples from position 4.
    resumed_samples = seen_resumed[1:]
    assert resumed_samples == fresh_samples[4 : 4 + len(resumed_samples)]


class FakeParameter:
    def __init__(self):
        self.requires_grad = True

    def requires_grad_(self, value):
        self.requires_grad = value
        return self

    def numel(self):
        return 10


class FakeModel:
    def __init__(self):
        self.parameters = [FakeParameter() for _ in range(3)]
        self.model = SimpleNamespace(visual=SimpleNamespace(parameters=lambda: iter(self.parameters)))
        self.config = SimpleNamespace(use_cache=True, text_config=SimpleNamespace(use_cache=True))


class FakeTrainer:
    instances: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.train_calls = []
        self.saved = []
        self.state = SimpleNamespace(global_step=3)
        self.args = SimpleNamespace()
        self.control = SimpleNamespace()
        self.model = None
        self.callback_handler = SimpleNamespace(on_save=lambda args, state, control: control)
        FakeTrainer.instances.append(self)

    def train(self, resume_from_checkpoint=None):
        self.train_calls.append(resume_from_checkpoint)

    def _save_checkpoint(self, model, trial):
        self.saved.append(trial)


def patch_hub_and_models(monkeypatch):
    """Capture the token kwarg of every from_pretrained call in the entry points."""
    FakeTrainer.instances = []
    tokens = {}
    live_transformers = sys.modules["transformers"]

    def fake_model_loader(*args, **kwargs):
        tokens["model"] = kwargs.get("token")
        return FakeModel()

    def fake_processor_loader(*args, **kwargs):
        tokens["processor"] = kwargs.get("token")
        # grpo.main sets the trainer processor's padding side (align_processor_padding).
        return SimpleNamespace(
            save_pretrained=lambda *a, **k: None, tokenizer=SimpleNamespace(padding_side="right")
        )

    monkeypatch.setattr(
        live_transformers, "AutoModelForMultimodalLM", SimpleNamespace(from_pretrained=fake_model_loader)
    )
    monkeypatch.setattr(
        live_transformers, "AutoProcessor", SimpleNamespace(from_pretrained=fake_processor_loader)
    )
    monkeypatch.setattr(sys.modules["huggingface_hub"], "HfApi", lambda: object())
    # The configs target a bf16 GPU (Colab/Modal); this box has none.
    monkeypatch.setattr(
        sys.modules["transformers.training_args"], "is_torch_bf16_gpu_available", lambda: True
    )
    return tokens


def test_sft_main_passes_hf_token(monkeypatch, tmp_path):
    tokens = patch_hub_and_models(monkeypatch)
    monkeypatch.setattr(sft, "build_datasets", lambda args, api, processor: (object(), None))
    monkeypatch.setattr(sft, "fetch_latest_checkpoint", lambda repo, dest: None)
    monkeypatch.setattr(sys.modules["trl"], "SFTTrainer", FakeTrainer)

    assert sft.main(["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path)]) == 0
    # token=False forced anonymous hub calls in the smoke run despite HF_TOKEN.
    assert tokens == {"model": True, "processor": True}
    (trainer,) = FakeTrainer.instances
    assert trainer.train_calls == [None]
    # The run ends with a final checkpoint save (pushed via the on_save path).
    assert trainer.saved == [None]


def test_grpo_main_passes_hf_token(monkeypatch, tmp_path):
    tokens = patch_hub_and_models(monkeypatch)
    monkeypatch.setattr(grpo, "build_datasets", lambda args, api, processor: object())
    monkeypatch.setattr(grpo, "fetch_latest_checkpoint", lambda repo, dest: None)
    monkeypatch.setattr(grpo, "DynamicSamplingGRPOTrainer", FakeTrainer)

    assert grpo.main(["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path)]) == 0
    assert tokens == {"model": True, "processor": True}
    (trainer,) = FakeTrainer.instances
    assert trainer.train_calls == [None]
    assert trainer.saved == [None]


def test_export_passes_hf_token(monkeypatch, tmp_path):
    tokens = patch_hub_and_models(monkeypatch)
    tokens["peft"] = None

    class FakeMerged:
        def save_pretrained(self, directory, safe_serialization=True):
            pass

    class FakePeftModel:
        @staticmethod
        def from_pretrained(model, path, token=None):
            tokens["peft"] = token
            return SimpleNamespace(merge_and_unload=lambda: FakeMerged())

    monkeypatch.setattr(
        sys.modules["peft"],
        "PeftConfig",
        SimpleNamespace(from_pretrained=lambda path: SimpleNamespace(base_model_name_or_path="base", revision=None)),
    )
    monkeypatch.setattr(sys.modules["peft"], "PeftModel", FakePeftModel)
    monkeypatch.setattr(sys.modules["huggingface_hub"], "snapshot_download", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(export, "push_export", lambda api, repo, merged_dir, tag: None)

    assert (
        export.main(
            ["--ckpt-repo", "some/repo", "--tag", "t", "--checkpoint", "checkpoints/checkpoint-1",
             "--work-dir", str(tmp_path)]
        )
        == 0
    )
    assert tokens == {"model": True, "processor": True, "peft": True}
