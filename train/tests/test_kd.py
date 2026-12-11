"""Offline distillation from cached teacher top-k (train/kd.py).

Tiny random Qwen3_5ForConditionalGeneration on CPU with the fake processor of
test_trainer_datasets. Teacher labels are fakes in the parquet shape of
teacher/label.py: the answer text, its tokens and a top-k distribution per
token.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig
from tokenizers import Regex, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

from train import data, kd, sft
from train import format as fmt
from train.tests.test_trainer_datasets import (
    FakeTrainer,
    TinyProcessor,
    TinyTokenizer,
    make_records,
    patch_hub_and_models,
    tiny_model,
)

VOCAB = 512  # vocab of tiny_model
HOLO_REPOS = ("Hcompany--Holo-3.1-4B", "Hcompany--Holo-3.1-0.8B")
ANSWERS = ['{"x": 200, "y": 375}', '{"x": 0, "y": 1000}', '{"x": 7, "y": 42}']
LABEL_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("answer_text", pa.string()),
        ("answer_token_ids", pa.list_(pa.int32())),
        ("topk_token_ids", pa.list_(pa.list_(pa.int32()))),
        ("topk_logprobs", pa.list_(pa.list_(pa.float32()))),
    ]
)


class DigitProcessor(TinyProcessor):
    """The fake processor with one token per digit, like the Qwen tokenizer."""

    def _ids(self, text):
        return super()._ids(" ".join(re.findall(r"\d|[^\W\d]+|[^\w\s]", text)))


def digit_processor():
    return DigitProcessor(TinyTokenizer())


def records_with_answers(tmp_path, count=4):
    """make_records with a different click target per record, so the answers differ."""
    records, stores = make_records(tmp_path, count=count)
    for index, record in enumerate(records):
        record["bbox_xyxy"] = [16.0 + 8.0 * index, 16.0, 32.0, 32.0]
        record["instruction"] = f"click the button number {index} " + "wide " * (3 * index)
    records[-1]["bbox_xyxy"] = [0.0, 0.0, 1.0, 1.0]  # one-digit answer: a shorter completion
    return records, stores


def answer_tokens(record, processor):
    """Token ids a teacher generates for the record's answer text."""
    return processor._ids(fmt.build_answer(record))


def fake_teacher(tokens, generator, answer_text, width=64):
    """A cached teacher distribution per token of answer_text (random top-k over the vocab)."""
    scores = torch.randn(tokens.numel(), width, generator=generator)
    ids = torch.stack([torch.randperm(VOCAB, generator=generator)[:width] for _ in range(tokens.numel())])
    return kd.TeacherLabel(tokens, ids.to(torch.int32), scores.log_softmax(dim=-1), answer_text)


def kd_log_fields(output):
    """The fields of the one KD dataset-build log line."""
    (line,) = [row for row in output.splitlines() if row.startswith("KD teacher=")]
    return dict(piece.split("=") for piece in line.split()[1:])


def make_trainer(
    tmp_path, model, dataset, processor, kd_weight=0.5, kd_temperature=1.0, name="kd", peft_config=None, **config
):
    options = {
        "output_dir": str(tmp_path / name),
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "learning_rate": 1e-4,
        "max_steps": 2,
        "bf16": False,
        "seed": 13,
        "data_seed": 13,
        "logging_steps": 1,
        "save_strategy": "no",
        "max_length": None,
        "completion_only_loss": True,
        "dataloader_num_workers": 0,
        "remove_unused_columns": False,
        "report_to": [],
        "disable_tqdm": True,
    }
    options.update(config)
    collator = kd.DistillCollator(
        DataCollatorForVisionLanguageModeling(processor=processor, max_length=None, completion_only_loss=True)
    )
    return kd.DistillSFTTrainer(
        model=model,
        args=SFTConfig(**options),
        train_dataset=dataset,
        processing_class=processor,
        data_collator=collator,
        peft_config=peft_config,
        kd_weight=kd_weight,
        kd_temperature=kd_temperature,
    )


def kd_batch(trainer, dataset, teachers, indices=None):
    """Collate the dataset rows with a teacher (or None) attached; also return the plain SFT batch."""
    indices = range(len(teachers)) if indices is None else indices
    examples = [{**dataset[index], "kd": teacher} for index, teacher in zip(indices, teachers)]
    batch = trainer.data_collator(examples)
    plain = {key: value for key, value in batch.items() if not key.startswith("kd_")}
    return batch, plain


def supervised(batch):
    """Supervised label tokens per row, in order."""
    return [row[row != -100] for row in batch["labels"]]


def token_cross_entropy(logits, plain):
    """CE of every supervised token, per row, from full logits."""
    rows = []
    for row in range(logits.shape[0]):
        positions = (plain["labels"][row, 1:] != -100).nonzero().flatten()
        targets = plain["labels"][row, 1:][plain["labels"][row, 1:] != -100]
        log_probs = logits[row, positions].float().log_softmax(dim=-1)
        rows.append(-log_probs[torch.arange(targets.numel()), targets])
    return rows


def implied_kl_sum(loss, batch, cross_entropy, weight, temperature):
    """KL sum implied by the loss: loss * N = sum CE - w * sum CE_kd + w T^2 sum KL."""
    distill_ce = sum(ce[: int(valid.sum())].sum() for ce, valid in zip(cross_entropy, batch["kd_valid"]))
    total_ce = sum(ce.sum() for ce in cross_entropy)
    count = sum(ce.numel() for ce in cross_entropy)
    return (loss * count - (total_ce - weight * distill_ce)) / (weight * temperature**2)


def reference_loss(model, batch, weight, temperature):
    """The loss as loops over the full logits: CE on every answer token, and
    (1 - w) CE + w T^2 KL(teacher || student) on the tokens with a teacher distribution."""
    inputs = {key: value for key, value in batch.items() if key != "labels" and not key.startswith("kd_")}
    with torch.no_grad():
        logits = model(**inputs).logits
    labels, kd_valid = batch["labels"], batch["kd_valid"]
    total = 0.0
    for row in range(labels.shape[0]):
        step = 0
        for position in range(labels.shape[1] - 1):
            target = labels[row, position + 1]
            if target == -100:
                continue
            row_logits = logits[row, position].float()
            cross_entropy = -row_logits.log_softmax(dim=-1)[target]
            if step < kd_valid.shape[1] and kd_valid[row, step]:
                mass = torch.isfinite(batch["kd_logprobs"][row, step])
                ids = batch["kd_ids"][row, step][mass]
                student = (row_logits[ids] / temperature).log_softmax(dim=-1)
                teacher = (batch["kd_logprobs"][row, step][mass] / temperature).log_softmax(dim=-1)
                divergence = F.kl_div(student, teacher.exp(), reduction="sum")
                total = total + (1 - weight) * cross_entropy + weight * temperature**2 * divergence
            else:
                total = total + cross_entropy
            step += 1
    return total / (labels[:, 1:] != -100).sum()


def test_label_tokens_lead_with_the_answer_tokens(tmp_path):
    processor = digit_processor()
    records, _ = records_with_answers(tmp_path)
    for record in records:
        tokens = answer_tokens(record, processor)
        # The collator supervises the answer and then the end-of-turn tokens.
        assert kd.label_token_ids(processor, record)[: len(tokens)] == tokens
        assert len(kd.label_token_ids(processor, record)) > len(tokens)
    assert kd.leads([5, 6], [5, 6, 7])
    assert not kd.leads([5, 6], [5, 7, 6]) and not kd.leads([5, 6, 7], [5, 6]) and not kd.leads([], [5])


def test_weight_zero_is_the_plain_sft_loss(tmp_path):
    processor = digit_processor()
    model = tiny_model()
    sft.freeze_vision_tower(model)
    sft.disable_use_cache(model)
    records, stores = records_with_answers(tmp_path)
    dataset = data.build_sft_dataset(records, stores)
    trainer = make_trainer(tmp_path, model, dataset, processor, kd_weight=0.0)
    plain = trainer.data_collator([dataset[0], dataset[1]])
    generator = torch.Generator().manual_seed(7)
    teachers = [
        fake_teacher(tokens, generator, fmt.build_answer(record))
        for record, tokens in zip(records, supervised(plain))
    ]
    batch, plain_inputs = kd_batch(trainer, dataset, teachers)

    model = trainer.model_wrapped
    plain_loss = SFTTrainer.compute_loss(trainer, model, plain_inputs)
    assert torch.allclose(trainer.compute_loss(model, batch), plain_loss, atol=1e-6)
    # Same with the trainer-wide token count that gradient accumulation passes in.
    assert torch.allclose(
        trainer.compute_loss(model, batch, num_items_in_batch=40),
        SFTTrainer.compute_loss(trainer, model, plain_inputs, num_items_in_batch=40),
        atol=1e-6,
    )


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_kl_is_zero_when_the_student_equals_the_cached_distribution(tmp_path, temperature):
    processor = digit_processor()
    model = tiny_model()
    sft.freeze_vision_tower(model)
    sft.disable_use_cache(model)
    records, stores = records_with_answers(tmp_path)
    dataset = data.build_sft_dataset(records, stores)
    trainer = make_trainer(tmp_path, model, dataset, processor, kd_temperature=temperature)
    model = trainer.model_wrapped
    plain = trainer.data_collator([dataset[0], dataset[1]])
    with torch.no_grad():
        logits = model(**{key: value for key, value in plain.items() if not key.startswith("kd_")}).logits

    # Cache the student's own top-64 at the answer positions as the teacher.
    teachers = []
    for row, tokens in enumerate(supervised(plain)):
        positions = (plain["labels"][row, 1:] != -100).nonzero().flatten()
        top = logits[row, positions].float().log_softmax(dim=-1).topk(64)
        count = len(answer_tokens(records[row], processor))
        teachers.append(
            kd.TeacherLabel(
                tokens[:count],
                top.indices[:count].to(torch.int32),
                top.values[:count],
                fmt.build_answer(records[row]),
            )
        )
    cross_entropy = token_cross_entropy(logits, plain)
    batch, _ = kd_batch(trainer, dataset, teachers)
    loss = trainer.compute_loss(model, batch)
    assert abs(implied_kl_sum(loss, batch, cross_entropy, 0.5, temperature).item()) < 1e-4

    # Another cached distribution gives a positive KL with the same bookkeeping.
    generator = torch.Generator().manual_seed(9)
    others = [fake_teacher(teacher.token_ids, generator, teacher.answer_text) for teacher in teachers]
    batch, _ = kd_batch(trainer, dataset, others)
    assert implied_kl_sum(trainer.compute_loss(model, batch), batch, cross_entropy, 0.5, temperature).item() > 0


def test_topk_kl_ignores_padded_slots_and_matches_kl_div():
    generator = torch.Generator().manual_seed(1)
    cached = torch.randn(6, 64, generator=generator).log_softmax(dim=-1)
    zeros = torch.zeros(6)
    for temperature in (0.5, 1.0, 3.0):
        assert torch.allclose(kd.topk_kl(cached, cached, temperature), zeros, atol=1e-6)
        # Raw student logits differ from cached log-probs by the log partition, which cancels.
        assert torch.allclose(kd.topk_kl(cached + 12.5, cached, temperature), zeros, atol=1e-6)
    # Slots without a finite cached log-prob carry no mass, whatever the student puts there.
    padded = cached.clone()
    padded[:, 40:] = float("-inf")
    student = torch.randn(6, 64, generator=generator)
    student[:, :40] = padded[:, :40] + 3.0
    assert torch.allclose(kd.topk_kl(student, padded, 1.0), zeros, atol=1e-6)
    # The value is KL(teacher || student) over the cached ids at the temperature.
    teacher = torch.randn(6, 64, generator=generator).log_softmax(dim=-1)
    expected = F.kl_div(
        (student / 2.0).log_softmax(dim=-1), (teacher / 2.0).log_softmax(dim=-1), reduction="none", log_target=True
    ).sum(dim=-1)
    assert torch.allclose(kd.topk_kl(student, teacher, 2.0), expected, atol=1e-6)
    assert (expected > 0).all()


def test_teacher_answer_replaces_the_label_and_is_distilled(tmp_path, capsys):
    """A teacher answer that differs from the label trains on the teacher's tokens."""
    processor = digit_processor()
    model = tiny_model()
    sft.freeze_vision_tower(model)
    sft.disable_use_cache(model)
    records, stores = records_with_answers(tmp_path)
    generator = torch.Generator().manual_seed(3)
    # The label of record 0 is '{"x": 375, "y": 375}'; the teacher clicked elsewhere.
    teacher_text = '{"x": 7, "y": 42}'
    teacher = fake_teacher(torch.tensor(processor._ids(teacher_text)), generator, teacher_text)
    usable = kd.select_distillable(records, {records[0]["id"]: teacher}, processor, "fake-tag")
    assert list(usable) == [records[0]["id"]]
    fields = kd_log_fields(capsys.readouterr().out)
    assert (fields["train"], fields["distill"], fields["hits_only"]) == ("4", "1", "False")
    assert (fields["teacher_target"], fields["label_fallback"], fields["without_labels"]) == ("1", "0", "3")

    dataset = data.build_sft_dataset(records, stores, usable)
    trainer = make_trainer(tmp_path, model, dataset, processor)
    model = trainer.model_wrapped
    batch = trainer.data_collator([dataset[0], dataset[1]])
    answer = batch["labels"][0][batch["labels"][0] != -100]
    count = teacher.token_ids.numel()
    # The supervised sequence is the teacher's answer, not the label's.
    assert torch.equal(answer[:count], teacher.token_ids)
    assert not torch.equal(teacher.token_ids, torch.tensor(kd.label_token_ids(processor, records[0])[:count]))
    assert batch["kd_valid"].sum(dim=1).tolist() == [count, 0]
    assert torch.allclose(trainer.compute_loss(model, batch), reference_loss(model, batch, 0.5, 1.0), atol=1e-5)

    # Even forced into the batch, a teacher whose cached tokens do not render
    # from its answer text gets no KL: the row stays CE only. (The completion
    # swap itself happens at dataset build, so this path is a safety net.)
    wrong = kd.TeacherLabel(
        (teacher.token_ids + 1) % VOCAB, teacher.topk_ids, teacher.topk_logprobs, teacher.answer_text
    )
    forced, _ = kd_batch(trainer, dataset, [wrong])
    assert not forced["kd_valid"].any()
    assert torch.allclose(trainer.compute_loss(model, forced), reference_loss(model, forced, 0.5, 1.0), atol=1e-5)


def test_kd_only_hits_keeps_hits_and_falls_back_for_misses(tmp_path, capsys):
    processor = digit_processor()
    records, _ = records_with_answers(tmp_path)
    # 64x64 images; boxes: record 0 [16, 16, 32, 32], record 1 [24, 16, 32, 32].
    hit_text, miss_text = '{"x": 375, "y": 375}', '{"x": 0, "y": 0}'  # (24, 24) px and (0, 0) px
    generator = torch.Generator().manual_seed(5)
    teachers = {
        records[0]["id"]: fake_teacher(torch.tensor(processor._ids(hit_text)), generator, hit_text),
        records[1]["id"]: fake_teacher(torch.tensor(processor._ids(miss_text)), generator, miss_text),
    }
    usable = kd.select_distillable(records, teachers, processor, "fake-tag", hits_only=True)
    assert list(usable) == [records[0]["id"]]
    fields = kd_log_fields(capsys.readouterr().out)
    assert (fields["distill"], fields["hits_only"]) == ("1", "True")
    assert (fields["teacher_target"], fields["label_fallback"], fields["without_labels"]) == ("1", "1", "2")
    assert int(fields["teacher_target"]) + int(fields["label_fallback"]) + int(fields["without_labels"]) == int(
        fields["train"]
    )

    # Without the flag both teacher answers distill, and the counts still add up.
    usable = kd.select_distillable(records, teachers, processor, "fake-tag")
    assert sorted(usable) == [records[0]["id"], records[1]["id"]]
    fields = kd_log_fields(capsys.readouterr().out)
    assert (fields["distill"], fields["hits_only"], fields["label_fallback"]) == ("2", "False", "0")
    assert int(fields["teacher_target"]) + int(fields["label_fallback"]) + int(fields["without_labels"]) == int(
        fields["train"]
    )


def test_teacher_hit_uses_the_harness_grid_convention():
    record = {"bbox_xyxy": [100.0, 100.0, 200.0, 200.0], "point": None, "image_wh": [1000, 1000]}
    assert kd.teacher_hit(record, (150, 150))
    # Inclusive edges, the ScreenSpot-Pro rule of the harness hit_test.
    assert kd.teacher_hit(record, (100, 100)) and kd.teacher_hit(record, (200, 200))
    assert not kd.teacher_hit(record, (99, 150)) and not kd.teacher_hit(record, (150, 201))
    # A point target is hit within the teacher's 20 px tolerance.
    point_record = {"bbox_xyxy": None, "point": [500.0, 500.0], "image_wh": [1000, 1000]}
    assert kd.teacher_hit(point_record, (520, 500))
    assert not kd.teacher_hit(point_record, (521, 500))
    assert not kd.teacher_hit({"bbox_xyxy": None, "point": None, "image_wh": [1000, 1000]}, (500, 500))


def test_unparseable_teacher_answer_falls_back_to_the_label_loss(tmp_path, capsys):
    processor = digit_processor()
    records, stores = records_with_answers(tmp_path)
    generator = torch.Generator().manual_seed(4)
    good_text = fmt.build_answer(records[1])
    good = fake_teacher(torch.tensor(processor._ids(good_text)), generator, good_text)
    bad = fake_teacher(torch.tensor(processor._ids("no point here")), generator, "no point here")
    usable = kd.select_distillable(records, {records[0]["id"]: bad, records[1]["id"]: good}, processor, "fake-tag")
    assert list(usable) == [records[1]["id"]]
    fields = kd_log_fields(capsys.readouterr().out)
    assert (fields["teacher_target"], fields["label_fallback"], fields["without_labels"]) == ("1", "1", "2")

    # The fallback record keeps its label answer and trains CE only.
    dataset = data.build_sft_dataset(records, stores, usable)
    assert dataset[0]["kd"] is None and dataset[1]["kd"] is not None
    assert dataset[0]["completion"][0]["content"] == fmt.build_answer(records[0])

    # A mix whose only teacher answers are unparseable has nothing to distill.
    with pytest.raises(RuntimeError, match="no training record"):
        kd.select_distillable(records, {records[0]["id"]: bad}, processor, "fake-tag")


def test_loss_uses_only_the_answer_tokens(tmp_path):
    processor = digit_processor()
    model = tiny_model()
    sft.freeze_vision_tower(model)
    sft.disable_use_cache(model)
    records, stores = records_with_answers(tmp_path)
    dataset = data.build_sft_dataset(records, stores)
    peft_config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[name.strip() for name in sft.DEFAULT_TARGETS.split(",")],
    )
    trainer = make_trainer(tmp_path, model, dataset, processor, peft_config=peft_config)
    model = trainer.model_wrapped
    plain = trainer.data_collator([dataset[0], dataset[1], dataset[3]])
    tokens = supervised(plain)
    # Prompts differ in length (left padding), completions too (right padding).
    assert int(plain["attention_mask"].shape[1]) > int(plain["attention_mask"].sum(dim=1).min())
    assert len(tokens[2]) < len(tokens[0]) == len(tokens[1])
    generator = torch.Generator().manual_seed(5)
    # Row 1 has a teacher for its first seven tokens only, row 2 none.
    teachers = [
        fake_teacher(tokens[0], generator, fmt.build_answer(records[0])),
        fake_teacher(tokens[1][:7], generator, fmt.build_answer(records[1])),
        None,
    ]
    batch, _ = kd_batch(trainer, dataset, teachers, indices=[0, 1, 3])
    assert batch["kd_valid"].sum(dim=1).tolist() == [len(tokens[0]), 7, 0]

    # Every teacher entry sits on the answer token it predicts; the rest of the row is padded.
    for row, teacher in enumerate(teachers[:2]):
        count = teacher.token_ids.numel()
        answer = batch["labels"][row][batch["labels"][row] != -100]
        assert torch.equal(answer[:count], teacher.token_ids)
        assert torch.equal(batch["kd_ids"][row, :count], teacher.topk_ids.long())
        assert torch.equal(batch["kd_logprobs"][row, :count], teacher.topk_logprobs)
        assert not batch["kd_valid"][row, count:].any()
        assert batch["kd_ids"][row, count:].eq(-1).all()
        assert torch.isneginf(batch["kd_logprobs"][row, count:]).all()
    assert torch.isneginf(batch["kd_logprobs"][2]).all() and batch["kd_ids"][2].eq(-1).all()

    # Only the positions that predict an answer token reach the LM head, and the
    # loss is the loop form over those tokens.
    settings = [(0.5, 1.0), (1.0, 2.0)]
    expected = [reference_loss(model, batch, weight, temperature) for weight, temperature in settings]
    projected = []
    hook = model.get_base_model().lm_head.register_forward_pre_hook(
        lambda module, args: projected.append(args[0].shape[0])
    )
    for (weight, temperature), target in zip(settings, expected):
        trainer.kd_weight, trainer.kd_temperature = weight, temperature
        assert torch.allclose(trainer.compute_loss(model, batch), target, atol=1e-5)
    hook.remove()
    assert projected == [sum(len(row) for row in tokens)] * len(settings)


def label_row(rid, tokens, topk_ids=None, topk_logprobs=None, answer_text='{"x": 1, "y": 2}'):
    """One label row in the shape teacher/label.py writes."""
    topk_ids = topk_ids if topk_ids is not None else [[token, token + 1] for token in tokens]
    topk_logprobs = topk_logprobs if topk_logprobs is not None else [[-0.1, -2.5]] * len(tokens)
    return {
        "id": rid,
        "answer_text": answer_text,
        "answer_token_ids": tokens,
        "topk_token_ids": topk_ids,
        "topk_logprobs": topk_logprobs,
    }


def test_parse_teacher_label_pads_and_rejects_unusable_rows():
    inf = float("-inf")
    label = kd.parse_teacher_label(
        label_row(
            "a",
            [7, 8, 9],
            topk_ids=[[7, 5, 3], [8], [9, 6, 4, 2]],
            topk_logprobs=[[-0.2, inf, -3.0], [-0.1], [0.0, float("nan"), -1.0, float("inf")]],
        )
    )
    assert label.token_ids.tolist() == [7, 8, 9]
    assert label.answer_text == '{"x": 1, "y": 2}'
    assert label.topk_ids.tolist() == [[7, 5, 3, -1], [8, -1, -1, -1], [9, 6, 4, 2]]
    assert label.topk_logprobs[0, [0, 2]].tolist() == pytest.approx([-0.2, -3.0])
    assert torch.isneginf(label.topk_logprobs[0, [1, 3]]).all()
    # NaN and +inf are not log-probabilities of a distribution: no mass.
    assert label.topk_logprobs[2, [0, 2]].tolist() == [0.0, -1.0] and torch.isneginf(label.topk_logprobs[2, [1, 3]]).all()

    # A distribution cached past the last answer token (the stop token) is dropped.
    extra = kd.parse_teacher_label(
        label_row(
            "g", [1, 2], topk_ids=[[1, 0], [2, 3], [9, 9]], topk_logprobs=[[-0.1, -2.0], [-0.2, -1.0], [-0.3, -0.4]]
        )
    )
    assert extra.topk_ids.tolist() == [[1, 0], [2, 3]]

    unusable = [
        label_row("b", []),  # no answer
        label_row("c", [1, 2], topk_ids=[[1, 0]], topk_logprobs=[[-0.1, -2.0]]),  # one top-k list short
        label_row("d", [1], topk_ids=[[1]], topk_logprobs=[[-0.1, -2.0]]),  # ids and log-probs differ in length
        label_row("e", [1], topk_ids=[[]], topk_logprobs=[[]]),  # nothing cached for the token
        label_row("f", [1], topk_logprobs=[[inf, inf]]),  # no finite entry
        {"id": "h", "answer_token_ids": [1], "topk_token_ids": None, "topk_logprobs": None},
    ]
    assert all(kd.parse_teacher_label(row) is None for row in unusable)


class FakeApi:
    def __init__(self, files):
        self.files = files

    def list_repo_files(self, repo_id, repo_type):
        assert repo_type == "dataset"
        return self.files


def test_label_shard_files_keeps_the_parts_of_the_source():
    files = [
        "labels/tag/src/part-00001.parquet",
        "labels/tag/src/part-00000.parquet",
        "labels/tag/src/_progress.json",
        "labels/tag/src/_DONE",
        "labels/tag/other/part-00000.parquet",
        "labels/other/src/part-00000.parquet",
        "data/src/train-00000.parquet",
    ]
    assert data.label_shard_files(FakeApi(files), "repo", "tag", "src") == [
        "labels/tag/src/part-00000.parquet",
        "labels/tag/src/part-00001.parquet",
    ]


def test_load_teacher_labels_reads_the_parts_of_the_mix_sources(tmp_path, monkeypatch):
    parts = tmp_path / "parts"
    parts.mkdir()
    for index, rows in enumerate([[label_row("a", [1, 2])], [label_row("b", [3]), label_row("c", [])]]):
        pq.write_table(pa.Table.from_pylist(rows, schema=LABEL_SCHEMA), parts / f"part-{index:05d}.parquet")
    files = ["labels/tag/src/part-00000.parquet", "labels/tag/src/part-00001.parquet", "labels/tag/src/_DONE"]
    monkeypatch.setattr(kd, "HfApi", lambda: FakeApi(files))
    monkeypatch.setattr(
        data, "hf_hub_download", lambda repo_id, filename, repo_type, cache_dir: str(parts / filename.rsplit("/", 1)[-1])
    )

    labels = kd.load_teacher_labels("repo", "tag", ["src", "unlabeled"], tmp_path / "cache")
    assert sorted(labels) == ["a", "b"]
    assert labels["a"].token_ids.tolist() == [1, 2] and labels["b"].topk_ids.tolist() == [[3, 4]]
    assert labels["a"].answer_text == '{"x": 1, "y": 2}'
    with pytest.raises(RuntimeError, match="no labels/missing/"):
        kd.load_teacher_labels("repo", "missing", ["src"], tmp_path / "cache")


def test_build_datasets_joins_teacher_labels(tmp_path, monkeypatch, capsys):
    records, _ = records_with_answers(tmp_path)
    image_paths = sorted(tmp_path.glob("images-*.parquet"))
    record_path = tmp_path / "train-0.parquet"
    pq.write_table(pa.Table.from_pylist(records), record_path)
    mix_path = tmp_path / "mix.yaml"
    mix_path.write_text("src: 1.0\n")
    args = sft.parse_args(
        [
            "--mix", str(mix_path), "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path / "out"),
            "--data-cache", str(tmp_path / "cache"), "--teacher-labels", "fake-tag", "--heldout-frac", "0",
            "--labels-repo", "labels/repo",
        ]
    )
    processor = digit_processor()
    generator = torch.Generator().manual_seed(11)
    # Record 1 gets record 0's teacher: its completion becomes record 0's answer.
    matching = fake_teacher(
        torch.tensor(answer_tokens(records[0], processor)), generator, fmt.build_answer(records[0])
    )
    calls = []

    def fake_load(repo_id, tag, sources, cache_dir):
        calls.append((repo_id, tag, list(sources), cache_dir))
        return {records[0]["id"]: matching, records[1]["id"]: matching}

    monkeypatch.setattr(kd, "load_teacher_labels", fake_load)
    monkeypatch.setattr(
        sft, "shard_files", lambda api, repo, source: (["data/src/train-0.parquet"], [path.name for path in image_paths])
    )
    monkeypatch.setattr(
        sft,
        "download_files",
        lambda repo_id, files, cache_dir: [record_path if name.startswith("data/") else tmp_path / name for name in files],
    )
    monkeypatch.setattr(sft, "drop_overlength", lambda by_source, processor, max_length, prompt_mode: by_source)

    train_dataset, eval_dataset = sft.build_datasets(args, object(), processor)
    assert calls == [("labels/repo", "fake-tag", ["src"], args.data_cache / "labels")]
    assert eval_dataset is None
    assert (
        "KD teacher=fake-tag train=4 distill=2 hits_only=False "
        "teacher_target=2 label_fallback=0 without_labels=2" in capsys.readouterr().out
    )

    # Exactly the labeled records reach the collator with their teacher.
    examples = [train_dataset[index] for index in range(len(train_dataset))]
    assert [example["kd"] is not None for example in examples].count(True) == 2
    batch = trainer_collator(processor)(examples)
    rows = batch["kd_valid"].any(dim=1).nonzero().flatten().tolist()
    assert len(rows) == 2
    for row in rows:
        assert torch.equal(batch["kd_ids"][row].long(), matching.topk_ids.long())
        assert torch.equal(batch["kd_logprobs"][row], matching.topk_logprobs)
        # The supervised sequence leads with the teacher's answer tokens, also
        # for record 1 whose label answer differs from the teacher's.
        answer = batch["labels"][row][batch["labels"][row] != -100]
        assert torch.equal(answer[: matching.token_ids.numel()], matching.token_ids)


def trainer_collator(processor):
    return kd.DistillCollator(
        DataCollatorForVisionLanguageModeling(processor=processor, max_length=None, completion_only_loss=True)
    )


def test_teacher_labels_with_the_refusal_prompt_mode(tmp_path, monkeypatch, capsys):
    """--teacher-labels and --prompt-mode refusal in one run: refusal prompts, same KD join."""
    records, _ = records_with_answers(tmp_path)
    image_paths = sorted(tmp_path.glob("images-*.parquet"))
    record_path = tmp_path / "train-0.parquet"
    pq.write_table(pa.Table.from_pylist(records), record_path)
    mix_path = tmp_path / "mix.yaml"
    mix_path.write_text("src: 1.0\n")
    args = sft.parse_args(
        [
            "--mix", str(mix_path), "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path / "out"),
            "--data-cache", str(tmp_path / "cache"), "--teacher-labels", "fake-tag",
            "--prompt-mode", "refusal", "--heldout-frac", "0",
        ]
    )
    processor = digit_processor()
    generator = torch.Generator().manual_seed(11)
    matching = fake_teacher(
        torch.tensor(answer_tokens(records[0], processor)), generator, fmt.build_answer(records[0])
    )
    calls = []

    def fake_load(repo_id, tag, sources, cache_dir):
        calls.append(repo_id)
        return {records[0]["id"]: matching}

    monkeypatch.setattr(kd, "load_teacher_labels", fake_load)
    monkeypatch.setattr(
        sft, "shard_files", lambda api, repo, source: (["data/src/train-0.parquet"], [path.name for path in image_paths])
    )
    monkeypatch.setattr(
        sft,
        "download_files",
        lambda repo_id, files, cache_dir: [record_path if name.startswith("data/") else tmp_path / name for name in files],
    )
    monkeypatch.setattr(sft, "drop_overlength", lambda by_source, processor, max_length, prompt_mode: by_source)

    train_dataset, eval_dataset = sft.build_datasets(args, object(), processor)
    assert eval_dataset is None
    # No --labels-repo: the labels come from the data repo.
    assert calls == [args.data_repo]
    assert (
        "KD teacher=fake-tag train=4 distill=1 hits_only=False "
        "teacher_target=1 label_fallback=0 without_labels=3" in capsys.readouterr().out
    )
    examples = [train_dataset[index] for index in range(len(train_dataset))]
    # Every prompt offers not_found; the teacher join by id is unchanged.
    assert all(fmt.REFUSAL_LINE in example["prompt"][0]["content"][1]["text"] for example in examples)
    assert [example["kd"] is not None for example in examples].count(True) == 1
    batch = trainer_collator(processor)(examples)
    rows = batch["kd_valid"].any(dim=1).nonzero().flatten().tolist()
    assert len(rows) == 1
    assert torch.equal(batch["kd_ids"][rows[0]].long(), matching.topk_ids.long())
    assert torch.equal(batch["kd_logprobs"][rows[0]], matching.topk_logprobs)


def test_sft_teacher_options_and_trainer_choice(tmp_path, monkeypatch):
    base = ["--mix", "m.yaml", "--ckpt-repo", "some/repo"]
    args = sft.parse_args(base)
    assert (args.teacher_labels, args.labels_repo, args.kd_weight, args.kd_temperature) == (None, None, 0.5, 1.0)
    assert args.kd_only_hits is False
    args = sft.parse_args(
        [*base, "--teacher-labels", "holo-3.1-4b", "--labels-repo", "labels/repo", "--kd-weight", "0.25", "--kd-temperature", "2"]
    )
    assert (args.teacher_labels, args.labels_repo, args.kd_weight, args.kd_temperature) == (
        "holo-3.1-4b",
        "labels/repo",
        0.25,
        2.0,
    )
    assert sft.parse_args([*base, "--teacher-labels", "holo-3.1-4b", "--kd-only-hits"]).kd_only_hits is True
    # --kd-only-hits without --teacher-labels is a misconfiguration.
    for option in (["--kd-weight", "1.5"], ["--kd-weight", "-0.1"], ["--kd-temperature", "0"], ["--kd-only-hits"]):
        with pytest.raises(SystemExit):
            sft.parse_args([*base, *option])

    tokens = patch_hub_and_models(monkeypatch)
    monkeypatch.setattr(sft, "build_datasets", lambda args, api, processor: (object(), None))
    monkeypatch.setattr(sft, "fetch_latest_checkpoint", lambda repo, dest: None)
    monkeypatch.setattr(sys.modules["trl"], "SFTTrainer", FakeTrainer)

    class FakeDistill(FakeTrainer):
        def __init__(self, *args, kd_weight, kd_temperature, **kwargs):
            super().__init__(*args, **kwargs)
            self.kd = (kd_weight, kd_temperature)

    monkeypatch.setattr(kd, "DistillSFTTrainer", FakeDistill)
    common = ["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path)]

    # Default path: the plain SFTTrainer with the TRL collator.
    assert sft.main(common) == 0
    (trainer,) = FakeTrainer.instances
    assert type(trainer) is FakeTrainer and not isinstance(trainer.kwargs["data_collator"], kd.DistillCollator)

    # KD path: the distillation trainer, the wrapped collator and both options.
    FakeTrainer.instances = []
    distill = [*common, "--teacher-labels", "holo-3.1-4b", "--kd-weight", "0.25", "--kd-temperature", "2.0"]
    assert sft.main(distill) == 0
    (trainer,) = FakeTrainer.instances
    assert isinstance(trainer, FakeDistill)
    assert isinstance(trainer.kwargs["data_collator"], kd.DistillCollator)
    assert trainer.kd == (0.25, 2.0)
    assert tokens == {"model": True, "processor": True}


def write_fake_tokenizer(path):
    """A tiny character tokenizer saved in the hub cache layout."""
    vocab = {"<pad>": 0, "<|end|>": 1, **{char: index + 2 for index, char in enumerate(sorted(set("".join(ANSWERS))))}}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<pad>"))
    tokenizer.pre_tokenizer = Split(Regex(""), "isolated")
    path.parent.mkdir(parents=True)
    tokenizer.save(str(path))
    return path


def cached_tokenizer_files():
    """tokenizer.json of both Holo models when they are already in a local hub cache, else None."""
    files = []
    for repo in HOLO_REPOS:
        found = [
            path
            for root in (Path.home() / ".cache/huggingface/hub", Path(__file__).resolve().parents[1] / ".cache/hf")
            for path in root.glob(f"models--{repo}/snapshots/*/tokenizer.json")
        ]
        if not found:
            return None
        files.append(found[0])
    return files


def test_teacher_and_student_token_ids_match(tmp_path, monkeypatch):
    # The real Holo-3.1 files are compared only when already cached (no download).
    # Otherwise the same tiny tokenizer saved under both repos stands in for the pair.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert cached_tokenizer_files() is None
    hub_cache = tmp_path / ".cache/huggingface/hub"
    files = [write_fake_tokenizer(hub_cache / f"models--{repo}/snapshots/rev/tokenizer.json") for repo in HOLO_REPOS]
    assert cached_tokenizer_files() == files
    teacher, student = (PreTrainedTokenizerFast(tokenizer_file=str(path)) for path in files)
    for answer in ANSWERS:
        ids = teacher(answer, add_special_tokens=False)["input_ids"]
        assert ids and ids == student(answer, add_special_tokens=False)["input_ids"]


def test_distill_trainer_runs_two_steps_with_lora(tmp_path):
    processor = digit_processor()
    records, stores = records_with_answers(tmp_path)
    generator = torch.Generator().manual_seed(13)
    teachers = {
        record["id"]: fake_teacher(
            torch.tensor(answer_tokens(record, processor)), generator, fmt.build_answer(record)
        )
        for record in records
    }
    dataset = data.build_sft_dataset(records, stores, teachers)
    example = dataset[0]
    assert set(example) == {"prompt", "completion", "images", "chat_template_kwargs", "kd"}
    assert isinstance(example["kd"], kd.TeacherLabel)

    model = tiny_model()
    sft.freeze_vision_tower(model)
    sft.disable_use_cache(model)
    peft_config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[name.strip() for name in sft.DEFAULT_TARGETS.split(",")],
    )
    trainer = make_trainer(
        tmp_path,
        model,
        dataset,
        processor,
        name="kd-lora",
        peft_config=peft_config,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        include_num_input_tokens_seen="non_padding",
        dataloader_num_workers=2,
    )
    before = {name: parameter.detach().clone() for name, parameter in trainer.model.named_parameters()}

    # The gradient of the mixed loss reaches the LoRA weights (lora_A starts
    # with a zero gradient because lora_B is initialised at zero).
    batch, _ = kd_batch(trainer, dataset, [teachers[records[0]["id"]], None])
    trainer.model.train()
    trainer.compute_loss(trainer.model_wrapped, batch).backward()
    lora = [(name, parameter) for name, parameter in trainer.model.named_parameters() if "lora_" in name]
    assert lora and all(parameter.grad is not None for _, parameter in lora)
    assert all(parameter.grad.abs().sum() > 0 for name, parameter in lora if "lora_B" in name)

    trainer.train()
    assert trainer.state.global_step == 2
    assert any(not torch.equal(parameter, before[name]) for name, parameter in lora)
    # Same logged metrics as the plain SFT trainer.
    logged = next(entry for entry in trainer.state.log_history if "loss" in entry)
    assert {"loss", "entropy", "mean_token_accuracy", "num_tokens"} <= set(logged)
