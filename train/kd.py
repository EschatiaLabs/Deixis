"""Offline distillation for stage A SFT: sequence-level KD on cached teacher top-k.

With --teacher-labels <tag>, train/sft.py reads the teacher labels of the data
repo (teacher/README.md "Output": labels/<tag>/<source>/part-*.parquet). A
training record with a usable teacher label trains on the teacher's own
generated answer: the completion becomes the teacher's answer text (same chat
template and answer format as the label answer) and its answer tokens train on
(1 - w) * CE + w * T^2 * KL(teacher || student) against the cached top-k,
which is only defined along the teacher's own token sequence. Both
distributions are softened by T and renormalized over the cached top-k ids.
Every other record keeps the plain label loss: no teacher row, an answer that
does not parse to a point, answer tokens that do not reproduce the cached ids,
or (with --kd-only-hits) a teacher point outside the record's target. Tokens
past the teacher's answer (the end-of-turn token) keep the plain CE.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi
from trl import SFTTrainer
from trl.data_utils import apply_chat_template, prepare_multimodal_messages

from .data import download_files, label_shard_files
from .format import build_answer, build_example, harness

LABEL_COLUMNS = ("id", "answer_text", "answer_token_ids", "topk_token_ids", "topk_logprobs")
KD_INPUTS = ("kd_ids", "kd_logprobs", "kd_valid")
# teacher/scoring.py DEFAULT_POINT_TOLERANCE_PX, the teacher's hit rule for point targets.
POINT_HIT_TOLERANCE_PX = 20.0


@dataclass(frozen=True)
class TeacherLabel:
    """Cached teacher output of one record: its answer text, tokens and their top-k."""

    token_ids: torch.Tensor  # int64 [n]
    topk_ids: torch.Tensor  # int32 [n, k], -1 where the teacher cached fewer than k
    topk_logprobs: torch.Tensor  # float32 [n, k], -inf where padded or non-finite
    answer_text: str = ""


def parse_teacher_label(row: dict[str, Any]) -> TeacherLabel | None:
    """Teacher tensors of one label row, or None when the cached top-k is unusable."""
    tokens = row["answer_token_ids"] or []
    topk_ids = (row["topk_token_ids"] or [])[: len(tokens)]
    topk_logprobs = (row["topk_logprobs"] or [])[: len(tokens)]
    if not tokens or len(topk_ids) < len(tokens) or len(topk_logprobs) < len(tokens):
        return None
    width = max(len(ids) for ids in topk_ids)
    if any(not ids or len(ids) != len(logprobs) for ids, logprobs in zip(topk_ids, topk_logprobs)):
        return None
    label = TeacherLabel(
        token_ids=torch.tensor(tokens, dtype=torch.long),
        topk_ids=torch.full((len(tokens), width), -1, dtype=torch.int32),
        topk_logprobs=torch.full((len(tokens), width), float("-inf")),
        answer_text=row.get("answer_text") or "",
    )
    for index, (ids, logprobs) in enumerate(zip(topk_ids, topk_logprobs)):
        label.topk_ids[index, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        label.topk_logprobs[index, : len(logprobs)] = torch.tensor(logprobs, dtype=torch.float32)
    # Grammar masking leaves -inf entries in the cached top-k; they carry no mass.
    label.topk_logprobs[~torch.isfinite(label.topk_logprobs)] = float("-inf")
    if not torch.isfinite(label.topk_logprobs).any(dim=1).all():
        return None
    return label


def load_teacher_labels(
    repo_id: str, tag: str, sources: Iterable[str], cache_dir: Path
) -> dict[str, TeacherLabel]:
    """Download the label parts of the sources and index them by record id."""
    api = HfApi()
    parts = [part for source in sources for part in label_shard_files(api, repo_id, tag, source)]
    if not parts:
        raise RuntimeError(f"no labels/{tag}/<source>/part-*.parquet in {repo_id} for the sources of the mix")
    labels: dict[str, TeacherLabel] = {}
    for path in download_files(repo_id, parts, cache_dir):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=list(LABEL_COLUMNS)):
            for row in batch.to_pylist():
                label = parse_teacher_label(row)
                if label is not None:
                    labels[row["id"]] = label
    return labels


def completion_token_ids(processor: Any, record: dict[str, Any], answer_text: str) -> list[int]:
    """Token ids of one completion text as the TRL collator renders it.

    Same calls as DataCollatorForVisionLanguageModeling._collate_prompt_completion, with no image pixels.
    """
    example = build_example(record, image=None)
    example["completion"] = [{"role": "assistant", "content": answer_text}]
    example["prompt"] = prepare_multimodal_messages(example["prompt"], images=example["images"])
    example["completion"] = prepare_multimodal_messages(example["completion"])
    rendered = apply_chat_template(example, processor)
    return processor(text=[rendered["completion"]], return_tensors="pt", add_special_tokens=False)["input_ids"][
        0
    ].tolist()


def label_token_ids(processor: Any, record: dict[str, Any]) -> list[int]:
    """Token ids of the supervised label completion as the TRL collator renders it."""
    return completion_token_ids(processor, record, build_answer(record))


def leads(teacher_tokens: Sequence[int], label_tokens: Sequence[int]) -> bool:
    """Whether the teacher answer tokens are the start of the label tokens."""
    count = len(teacher_tokens)
    return 0 < count <= len(label_tokens) and list(label_tokens[:count]) == list(teacher_tokens)


def teacher_hit(record: dict[str, Any], grid_point: Sequence[int]) -> bool:
    """Whether the teacher's [0, 1000] grid point hits the record's target.

    Same coordinate convention as the harness scoring (teacher/scoring.py
    score_point): the grid point of the image the teacher saw is normalized by
    1000 and tested against the pixel box with the inclusive harness rule; a
    point target is hit within POINT_HIT_TOLERANCE_PX pixels.
    """
    bbox = record.get("bbox_xyxy")
    if bbox:
        normalized = harness.holo_point_to_normalized((int(grid_point[0]), int(grid_point[1])))
        return harness.hit_test(normalized, bbox, record["image_wh"])
    point = record.get("point")
    if point:
        width, height = (float(value) for value in record["image_wh"])
        x, y = float(grid_point[0]) / 1000.0 * width, float(grid_point[1]) / 1000.0 * height
        return math.hypot(x - float(point[0]), y - float(point[1])) <= POINT_HIT_TOLERANCE_PX
    return False


def select_distillable(
    records: list[dict[str, Any]],
    teacher_labels: dict[str, TeacherLabel],
    processor: Any,
    tag: str,
    hits_only: bool = False,
) -> dict[str, TeacherLabel]:
    """Teacher labels of the training records that distill on the teacher's answer.

    A record distills when the teacher's answer parses to a [0, 1000] grid
    point, the rendered answer reproduces the cached teacher tokens and, with
    hits_only, the point hits the record's target. The others train on the
    plain label loss. Their counts are logged once, before training.
    """
    usable: dict[str, TeacherLabel] = {}
    missing = fallback = 0
    for record in records:
        teacher = teacher_labels.get(record["id"])
        if teacher is None:
            missing += 1
            continue
        point = harness.parse_answer(teacher.answer_text)
        if (
            not isinstance(point, tuple)
            or (hits_only and not teacher_hit(record, point))
            or not leads(teacher.token_ids.tolist(), completion_token_ids(processor, record, teacher.answer_text))
        ):
            fallback += 1
            continue
        usable[record["id"]] = teacher
    print(
        f"KD teacher={tag} train={len(records)} distill={len(usable)} hits_only={hits_only} "
        f"teacher_target={len(usable)} label_fallback={fallback} without_labels={missing}",
        flush=True,
    )
    if not usable:
        raise RuntimeError(f"--teacher-labels {tag}: no training record has a usable teacher answer")
    return usable


def topk_kl(student_logits: torch.Tensor, teacher_logprobs: torch.Tensor, temperature: float) -> torch.Tensor:
    """KL(teacher || student) per answer token, over the cached top-k.

    student_logits holds the student's raw logits at the cached top-k ids.
    Both sides are softened by the temperature and renormalized over those
    ids; slots without a finite teacher log-prob carry no mass.
    """
    mass = torch.isfinite(teacher_logprobs)
    teacher = (teacher_logprobs / temperature).log_softmax(dim=-1)
    student = (student_logits / temperature).masked_fill(~mass, float("-inf")).log_softmax(dim=-1)
    return (teacher.exp() * (teacher - student).masked_fill(~mass, 0.0)).sum(dim=-1)


class DistillCollator:
    """TRL vision collator plus the teacher top-k aligned with the labels.

    A row with a "kd" teacher trains on the teacher's own answer: its
    completion is replaced by the teacher's answer text before collation, and
    the batch gains kd_ids [batch, answer, topk] (-1 padded), kd_logprobs of
    the same shape (-inf padded) and kd_valid [batch, answer]. Entry j of a
    row is the teacher distribution of the j-th supervised label token, which
    must equal the teacher's j-th answer token; a row that fails this stays CE
    only.
    """

    def __init__(self, collator: Any) -> None:
        self.collator = collator

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        for example in examples:
            teacher = example.get("kd")
            if teacher is not None:
                example["completion"] = [{"role": "assistant", "content": teacher.answer_text}]
        batch = self.collator(examples)
        rows = []
        for row, teacher in enumerate(example.get("kd") for example in examples):
            if teacher is None:
                continue
            answer = batch["labels"][row][batch["labels"][row] != -100]
            count = teacher.token_ids.numel()
            if count <= answer.numel() and torch.equal(answer[:count], teacher.token_ids):
                rows.append((row, teacher))
        length = max((teacher.token_ids.numel() for _, teacher in rows), default=0)
        width = max((teacher.topk_ids.shape[1] for _, teacher in rows), default=0)
        kd_ids = torch.full((len(examples), length, width), -1, dtype=torch.long)
        kd_logprobs = torch.full((len(examples), length, width), float("-inf"))
        kd_valid = torch.zeros((len(examples), length), dtype=torch.bool)
        for row, teacher in rows:
            count = teacher.token_ids.numel()
            kd_ids[row, :count] = teacher.topk_ids.to(torch.long)
            kd_logprobs[row, :count] = teacher.topk_logprobs
            kd_valid[row, :count] = True
        batch.update({"kd_ids": kd_ids, "kd_logprobs": kd_logprobs, "kd_valid": kd_valid})
        return batch


class DistillSFTTrainer(SFTTrainer):
    """SFTTrainer with the distillation term of train/kd.py on the answer tokens.

    The model projects its logits only at the answer tokens (logits_to_keep),
    so no (batch, sequence, vocab) logits are built. The KL sum shares the
    denominator of the CE sum, which keeps the per-token weights (1 - w) and w
    under gradient accumulation.
    """

    def __init__(self, *args, kd_weight: float, kd_temperature: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.kd_weight = kd_weight
        self.kd_temperature = kd_temperature

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        mode = "train" if self.model.training else "eval"
        inputs["use_cache"] = False
        labels = inputs["labels"]
        # The logit at position t predicts labels[:, t + 1]: one row per supervised
        # answer token, in row-major order.
        supervised = labels[:, 1:] != -100
        keep = torch.zeros_like(labels, dtype=torch.bool)
        keep[:, :-1] = supervised
        logits_inputs = {key: value for key, value in inputs.items() if key != "labels" and key not in KD_INPUTS}
        logits = model(**logits_inputs, logits_to_keep=keep).logits
        log_probs = logits.float().log_softmax(dim=-1)
        targets = labels[:, 1:][supervised]
        token_loss = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        total = token_loss.sum()
        rows, steps = inputs["kd_valid"].nonzero(as_tuple=True)
        if rows.numel():
            per_row = supervised.sum(dim=1)
            # The j-th supervised token of a row sits after the supervised tokens of the earlier rows.
            index = (per_row.cumsum(dim=0) - per_row)[rows] + steps
            student = logits.index_select(0, index).float().gather(1, inputs["kd_ids"][rows, steps].clamp_min(0))
            kl = topk_kl(student, inputs["kd_logprobs"][rows, steps], self.kd_temperature)
            total = total + self.kd_weight * (
                self.kd_temperature**2 * kl.sum() - token_loss.index_select(0, index).sum()
            )
        loss = total / torch.as_tensor(
            num_items_in_batch if num_items_in_batch is not None else supervised.sum().clamp(min=1)
        )

        # Same logged metrics as SFTTrainer.compute_loss.
        gather = self.accelerator.gather_for_metrics
        num_valid = gather(supervised.sum()).sum()
        entropy = gather(-(log_probs.exp() * log_probs).sum(dim=1).detach().sum()).sum()
        num_correct = gather((logits.argmax(dim=-1) == targets).sum()).sum()
        self._metrics[mode]["entropy"].append((entropy / num_valid).item() if num_valid > 0 else 0.0)
        self._metrics[mode]["mean_token_accuracy"].append(
            (num_correct / num_valid).item() if num_valid > 0 else 0.0
        )
        if mode == "train":
            self._total_train_tokens += gather(inputs["attention_mask"].sum()).sum().item() // self._tp_size
        self._metrics[mode]["num_tokens"] = [self._total_train_tokens]

        if return_outputs:
            with torch.no_grad():
                outputs = model(**logits_inputs)
            return loss, outputs
        return loss
