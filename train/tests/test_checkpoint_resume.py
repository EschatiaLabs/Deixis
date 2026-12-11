"""Checkpoint save and resume restore the step and the data position.

Uses a tiny randomly initialised Qwen3_5ForConditionalGeneration (the stage A
architecture class) built from a config, no downloads, on CPU.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from torch.utils.data import Dataset
from transformers import (
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from train import hub
from train.callbacks import (
    HubPushCallback,
    TimeBasedCheckpointCallback,
    save_final_checkpoint,
)


def tiny_model() -> Qwen3_5ForConditionalGeneration:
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
        "vocab_size": 128,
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
        image_token_id=100,
        video_token_id=101,
        vision_start_token_id=102,
        vision_end_token_id=103,
        tie_word_embeddings=True,
    )
    return Qwen3_5ForConditionalGeneration(config)


class RecordingDataset(Dataset):
    """24 tiny text samples; records every index the Trainer pulls."""

    def __init__(self, seen: list[int], size: int = 24, length: int = 8) -> None:
        self.seen = seen
        self.size = size
        self.length = length

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        self.seen.append(index)
        ids = torch.full((self.length,), (index % 100) + 1, dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


def collate(features):
    return {
        "input_ids": torch.stack([f["input_ids"] for f in features]),
        "labels": torch.stack([f["labels"] for f in features]),
        "attention_mask": torch.ones(len(features), features[0]["input_ids"].shape[0], dtype=torch.long),
    }


def make_trainer(tmp_path, seen, max_steps, name):
    args = TrainingArguments(
        output_dir=str(tmp_path / name),
        per_device_train_batch_size=2,
        max_steps=max_steps,
        save_strategy="no",
        logging_steps=1000,
        report_to=[],
        seed=13,
        data_seed=13,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    return Trainer(
        model=tiny_model(),
        args=args,
        train_dataset=RecordingDataset(seen),
        data_collator=collate,
        callbacks=[TimeBasedCheckpointCallback(interval_minutes=0.0)],
    )


def test_checkpoint_and_resume_restore_step_and_data_position(tmp_path):
    seen_first: list[int] = []
    first = make_trainer(tmp_path, seen_first, max_steps=3, name="first")
    first.train()
    assert first.state.global_step == 3

    checkpoint = tmp_path / "first" / "checkpoint-3"
    assert checkpoint.is_dir()
    # Optimizer, scheduler, RNG and trainer state are all in the checkpoint.
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
        assert (checkpoint / name).is_file(), name

    seen_fresh: list[int] = []
    fresh = make_trainer(tmp_path, seen_fresh, max_steps=6, name="fresh")
    fresh.train()
    assert fresh.state.global_step == 6
    # The Trainer prefetches one batch past max_steps, so compare windows.
    assert seen_first == seen_fresh[: len(seen_first)]

    seen_resumed: list[int] = []
    resumed = make_trainer(tmp_path, seen_resumed, max_steps=6, name="resumed")
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 6
    # The resume skips the first 3 batches at the sampler level (no dataset
    # reads), then trains on exactly the fresh run's samples from position 6.
    assert seen_resumed == seen_fresh[6 : 6 + len(seen_resumed)]


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_time_based_checkpoint_interval():
    clock = FakeClock()
    callback = TimeBasedCheckpointCallback(interval_minutes=20.0, clock=clock)
    args = SimpleNamespace()
    state = SimpleNamespace(global_step=0)
    callback.on_train_begin(args, state, SimpleNamespace(should_save=False))

    control = SimpleNamespace(should_save=False)
    clock.now = 19 * 60
    callback.on_step_end(args, state, control)
    assert control.should_save is False

    clock.now = 21 * 60
    callback.on_step_end(args, state, control)
    assert control.should_save is True

    control.should_save = False
    clock.now = 30 * 60  # 9 minutes after the last save
    callback.on_step_end(args, state, control)
    assert control.should_save is False


class FakeApi:
    def __init__(self):
        self.calls = []

    def repo_info(self, repo_id, revision=None):
        self.calls.append(("repo_info", revision))
        return object()

    def create_branch(self, repo_id, branch=None):
        self.calls.append(("create_branch", branch))

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))

    def upload_file(self, **kwargs):
        self.calls.append(("upload_file", kwargs))


def test_hub_push_callback_uploads_checkpoint_and_pointer(tmp_path):
    checkpoint = tmp_path / "checkpoint-7"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text("{}")
    api = FakeApi()
    callback = HubPushCallback("some/repo", api=api)
    callback.on_save(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=7), None)

    folders = [c for c in api.calls if c[0] == "upload_folder"]
    assert len(folders) == 1
    assert folders[0][1]["path_in_repo"] == "checkpoints/checkpoint-7"
    assert folders[0][1]["revision"] == "checkpoints"

    files = [c for c in api.calls if c[0] == "upload_file"]
    assert len(files) == 1
    assert files[0][1]["path_in_repo"] == "latest.json"
    assert json.loads(files[0][1]["path_or_fileobj"].decode()) == {
        "checkpoint": "checkpoints/checkpoint-7",
        "step": 7,
    }


def test_final_checkpoint_saves_and_pushes(tmp_path):
    """A run shorter than the checkpoint interval still leaves its last state."""
    api = FakeApi()
    args = TrainingArguments(
        output_dir=str(tmp_path / "final"),
        per_device_train_batch_size=2,
        max_steps=3,
        save_strategy="no",
        logging_steps=1000,
        report_to=[],
        seed=13,
        data_seed=13,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=tiny_model(),
        args=args,
        train_dataset=RecordingDataset([]),
        data_collator=collate,
        callbacks=[
            TimeBasedCheckpointCallback(interval_minutes=10**6),  # never fires
            HubPushCallback("some/repo", api=api),
        ],
    )
    trainer.train()
    step = trainer.state.global_step
    # The interval never fired, so nothing is saved or pushed yet.
    assert list((tmp_path / "final").glob("checkpoint-*")) == []
    assert api.calls == []

    save_final_checkpoint(trainer)

    checkpoint = tmp_path / "final" / f"checkpoint-{step}"
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
        assert (checkpoint / name).is_file(), name
    folders = [c for c in api.calls if c[0] == "upload_folder"]
    assert len(folders) == 1
    assert folders[0][1]["path_in_repo"] == f"checkpoints/checkpoint-{step}"
    files = [c for c in api.calls if c[0] == "upload_file"]
    assert len(files) == 1
    assert json.loads(files[0][1]["path_or_fileobj"].decode()) == {
        "checkpoint": f"checkpoints/checkpoint-{step}",
        "step": step,
    }


def test_fetch_latest_checkpoint(tmp_path, monkeypatch):
    from huggingface_hub.errors import EntryNotFoundError

    def missing(*args, **kwargs):
        raise EntryNotFoundError("no latest.json")

    monkeypatch.setattr(hub, "hf_hub_download", missing)
    assert hub.fetch_latest_checkpoint("some/repo", tmp_path / "a") is None

    pointer = tmp_path / "latest.json"
    pointer.write_text(json.dumps({"checkpoint": "checkpoints/checkpoint-9", "step": 9}))
    monkeypatch.setattr(hub, "hf_hub_download", lambda *args, **kwargs: str(pointer))

    snapshot_root = tmp_path / "snapshot"
    (snapshot_root / "checkpoints" / "checkpoint-9").mkdir(parents=True)
    monkeypatch.setattr(hub, "snapshot_download", lambda *args, **kwargs: str(snapshot_root))
    found = hub.fetch_latest_checkpoint("some/repo", tmp_path / "b")
    assert found == snapshot_root / "checkpoints" / "checkpoint-9"
