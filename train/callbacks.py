"""Trainer callbacks: time-based checkpoints, hub push, throughput logging."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from transformers import TrainerCallback


class TimeBasedCheckpointCallback(TrainerCallback):
    """Request a checkpoint every N minutes (default 20) of wall time.

    Sets control.should_save, which the Trainer honors regardless of
    save_strategy; the checkpoint includes optimizer, scheduler, RNG and the
    trainer state, so a preempted VM loses at most N minutes.
    """

    def __init__(self, interval_minutes: float = 20.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.interval_seconds = interval_minutes * 60.0
        self.clock = clock
        self._last: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._last = self.clock()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        now = self.clock()
        if self._last is None:
            self._last = now
        if now - self._last >= self.interval_seconds:
            control.should_save = True
            self._last = now
        return control


class HubPushCallback(TrainerCallback):
    """Upload each saved checkpoint to the private hub repo and move latest.json."""

    def __init__(self, repo_id: str, api: Any = None) -> None:
        self.repo_id = repo_id
        self.api = api

    def on_save(self, args, state, control, **kwargs):
        from huggingface_hub import HfApi

        from .hub import push_checkpoint

        api = self.api or HfApi()
        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not checkpoint_dir.is_dir():
            print(f"HUB_PUSH skipped: {checkpoint_dir} is missing", flush=True)
            return control
        try:
            push_checkpoint(api, self.repo_id, checkpoint_dir, state.global_step)
            print(f"HUB_PUSH checkpoint-{state.global_step} -> {self.repo_id}", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep training; the next interval retries
            print(f"HUB_PUSH failed at step {state.global_step}: {exc}", flush=True)
        return control


def save_final_checkpoint(trainer) -> None:
    """Save and push a final checkpoint through the interval-save code path.

    The Trainer honors control.should_save only inside the training loop
    (transformers/trainer.py:2321-2323); after on_train_end nothing checks it,
    so a run shorter than the checkpoint interval would leave nothing behind.
    These are the same two calls the loop makes for an interval save, with
    trial=None; _save_checkpoint fires no callbacks itself in 5.26.
    """
    trainer._save_checkpoint(trainer.model, None)
    trainer.control = trainer.callback_handler.on_save(trainer.args, trainer.state, trainer.control)


def _peak_gpu_memory_gb() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 1e9


class ThroughputCallback(TrainerCallback):
    """Print step time, samples/s, tokens/s and peak GPU memory every logging step.

    Tokens come from state.num_input_tokens_seen, which the Trainer maintains
    per micro-batch in the main process when the config sets
    include_num_input_tokens_seen="non_padding" (transformers/trainer.py:1971
    and 2774-2776). Samples are steps x per-device batch x grad accumulation x
    world size. A collator-side counter stays zero on the real trainer:
    with dataloader workers the collate call runs in the worker processes.
    """

    def __init__(
        self,
        every: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.every = every  # None -> the run's logging_steps
        self.clock = clock
        self._last_time: float | None = None
        self._last_step = 0
        self._last_tokens = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self._last_time = self.clock()
        self._last_step = state.global_step
        self._last_tokens = state.num_input_tokens_seen
        return control

    def on_step_end(self, args, state, control, **kwargs):
        every = self.every if self.every is not None else args.logging_steps
        if state.global_step <= 0 or state.global_step % every != 0:
            return control
        now = self.clock()
        if self._last_time is None:
            return control
        elapsed = now - self._last_time
        steps = state.global_step - self._last_step
        if elapsed <= 0 or steps <= 0:
            return control
        samples = steps * args.per_device_train_batch_size * args.gradient_accumulation_steps * args.world_size
        tokens = state.num_input_tokens_seen - self._last_tokens
        line = (
            f"THROUGHPUT step={state.global_step} sec_per_step={elapsed / steps:.2f} "
            f"samples_per_s={samples / elapsed:.2f} tokens_per_s={tokens / elapsed:.1f}"
        )
        peak_gb = _peak_gpu_memory_gb()
        if peak_gb is not None:
            line += f" peak_gpu_mem_gb={peak_gb:.2f}"
        print(line, flush=True)
        self._last_time = now
        self._last_step = state.global_step
        self._last_tokens = state.num_input_tokens_seen
        return control
