# Stage A SFT trainer: framework decision and run notes

## Decision: TRL SFTTrainer + PEFT (pinned), not ms-swift

Chosen: `trl==1.19.0` SFTTrainer with `peft==0.22.0` LoRA on
`transformers==5.26.0` (the harness pin). Evidence, all checked 2026-12-05:

- Holo-3.1 is `Qwen3_5ForConditionalGeneration` (`model_type: qwen3_5`), from
  the pinned config:
  https://huggingface.co/Hcompany/Holo-3.1-0.8B/raw/72da4c53b351eb60e10a7022279019633c479292/config.json
- TRL had a real crash on exactly this class: SFTTrainer init assumed
  `model.forward.__func__`, but Qwen3.5's forward is a `functools.partial`
  (https://github.com/huggingface/trl/issues/6483). The maintainer closed it
  on 2026-07-27 after verifying the recommended path (messages dataset,
  per-example `chat_template_kwargs`, LoraConfig) works.
- TRL 1.19.0 source confirms the pieces this brief needs:
  `DataCollatorForVisionLanguageModeling` handles prompt-completion vision
  examples on the fly and masks everything outside the completion when
  `completion_only_loss=True` (trl/trainer/sft_trainer.py, class at line 273,
  masking in `_collate_prompt_completion`), `SFTTrainer` accepts a custom
  `data_collator` (line 673), and per-example `chat_template_kwargs` reach
  `apply_chat_template` (trl/data_utils.py lines 198 and 219), which is how
  `enable_thinking=False` matches the harness.
- ms-swift also supports Qwen3.5 multimodal training (docs at 4.7.0.dev0:
  https://swift.readthedocs.io/en/latest/BestPractices/Qwen3_8-Best-Practice.html,
  model registry lists Qwen/Qwen3.5-* with `model_type qwen3_5`), but no
  Hcompany/Holo-3.1 entry exists in its model list, so it would run through
  `--model_type qwen3_5` overrides. Its own template registry (template
  `qwen3_5`, `--add_non_thinking_prefix`, loss-scale hooks) would own the
  rendered text, and matching the harness byte for byte would rest on swift's
  template matching the HF processor template, which cannot be verified
  offline. TRL renders through the same `AutoProcessor.apply_chat_template`
  the harness uses, so format identity holds by construction and is tested.

## Format contract with the harness

- Prompt text is imported from `harness/eval_screenspot_pro.py`
  (`build_prompt`), loaded by file path; the message shape mirrors
  `generate_batch`: one user turn, image first, text second, no system
  message, `enable_thinking=False`.
- Targets: box centre for box records, the point itself for point records,
  converted to the integer [0, 1000] grid; the answer is the harness
  `{"x", "y"}` JSON. Drag records are excluded from stage A SFT (the harness
  answer format is a single point); they stay in the dataset for later stages.
- Negatives (`data/negatives.py`, source `negatives`, column `negative_kind`)
  carry no geometry and are answered with `{"not_found": true}`. They count as
  targets in `has_target`, so a mix line `negatives: <weight>` is all they need.
- Prompt modes ([the answer and refusal specification](../docs/answer-format.md)): `--prompt-mode plain` (default, every
  existing run unchanged) and `--prompt-mode refusal`, which swaps
  GROUNDING_SCHEMA for REFUSAL_SCHEMA and adds the not_found line. Both are
  defined in `train/format.py` until the harness carries them; the refusal text
  is byte-identical to the harness function on lane/evals (e01aebe).
- `--max-pixels` uses HARNESS_MAX_PIXELS semantics (sets
  `image_processor.size["longest_edge"]`, rejects values below
  `shortest_edge`), same as the harness `load_model`.
- TRL renders the completion as the suffix of the full conversation, so the
  template's end-of-turn token is supervised after the JSON. That is wanted:
  the model learns to stop.

## Length handling and throughput

- Full-resolution screenshots carry over 10k image tokens and stay at full
  resolution on purpose (the eval harness runs full resolution; lowering
  pixels at eval cost 2.4 to 13.2 points). The first smoke run crashed on
  this: TRL's collator truncated `input_ids` to `max_length=4096` while the
  image features stayed intact (`ValueError: Image features and image tokens
  do not match, tokens: 9092, features: 10734`).
- `--max-length` (default 16384) is a pre-training filter, not a truncation:
  `drop_overlength` (train/data.py) measures each record's rendered length
  from the chat-templated text plus the processor's own grid math on the
  stored `image_wh` (`rendered_length`/`image_token_count` in
  train/format.py, no pixels loaded) and drops samples over the cap, logging
  the count and share dropped per source.
- TRL-side truncation is disabled so it can never cut a sample: the collator
  gets `max_length=None` (the slice at trl/trainer/sft_trainer.py:499-506 is
  gated on it) and SFTConfig gets `max_length=None` (sft_config.py:202-208).
  The dataset-level truncation map is skipped for vision datasets anyway
  (`_skip_prepare_dataset`, sft_trainer.py:1113-1117).
- GRPO has the same crash class at generation time: vLLM rejects prompts over
  `vllm_max_model_length` (default 8192). train/grpo.py applies the same
  filter, with the cap tightened to `min(--max-length, --vllm-max-model-length
  - --max-completion-length)` when `--use-vllm` is on.
- SFT defaults are now `--batch-size 1 --grad-accum 16`: the same 16 samples
  per step as 4x4 with far lower peak memory next to 10k-token samples.
- `ThroughputCallback` logs every logging step (`logging_steps`, default 10):
  seconds per step, samples/s, tokens/s, and `peak_gpu_mem_gb` from
  `torch.cuda.max_memory_allocated` when CUDA exists. Tokens come from
  `state.num_input_tokens_seen`, which the Trainer maintains per micro-batch
  in the main process because SFTConfig sets
  `include_num_input_tokens_seen="non_padding"` (transformers/trainer.py:1971
  and 2774-2776); samples are steps x batch size x grad accumulation x world
  size. The first smoke run logged zeros: the old collator-side counter
  incremented inside the collate call, which runs in the dataloader worker
  processes, so the main-process totals never moved.

## Checkpointing and resume

- `TimeBasedCheckpointCallback` requests a save every `--ckpt-interval-minutes`
  (default 20) of wall time via `control.should_save`; the checkpoint carries
  optimizer, scheduler, RNG and trainer state. `HubPushCallback` uploads it to
  branch `checkpoints` of `--ckpt-repo` and moves `latest.json`. A preempted
  Colab VM or Modal container loses at most one interval.
- When `trainer.train` returns, sft.py and grpo.py call `save_final_checkpoint`
  (train/callbacks.py), which runs the same save pair the training loop runs
  for an interval save (`_save_checkpoint` plus the `on_save` callbacks;
  transformers 5.26 honors `should_save` only inside the loop, so a run
  shorter than the interval otherwise saves nothing). The first smoke run
  ended after 7 minutes, pushed nothing, and export reported "no checkpoint
  found".
- On start, `fetch_latest_checkpoint` downloads the checkpoint named by
  `latest.json` and `trainer.train(resume_from_checkpoint=...)` restores step,
  optimizer and data position (transformers skips already-trained batches at
  the sampler level; proven in `train/tests/test_checkpoint_resume.py`).
- Export (`train/export.py`) merges the LoRA adapter into bf16, saves with the
  processor, uploads to `main` and creates the tag. vLLM 0.34 loads it with
  `HARNESS_MODEL=<ckpt-repo> HARNESS_REVISION=<tag>`.

## Unverified (must be checked on the first GPU run)

- No real model was loaded and no training step ran here (machine rule). The
  first Colab/Modal smoke must confirm: TRL 1.19.0 + transformers 5.26.0 +
  peft 0.22.0 on GPU with the real Holo processor and weights; the default
  LoRA target list (`q_proj,k_proj,v_proj,o_proj,in_proj,out_proj,gate_proj,
  up_proj,down_proj`) covers the LLM and misses the vision tower (check the
  PEFT trainable-parameter log; vision stays frozen via
  `freeze_vision_tower`).
- The over-length filter ran here only against fake processors. The smoke
  must confirm the per-source drop counts look sane on the real mix and that
  the Holo processor's `get_number_of_image_patches` matches the collator's
  placeholder expansion (a sample at the cap must fit without truncation).
- Image IO: `ImageStore` caches one image shard per dataloader worker;
  shuffled access reloads shards. Fine for smoke runs; measure on the first
  full run and tune `--workers` or shard sizes if IO-bound.
- `causal_conv1d` is not in requirements.txt; transformers falls back to a
  reference PyTorch path (correct, slower). Install it on the GPU image if
  profiling says so.
- Resume after a preemption mid-upload: `latest.json` moves only after the
  full checkpoint upload, so a torn upload is never resumed from.
- HF auth on Colab: the driver assumes `HF_TOKEN` in the environment (private
  dataset and checkpoint repos). Modal gets it from the `deixis-hf` secret.

## Tests

```bash
uv venv train/.venv --python 3.12
uv pip install --python train/.venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python train/.venv/bin/python -r train/requirements-dev.txt
HF_HUB_OFFLINE=1 train/.venv/bin/python -m pytest train/tests -q
```

54 offline tests: harness format identity, answer construction against harness
parse/hit-test, answer-only loss mask through the real TRL collator,
`chat_template_kwargs` passthrough, checkpoint save plus resume restoring step
and data position on a tiny randomly initialised `Qwen3_5ForConditionalGeneration`
(built from a config, no downloads), the same resume on the real
datasets.Dataset + set_transform dataset, the final checkpoint save and hub
push when a run ends before the checkpoint interval, real SFTTrainer and
DynamicSamplingGRPOTrainer 2-step CPU runs on the real dataset objects (TRL
1.19 rejects torch datasets, which crashed the first smoke run), held-out
split fallback for app-less sources, HF token passthrough in sft/grpo/export,
time-based checkpoint interval, hub push and latest-pointer logic, mix weights
and held-out-by-app split, the over-length drop with per-source logging
against a fake processor with known grid token counts, and the
per-logging-step throughput line, from fake state and from the real trainer
state on a 2-step CPU run with dataloader workers.

One opt-in online test (`DEIXIS_ONLINE_TEST=1`, downloads only the Holo
processor, no weights) proves the trainer and the harness render byte-identical
chat text for one item through the real `AutoProcessor`; it passed on
2026-12-05. The Holo processor's video processor imports torchvision, which
Colab images ship and the Modal image installs next to torch.

## Runs

Colab (driver mirrors tools/colab-harness-run.sh: upload `train/` and
`harness/` to `/content`, then exec with `COLAB_TRAIN_MODE`):

```bash
# start (env TRAIN_SFT_ARGS carries the train.sft arguments)
COLAB_TRAIN_MODE=start TRAIN_SFT_ARGS="--mix /content/train/mix.example.yaml --ckpt-repo <private-repo> --max-steps 200 --limit-per-source 200 --max-pixels 1003520" python /content/train/colab_driver.py
# poll
COLAB_TRAIN_MODE=poll python /content/train/colab_driver.py
```

Modal (from the repo root; `DEIXIS_GPU=H100` switches the GPU):

```bash
modal run train/modal_train.py --sft-args "--mix train/mix.example.yaml --ckpt-repo <private-repo> --max-steps 200 --limit-per-source 200 --max-pixels 1003520"
```

Export after the smoke:

```bash
python -m train.export --ckpt-repo <private-repo> --tag stage-a-smoke-step200
```

## Stage C GRPO: TRL GRPOTrainer (pinned) with vLLM colocate generation

Decision: `trl==1.20.0` GRPOTrainer + `peft==0.22.0` LoRA on
`transformers==5.25.1`, generation with `vllm==0.35.0` in `colocate` mode (one
Colab GPU). vLLM 0.35.0 requires `transformers>=5.16.1,<5.26.0`, so stage C
pins an older Transformers than stage A. Evidence, read on 2026-12-05 from
TRL 1.19.0, the pin at that time (paths under
`train/.venv/lib/python3.12/site-packages/`):

- VLM support is built in: GRPOTrainer picks `AutoProcessor` when
  `model_accepts_images(model)` (trl/trainer/grpo_trainer.py:373), sets
  `_is_vlm` for a ProcessorMixin (line 390), reads the dataset `images` key
  and merges it into the conversational prompt via
  `prepare_multimodal_messages` (lines 2555-2579), and slices
  `pixel_values`/`image_grid_thw` per sample in the forward pass
  (lines 1539-1595).
- The model class resolves to `Qwen3_5ForConditionalGeneration`:
  `create_model_from_path` instantiates `config.architectures[0]` from the
  checkpoint config (trl/trainer/utils.py:1366-1379), and
  `model_accepts_images` names Qwen3.5 explicitly
  (trl/trainer/utils.py:1412-1431, transformers>=5.21 branch).
- The prompt is rendered by the same `AutoProcessor.apply_chat_template` the
  harness uses: `_tokenize_prompts` passes the config's
  `chat_template_kwargs` through (trl/trainer/grpo_trainer.py:1853-1862), so
  `GRPOConfig(chat_template_kwargs={"enable_thinking": False})` keeps the
  format identity by construction (same mechanism as stage A, but a config
  field instead of per-example).
- Reward funcs receive the extra dataset columns (`target_box`,
  `target_point`) as per-completion lists
  (trl/trainer/grpo_trainer.py:1699-1701, call at 1742-1743); conversational
  completions arrive as `[[{"role": "assistant", "content": text}]]`
  (line 2389); `log_metric` logs custom scalars with the built-in metrics
  (lines 1681-1692).
- vLLM generation inside training is supported for VLMs:
  `_generate_single_turn` calls `vllm_generation.generate(prompts=...,
  images=images, ...)` (trl/trainer/grpo_trainer.py:1891-1896). Mode
  `colocate` (the GRPOConfig default, grpo_config.py:612) runs vLLM in the
  training process (trl/generation/vllm_generation.py:388-441); `server`
  mode exists for a separate `vllm serve`. LoRA is merged into the base
  weights on each weight sync (`_merge_lora`,
  trl/generation/vllm_generation.py:111-134), so stage C stays LoRA. vLLM is
  pinned in train/requirements-grpo.txt (`vllm==0.35.0`, the newest
  release TRL 1.20.0 supports, inside the harness range `vllm>=0.34`); stage A installs stay vLLM-free.

### Rewards and dynamic sampling (train/rewards.py)

- Click reward: 1.0 inside the target box (edges inclusive, the harness
  `hit_test` rule); otherwise `shaped_max * exp(-tau * d / diagonal)` with
  `d` the distance to the box in grid units (defaults 0.5 and 1.0, so the
  term stays in [0, 0.5] and falls with distance in units of the box
  diagonal). Point targets hit within `--point-radius` (default 25 grid
  units) and use the diameter as the scale. Unparseable output scores 0. A
  separate format reward returns 1.0 when the harness `parse_answer` accepts
  the completion. Weights: `--w-click 1.0`, `--w-format 0.2` (GRPO
  `reward_weights`).
- Dynamic sampling (DAPO): a prompt whose k samples are all hits or all
  misses is dropped by zeroing its advantages
  (`DynamicSamplingGRPOTrainer._generate_and_score_completions` +
  `zero_dropped_advantages`). Groups are consecutive runs of k rows
  (trl/trainer/grpo_trainer.py:2936); with the default `beta=0.0`
  (grpo_config.py:699-706) there is no KL term, so a zeroed group contributes
  exactly nothing to the loss. TRL has no hook to refill dropped prompts with
  fresh ones, so a dropped prompt still costs its generation compute; the
  kept share is logged per generation batch as `dynamic_sampling/kept_share`
  through the reward-func `log_metric` channel. Kept-share counting uses the
  local process rows, exact on the single-GPU lanes.

### Checkpointing, resume, start points

Same rules as stage A: `TimeBasedCheckpointCallback` every
`--ckpt-interval-minutes` (default 20), `HubPushCallback` to branch
`checkpoints` of `--ckpt-repo`, resume via `fetch_latest_checkpoint` +
`trainer.train(resume_from_checkpoint=...)`. `--model/--revision` default to
Holo-3.1-0.8B at 72da4c53b351eb60e10a7022279019633c479292; an SFT start is
`--model <ckpt-repo> --revision <export-tag>`. The effective batch
(`--batch-size * --grad-accum`) must divide by `--num-generations` (checked
in parse_args; GRPOConfig enforces the same rule).

### Bug found by the GRPO tests (fixed in both lanes)

transformers 5.26.0 removed `TrainingArguments.warmup_ratio` (only
`warmup_steps` remains, an int or a float ratio in [0, 1),
transformers/training_args.py:220-223 and 798-803). `train/sft.py` passed
`warmup_ratio=0.03` and would have crashed at config construction on the
first real run; the GRPO wiring test surfaced the identical TypeError
through GRPOConfig. Both entry points now pass `warmup_steps=0.03`, the
same 3% ratio.

### GRPO tests

`train/tests/test_rewards.py` (reward values at the box edge, inside, just
outside, far, unparseable; point radius; configurable shaped cap; format
reward; grid conversion; keep mask; advantage zeroing; tracker + kept
share) and `train/tests/test_grpo.py` (resume wiring from the hub pointer,
fresh run, GRPOConfig fields, LoRA vs full, batch divisibility, dataset
example shape) run in the same offline suite:

```bash
HF_HUB_OFFLINE=1 train/.venv/bin/python -m pytest train/tests -q
```

46 passed, 1 skipped (the opt-in online identity test) on 2026-12-05. The
wiring tests fake the trainer and the model classes; no real model is loaded
on this machine. Trainer-level step and data-position restore is proven by
`train/tests/test_checkpoint_resume.py` and shared by both stages.

### Colab smoke (100 steps, Holo-3.1-0.8B at the pin)

Driver modes: `COLAB_TRAIN_TASK=grpo` selects train.grpo,
TRAIN_GRPO_ARGS and train/requirements-grpo.txt (default `sft` is
unchanged).

```bash
COLAB_TRAIN_MODE=start COLAB_TRAIN_TASK=grpo TRAIN_GRPO_ARGS="--mix /content/train/mix.smoke.yaml --ckpt-repo <private-repo> --max-steps 100 --limit-per-source 128 --model Hcompany/Holo-3.1-0.8B --revision 72da4c53b351eb60e10a7022279019633c479292 --num-generations 8 --batch-size 8 --max-pixels 1003520 --use-vllm --vllm-mode colocate" python /content/train/colab_driver.py
# poll
COLAB_TRAIN_MODE=poll python /content/train/colab_driver.py
```

### Unverified (must be checked on the first GPU run)

- No real model was loaded and no GRPO step ran here (machine rule). The
  smoke must confirm: GRPOTrainer + Qwen3_5 vision forward with LoRA on GPU,
  the vLLM colocate memory split next to the trainer
  (`--vllm-gpu-memory-utilization`, default 0.3), LoRA weight sync into vLLM
  each step, and the `vllm==0.35.0` install on the Colab image (pin resolved
  on PyPI, never installed here).
- Dropped prompts still consume generation compute (no refill hook in TRL);
  if the kept share sits low, raise `--temperature` or filter the mix
  offline before adding a resampling loop.
- The non-vLLM fallback generation path runs with `use_cache=False` (set for
  gradient checkpointing parity with stage A) and is slow; treat
  `--use-vllm` as the default for real runs.
