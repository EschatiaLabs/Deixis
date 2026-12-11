"""GRPO entry point wiring: resume from the hub pointer, config, callbacks.

The trainer itself is replaced with a fake (no model is loaded on this
machine); Trainer-level state restore is proven in test_checkpoint_resume.py.
"""

from __future__ import annotations

import io
import sys
from types import SimpleNamespace
from typing import ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from peft import LoraConfig
from PIL import Image

pytest.importorskip("trl")

from train import grpo, vista
from train.callbacks import HubPushCallback, TimeBasedCheckpointCallback
from train.data import ImageStore
from train.rewards import DynamicSamplingTracker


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

    def __init__(self, *args, tracker, **kwargs):
        self.kwargs = kwargs
        self.tracker = tracker
        self.train_calls = []
        self.saved = []
        self.state = SimpleNamespace(global_step=7)
        self.args = SimpleNamespace()
        self.control = SimpleNamespace()
        self.model = None
        self.callback_handler = SimpleNamespace(on_save=lambda args, state, control: control)
        FakeTrainer.instances.append(self)

    def train(self, resume_from_checkpoint=None):
        self.train_calls.append(resume_from_checkpoint)

    def _save_checkpoint(self, model, trial):
        self.saved.append(trial)


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    FakeTrainer.instances = []
    model = FakeModel()
    # Patch through sys.modules: importing trl swaps in a fresh lazy
    # transformers module, so a directly imported reference can be stale.
    live_transformers = sys.modules["transformers"]
    monkeypatch.setattr(grpo, "DynamicSamplingGRPOTrainer", FakeTrainer)
    monkeypatch.setattr(grpo, "build_datasets", lambda args, api, processor: object())
    monkeypatch.setattr(sys.modules["huggingface_hub"], "HfApi", lambda: object())
    monkeypatch.setattr(
        live_transformers,
        "AutoModelForMultimodalLM",
        SimpleNamespace(from_pretrained=lambda *a, **kw: model),
    )
    monkeypatch.setattr(
        live_transformers,
        "AutoProcessor",
        # main() sets the trainer processor's padding side (align_processor_padding).
        SimpleNamespace(
            from_pretrained=lambda *a, **kw: SimpleNamespace(tokenizer=SimpleNamespace(padding_side="right"))
        ),
    )
    # The config targets a bf16 GPU (Colab/Modal); this box has none.
    monkeypatch.setattr(
        sys.modules["transformers.training_args"], "is_torch_bf16_gpu_available", lambda: True
    )
    return model


def test_main_resumes_from_hub_pointer(fakes, tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "hub-resume" / "checkpoints" / "checkpoint-40"
    monkeypatch.setattr(grpo, "fetch_latest_checkpoint", lambda repo, dest: checkpoint)
    assert grpo.main(["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path)]) == 0

    (trainer,) = FakeTrainer.instances
    assert trainer.train_calls == [checkpoint]
    assert trainer.saved == [None]  # final checkpoint save runs before TRAIN_DONE
    assert "RESUME" in capsys.readouterr().out

    config = trainer.kwargs["args"]
    assert config.num_generations == 8
    assert config.temperature == 0.7
    assert config.beta == 0.0
    assert config.reward_weights == [1.0, 0.2]
    assert config.chat_template_kwargs == {"enable_thinking": False}
    assert config.use_vllm is False
    assert config.save_strategy == "no"  # checkpoints come from the time-based callback

    assert isinstance(trainer.kwargs["peft_config"], LoraConfig)
    assert isinstance(trainer.tracker, DynamicSamplingTracker)
    assert len(trainer.kwargs["reward_funcs"]) == 2
    callbacks = trainer.kwargs["callbacks"]
    assert isinstance(callbacks[0], TimeBasedCheckpointCallback)
    assert isinstance(callbacks[1], HubPushCallback)
    assert callbacks[1].repo_id == "some/repo"

    # The vision tower is frozen by default.
    assert all(not parameter.requires_grad for parameter in fakes.parameters)
    assert fakes.config.use_cache is False


def test_main_fresh_run_trains_without_resume(fakes, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(grpo, "fetch_latest_checkpoint", lambda repo, dest: None)
    assert grpo.main(["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path)]) == 0
    (trainer,) = FakeTrainer.instances
    assert trainer.train_calls == [None]
    assert trainer.saved == [None]
    assert "TRAIN_DONE step=7" in capsys.readouterr().out


def test_full_ft_disables_peft(fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(grpo, "fetch_latest_checkpoint", lambda repo, dest: None)
    grpo.main(
        ["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path), "--full-ft"]
    )
    (trainer,) = FakeTrainer.instances
    assert trainer.kwargs["peft_config"] is None


def test_batch_must_split_into_prompt_groups():
    with pytest.raises(SystemExit):
        grpo.parse_args(
            ["--mix", "m.yaml", "--ckpt-repo", "r", "--batch-size", "6", "--grad-accum", "1", "--num-generations", "8"]
        )
    args = grpo.parse_args(
        ["--mix", "m.yaml", "--ckpt-repo", "r", "--batch-size", "4", "--grad-accum", "2"]
    )
    assert args.num_generations == 8
    assert args.use_vllm is False
    assert args.vllm_mode == "colocate"
    assert args.model == "Hcompany/Holo-3.1-0.8B"
    assert args.revision == "72da4c53b351eb60e10a7022279019633c479292"


def test_default_arguments_give_the_old_behavior():
    args = grpo.parse_args(["--mix", "m.yaml", "--ckpt-repo", "r"])
    # The original run: shaped click reward, format reward at 0.2, no arm option.
    assert args.reward == "shaped"
    assert (args.w_click, args.w_format) == (1.0, 0.2)
    assert args.prompt_filter is None
    assert args.refusal_reward is False
    assert args.prompt_mode == "plain"
    assert args.vista_views == 0
    assert args.vista_anchor is False
    # R-12a, the one documented default change: 8 prompts per optimizer step
    # (batch_size * grad_accum / num_generations), the micro-batch unchanged.
    assert (args.batch_size, args.grad_accum) == (8, 8)
    assert args.batch_size * args.grad_accum // args.num_generations == 8
    assert args.steps_per_generation is None  # TRL's default: one call per optimizer step


def generation_step_batches(config):
    """TRL's train dataloader (GRPOTrainer._get_train_sampler and get_train_dataloader) for one optimizer step."""
    from itertools import islice

    from torch.utils.data import DataLoader
    from trl.trainer.utils import RepeatSampler

    sampler = RepeatSampler(
        data_source=range(64),
        mini_repeat_count=config.num_generations,
        batch_size=config.generation_batch_size // config.num_generations,
        repeat_count=config.num_iterations * config.steps_per_generation,
        shuffle=False,
    )
    loader = DataLoader(
        range(64), batch_size=config.per_device_train_batch_size * config.steps_per_generation, sampler=sampler
    )
    return [batch.tolist() for batch in islice(loader, config.gradient_accumulation_steps)]


def test_steps_per_generation_generates_in_micro_batches(fakes, tmp_path, monkeypatch):
    """19: --steps-per-generation 1: one generation call handles one prompt (8 completions); the step is unchanged."""
    monkeypatch.setattr(grpo, "fetch_latest_checkpoint", lambda repo, dest: None)
    base = [
        "--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path),
        "--batch-size", "8", "--grad-accum", "8", "--num-generations", "8",
    ]
    grpo.main(base + ["--steps-per-generation", "1"])
    grpo.main(base)
    micro, default = (trainer.kwargs["args"] for trainer in FakeTrainer.instances)

    assert (micro.steps_per_generation, micro.generation_batch_size) == (1, 8)
    assert (default.steps_per_generation, default.generation_batch_size) == (8, 64)
    for config in (micro, default):
        step = config.generation_batch_size * config.gradient_accumulation_steps // config.steps_per_generation
        assert step == config.per_device_train_batch_size * config.gradient_accumulation_steps == 64

    micro_step = generation_step_batches(micro)
    assert [len(batch) for batch in micro_step] == [8] * 8
    assert [batch[0] for batch in micro_step] == list(range(8))
    assert all(len(set(batch)) == 1 for batch in micro_step)
    default_step = generation_step_batches(default)
    assert len(default_step[0]) == 64 and len(set(default_step[0])) == 8
    assert default_step[0] == default_step[7]


def test_steps_per_generation_fails_early_on_broken_batch_settings(fakes, tmp_path, monkeypatch, capsys):
    """19: an unusable generation batch is rejected before the model loads."""
    def load_model(*args, **kwargs):
        raise AssertionError("the model was loaded before the batch settings were validated")

    monkeypatch.setattr(
        sys.modules["transformers"], "AutoModelForMultimodalLM", SimpleNamespace(from_pretrained=load_model)
    )
    base = ["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path)]
    for extra, message in (
        (["--batch-size", "2", "--steps-per-generation", "1"], "(2) must be divisible by --num-generations (8)"),
        (["--steps-per-generation", "3"], "--steps-per-generation must divide --grad-accum"),
        (["--steps-per-generation", "0"], "--steps-per-generation must be at least 1"),
    ):
        with pytest.raises(SystemExit):
            grpo.main(base + extra)
        assert message in capsys.readouterr().err
    assert FakeTrainer.instances == []

    for value in (1, 2, 4, 8):
        assert grpo.parse_args(base + ["--steps-per-generation", str(value)]).steps_per_generation == value

    with pytest.raises(ValueError, match=r"generation_batch_size \(2\) must be divisible by num_generations"):
        grpo.GRPOConfig(
            output_dir=str(tmp_path),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            steps_per_generation=1,
            num_generations=8,
            report_to=[],
        )


def test_reward_and_arm_options():
    base = ["--mix", "m.yaml", "--ckpt-repo", "r"]
    assert grpo.parse_args(base + ["--reward", "gauss"]).w_format == 0.1
    assert grpo.parse_args(base + ["--reward", "binary"]).w_format == 0.2
    assert grpo.parse_args(base + ["--reward", "gauss", "--w-format", "0.3"]).w_format == 0.3
    vista_args = grpo.parse_args(base + ["--num-generations", "4", "--vista-views", "4", "--vista-anchor"])
    assert (vista_args.vista_views, vista_args.vista_anchor) == (4, True)
    for extra in (
        ["--vista-views", "4"],  # must equal --num-generations (8 here)
        ["--vista-anchor"],  # needs views
        ["--use-vllm", "--vllm-mode", "server", "--vista-views", "8"],  # one view per group there
    ):
        with pytest.raises(SystemExit):
            grpo.parse_args(base + extra)


def test_refusal_prompt_comes_from_train_format():
    """09b: grpo.py has no local prompt copy; the text is train/format.py's (spec test there)."""
    from train import format as fmt

    instruction = "click the button"
    assert grpo.build_messages is fmt.build_messages
    assert grpo.NOT_FOUND_ANSWER == fmt.NOT_FOUND_ANSWER
    assert grpo.build_messages(instruction) == fmt.build_messages(instruction, "plain")
    messages = grpo.build_messages(instruction, "refusal")
    assert messages[0]["content"][0] == {"type": "image"}
    assert messages[0]["content"][1]["text"] == fmt.prompt_text(instruction, "refusal")
    assert '"not_found": true' in messages[0]["content"][1]["text"]


def test_prompt_filter_keeps_only_the_listed_ids(tmp_path, capsys):
    path = tmp_path / "filter.jsonl"
    path.write_text('{"id": "r1"}\n"r3"\n\n{"id": 7}\n')
    assert grpo.load_prompt_filter(path) == {"r1", "r3", "7"}
    records = {
        "a": [{"id": "r1"}, {"id": "r2"}],
        "b": [{"id": "r3"}, {"id": 7}, {"id": "r9"}],
    }
    kept = grpo.apply_prompt_filter(records, {"r1", "r3", "7", "missing"})
    assert [record["id"] for record in kept["a"]] == ["r1"]
    assert [record["id"] for record in kept["b"]] == ["r3", 7]
    assert "DATA prompt_filter: kept 3 records, 1 listed ids not in the mix" in capsys.readouterr().out
    with pytest.raises(ValueError):
        grpo.apply_prompt_filter(records, {"missing"})
    for bad in ("not json", '{"record": "r1"}', "[1, 2]", '{"id": true}'):
        path.write_text(bad + "\n")
        with pytest.raises(ValueError):
            grpo.load_prompt_filter(path)
    path.write_text("\n\n")
    with pytest.raises(ValueError):
        grpo.load_prompt_filter(path)


def write_image(tmp_path, sha):
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), (255, 0, 0)).save(buffer, format="WEBP")
    path = tmp_path / f"images-{sha}.parquet"
    pq.write_table(pa.table({"image_sha": [sha], "image": [buffer.getvalue()]}), path)
    return path


def test_build_datasets_applies_the_filter_and_the_arm_options(tmp_path, monkeypatch, capsys):
    records = [
        {
            "id": f"r{index}",
            "source": "src",
            "image_sha": "sha1",
            "image_wh": [200, 100],
            "instruction": f"click the button {index}",
            "bbox_xyxy": [20, 10, 40, 30],
            "point": None,
            "negative_kind": None,
        }
        for index in range(3)
    ]
    # r2 is an erased negative from data/negatives.py: no geometry, answered not_found.
    records[2].update(instruction="click the missing button 2", bbox_xyxy=None, negative_kind="erased")
    mix = tmp_path / "mix.yaml"
    mix.write_text("src: 1.0\n")
    filter_path = tmp_path / "filter.jsonl"
    filter_path.write_text('{"id": "r1"}\n"r2"\n"gone"\n')
    monkeypatch.setattr(grpo, "shard_files", lambda api, repo, source: (["r.parquet"], ["i.parquet"]))
    monkeypatch.setattr(
        grpo, "download_files", lambda repo, files, cache: [write_image(tmp_path, "sha1")]
    )
    monkeypatch.setattr(grpo, "iter_records", lambda paths: iter(records))
    monkeypatch.setattr(
        grpo, "drop_overlength", lambda by_source, processor, max_length, prompt_mode="plain": by_source
    )

    def build(*extra):
        args = grpo.parse_args(
            ["--mix", str(mix), "--ckpt-repo", "r", "--data-cache", str(tmp_path / "cache"), *extra]
        )
        return grpo.build_datasets(args, None, None)

    def row(dataset, record_id):
        return dataset[dataset.data.column("id").to_pylist().index(record_id)]

    # Without the refusal arm the negative has no click target and is dropped.
    assert sorted(build().data.column("id").to_pylist()) == ["r0", "r1"]
    assert "DATA dropped 1 negative records (no --refusal-reward)" in capsys.readouterr().out
    filtered = build("--prompt-filter", str(filter_path))
    assert sorted(filtered.data.column("id").to_pylist()) == ["r1"]
    example = row(filtered, "r1")
    assert "not_found" not in example["prompt"][0]["content"][1]["text"]
    assert "target_absent" not in example

    # The refusal arm keeps the negative as an absent target.
    refusal = build("--refusal-reward", "--prompt-mode", "refusal")
    assert sorted(refusal.data.column("id").to_pylist()) == ["r0", "r1", "r2"]
    example = row(refusal, "r1")
    assert '"not_found": true' in example["prompt"][0]["content"][1]["text"]
    assert example["target_absent"] is False
    absent = row(refusal, "r2")
    assert absent["target_absent"] is True
    assert absent["target_box"] is None and absent["target_point"] is None


def test_build_datasets_drops_records_without_a_click_target(tmp_path, monkeypatch, capsys):
    """19 rev 1: a drag record (deixis_synth2) has a start and an end point, no box and no point, so
    target_geometry returns None for it and g08 failed in step 1 on one."""
    def record(record_id, **fields):
        row = {
            "id": record_id,
            "source": "deixis_synth2",
            "image_sha": "sha1",
            "image_wh": [200, 100],
            "instruction": f"target {record_id}",
            "bbox_xyxy": None,
            "point": None,
            "drag_start": None,
            "drag_end": None,
            "action": "click",
            "negative_kind": None,
        }
        row.update(fields)
        return row

    games = record("g1", source="deixis_games", bbox_xyxy=[20, 10, 40, 30])
    drag = record("s0", action="drag", drag_start=[20.0, 50.0], drag_end=[120.0, 50.0])
    box = record("s1", action="box", bbox_xyxy=[20, 10, 40, 30])
    erased = record("s2", negative_kind="erased")  # no geometry, answered not_found
    records = [games, drag, box, erased]
    mix = tmp_path / "mix.yaml"
    mix.write_text("deixis_games: 0.88\ndeixis_synth2: 0.12\n")
    images = write_image(tmp_path, "sha1")
    monkeypatch.setattr(grpo, "shard_files", lambda api, repo, source: ([f"{source}.parquet"], [images.name]))
    monkeypatch.setattr(grpo, "download_files", lambda repo, files, cache: [tmp_path / name for name in files])
    monkeypatch.setattr(
        grpo, "iter_records", lambda paths: iter([row for row in records if row["source"] == paths[0].stem])
    )
    monkeypatch.setattr(
        grpo, "drop_overlength", lambda by_source, processor, max_length, prompt_mode="plain": by_source
    )

    def build(*extra):
        args = grpo.parse_args(
            ["--mix", str(mix), "--ckpt-repo", "r", "--data-cache", str(tmp_path / "cache"), *extra]
        )
        return grpo.build_datasets(args, None, None)

    def ids(dataset):
        return sorted(dataset.data.column("id").to_pylist())

    # The drag record is dropped; the games click and the synth2 box stay.
    assert ids(build()) == ["g1", "s1"]
    out = capsys.readouterr().out.splitlines()
    assert "DATA dropped 1 negative records (no --refusal-reward)" in out
    assert "DATA dropped 1 records without a click target (deixis_synth2: 1)" in out

    # The refusal arm keeps the negative as an absent target; the drag record stays out.
    refusal = build("--refusal-reward", "--prompt-mode", "refusal")
    assert ids(refusal) == ["g1", "s1", "s2"]
    out = capsys.readouterr().out.splitlines()
    assert "DATA dropped 1 records without a click target (deixis_synth2: 1)" in out
    assert not any("negative records" in line for line in out)

    def row(dataset, record_id):
        return dataset[dataset.data.column("id").to_pylist().index(record_id)]

    assert row(refusal, "s1")["target_box"] == [100.0, 100.0, 200.0, 300.0]
    assert row(refusal, "s2")["target_absent"] is True

    # The transform guard stays: a drag record that reaches it still fails.
    with pytest.raises(ValueError, match="no click target"):
        grpo.build_grpo_dataset([drag], {"deixis_synth2": ImageStore([images])})[0]


def test_step_metrics_log_and_callback(capsys):
    log = grpo.StepMetricsLog()
    log.take(
        {
            "frac_reward_zero_std": [0.25, 0.75],
            "click/hit_rate": [0.5],
            "dynamic_sampling/kept_share": [0.5],
            "entropy": [],
        }
    )
    log.add("entropy", 0.2, weight=1)
    log.add("entropy", 0.6, weight=3)  # token-weighted: the mean is a token mean
    control = SimpleNamespace()
    assert grpo.StepMetricsCallback(log).on_step_end(None, SimpleNamespace(global_step=3), control) is control
    assert capsys.readouterr().out.splitlines() == [
        "Q4 step=3 all_equal_groups=0.7500 hit_rate=0.5000 kept_share=0.5000 entropy=0.5000 rl/zero_grad_step=0.0000"
    ]
    assert log.means() == {}

    # R-12c: every group of the step dropped, so the step had no gradient.
    log.take({"dynamic_sampling/kept_share": [0.0, 0.0]})
    grpo.StepMetricsCallback(log).on_step_end(None, SimpleNamespace(global_step=4), control)
    assert capsys.readouterr().out.splitlines() == [
        "Q4 step=4 kept_share=0.0000 rl/zero_grad_step=1.0000"
    ]


def test_vista_arm_builds_the_vista_trainer(fakes, tmp_path, monkeypatch):
    seen = {}

    class RecordingTrainer(FakeTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen.update(kwargs)

    monkeypatch.setattr(grpo, "fetch_latest_checkpoint", lambda repo, dest: None)
    monkeypatch.setattr(vista, "VistaGRPOTrainer", RecordingTrainer)
    grpo.main(
        ["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path),
         "--num-generations", "4", "--vista-views", "4", "--vista-anchor"]
    )
    assert (seen["vista_views"], seen["vista_anchor"]) == (4, True)
    assert isinstance(seen["step_log"], grpo.StepMetricsLog)
    assert isinstance(seen["callbacks"][-1], grpo.StepMetricsCallback)


def test_gauss_and_refusal_arms_wire_their_rewards(fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(grpo, "fetch_latest_checkpoint", lambda repo, dest: None)
    base = ["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path)]
    grpo.main(base + ["--reward", "gauss"])
    (gauss,) = FakeTrainer.instances
    assert gauss.kwargs["args"].reward_weights == [1.0, 0.1]  # the Gaussian arm: format at 0.1
    assert len(gauss.kwargs["reward_funcs"]) == 2

    grpo.main(base + ["--refusal-reward", "--prompt-mode", "refusal"])
    (refusal,) = FakeTrainer.instances[1:]
    assert refusal.kwargs["args"].reward_weights == [1.0]  # replaces the click and format rewards
    assert len(refusal.kwargs["reward_funcs"]) == 1


def test_absent_targets_in_the_dataset(tmp_path, monkeypatch):
    images = write_image(tmp_path, "sha1")
    positive = {
        "id": "r1",
        "source": "src",
        "image_sha": "sha1",
        "image_wh": [200, 100],
        "instruction": "click the button",
        "bbox_xyxy": [20, 10, 40, 30],
        "point": None,
        "negative_kind": None,
    }
    erased = {**positive, "id": "r2", "negative_kind": "erased", "bbox_xyxy": None}
    kept_box = {**positive, "id": "r3", "negative_kind": "erased"}  # a negative that still carries its box
    stores = {"src": ImageStore([images])}
    dataset = grpo.build_grpo_dataset([positive, erased, kept_box], stores, "refusal", refusal=True)
    assert sorted(dataset[0]) == ["images", "prompt", "target_absent", "target_box", "target_point"]
    assert dataset[0]["target_absent"] is False
    assert dataset[0]["target_box"] == [100.0, 100.0, 200.0, 300.0]
    assert '"not_found": true' in dataset[0]["prompt"][0]["content"][1]["text"]
    for index in (1, 2):
        assert dataset[index]["target_absent"] is True
        assert dataset[index]["target_box"] is None and dataset[index]["target_point"] is None

    # An answer of not_found marks an absent target too, even without negative_kind.
    monkeypatch.setattr(grpo, "build_answer", lambda record: '{"not_found": true}' if record["id"] == "r1" else None)
    assert [grpo.is_absent_target(record) for record in (positive, erased, kept_box)] == [True, True, True]

    # Without the refusal reward the example shape and the missing-target error are the old ones.
    plain = grpo.build_grpo_dataset([positive], stores)
    assert set(plain[0]) == {"prompt", "images", "target_box", "target_point"}
    assert "not_found" not in plain[0]["prompt"][0]["content"][1]["text"]
    with pytest.raises(ValueError, match="no click target"):
        grpo.build_grpo_dataset([positive, erased], stores)[1]


def test_dataset_example_carries_targets_and_prompt(tmp_path):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Dataset
    from PIL import Image

    from train.data import ImageStore

    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), (255, 0, 0)).save(buffer, format="WEBP")
    images = tmp_path / "images-0.parquet"
    pq.write_table(
        pa.table({"image_sha": ["sha1"], "image": [buffer.getvalue()]}), images
    )
    record = {
        "id": "r1",
        "source": "src",
        "image_sha": "sha1",
        "image_wh": [200, 100],
        "instruction": "click the button",
        "bbox_xyxy": [20, 10, 40, 30],
        "point": None,
    }
    dataset = grpo.build_grpo_dataset([record], {"src": ImageStore([images])})
    # TRL 1.19 rejects torch datasets; the GRPO dataset must be a datasets.Dataset.
    assert isinstance(dataset, Dataset)
    example = dataset[0]
    assert example["images"][0].size == (200, 100)
    assert example["target_box"] == [100.0, 100.0, 200.0, 300.0]
    assert example["target_point"] is None
    content = example["prompt"][0]["content"]
    assert content[0] == {"type": "image"}
    assert "click the button" in content[1]["text"]
