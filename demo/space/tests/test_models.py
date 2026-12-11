"""Model ids, GPU durations, the stop ids of the generation and the bind address."""

import contextlib
import sys
from types import SimpleNamespace

import app
import pytest
from deixis_prompt import build_prompt

SEEDS: list = []


class FakeTokenizer:
    def __init__(self, ids=None, unk_token_id=None):
        self.ids = ids or {}
        self.unk_token_id = unk_token_id

    def convert_tokens_to_ids(self, token):
        return self.ids.get(token, self.unk_token_id)


class FakeGenerationConfig:
    def __init__(self, eos_token_id):
        self.eos_token_id = eos_token_id


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return Ids([[5, 6, 7]])


class Ids:
    """A 2-D tensor stand-in: a shape and [row, slice] indexing."""

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def __getitem__(self, key):
        row, cols = key
        return self.rows[row][cols]


class FakeInputs(dict):
    def to(self, device):
        return self


def test_default_model_refs():
    assert app.MODELS["deixis-0.8b"] == ("eschatialabs/deixis-ckpt-a0-feat2", "a0-feat2-wise050")
    assert app.MODELS["deixis-4b"] == ("eschatialabs/deixis-ckpt-a9-feat2", "a9-feat2-wise050")
    assert app.MODELS["deixis-0.8b-screen"] == ("eschatialabs/deixis-ckpt-a0-feat2", "a0-feat2-wise050")
    assert app.MODELS["deixis-4b-screen"] == ("eschatialabs/deixis-ckpt-a9-feat2", "a9-feat2-wise050")


def test_model_ref_parsing(monkeypatch):
    monkeypatch.setenv("DEIXIS_08", "eschatialabs/deixis-rl@rl-v1")
    monkeypatch.delenv("DEIXIS_4", raising=False)
    assert app._model_ref("DEIXIS_08", "x@y") == ("eschatialabs/deixis-rl", "rl-v1")
    assert app._model_ref("DEIXIS_4", "repo@rev") == ("repo", "rev")
    assert app._model_ref("DEIXIS_4", "repo-only") == ("repo-only", None)


def test_gpu_durations_are_short_and_per_model():
    assert app._duration(None, "deixis-0.8b") == 30
    assert app._duration(None, "deixis-4b") == 55
    assert app._duration(None, "deixis-0.8b-screen") == 30
    assert app._duration(None, "deixis-4b-screen") == 55
    assert app._duration(None, "unknown") == 30


def test_stop_ids_add_the_chat_turn_end_token():
    tokenizer = FakeTokenizer({app.IM_END: 151645})
    assert app._stop_ids(tokenizer, FakeGenerationConfig(151643)) == [151643, 151645]
    assert app._stop_ids(tokenizer, FakeGenerationConfig([151643, 151645])) == [151643, 151645]
    assert app._stop_ids(tokenizer, FakeGenerationConfig(None)) == [151645]


def test_stop_ids_without_the_chat_turn_end_token():
    assert app._stop_ids(FakeTokenizer(unk_token_id=0), FakeGenerationConfig(151643)) == [151643]
    assert app._stop_ids(FakeTokenizer(), FakeGenerationConfig([151643])) == [151643]
    assert app._stop_ids(None, FakeGenerationConfig(151643)) == [151643]


def test_generate_stops_at_the_stop_ids(monkeypatch):
    torch = SimpleNamespace(inference_mode=contextlib.nullcontext,
                            cuda=SimpleNamespace(mem_get_info=lambda: (1 << 30, 2 << 30)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    model = FakeModel()
    processor = SimpleNamespace(decode=lambda ids, skip_special_tokens: "raw answer")
    monkeypatch.setitem(app._model_cache, "deixis-0.8b", (processor, model, [151643, 151645]))
    inputs = FakeInputs(input_ids=Ids([[1, 2, 3]]))

    assert app.generate(inputs, "deixis-0.8b") == "raw answer"

    (call,) = model.calls
    assert call["eos_token_id"] == [151643, 151645]
    assert call["max_new_tokens"] == app.MAX_NEW_TOKENS["click"]
    assert call["do_sample"] is False


class FakeProcessor:
    """A processor stand-in: the chat template and the decode of the model path."""

    def __init__(self, raw):
        self.raw = raw
        self.templates = []

    def apply_chat_template(self, conversations, **options):
        self.templates.append((conversations, options))
        return FakeInputs(input_ids=Ids([[1, 2, 3]]))

    def decode(self, ids, skip_special_tokens):
        return self.raw


def fake_model_path(monkeypatch, raw):
    """The model cache as load_models fills it: (processor, model, stop ids)."""
    torch = SimpleNamespace(inference_mode=contextlib.nullcontext, manual_seed=lambda seed: SEEDS.append(seed),
                            cuda=SimpleNamespace(mem_get_info=lambda: (1 << 30, 2 << 30)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(app, "FAKE", False)
    processor = FakeProcessor(raw)
    for name in app.MODELS:
        monkeypatch.setitem(app._model_cache, name, (processor, FakeModel(), [151643, 151645]))


def test_prepare_inputs_reads_the_cache_entry(monkeypatch):
    from PIL import Image

    fake_model_path(monkeypatch, "unused")
    processor = app._model_cache["deixis-4b"][0]

    inputs = app.prepare_inputs(Image.new("RGB", (64, 48), (200, 30, 30)), "the save button", "click", "deixis-4b")

    assert inputs["input_ids"].shape == (1, 3)
    ((conversations, options),) = processor.templates
    assert options["add_generation_prompt"] is True
    assert options["tokenize"] is True
    assert options["enable_thinking"] is False
    ((message,),) = conversations
    image_part, text_part = message["content"]
    assert image_part["type"] == "image" and image_part["url"].endswith(".png")
    assert text_part["text"] == build_prompt("the save button", app.PROMPT_MODE, "click")


@pytest.mark.parametrize("task", ["click", "box", "drag"])
@pytest.mark.parametrize("name", list(app.MODELS))
def test_answer_runs_the_model_path_with_the_cache_entry(monkeypatch, task, name):
    """Every real call on the live Space failed with "too many values to unpack
    (expected 2)": prepare_inputs read the three-field cache entry as two."""
    from PIL import Image

    raw = {
        "click": '{"x": 369, "y": 230}',
        "box": '{"box": [1, 2, 3, 4]}',
        "drag": '{"start": {"x": 1, "y": 2}, "end": {"x": 3, "y": 4}}',
    }[task]
    fake_model_path(monkeypatch, raw)

    payload = app.answer(Image.new("RGB", (64, 48)), "the save button", task, name)

    assert payload["raw"] == raw
    assert payload["gpu_seconds"] >= 0
    assert payload["answer"] == {
        "click": {"x": 369, "y": 230},
        "box": [1, 2, 3, 4],
        "drag": {"start": [1, 2], "end": [3, 4]},
    }[task]
    (call,) = app._model_cache[name][1].calls
    assert call["eos_token_id"] == [151643, 151645]
    assert call["max_new_tokens"] == app.MAX_NEW_TOKENS[task]
    assert call["do_sample"] is False


def test_bind_address_reads_the_space_variables_first(monkeypatch):
    for name in ("GRADIO_SERVER_NAME", "GRADIO_SERVER_PORT", "PORT", "SPACE_ID"):
        monkeypatch.delenv(name, raising=False)
    assert app._bind_address() == ("127.0.0.1", 7860)
    monkeypatch.setenv("PORT", "8055")
    assert app._bind_address() == ("127.0.0.1", 8055)
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")
    monkeypatch.setenv("GRADIO_SERVER_PORT", "7860")
    assert app._bind_address() == ("0.0.0.0", 7860)


def test_gradio_is_mounted_without_ssr_mode(monkeypatch):
    monkeypatch.setenv("GRADIO_SSR_MODE", "true")
    app.create_app()
    assert app.demo.ssr_mode is False


def test_token_caps_fit_the_longest_answer_of_each_task():
    # Qwen tokenizer lengths of the longest well-formed answers (four-digit numbers).
    longest = {"click": 18, "box": 27, "drag": 42}
    for task, tokens in longest.items():
        assert tokens < app.MAX_NEW_TOKENS[task] <= tokens + 8


def test_sampling_options():
    assert app.sampling_options(0.0, None) == {"do_sample": False}
    assert app.sampling_options(0.7, 3) == {"do_sample": True, "temperature": 0.7, "top_k": 0, "top_p": 1.0}


def test_sampled_retry_seeds_the_generation(monkeypatch):
    from PIL import Image

    fake_model_path(monkeypatch, '{"x": 1, "y": 2}')
    SEEDS.clear()
    payload = app.answer(Image.new("RGB", (64, 48)), "the save button", "click", "deixis-0.8b", 0.7, 41)
    assert payload["answer"] == {"x": 1, "y": 2}
    (call,) = app._model_cache["deixis-0.8b"][1].calls
    assert call["do_sample"] is True and call["temperature"] == 0.7
    assert SEEDS == [41]


def test_temperature_out_of_range_is_rejected(monkeypatch):
    from PIL import Image

    fake_model_path(monkeypatch, '{"x": 1, "y": 2}')
    with pytest.raises(ValueError):
        app.answer(Image.new("RGB", (64, 48)), "the save button", "click", "deixis-0.8b", 3.0, 1)


def test_warm_runs_one_generation_per_checkpoint(monkeypatch):
    fake_model_path(monkeypatch, '{"x": 1, "y": 2}')
    monkeypatch.setattr(app, "ZERO_GPU", False)
    monkeypatch.setattr(app, "_warmed", set())
    assert app.warm("deixis-0.8b")["ready"] is True
    assert app.warm("deixis-0.8b")["ready"] is True
    assert len(app._model_cache["deixis-0.8b"][1].calls) == 1


def test_warm_is_a_no_op_on_zero_gpu(monkeypatch):
    fake_model_path(monkeypatch, '{"x": 1, "y": 2}')
    monkeypatch.setattr(app, "ZERO_GPU", True)
    assert app.warm("deixis-4b")["ready"] is True
    assert app._model_cache["deixis-4b"][1].calls == []
