"""Deixis demo Space: the built React app at the root, one ZeroGPU endpoint.

Serving design (huggingface.co/docs/hub/spaces-zerogpu): ZeroGPU works only
with the Gradio SDK, so the GPU function sits behind a Gradio app mounted at
/gradio inside a FastAPI app that serves the built React demo (demo/dist,
uploaded as static/) at the root. The spaces package patches
gr.mount_gradio_app to attach its middleware to the parent app
(spaces/zero/gradio.py), which is what makes this layout ZeroGPU-compatible.
The browser calls the endpoint on the same origin, so no token reaches the
browser; HF_TOKEN only downloads the private model weights at startup. The
Gradio endpoint runs on CPU and does the preprocessing (prompt, chat
template); only the inference call is decorated with @spaces.GPU.

Answers are greedy by default; a retry after a miss asks again with sampling
(temperature > 0 and a seed). On dedicated GPU hardware the app warms every
model once at startup (the first call per model compiles kernels, about 40 s),
and the warm endpoint lets a page wait for that before its first turn.

FAKE_MODEL=1 replaces the models with recorded answers (fake_answers.json) so
the whole app runs on CPU for tests. FAKE_FAIL=1 makes the endpoint fail.
"""

from __future__ import annotations  # noqa: I001  # import order is load-bearing: spaces patches gradio/torch at import

import itertools
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import spaces  # import before gradio/torch: ZeroGPU patches them at import
import gradio as gr
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from deixis_prompt import NOT_FOUND, build_prompt, parse_task_answer


def _model_ref(env_name: str, default: str) -> tuple[str, str | None]:
    """Model id from an env var in the "repo@revision" form, with a default."""
    raw = os.environ.get(env_name, default)
    repo, sep, revision = raw.partition("@")
    return repo, revision if sep else None


# The lead switches models (for example to the RL-tuned ones) by setting
# DEIXIS_08 / DEIXIS_4 on the Space, no code change needed.
MODELS = {
    "deixis-0.8b": _model_ref("DEIXIS_08", "eschatialabs/deixis-ckpt-a0-feat2@a0-feat2-wise050"),
    "deixis-4b": _model_ref("DEIXIS_4", "eschatialabs/deixis-ckpt-a9-feat2@a9-feat2-wise050"),
    # The Live page takes any screenshot, so it asks the screen models: a games
    # fine-tune set on DEIXIS_08 / DEIXIS_4 scores lower on screens.
    "deixis-0.8b-screen": _model_ref("DEIXIS_08_SCREEN", "eschatialabs/deixis-ckpt-a0-feat2@a0-feat2-wise050"),
    "deixis-4b-screen": _model_ref("DEIXIS_4_SCREEN", "eschatialabs/deixis-ckpt-a9-feat2@a9-feat2-wise050"),
}
# Same prompt and parse as the harness evals (eval_screenspot_pro.py
# generate_batch: refusal prompt mode, no image resize). The harness allows 128
# new tokens; the longest answer of each task is far shorter in the Qwen
# tokenizer (drag with four 4-digit numbers 42 tokens, box 27, click 18), so the
# cap per task is that length plus a margin for spacing variants. A complete
# answer is never cut and a model that runs on stops sooner.
MAX_NEW_TOKENS = {"click": 24, "box": 32, "drag": 48}
PROMPT_MODE = "refusal"
# Sampled retries (paper RQ4: any of eight samples at temperature 0.7).
MAX_TEMPERATURE = 1.5

FAKE = os.environ.get("FAKE_MODEL") == "1"
# ZeroGPU sets SPACES_ZERO_GPU (spaces/config.py); there a GPU exists only inside
# a decorated call, so the startup warm-up applies to dedicated hardware only.
ZERO_GPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "true")

# Short @spaces.GPU durations sized per model: shorter durations improve the
# queue priority (huggingface.co/docs/hub/spaces-zerogpu, "Duration
# Management"), and the dynamic form takes the decorated function's inputs.
GPU_SECONDS = {"deixis-0.8b": 30, "deixis-4b": 55, "deixis-0.8b-screen": 30, "deixis-4b-screen": 55}


def _duration(inputs, model_name: str, task: str = "click", temperature: float = 0.0, seed: int | None = None) -> int:
    return GPU_SECONDS.get(model_name, 30)

_model_cache: dict = {}


def load_models() -> None:
    """Load both models and processors once, at startup, on cuda.

    ZeroGPU emulates CUDA outside @spaces.GPU functions, so placing the models
    on cuda at module level is the documented pattern; the weights are
    materialized on the real GPU inside the decorated call. The loader matches
    the harness (eval_screenspot_pro.py load_model): AutoModelForMultimodalLM,
    bf16, left padding, no trust_remote_code.
    """
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    token = os.environ.get("HF_TOKEN")
    loaded: dict = {}
    for name, (repo, revision) in MODELS.items():
        # Two ids on the same repo and revision share one model in memory.
        if (repo, revision) in loaded:
            _model_cache[name] = loaded[(repo, revision)]
            continue
        processor = AutoProcessor.from_pretrained(repo, revision=revision, token=token)
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left"
        model = AutoModelForMultimodalLM.from_pretrained(
            repo,
            revision=revision,
            dtype=torch.bfloat16,
            token=token,
            trust_remote_code=False,
        )
        model.to("cuda")
        model.eval()
        _model_cache[name] = loaded[(repo, revision)] = (processor, model, _stop_ids(tokenizer, model.generation_config))


# The end of a chat turn in the Qwen chat template. The a0-feat2-wise050 export
# does not stop at it, so greedy decoding ran on to max_new_tokens with
# unrelated text after the answer; stopping there keeps the answer an exact
# prefix of that longer text.
IM_END = "<|im_end|>"


def _stop_ids(tokenizer, generation_config) -> list[int]:
    """End-of-sequence ids: the generation config eos ids plus the id of IM_END."""
    eos = getattr(generation_config, "eos_token_id", None)
    ids = [] if eos is None else list(eos) if isinstance(eos, (list, tuple)) else [eos]
    if tokenizer is not None:
        im_end = tokenizer.convert_tokens_to_ids(IM_END)
        if im_end is not None and im_end != getattr(tokenizer, "unk_token_id", None):
            ids.append(im_end)
    return list(dict.fromkeys(int(token_id) for token_id in ids))


def prepare_inputs(image, instruction: str, task: str, model_name: str):
    """CPU-side preprocessing: the harness prompt and the chat template inputs.

    The harness passes the screenshot as a file path in the chat message
    (generate_batch), so the image goes through the same loader here. Running
    this outside @spaces.GPU keeps the GPU call inference-only.
    """
    processor = _model_cache[model_name][0]
    prompt = build_prompt(instruction, PROMPT_MODE, task)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        image.convert("RGB").save(handle.name)
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "url": handle.name},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
        ]
        inputs = processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            enable_thinking=False,
        )
    Path(handle.name).unlink(missing_ok=True)
    return inputs


def sampling_options(temperature: float, seed: int | None) -> dict:
    """Greedy at temperature 0; otherwise plain temperature sampling (no top-k or top-p cut)."""
    if not temperature or temperature <= 0:
        return {"do_sample": False}
    return {"do_sample": True, "temperature": min(float(temperature), MAX_TEMPERATURE), "top_k": 0, "top_p": 1.0}


def generate(inputs, model_name: str, task: str = "click", temperature: float = 0.0, seed: int | None = None) -> str:
    """GPU-side inference only: returns the raw answer text."""
    import torch

    processor, model, stop_ids = _model_cache[model_name]
    prompt_length = inputs["input_ids"].shape[-1]
    inputs = inputs.to(model.device)
    options = sampling_options(temperature, seed)
    if options["do_sample"] and seed is not None:
        torch.manual_seed(int(seed))
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS[task],
            eos_token_id=stop_ids,
            **options,
        )
    # For the Space log: how much of the GPU the loaded models take.
    free, total = torch.cuda.mem_get_info()
    print(f"gpu memory after {model_name}: {(total - free) / 2**30:.1f} GiB used of {total / 2**30:.1f} GiB", flush=True)
    return processor.decode(output_ids[0, prompt_length:], skip_special_tokens=True)


_FAKE_ANSWERS = json.loads((Path(__file__).parent / "fake_answers.json").read_text(encoding="utf-8"))
_fake_counters = {task: itertools.count() for task in _FAKE_ANSWERS}


def fake_answer(task: str) -> str:
    if os.environ.get("FAKE_FAIL") == "1":
        raise RuntimeError("FAKE_FAIL is set: the fake endpoint fails on purpose")
    raws = _FAKE_ANSWERS[task]
    return raws[next(_fake_counters[task]) % len(raws)]


def answer_payload(raw: str, task: str, gpu_seconds: float) -> dict:
    parsed = parse_task_answer(raw, task)
    if parsed == NOT_FOUND or parsed is None:
        answer = parsed
    elif task == "click":
        answer = {"x": parsed[0], "y": parsed[1]}
    elif task == "box":
        answer = list(parsed)
    else:
        answer = {"start": list(parsed["start"]), "end": list(parsed["end"])}
    return {"answer": answer, "raw": raw, "gpu_seconds": round(gpu_seconds, 3)}


def answer(image, instruction: str, task: str, model: str, temperature: float = 0.0, seed: float | None = None) -> dict:
    if image is None:
        raise ValueError("an image is required")
    if task not in ("click", "box", "drag"):
        raise ValueError(f"unknown task: {task}")
    if model not in MODELS:
        raise ValueError(f"unknown model: {model}")
    temperature = float(temperature or 0.0)
    if not 0.0 <= temperature <= MAX_TEMPERATURE:
        raise ValueError(f"temperature must be in [0, {MAX_TEMPERATURE}]")
    seed = None if seed is None else int(seed)
    started = time.monotonic()
    if FAKE:
        raw = fake_answer(task)
    else:
        raw = gpu_generate(prepare_inputs(image, instruction, task, model), model, task, temperature, seed)
    return answer_payload(raw, task, time.monotonic() - started)


# The frame size of a game turn: warming on it compiles the kernels a real turn needs.
WARM_FRAME = (1280, 800)
_warm_locks: dict = {}
_warmed: set = set()


def warm_model(model: str) -> bool:
    """Run one short generation on `model` unless it ran already; True once it is warm."""
    if FAKE or ZERO_GPU:
        return True
    from PIL import Image

    key = MODELS[model]
    with _warm_locks.setdefault(key, threading.Lock()):
        if key not in _warmed:
            generate(prepare_inputs(Image.new("RGB", WARM_FRAME, (255, 255, 255)), "the first button", "click", model), model)
            _warmed.add(key)
    return True


def warm(model: str) -> dict:
    """Wake the Space and wait until `model` is warm (no GPU work on ZeroGPU or with fake answers)."""
    if model not in MODELS:
        raise ValueError(f"unknown model: {model}")
    started = time.monotonic()
    warm_model(model)
    return {"ready": True, "seconds": round(time.monotonic() - started, 3)}


def _warm_all() -> None:
    for name in MODELS:
        try:
            warm_model(name)
        except Exception as error:  # noqa: BLE001  # a failed warm-up leaves the model cold; the first real call warms it
            print(f"warm-up of {name} failed: {error}", flush=True)


if not FAKE:
    load_models()
    if not ZERO_GPU:
        threading.Thread(target=_warm_all, daemon=True).start()

# The GPU does only inference; preprocessing stays on the CPU endpoint
# (huggingface.co/docs/hub/spaces-zerogpu: the GPU is requested per decorated
# call, so the CPU work around it does not hold a GPU).
gpu_generate = spaces.GPU(duration=_duration)(generate)

with gr.Blocks(title="Deixis") as demo:
    with gr.Row():
        image_in = gr.Image(type="pil", label="Frame")
        with gr.Column():
            instruction_in = gr.Textbox(label="Instruction")
            task_in = gr.Dropdown(["click", "box", "drag"], value="click", label="Task")
            model_in = gr.Dropdown(list(MODELS), value="deixis-0.8b", label="Model")
            temperature_in = gr.Number(value=0.0, label="Temperature")
            seed_in = gr.Number(value=None, precision=0, label="Seed")
            button = gr.Button("Answer")
            warm_button = gr.Button("Warm")
    out = gr.JSON(label="Answer")
    button.click(answer, [image_in, instruction_in, task_in, model_in, temperature_in, seed_in], out, api_name="answer")
    # No queue limit: a warm call waits on the startup warm-up, never behind answers.
    warm_button.click(warm, [model_in], out, api_name="warm", concurrency_limit=None)


def create_app() -> FastAPI:
    static = Path(os.environ.get("DEIXIS_STATIC", Path(__file__).parent / "static"))
    if not static.is_dir():
        static = Path(__file__).parent.parent / "dist"
    app = FastAPI()
    # ssr_mode=False: with GRADIO_SSR_MODE set on the Space, SSR starts a Node
    # server that takes the app port and the uvicorn bind fails.
    app = gr.mount_gradio_app(app, demo, path="/gradio", ssr_mode=False)
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="static")
    return app


app = create_app()

def _bind_address() -> tuple[str, int]:
    """uvicorn bind address: the Space's GRADIO_SERVER_* variables come first."""
    host = os.environ.get("GRADIO_SERVER_NAME") or (
        "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    )
    return host, int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT", "7860"))


if __name__ == "__main__":
    import uvicorn

    host, port = _bind_address()
    uvicorn.run(app, host=host, port=port)
