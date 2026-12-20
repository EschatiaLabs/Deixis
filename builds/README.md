# Deixis build exports

These scripts export a pinned Holo/Qwen3.5 revision. They do not upload model
repositories. Each job writes its artifacts to the existing private
`eschatialabs/jobs-artifacts` bucket.

Run the commands from the repository root after this lane is merged. The test
revision below is the immutable revision behind `Hcompany/Holo-3.1-0.8B` on
2026-12-05.

## GGUF

This produces Q4_K_M, Q8_0, and a Q8_0 mmproj file. The job builds only the
`llama-quantize` target with two build workers.

```bash
hf jobs run --detach --namespace eschatialabs --flavor cpu-upgrade --timeout 1d -v ./builds:/workspace/builds:ro -v hf://buckets/eschatialabs/jobs-artifacts:/artifacts python:3.12-bookworm bash /workspace/builds/gguf.sh Hcompany/Holo-3.1-0.8B 72da4c53b351eb60e10a7022279019633c479292 /artifacts/deixis/holo-gguf
```

## MLX

This produces 4-bit and 8-bit MLX-VLM directories. MLX-VLM applies its
Qwen3.5 quantization predicate, which keeps the multimodal modules at their
source precision and quantizes the language model.

```bash
hf jobs run --detach --namespace eschatialabs --flavor cpu-upgrade --timeout 1d -v ./builds:/workspace/builds:ro -v hf://buckets/eschatialabs/jobs-artifacts:/artifacts python:3.12-slim bash /workspace/builds/mlx.sh Hcompany/Holo-3.1-0.8B 72da4c53b351eb60e10a7022279019633c479292 /artifacts/deixis/holo-mlx
```

## ONNX for Transformers.js WebGPU

This produces the three q4f16 files expected by the Transformers.js
image-to-text session layout under `onnx/`, fp16 companion graphs
(`onnx/<name>_fp16.onnx` with external data) for the parity matrix, plus
tokenizer and processor assets. The build uses a pinned Mobius revision for
the Qwen3.5 hybrid KV/DeltaNet graph split and ONNX Runtime weight-only INT4
quantization.

```bash
hf jobs uv run --detach --namespace eschatialabs --flavor cpu-upgrade --timeout 1d --python 3.12 -v hf://buckets/eschatialabs/jobs-artifacts:/artifacts builds/onnx.py Hcompany/Holo-3.1-0.8B 72da4c53b351eb60e10a7022279019633c479292 /artifacts/deixis/holo-onnx
```

The ONNX exporter and generated graphs still require a real end-to-end
Transformers.js WebGPU run. See `NOTES.md` for the upstream export gap.

## Colab demo check

The maintainers run this check on Colab. They use a private script,
`tools/colab-build.sh`, for it. That script is not in this repository, so a
fresh clone cannot run it. You do not need it for the local checks below.

In that workflow, the GGUF and ONNX builds run on Colab instead of HF Jobs.
Weight downloads and conversion happen on Colab. Artifacts and parity
predictions go to the same bucket under `deixis/demo-check/holo-3.1-0.8b/`.

The parity check answers the 20 ids picked by `builds/parity_items.py` from
`harness/subsets/sspro_400.json` with the harness prompt. It then compares
hits and point distance against the same ids in `runs/full/out.jsonl` with
`builds/parity.py`. The llama.cpp run uses the pinned commit with CUDA and
the harness JSON schema. The ONNX run uses onnxruntime on CPU and drives the
three graphs with one token per decoder call. The exported DeltaNet step
takes one token at a time (seq_len=1), as in Mobius's integration test.

The matrix check measures the two causes of the q4f16 parity gap apart. In
one CPU high-mem session it runs the bf16 transformers CPU reference and the
all-q4f16, vision+embed fp16, and all-fp16 ONNX variants on the 20 items at
2073600 pixels. It writes `summary.json` with hits and mean point distance
per variant against the capped bf16 reference. It needs the fp16 graphs in
the bucket first, so the ONNX build runs before it. Each variant runs in its
own process and logs peak RSS per item.

For the browser check, serve `builds/webgpu-test/index.html` next to the
synced ONNX directory and open it with `?model=<url>`; the page loads the
q4f16 graphs with Transformers.js 4.3.2 on WebGPU and answers one screenshot.

## Parity

Run the evaluation harness with the same item set for bf16 and each exported
build. Then compare its JSONL outputs:

```bash
python3 builds/parity.py /path/to/bf16.predictions.jsonl /path/to/quantized.predictions.jsonl
```

`hit_rate_delta` is `quantized - bf16`. The percentage-point field is the same
delta multiplied by 100. Mean point distance is Euclidean distance in the
harness `[0, 1]` normalized coordinate space. Items missing either point
are counted in `excluded_point_pair_count` and omitted from that mean.
Each `prediction_normalized` must be null or a two-number list of finite
coordinates in `[0, 1]`; boolean coordinates are rejected.

The release gate is a quantized hit rate no more than 2 percentage points
below bf16. ONNX q4f16 must also pass the WebGPU parity sample before publish.

## Local checks

These checks do not download or run model weights:

```bash
uv venv builds/.venv && uv pip install --python builds/.venv/bin/python -r builds/requirements.txt && bash -n builds/gguf.sh builds/mlx.sh && builds/.venv/bin/python -m pytest -q builds
```
