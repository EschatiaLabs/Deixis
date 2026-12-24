# ScreenSpot-Pro scoring harness

This one-file Colab harness evaluates a Holo model on the English positive-target ScreenSpot-Pro annotations, and on OSWorld-G and VenusBench-GD with their refusal items scored as absent targets. The default vLLM engine constrains JSON output to the prompt schema; Transformers remains the unconstrained fallback. It appends JSONL prediction records after each batch, resumes items already present in the JSONL, and writes the accuracy summary at completion. CPU tests cover parsing, coordinate conversion, the benchmark hit test, refusal scoring, and the dataset loaders without loading a model.

## Run on Colab

From `harness/`, the lead starts an L4-backed session, uploads the script, runs a 50-item smoke test, downloads both output files, then stops the session:

```bash
tools/colab-grab.sh deixis-gpu "L4 G4 A100 H100"
colab-deixis upload -s deixis-gpu eval_screenspot_pro.py /content/eval_screenspot_pro.py
colab-deixis exec -s deixis-gpu --timeout 0 --env HARNESS_LIMIT=50 -f eval_screenspot_pro.py
colab-deixis download -s deixis-gpu /content/out.json
colab-deixis download -s deixis-gpu /content/out.jsonl
colab-deixis stop -s deixis-gpu
```

For the full evaluation, use the same flow and omit `--env HARNESS_LIMIT=50`. The default output files are `/content/out.json` and `/content/out.jsonl`.

```bash
tools/colab-grab.sh deixis-gpu "L4 G4 A100 H100"
colab-deixis upload -s deixis-gpu eval_screenspot_pro.py /content/eval_screenspot_pro.py
colab-deixis exec -s deixis-gpu --timeout 0 -f eval_screenspot_pro.py
colab-deixis download -s deixis-gpu /content/out.json
colab-deixis download -s deixis-gpu /content/out.jsonl
colab-deixis stop -s deixis-gpu
```

For long runs, use `colab-harness-run.sh` from `speech-vision-models-research/tools`:

```bash
./colab-harness-run.sh /path/to/output [LIMIT]
```

The runner reuses the `deixis-gpu` session, starts the harness detached, downloads partial JSONL results every 10 minutes, and retries failed polls up to 10 consecutive times. If the output directory already contains `out.jsonl`, it uploads that file before starting so the harness can resume.

The script installs vLLM on the Colab VM by default, or Transformers and Flash Linear Attention when `--engine transformers` is selected. It prints item-counter progress at least every 15 seconds and refuses a T4 because Qwen3.5 Gated DeltaNet's Triton kernels do not support sm75 and the model is loaded in BF16.

Settings can be provided through `HARNESS_LIMIT`, `HARNESS_MAX_PIXELS`, `HARNESS_MODEL`, `HARNESS_REVISION`, `HARNESS_OUT`, `HARNESS_BATCH_SIZE`, `HARNESS_ENGINE`, `HARNESS_BENCHMARK`, `HARNESS_PROMPT_MODE`, `HARNESS_OSWORLD_G_INSTRUCTIONS`, and `HARNESS_OSWORLD_G_HIT`. The corresponding argparse options remain available and override environment defaults. `HARNESS_OUT` is a filename prefix; without an extension it produces `<prefix>.json` and `<prefix>.jsonl`. The default is `/content/out`. The model defaults to `Hcompany/Holo-3.1-0.8B` at revision `72da4c53b351eb60e10a7022279019633c479292`. `HARNESS_ENGINE` accepts `vllm` or `transformers` and defaults to `vllm`. `HARNESS_SUBSET` (`--subset`) names a JSON file with an `ids` list and restricts the run to those annotation ids; `subsets/sspro_400.json` holds the fixed 400-item ScreenSpot-Pro subset (seed 0, stratified by group and ui_type) that the stage A arms are compared on. `HARNESS_BENCHMARK` accepts `screenspot_pro`, `osworld_g`, or `venusbench_gd` and defaults to `screenspot_pro`. `HARNESS_PROMPT_MODE` accepts `plain` or `refusal` and defaults to `plain`.

`colab-harness-run.sh` (in `tools/`) forwards this fixed environment list to the runtime and its generated `driver.py` keeps the same names, so `HARNESS_BENCHMARK`, `HARNESS_PROMPT_MODE`, `HARNESS_SUBSET` (uploaded as `/content/subset.json`), `HARNESS_OSWORLD_G_INSTRUCTIONS`, and `HARNESS_OSWORLD_G_HIT` all reach the VM.

`--model` accepts a local model directory, a Hugging Face model repo, or a PEFT LoRA adapter repo when PEFT is already available with the Transformers engine. `--max-pixels` sets the image pixel cap; leave it unset to keep the checkpoint's processor default. `--batch-size` defaults to 32 for vLLM and 1 for Transformers.

## Sampled answers with cluster voting

`HARNESS_SAMPLES=k` adds `k` sampled answers to every item. It needs the vLLM engine, does not combine with `--zoom`, and sends the same constrained request a second time with `n=k`, `HARNESS_TEMPERATURE` (default 0.7) and top_p 0.95. `--samples`, `--temperature` and `--vote-radius` override the environment.

Each record keeps the greedy answer in `raw_answer`, `holo_point_0_1000` and `greedy_point`, and adds `sample_points` (all `k` in pixels, `null` for an answer that does not parse), `vote_point`, `correct_greedy` and `correct_medoid`. `prediction_normalized` and `correct` follow `vote_point`.

- Vote: the sample with the most other samples within `HARNESS_VOTE_RADIUS` pixels, default 2% of the image width. Ties go to the sample closest to the greedy answer, then to the earliest sample.
- Medoid: the sample with the smallest distance sum to the other samples.
- When no sample parses, the vote falls back to the greedy answer.

The summary keeps vote accuracy in `accuracy` and `near_miss`; `vote` holds the greedy near-miss block and the medoid accuracy block. The final `SCREENSPOT_PRO` line ends with `greedy_accuracy=` and `medoid_accuracy=`. `rescore.py` reproduces both from the predictions JSONL.

```bash
tools/colab-grab.sh deixis-gpu "L4 G4 A100 H100"
colab-deixis upload -s deixis-gpu eval_screenspot_pro.py /content/eval_screenspot_pro.py
colab-deixis exec -s deixis-gpu --timeout 0 --env HARNESS_SAMPLES=8 --env HARNESS_OUT=/content/vote -f eval_screenspot_pro.py
colab-deixis download -s deixis-gpu /content/vote.json
colab-deixis download -s deixis-gpu /content/vote.jsonl
colab-deixis stop -s deixis-gpu
```

Use a new `HARNESS_OUT` prefix. The harness refuses to resume records from a run without samples or with another `k`.

## Prompt, coordinates, and scoring

The prompt and JSON schema in `build_prompt` follow H Company's Element Localization Python example, lines 26-45: [Element localization](https://hub.hcompany.ai/models-api/element-localization.md). Holo's coordinate contract is integer `x` and `y` values in `[0, 1000]`, normalized to the supplied screenshot with the origin at top left; see [Core concepts, lines 58-65](https://hub.hcompany.ai/models-api/build-an-agent/core-concepts.md). The evaluator converts that point to `[0, 1]` and uses the original screenshot dimensions in `img_size`. `--max-pixels` sets Qwen2VLImageProcessor's `size.longest_edge`, which is its total-pixel cap ([Transformers v5.26.0 source, lines 96-116 and 169](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L96-L116)). The prompt still receives the original image, so no extra resize factor is applied.

The original dataset is [likaixin/ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro), linked by the authors' [benchmark repository](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding). The official runner points at the `images` and `annotations` directories in [run_ss_pro.sh, lines 11-12](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/main/run_ss_pro.sh#L11-L12), then resolves each screenshot from `img_filename` in [eval_screenspot_pro.py, lines 386-387](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/main/eval_screenspot_pro.py#L386-L387). The script loads the author annotation JSON files and downloads referenced images from the same pinned Hugging Face dataset revision. For this English run it reads `img_filename`, `bbox`, `instruction`, `id`, `application`, `platform`, `img_size`, `ui_type`, and `group`. The typed Parquet schema also lists `image` and `instruction_cn` in the [lmms-lab dataset card, lines 1-37](https://huggingface.co/datasets/lmms-lab/ScreenSpot-Pro/blob/main/README.md#L1-L37).

The author's scorer treats `bbox` as pixel `xyxy`, normalizes it by `img_size=[width, height]`, and counts a hit when the normalized point is inside the box, including its edges: [official evaluator, lines 138-150](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/main/eval_screenspot_pro.py#L138-L150). The evaluation loop reads the per-item fields in [lines 386-410](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/main/eval_screenspot_pro.py#L386-L410). Group accuracy uses `group`; text and icon accuracy use `ui_type`.

The Transformers engine uses the loading path shown on [Holo-3.1-0.8B's official model page](https://huggingface.co/Hcompany/Holo-3.1-0.8B): `AutoProcessor` and `AutoModelForMultimodalLM`. The vLLM engine uses offline `LLM.chat` with `StructuredOutputsParams(json=...)` and the same schema in the prompt. Both engines use greedy decoding.

## Benchmarks and refusal mode

`--benchmark` / `HARNESS_BENCHMARK` selects the dataset; every benchmark uses the same prompt builder and decoding. The hit rule is the benchmark's official one: inclusive point-in-box everywhere, plus the official point-in-polygon rule for OSWorld-G polygon rows.

- `screenspot_pro` (default): the author annotations described above. Every item has a target.
- `osworld_g`: [MMInstruction/OSWorld-G](https://huggingface.co/datasets/MMInstruction/OSWorld-G) at revision `e387cfda6fbc69a98034decb2f6f52552883d3cc` (510 present-target rows, `mimo_bbox` xyxy pixels). The 54 `box_type: "refusal"` rows, the 40 polygon outlines, the refined instruction variant, and the official per-item bucket classification (`text_matching`, `element_recognition`, `layout_understanding`, `fine_grained_manipulation`, `refusal`) come from the official [xlang-ai/OSWorld-G](https://github.com/xlang-ai/OSWorld-G) repo, pinned to commit `daa6bd8e0e629f0917ad2984df930bf0bd967540`. Screenshots come from the parquet's embedded image column; the one screenshot missing there (`2su9HTmO8V.png`, used only by refusal rows) falls back to the pinned GitHub repo. 564 items load: 510 present, 54 absent.
- `venusbench_gd`: [inclusionAI/VenusBench-GD](https://huggingface.co/datasets/inclusionAI/VenusBench-GD) at revision `7e5714566f912203c9989b06ef4c08bdf913e3fa`, all six instruction files (`element`, `functional`, `reason`, `refusal`, `spatial`, `visual` grounding). 6165 items load: 5266 present, 899 absent (`refusal_grounding` rows carry no `bbox`). `bbox` is xyxy pixels, matching the authors' evaluator, which normalizes `bbox` by the image size and compares inclusively ([UI-Venus eval_single_benchmark.py, lines 241-258](https://github.com/inclusionAI/UI-Venus/blob/UI-Venus-2/models/grounding/eval_single_benchmark.py#L241-L258)); image size is not annotated and is read from the downloaded screenshot. The English `instruction` is used; `group` is the category, and `application`/`platform` come from `meta.json`.

### OSWorld-G protocol

The default OSWorld-G run reproduces the official protocol, so its numbers are comparable with published ones:

- Instructions: the original `benchmark/OSWorld-G.json` text, which is what the HF parquet carries (verified identical for all 510 present rows) and what the official evaluation example passes (`--annotation_path ../benchmark/OSWorld-G.json`, [evaluation/README.md line 41](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/evaluation/README.md#L41)). The paper's main results (Table 5 of [arXiv:2505.13227](https://arxiv.org/abs/2505.13227)) are on these instructions; the refined rephrasings appear only in its Figure 5 analysis. `--osworld-g-instructions refined` (`HARNESS_OSWORLD_G_INSTRUCTIONS`) swaps in `benchmark/OSWorld-G_refined.json` by id.
- Hit rule: the official [evaluation/eval.py lines 44-87](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/evaluation/eval.py#L44-L87) tests the click point against the annotation: bbox rows use an inclusive point-in-rectangle check (identical to the ScreenSpot-Pro rule, since Holo answers with a point rather than a box center), polygon rows use ray-casting point-in-polygon on the outline from the GitHub annotations. Records for polygon rows carry the outline in `polygon`. `--osworld-g-hit bbox` (`HARNESS_OSWORLD_G_HIT`) scores polygon rows by their bounding box instead (the parquet's `mimo_bbox`, the polygon envelope). The official script's refusal rule (a negative center point counts as abstaining) is replaced by the spec's absent-target rule described below.
- The summary records both choices as `osworld_g_instructions` and `osworld_g_hit`.

Refusal items follow [the answer and refusal specification](../docs/answer-format.md): an absent target is correct only when the answer is `{"not_found": true}`; any point is a wrong click. On present items a `not_found` answer is a miss and counts as a false refusal. Records for absent items carry `"target_present": false` and `"bbox_xyxy_pixels": null`; refusal answers carry `"not_found": true`.

`--prompt-mode` / `HARNESS_PROMPT_MODE` selects the prompt. `plain` is the original H Company grounding prompt with `GROUNDING_SCHEMA` and keeps every existing run identical. `refusal` swaps in `REFUSAL_SCHEMA` (the grounding schema or `{"not_found": true}`) and adds one line offering the refusal option; the vLLM constrained decoding schema follows the mode.

The summary and `rescore.py` report a `refusal` block: accuracy on present items, refusal accuracy on absent items, the false-refusal rate and count on present items, and unparseable counts (answers that are neither a valid point nor a refusal; they count as misses). The `SCREENSPOT_PRO`-style log line gains `refusal_accuracy=`, `false_refusal_rate=`, and `unparseable=` fields only when the run has absent items, refusals, or unparseable answers, so plain ScreenSpot-Pro output is unchanged. Group breakdowns use each benchmark's own groups: ScreenSpot-Pro `group`/`ui_type`, VenusBench-GD categories, and the OSWorld-G buckets (an item counts once per bucket it belongs to, matching the official multi-label classification).

Loader downloads at runtime go to `.cache/` under the working directory (`test.parquet`, the GitHub JSON files, and the VenusBench-GD instruction files); screenshots are fetched per item through `hf_hub_download` except OSWorld-G's, which are extracted from the parquet once.

## Output

The JSON summary records overall accuracy, accuracy by application group, text and icon accuracy, the `refusal` block (present accuracy, absent refusal accuracy, false-refusal rate, unparseable counts), correct and total counts, elapsed seconds, GPU name, engine, prompt mode, package versions, and run settings. The adjacent JSONL records each item, its raw answer, parsed Holo point, normalized prediction, ground-truth box, and hit result. Invalid or out-of-range JSON answers count as misses.

Run the CPU-only checks from this directory:

```bash
python3 -m pytest -q test_scoring.py test_benchmarks.py
```

## Outside baseline models

`baselines.py` holds prompt builders and answer parsers for these outside baseline models (Qwen3-VL, GUI-Owl-1.5, UI-Venus-1.5, GTA1, InfiGUI-G1). `HARNESS_MODEL` selects
the adapter by HF id; Holo and Deixis ids keep the default path above. Baseline runs need
`baselines.py` uploaded next to `eval_screenspot_pro.py`; without it the script silently runs the
default Holo path. Baseline runs use free-form decoding (no JSON schema) and do not combine with
`--zoom` or `--samples`. `subsets/dxb2-baseline.jsonl` (built by `build_subset.py`, seed 2027) is
the fixed 1,860-item DeixisBench test v2 subset for outside models, and `subset_score.py`
rescores any existing predictions JSONL on it without a GPU:

```bash
python3 subset_score.py /path/to/out.jsonl
```

For a partial run, `items` shows how many subset IDs have predictions. Missing predictions count as incorrect in overall accuracy. Per-task and per-language metrics cover only the predictions found: the subset contains IDs, not their task or language.

The loader tests in `test_benchmarks.py` download the pinned annotation files (under 200 MB, dominated by the 127 MB OSWorld-G parquet) into `.cache/` on first run and reuse them afterwards.

## Sources

- H Company, [Element localization](https://hub.hcompany.ai/models-api/element-localization.md), Python example lines 26-45, and [Core concepts](https://hub.hcompany.ai/models-api/build-an-agent/core-concepts.md), coordinate contract lines 58-65.
- H Company, [Holo-3.1-0.8B model page](https://huggingface.co/Hcompany/Holo-3.1-0.8B), Transformers usage example and model metadata.
- Holo-3.1's [preprocessor config](https://huggingface.co/Hcompany/Holo-3.1-0.8B/blob/main/preprocessor_config.json) and the [Transformers Qwen2VL image processor](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L96-L169) define the `longest_edge` pixel limit used by `--max-pixels`.
- ScreenSpot-Pro author dataset, [Hugging Face repo](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro), and [official evaluation code](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/main/eval_screenspot_pro.py#L138-L150).
- ScreenSpot-Pro paper, [arXiv:2504.07981](https://arxiv.org/abs/2504.07981), and [lmms-lab Parquet card](https://huggingface.co/datasets/lmms-lab/ScreenSpot-Pro/blob/main/README.md#L1-L37) for the 1,581-example published schema.
- The author evaluator reads `bbox`, `img_size`, `img_filename`, `id`, `group`, `platform`, `application`, and `ui_type` in [its evaluation loop](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/main/eval_screenspot_pro.py#L386-L410). The prompt instruction field is read in the author's [instruction helper](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/main/screenspot_instructions.py).
- OSWorld-G: [MMInstruction/OSWorld-G dataset card](https://huggingface.co/datasets/MMInstruction/OSWorld-G) (510 rows, no license stated in the card) and the official [xlang-ai/OSWorld-G repo](https://github.com/xlang-ai/OSWorld-G) (Apache 2.0 LICENSE; `benchmark/OSWorld-G.json` holds the original instructions and all 564 rows including the 54 refusal rows, `benchmark/OSWorld-G_refined.json` the refined instructions, `benchmark/classification_result.json` the bucket membership). The official [eval script](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/evaluation/eval.py#L44-L87) defines the hit rule (inclusive rectangle for bbox rows, ray-casting point-in-polygon for polygon rows, negative center point for refusal abstentions); this harness keeps the first two and maps refusal items to the spec's absent-target rule instead. Paper: [arXiv:2505.13227](https://arxiv.org/abs/2505.13227) (Table 5 reports the original-instruction results; Figure 5 compares original and refined).
- VenusBench-GD: [inclusionAI/VenusBench-GD dataset card](https://huggingface.co/datasets/inclusionAI/VenusBench-GD) (license: MIT; six instruction JSONs plus `meta.json`). Official evaluator: [UI-Venus eval_single_benchmark.py, lines 241-258](https://github.com/inclusionAI/UI-Venus/blob/UI-Venus-2/models/grounding/eval_single_benchmark.py#L241-L258) (bbox normalized by image size, inclusive comparison, negative-GT refusal items). Paper: [arXiv:2512.16501](https://arxiv.org/abs/2512.16501).
- vLLM structured outputs: the [vLLM 0.34 docs](https://docs.vllm.ai/en/v0.34.0/features/structured_outputs.html) set the default backend to `auto`, which tries xgrammar first ([sampling_params.py `_validate_structured_outputs`](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/sampling_params.py)); vLLM 0.34.0 pins `xgrammar == 0.2.8` ([requirements/common.txt](https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/common.txt)), whose schema converter parses `anyOf` members as full subschemas and supports `const` ([json_schema_converter.cc lines 814, 1455, 1532-1549](https://github.com/mlc-ai/xgrammar/blob/v0.2.8/cpp/json_schema_converter.cc)), so REFUSAL_SCHEMA's `anyOf` with a `const` member compiles on the default backend.

The default runtime requirement is `vllm>=0.34`; the Transformers fallback installs Transformers 5.26.0 and Flash Linear Attention 0.6.1. The summary records the installed vLLM version and whether `fla` and `causal_conv1d` can be imported. PyTorch stays at the Colab-provided CUDA build.

## Unverified

- The script has not run the model or called Colab. The lead must compare the full-run score with H Company's published 54.3 result.
- H Company's public example uses the Models API `structured_outputs` field. Transformers runs the same documented prompt and JSON schema locally, but does not apply that API-side constraint. Its effect on the published score has not been measured.
- The author's current `eval.yaml` describes 1,585 images, while the ScreenSpot-Pro paper and the `lmms-lab` Parquet card report 1,581 examples. Development did not download annotation files, so the pinned author revision's row count has not been checked here. The harness reports the number it loads.
- H Company's public material does not identify the `max_pixels` value used for the published 54.3 result. The script leaves the processor default unchanged unless `--max-pixels` is supplied.
- Colab package installation and model evaluation have not been exercised. The lead should confirm the pinned packages install and compare the full-run score with H Company's published result.
- The sampled mode has not run against vLLM. That `n=k` returns `k` schema-valid answers per item on the Colab vLLM build, and its runtime cost against the greedy run, are unverified.
- The OSWorld-G and VenusBench-GD loaders are tested against the pinned files on CPU, but no model has scored them. REFUSAL_SCHEMA's `anyOf` with a `const` member is verified to compile against the xgrammar 0.2.8 source that vLLM 0.34.0 pins (see Sources), but no live vLLM run has exercised it yet.
- H Company does not publish how its OSWorld-G numbers (0.8B 57.5, 4B 73.1 in the [Holo3.1 announcement table](https://hcompany.ai/blog/holo3.1)) were computed; the harness default follows the official xlang-ai evaluation script and paper, which is the comparable standard. Whether H Company's harness matches it (instruction file, polygon rule, refusal handling in the overall average) is unknown.
- OSWorld-G bucket membership follows the official `classification_result.json`, which disagrees with a plain GUI-types-to-buckets mapping on 3 items.
- Near-miss distances and `bbox_xyxy_pixels` use the bounding box (the polygon envelope for polygon rows, truncated to integers as for every benchmark); only the `correct` flag uses the polygon outline.
