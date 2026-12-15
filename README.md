<p align="center"><img src="assets/deixis-logo.svg" alt="Deixis" width="96"></p>

<h1 align="center">Deixis</h1>

<p align="center">Small multilingual vision-language models that point, box, drag and refuse on screens.</p>

<p align="center">
<a href="https://deixisai.com"><img src="https://img.shields.io/badge/Site-deixisai.com-1f3a5f" alt="Site"></a>
<a href="https://demo.deixisai.com"><img src="https://img.shields.io/badge/Demo-demo.deixisai.com-1f3a5f" alt="Demo"></a>
<a href="https://deixisai.com/research"><img src="https://img.shields.io/badge/Paper-ICAIIC%202027%20submission-555" alt="Paper"></a>
<a href="https://huggingface.co/eschatialabs/Deixis-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-Deixis-ff9d00" alt="Models"></a>
<a href="https://huggingface.co/datasets/eschatialabs/DeixisBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-DeixisBench-ff9d00" alt="Benchmark"></a>
<a href="#downloads"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.deixis.downloads&label=downloads&color=2ea44f" alt="Downloads across all platforms"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="License"></a>
<a href="https://github.com/EschatiaLabs/Deixis/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/EschatiaLabs/Deixis/ci.yml?branch=main&label=CI" alt="CI"></a>
<a href="https://scorecard.dev/viewer/?uri=github.com/EschatiaLabs/Deixis"><img src="https://api.scorecard.dev/projects/github.com/EschatiaLabs/Deixis/badge" alt="OpenSSF Scorecard"></a>
</p>

<p align="center"><img src="assets/deixis-4b-en-click.gif" width="560" alt="Deixis-4B clicks the UTF-8 encoding label in an English editor"><br><sub>Deixis-4B clicks the UTF-8 encoding label in an English editor.</sub></p>


Deixis is one of the strongest small open vision models for screen pointing: Deixis-4B boxes and drags better
than any open model we tested, including models up to 32B, and refuses absent targets with far fewer false
refusals than the one model that refuses more often. On a shared DeixisBench subset, Deixis-4B reaches 46.2% box
IoU50 and 37.0% drag accuracy, the highest of nine models, and refuses 70.6% of absent targets with 4.3% false
refusals; Qwen3-VL-4B refuses 73.9% with 34.2% false refusals ([comparison](#results)). Four larger models click more
accurately on that subset: Holo2-8B, UI-Venus-1.5-8B, UI-Venus-1.5-30B-A3B and GUI-Owl-1.5-32B.

Deixis is a complete open-source solution: weights, code and training recipe under Apache-2.0 and the benchmark under CC BY 4.0, small enough to run on one consumer GPU; the 0.8B model is built to run in the browser. Give it a screenshot and an instruction in English, Turkish, German,
Japanese, Korean or Chinese, and it answers with one JSON object on a 0 to 1,000 grid:

| Form | Instruction | Answer |
|---|---|---|
| Click | Tap on test_api.py | `{"x": 120, "y": 150}` |
| Box | Please draw a box around the Tests icon | `{"box": [6, 238, 28, 272]}` |
| Drag | Push the entry 'model_base.py' over to the space above '.gitignore' | `{"start": {"x": 120, "y": 410}, "end": {"x": 120, "y": 508}}` |
| Refusal | Go ahead and click src (the entry was hidden) | `{"not_found": true}` |

## Sponsors

Want to support us? For sponsorship inquiries: **[founders@eschatialabs.com](mailto:founders@eschatialabs.com?subject=Sponsorship%20inquiry%3A%20Deixis)**

We need your support to share this work with the world. We also accept GPU sponsorships.

<a href="mailto:founders@eschatialabs.com?subject=Sponsorship%20inquiry%3A%20Deixis"><img src="https://raw.githubusercontent.com/EschatiaLabs/.github/main/assets/sponsor/your-logo-en.svg" alt="Your logo here" width="240" height="80"></a>

## Models

| Model | Base | Use it for |
|---|---|---|
| [Deixis-0.8B](https://huggingface.co/eschatialabs/Deixis-0.8B) | Holo-3.1-0.8B | app screens on small hardware; `alpha-0.5` and `alpha-0.7` branches hold the blends |
| [Deixis-4B](https://huggingface.co/eschatialabs/Deixis-4B) | Holo-3.1-4B | app screens; `alpha-0.5` branch holds the blend |
| [Deixis-0.8B-Games](https://huggingface.co/eschatialabs/Deixis-0.8B-Games) | Deixis-0.8B/0.5 | board games plus app screens |
| [Deixis-4B-Games](https://huggingface.co/eschatialabs/Deixis-4B-Games) | Deixis-4B/0.5 | board games plus app screens |
| [Deixis-0.8B-GGUF](https://huggingface.co/eschatialabs/Deixis-0.8B-GGUF) | Deixis-0.8B | llama.cpp on CPUs and small devices, 512 MB to 1.5 GB |
| [Deixis-4B-GGUF](https://huggingface.co/eschatialabs/Deixis-4B-GGUF) | Deixis-4B | llama.cpp, 2.3 GB to 8.4 GB |

The alpha 1.0 models refuse most absent targets; the `alpha-0.5` blends refuse fewer present targets and suit a
general computer-use agent (paper, Section VII). Each model card has its full results and a quickstart.

### Downloads

Total downloads across every platform below: <img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.deixis.downloads&label=downloads&color=2ea44f" alt="Total downloads">.

| Platform | Downloads | Links |
|---|---|---|
| Hugging Face | <img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.deixis.byPlatform.huggingFace&label=downloads&color=ff9d00" alt="Hugging Face downloads"> | [Deixis collection](https://huggingface.co/collections/eschatialabs/deixis-6b179a00cb06ec3bde1181fc): [0.8B](https://huggingface.co/eschatialabs/Deixis-0.8B), [4B](https://huggingface.co/eschatialabs/Deixis-4B), [0.8B-Games](https://huggingface.co/eschatialabs/Deixis-0.8B-Games), [4B-Games](https://huggingface.co/eschatialabs/Deixis-4B-Games), [0.8B-GGUF](https://huggingface.co/eschatialabs/Deixis-0.8B-GGUF), [4B-GGUF](https://huggingface.co/eschatialabs/Deixis-4B-GGUF) |
| Community quantizations | <img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.deixis.byPlatform.community&label=downloads&color=ff9d00" alt="Community quantization downloads"> | GGUF and other builds that other people made: [Deixis-4B](https://huggingface.co/models?other=base_model:quantized:eschatialabs/Deixis-4B), [Deixis-0.8B](https://huggingface.co/models?other=base_model:quantized:eschatialabs/Deixis-0.8B) |
| Ollama | <img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.deixis.byPlatform.ollama&label=pulls&color=555" alt="Ollama pulls"> | [deixis-0.8b](https://ollama.com/mertkayacs/deixis-0.8b), [deixis-4b](https://ollama.com/mertkayacs/deixis-4b), [deixis-0.8b-games](https://ollama.com/mertkayacs/deixis-0.8b-games), [deixis-4b-games](https://ollama.com/mertkayacs/deixis-4b-games) |
| Docker Hub | <img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.deixis.byPlatform.dockerHub&label=pulls&color=1d63ed" alt="Docker Hub pulls"> | [mertkayacs/deixis-0.8b](https://hub.docker.com/r/mertkayacs/deixis-0.8b), [mertkayacs/deixis-4b](https://hub.docker.com/r/mertkayacs/deixis-4b) |
| ModelScope | <img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.deixis.byPlatform.modelScope&label=downloads&color=624aff" alt="ModelScope downloads"> | [Deixis-0.8B](https://www.modelscope.ai/models/mertkayaai/Deixis-0.8B), [Deixis-4B](https://www.modelscope.ai/models/mertkayaai/Deixis-4B), [Deixis-0.8B-GGUF](https://www.modelscope.ai/models/mertkayaai/Deixis-0.8B-GGUF), [Deixis-4B-GGUF](https://www.modelscope.ai/models/mertkayaai/Deixis-4B-GGUF) |
| Kaggle | <img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.deixis.byPlatform.kaggle&label=downloads&color=20beff" alt="Kaggle downloads"> | [DeixisBench dataset](https://www.kaggle.com/datasets/mertkayacs/deixisbench) |
| LM Studio | | [deixis-0.8b](https://lmstudio.ai/mertkayaai/deixis-0.8b), [deixis-4b](https://lmstudio.ai/mertkayaai/deixis-4b), [deixis-0.8b-games](https://lmstudio.ai/mertkayaai/deixis-0.8b-games), [deixis-4b-games](https://lmstudio.ai/mertkayaai/deixis-4b-games) |

<table><tr>
<td align="center" width="33%"><img src="assets/deixis-4b-en-box.gif" alt="Deixis-4B boxes the requested value in an English spreadsheet"><br><sub>Deixis-4B boxes the requested value in an English spreadsheet.</sub></td>
<td align="center" width="33%"><img src="assets/deixis-4b-en-drag.gif" alt="Deixis-4B drags the Budget tab onto the Income tab in an English spreadsheet"><br><sub>Deixis-4B drags the Budget tab onto the Income tab in an English spreadsheet.</sub></td>
<td align="center" width="33%"><img src="assets/deixis-4b-en-not-found.gif" alt="Deixis-4B returns not_found for a missing page in an English email view"><br><sub>Deixis-4B returns not_found for a missing page in an English email view.</sub></td>
</tr></table>


## Results

DeixisBench test v2, refusal prompt, percent (paper, Table I).

| Model | Click | Box IoU50 | Drag | Absent refused | Present refused |
|---|---|---|---|---|---|
| Holo-3.1-0.8B | 30.6 | 1.3 | 9.0 | 20.8 | 24.9 |
| **Deixis-0.8B** | **44.5** | **29.8** | **31.7** | **63.3** | **5.5** |
| Holo-3.1-4B | 49.3 | 13.7 | 12.7 | 6.7 | 1.5 |
| **Deixis-4B** | **55.3** | **46.0** | **37.0** | **70.6** | **5.1** |

Against seven outside models on a shared subset (600 click, 600 box, all 300 drag and all 360 absent items):

<p align="center"><img src="assets/fig_outside.png" alt="Click, box, drag and refusal scores of Deixis and seven outside models against parameter count" width="720"></p>

| Model | Params (B) | Box IoU50 | Drag | Refusal | False refusals | Click |
|---|---|---|---|---|---|---|
| **Deixis-4B** | 4 | **46.2** | **37.0** | **70.6** | **4.3** | **57.2** |
| Holo2-8B | 8 | 35.0 | 27.7 | 0.0 | 0.0 | 58.2 |
| UI-Venus-1.5-8B | 8 | 29.5 | 17.0 | 35.0 | 0.5 | 64.8 |
| **Deixis-0.8B** | 0.8 | **28.7** | **31.7** | **63.3** | **4.5** | **46.8** |
| UI-Venus-1.5-30B-A3B | 30 | 28.5 | 1.0 | 23.9 | 0.0 | 69.8 |
| Qwen3-VL-4B | 4 | 25.2 | 2.0 | 73.9 | 34.2 | 37.3 |
| InfiGUI-G1-7B | 7 | 2.2 | 15.0 | 0.3 | 0.0 | 51.3 |
| GUI-Owl-1.5-32B | 32 | 0.2 | 1.3 | 3.1 | 0.2 | 60.7 |
| GUI-Owl-1.5-8B | 8 | 0.0 | 0.0 | 0.0 | 0.0 | 56.0 |

Most outside models document no box or drag format, so their box, drag and refusal scores also reflect how they
follow our answer format. On ScreenSpot-Pro and OSWorld-G, Deixis-4B at alpha 1.0 scores below its base; the
model cards and the paper give those numbers.

<p align="center"><img src="assets/tasks.png" width="720" alt="Deixis against its Holo-3.1 base on click, box, refusal and drag"></p>

<p align="center"><img src="assets/languages.png" width="720" alt="Deixis against its Holo-3.1 base on click in six languages"></p>


## Install

```bash
git clone https://github.com/EschatiaLabs/Deixis.git
cd Deixis
python3 -m venv .venv && . .venv/bin/activate
pip install -r harness/requirements.txt
```

The evaluation harness installs its GPU runtime on first run: `vllm>=0.34` for the default vLLM engine, or
`transformers==5.26.0` and `flash-linear-attention==0.6.1` with `--engine transformers`. It needs a bf16 GPU
newer than the T4 (our runs used L4 and A100).

## Quickstart

Install `torch` and the transformers build the harness pins, then run:

```bash
pip install torch transformers==5.26.0 flash-linear-attention==0.6.1
```

```python
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from harness.eval_screenspot_pro import build_prompt

MODEL_ID = "eschatialabs/Deixis-0.8B"
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()

messages = [{"role": "user", "content": [
    {"type": "image", "url": "screenshot.png"},
    {"type": "text", "text": build_prompt("the Save button", prompt_mode="refusal", task="click")},
]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True,
    return_tensors="pt", enable_thinking=False,
).to(model.device)
output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
print(processor.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

Keep the prompt from `build_prompt` character for character: the models saw exactly that text in training.
The model cards show the vLLM path with schema-constrained decoding.

## Evaluate on DeixisBench

```bash
hf download eschatialabs/DeixisBench --repo-type dataset --local-dir DeixisBench
for task in click box drag; do
  python3 harness/eval_screenspot_pro.py --model eschatialabs/Deixis-4B \
    --items DeixisBench/test/items.jsonl --task "$task" --prompt-mode refusal \
    --out "runs/deixis-4b-$task"
done
```

The click run also scores the 360 absent-target items. Add `--subset DeixisBench/test/subset-outside.json` for
the 1,860-item subset of the outside-model table. For the games track, run the same command on
`DeixisBench/games/items.jsonl`; for the play items, run `--task click` on `DeixisBench/games/play.jsonl` and
score the output with `python3 bench/games/score_play.py --items DeixisBench/games/play.jsonl --pred <out.jsonl>`.

## Train

The training data is rebuilt from public sources and the screen generators; the packed training dataset itself
is not part of this release.

1. `data/` downloads, filters and deduplicates the public grounding sources listed in `data/sources.yaml`
   (each keeps its own license) and removes every image that also appears in an evaluation benchmark.
2. `bench/synth.py` renders the generated training screens (the four apps the test set does not use), and
   `bench/pack_hub.py` packs them next to the public sources.
3. `train/sft.py` trains the LoRA adapter; `train/export.py` merges it, with `--alpha` for the WiSE-FT blends.

The Deixis-0.8B run, with your own dataset and checkpoint repos:

```bash
python3 -m train.sft --data-repo <your-dataset-repo> --ckpt-repo <your-private-model-repo> \
  --mix train/mix.feat2.yaml --limit-per-source 20000 --sampling mix --prompt-mode refusal \
  --lora-rank 16 --lora-alpha 32 --lr 1e-4 --max-steps 1200
```

Deixis-4B adds `--model Hcompany/Holo-3.1-4B --revision 8c88265a5a159bfd1492db9243733dd2e6e04a6e --max-steps 800`.
The Games models start from the `alpha-0.5` blend with `--mix train/mix.games-sft.yaml` (800 steps at 0.8B,
600 at 4B).

## Repository map

| Path | What it holds |
|---|---|
| `bench/` | screen generator, DeixisBench item builder, scorer, and the games track (`bench/games/`) |
| `harness/` | evaluation harness for DeixisBench, ScreenSpot-Pro, OSWorld-G and VenusBench-GD |
| `train/` | SFT, merge and export, data mixes, GRPO code |
| `data/` | public-source adapters, filters, deduplication and benchmark decontamination |
| `teacher/` | teacher labeling and hard-example scoring with a Holo model |
| `builds/` | GGUF, MLX and ONNX export scripts and parity checks |
| `demo/` | the web demo and its Gradio model server |

## Contributing

Issues and pull requests are welcome, especially new languages, new screen generators for DeixisBench and reproduction reports. Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

New here? Pick an issue labelled [good first issue](https://github.com/EschatiaLabs/Deixis/labels/good%20first%20issue) or [help wanted](https://github.com/EschatiaLabs/Deixis/labels/help%20wanted).

To take an issue, comment `/claim` on it. The first claim gets it, you can hold two assigned issues at a time across all of our projects, and you have 48 hours to open a pull request (a draft is fine) before the issue goes back to the pool. Comment `/unclaim` if you can't finish it.

## Citation

```bibtex
@misc{kaya2026deixis,
  title        = {Deixis: Here, There, Nowhere. Small Multilingual Vision-Language Models That Point, Box, Drag, and Refuse},
  author       = {Kaya, Mert and Demirci, Berk},
  year         = {2026},
  note         = {Submitted to ICAIIC 2027},
  howpublished = {\url{https://github.com/EschatiaLabs/Deixis}}
}
```

## License

Apache-2.0 for the code and the weights (`LICENSE`). The DeixisBench benchmark is CC BY 4.0: the packed items and
screenshots on Hugging Face, and in this repo the benchmark instruction templates in `bench/templates/` and the
sample items in `bench/games/sample-items.jsonl` (`bench/templates/LICENSE`). The base models Holo-3.1-0.8B and Holo-3.1-4B are
Apache-2.0. Public training sources keep their own licenses (`data/sources.yaml`), the bundled Noto Sans CJK
fonts are under the SIL Open Font License (`bench/apps/fonts/LICENSE`), and the demo's third-party notices are in
`demo/licenses/`.

## Authors

- [Mert Kaya](https://mertkayacs.com), [Eschatia Labs](https://eschatialabs.com), lead researcher
- [Berk Demirci](https://demirciberk.com), TED University

**More from [Mert Kaya](https://mertkayacs.com/?utm_source=github&utm_medium=readme&utm_campaign=deixis-repo&utm_content=more-from) and [Eschatia Labs](https://eschatialabs.com/?utm_source=github&utm_medium=readme&utm_campaign=deixis-repo&utm_content=more-from):** [ReevesAgents](https://github.com/mertkayacs/reevesagents), [xdfdet](https://github.com/mertkayacs/xdfdet), [postkitty](https://github.com/mertkayacs/postkitty), [Ultra Mod](https://github.com/mertkayacs/ultramod), [JevAlt](https://github.com/mertkayacs/jevalt).

---

<sub>Like this project? [Become a sponsor](mailto:founders@eschatialabs.com?subject=Sponsorship%20inquiry%3A%20Deixis) and see your company or product here.</sub>
