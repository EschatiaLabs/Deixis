# Deixis data pipeline

This lane pins and normalizes the training sources listed in [`sources.yaml`](sources.yaml). The output record is:

```text
{id, source, image_ref, image_sha, image_wh, instruction, bbox_xyxy, point,
 drag_start, drag_end, action, app, platform, lang}
```

Exactly one of box, point, or drag geometry is required. Coordinates are image pixels. Source files keep their original license strings in `sources.yaml`.

Images are persisted in the output dataset: every unique image is re-encoded once to WebP quality 90 at original resolution and stored in image shards keyed by the sha256 of its decoded pixels (`image_sha`); records carry `image_sha` and `image_wh` (the real decoded size). Layout per source: `data/<source>/train-*.parquet` (records) and `data/<source>/images-*.parquet` (`image_sha`, `image` WebP bytes). `image_ref` is kept as source provenance only.

## Pipeline

`hf_job.py` runs these stages in order:

1. Download each source at its pinned revision and normalize up to 50,000 candidate records. Large sources stream: AndroidControl downloads one GCS TFRecord shard at a time (about 2.7 GB peak) and ScaleCUA one `data_YYYYMMDD` ubuntu tar group at a time (about 30 GB peak), deleting each shard or archive right after use. Every archive is deleted right after extraction. pHashes, pixel sha256 and WebP re-encodes run in an 8-process pool.

   Every source keeps at most 8 records per screenshot (`--max-records-per-image`). The cap counts by `image_sha`, the content hash of the stored image, so every raw key that points at the same image bytes shares one budget; it runs after dedupe and before the filters, across the whole source. An earlier cap keyed by `image_ref` runs inside normalization before the image work and only bounds what each raw key contributes. A screenshot over the cap keeps one record per element first: an element is a box, where boxes with IoU at least 0.8 count as one, or an equal point or drag, and a seeded random record of it stands for it. Once every element is kept, the other records of those elements fill the budget left. A screenshot at or under the cap keeps every record, and a screenshot that returns later in the stream spends only what is left of its budget. The sample of a screenshot depends on the seed and on that screenshot's records only. Unit selection values a screenshot at the lower of its `records_per_image` and the cap, so GroundCUA (62 records per screenshot) takes 8,125 units for the default limit instead of 1,049. The job report lists the record count of every source before and after each cap under `image_cap` (`image_ref`, `image_sha`), and the max and mean records per `image_sha` under `records_per_image`. A source whose max exceeds the cap gets no `_DONE` marker, so the next run reprocesses it.

   With a candidate limit (the default 50,000, or `--limit`), a source that declares `units` in `sources.yaml` downloads only what `limit x 1.3` candidates need: first the files its `file_patterns` match outside the units (README, index, split), then a seeded shuffle of its screenshot plus annotation units until their estimated record count reaches the target. GroundCUA pairs `data/<App>/<sha>.json` with `images/<App>/<sha>.png`; Hcompany/trajectories pairs `data/t/<id>.json` with `img/<id>/`; GUIOdyssey pairs `annotations/<episode>.json` with `screenshots/data_N/<episode>_<step>.png` in the OpenGVLab mirror and takes train episodes only. The chosen paths are listed in the job report under `sources.<name>.download`. Exact path lists go through `download_paths` (one `hf_hub_download` per file) instead of `snapshot_download`, whose pattern filter matches every repo file against every pattern and spent 177 s on 2,000 exact paths over GroundCUA's 102,355 files. Downloads use 16 workers, or 4 for a source with more than 2,000 files: HF caps resolver requests at 12,000 per 5 minutes and 16 threads over GroundCUA's 8,125 files exhausted it. A Hub 429 answer waits the Retry-After time (65 s without one) and retries up to 8 times. A source that still fails is logged `FAIL <name>` and the job moves on to the next source, exiting 1 at the end when any source failed; the failed source has no `_DONE` marker, so a rerun retries it. `hf_xet` 1.8.0 is a dependency of `huggingface-hub` 1.2.3 on x86_64 and arm64 and is used automatically for Xet-backed repos; the job sets `HF_XET_HIGH_PERFORMANCE=1` when it is installed. `HF_HUB_ENABLE_HF_TRANSFER` is deprecated and has no effect in this version.
2. Remove perceptual near-duplicates with pHash distance at most 4: one image per near-duplicate group across sources, and within a source repeated annotations of one image stay while near-duplicate images are dropped.
3. Reject malformed geometry, reject boxes larger than 5 percent of the screen, drop bad instructions (empty text, click instructions over 300 characters, repeated-word glitches such as "this This", leftover template markers), and cap each source at 50,000 records. Drop counts per source and reason land in the job report's `filter` section.
4. Compute benchmark pHashes and remove matching training images. The job fails closed if any benchmark set is absent or empty, and if a benchmark parquet yields zero image hashes (GUI-Perturbed hashes its `screenshot` column). The hashes are cached in the dataset repo as `meta/benchmark_hashes.json` (benchmark names, revisions, hash algorithm and parameters, and the hashes): later runs load that file and skip the benchmark downloads when every benchmark name and revision in `sources.yaml` matches, and rebuild and re-upload otherwise. `--rebuild-benchmark-hashes` forces a rebuild.
5. Write Zstandard-compressed record and image shards per source, print the stored size per source, and upload each source to `data/<source>/` in the Hub dataset repository as soon as it finishes, followed by a `_DONE` marker. A rerun skips every source whose marker exists, so a crash keeps finished sources.

The CPU pipeline does not run OmniParser or model-based alignment checks. `filter.run_gpu_filters` is the explicit entry point for that later GPU stage.

AndroidControl has no official Hub repository. Its manifest entry records the official GCS source (`gs://gresearch/android_control`, 20 GZIP TFRecord shards plus split files) with its HTTPS download method, and the downloader fetches the shards directly. The adapter decodes the TFRecord episodes itself. Unofficial Hub mirrors (the most downloaded is `smolagents/android-control`) were checked on 2026-12-05 and rejected: derivative conversions with no license stated. AndroidControl-Curated stays on the Hub at `batwBMW/AndroidControl_Curated`, the official repository of its paper.

Hcompany/trajectories contributes only its GUI benchmarks (OSWorld, OSWorld 2, AndroidWorld), verified per benchmark against `data/index.json` and one trajectory each: AutomationBench (REST API calls), PinchBench (terminal and file tools) and Agents' Last Exam (shell and file tools, no GUI actions) are dropped. Image sizes come from the real image files, never a default.

## Tests

From the repository root:

```bash
uv venv --python 3.12 data/.venv && uv pip install --python data/.venv/bin/python -r data/requirements.txt && data/.venv/bin/python -m pytest -q data/tests
```

`test_modal_job.py` checks the Modal wrapper's function settings and is skipped unless the `modal` client is installed (`uv pip install --python data/.venv/bin/python modal==1.7.0`).

The live adapter test parses one small real record from every pinned source and checks that each source's real image path resolves (GUI-Odyssey screenshot URL, ScaleCUA archive bytes, Hcompany trajectory image decoded for the true size), so a source that would silently yield zero records fails the suite. On the first run it stores each sample under `data/.cache/samples/` (gitignored, a few MB total, well under the 200 MB cap); later runs read the cache. The AndroidControl sample streams only the first TFRecord episode from the official GCS shard and closes the response after that record.

Verify every available source revision against the Hub API and the GCS bucket listing:

```bash
data/.venv/bin/python -m data.verify_sources
```

## Colab commands

The job runs on Colab CPU runtimes through `tools/colab-job.sh` (owned by the lead), which uploads this worktree and runs one quoted shell command on the runtime. Modal is blocked by its spend limit, so `data/modal_job.py` is kept but unused. HF Jobs is not used because it needs a prepaid credit balance (both the user and the eschatialabs namespace get "402 Payment Required"). Run from the repository root.

Smoke run on one source with a small record cap. Limited runs upload real shards but no `_DONE` marker, so the full run later reprocesses and overwrites them:

```bash
COLAB_WRAPPER=<wrapper> tools/colab-job.sh <session> ~/projects/deixis-data <outdir> '(apt-get -qq update && apt-get -qq install -y p7zip-full) >/dev/null 2>&1; python -m pip install -q -r data/requirements.txt && python -m data.hf_job --repo-id eschatialabs/deixis-data-v1 --only groundcua --limit 500 --work-dir /content/work'
```

Full run:

```bash
COLAB_WRAPPER=<wrapper> tools/colab-job.sh <session> ~/projects/deixis-data <outdir> '(apt-get -qq update && apt-get -qq install -y p7zip-full) >/dev/null 2>&1; python -m pip install -q -r data/requirements.txt && python -m data.hf_job --repo-id eschatialabs/deixis-data-v1 --candidate-limit 50000 --work-dir /content/work'
```

The first run uploads the benchmark hash cache to `meta/benchmark_hashes.json`; every later run skips the 20,000+ benchmark file downloads unless a benchmark revision changed or `--rebuild-benchmark-hashes` is passed.

`--only <source>` restricts the run to one source; `--limit <n>` caps records per source; `--max-records-per-image <n>` caps records per screenshot (default 8). `--only` and `--limit` combine for smoke runs. The command does not create the output dataset repository.

## Negatives

`negatives.py` builds the records that teach NOT_FOUND from finished sources, the ones with a `_DONE` marker. It uses records with a box only and writes `data/negatives/` in the layout of a source, with two more columns: `negative_kind` (`erased` or `swapped`) and `source_record_id`. A negative carries no geometry and its answer is `{"not_found": true}` (train/format.py). Its `source` is `negatives`. `source_record_id` is the erased record, or for swapped the record the instruction comes from; the screenshot is `image_sha` and `image_ref`.

- erased: the box is painted out of the screenshot with the per-channel median colour of a 6 px ring around it, then a Gaussian blur of radius 3 px inside the box edge. The instruction stays. Boxes over 5 percent of the screen and boxes that touch a pixel of the image border are skipped, and so are records whose instruction text another record of the same screenshot gives to a different element.
- swapped: the instruction of a record from another screenshot of the same source is shown on a screenshot where no record has that text. The check is an exact text match on the records the dataset keeps for that screenshot, at most 8. Each pair of screenshot and instruction text is used once.

`--per-source N` takes N records per source, half per kind, as a seeded sample (`--seed`). `--samples N` writes N sample images per source to `--sample-dir` (default `.cache/negatives`), a seeded pick with half per kind. An erased sample shows the screenshot around the box with the box outlined, next to the same crop erased. A swapped sample shows the screenshot with every box the dataset has for it outlined. `samples.json` lists the samples with their instructions.

A `_DONE` marker in `data/negatives/` on the Hub, or in the work dir with `--no-upload`, makes the job skip. To rebuild, delete `data/negatives/` on the Hub first. `report.json` sits in the same folder with the skip counts and the records written per source.

```bash
COLAB_WRAPPER=<wrapper> tools/colab-job.sh <session> <worktree> <outdir> 'python -m pip install -q -r data/requirements.txt && python -m data.negatives --repo-id eschatialabs/deixis-data-v1 --sources os_atlas,jedi,aria_ui,agentnet --per-source 5000 --seed 0 --samples 8 --work-dir /content/work'
```