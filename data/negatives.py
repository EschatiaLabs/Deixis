"""Negatives that teach NOT_FOUND, built from the finished sources of the dataset repo.

Two kinds, both answered with {"not_found": true} by train/format.py:

- erased: the box of a record is painted out of its screenshot, with the median colour
  of a 6 px ring around the box and a light blur inside the box edge; the instruction
  stays. Boxes over 5 percent of the screen and boxes touching the image border are
  skipped, and so are records whose instruction text also names another element of the
  same screenshot.
- swapped: the instruction of a record from another screenshot of the same source is
  shown on a screenshot where no record carries that text.

Output under <work-dir>/output/negatives/: train-*.parquet with the source schema plus
negative_kind and source_record_id, images-*.parquet, report.json and _DONE. The same
folder is uploaded to data/negatives/.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import multiprocessing
import random
import shutil
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from PIL import Image, ImageDraw, ImageFilter

from .downloader import download_paths
from .filter import box_too_large
from .hf_job import SCHEMA, SourceWriter
from .image_cap import NEAR_DUPLICATE_IOU, iou
from .normalizer import encode_stored_image

NEGATIVES = "negatives"
ERASED = "erased"
SWAPPED = "swapped"
NEGATIVE_SCHEMA = pa.schema(list(SCHEMA) + [("negative_kind", pa.string()), ("source_record_id", pa.string())])

RING = 6  # px around the box that give the fill colour
BLUR_RADIUS = 3  # px, inside the box edge
BLUR_PAD = 12  # px of context around the box that the blur reads
WORKERS = 8
IMAGE_BATCH = 64
SAMPLES = 8
SAMPLE_DIR = ".cache/negatives"


def box_pixels(box: list[float]) -> tuple[int, int, int, int]:
    """Every pixel the float box touches, as a half-open (left, top, right, bottom)."""
    x0, y0, x1, y1 = (float(value) for value in box)
    return math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)


def touches_border(box: list[float], image_wh: list[int]) -> bool:
    left, top, right, bottom = box_pixels(box)
    return left <= 0 or top <= 0 or right >= image_wh[0] or bottom >= image_wh[1]


def ring_median(image: Image.Image, inner: tuple[int, int, int, int]) -> tuple[int, int, int]:
    """Per-channel median colour of the RING px band around the inner box."""
    left, top, right, bottom = inner
    x0, y0 = max(0, left - RING), max(0, top - RING)
    x1, y1 = min(image.width, right + RING), min(image.height, bottom + RING)
    strips = ((x0, y0, x1, top), (x0, bottom, x1, y1), (x0, top, left, bottom), (right, top, x1, bottom))
    return tuple(round(statistics.median(b"".join(image.crop(s).tobytes()[c::3] for s in strips))) for c in range(3))


def erase_box(image: Image.Image, box: list[float]) -> Image.Image:
    """Paint the box out of the RGB image, in place: flat fill, then a light blur inside the box edge."""
    left, top, right, bottom = box_pixels(box)
    image.paste(ring_median(image, (left, top, right, bottom)), (left, top, right, bottom))
    x0, y0 = max(0, left - BLUR_PAD), max(0, top - BLUR_PAD)
    x1, y1 = min(image.width, right + BLUR_PAD), min(image.height, bottom + BLUR_PAD)
    blurred = image.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    image.paste(blurred.crop((left - x0, top - y0, right - x0, bottom - y0)), (left, top))
    return image


def erase_boxes(payload: tuple[bytes, list[list[float]]]) -> list[tuple[str, bytes]]:
    """Pool worker: one stored image (sha, webp) per box, each erased from a fresh copy."""
    with Image.open(io.BytesIO(payload[0])) as source:
        image = source.convert("RGB")
    return [encode_stored_image(erase_box(image.copy(), box)) for box in payload[1]]


def shared_instruction(record: dict[str, Any], screen: list[dict[str, Any]]) -> bool:
    """True when another record of the screenshot carries the same instruction for a different element."""
    return any(
        other is not record
        and other["instruction"] == record["instruction"]
        and (not other["bbox_xyxy"] or iou(record["bbox_xyxy"], other["bbox_xyxy"]) < NEAR_DUPLICATE_IOU)
        for other in screen
    )


def erase_skip_reason(record: dict[str, Any], screen: list[dict[str, Any]]) -> str | None:
    """Why the record keeps its screenshot: large box, box at the border, or a shared instruction."""
    if box_too_large(record):
        return "large_box"
    if touches_border(record["bbox_xyxy"], record["image_wh"]):
        return "border_box"
    if shared_instruction(record, screen):
        return "shared_instruction"
    return None


def select_negatives(
    records: list[dict[str, Any]], per_source: int, seed: int, source: str
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], Counter[str]]:
    """Seeded sample of erased and swapped tasks, half of per_source each, plus the skip counts.

    A task is {"kind", "record", "box"} for erased and {"kind", "record", "donor"} for
    swapped, where record is the screenshot's record and donor the record the
    instruction comes from. The sample of a source depends on the seed and its own
    records only.
    """
    screens: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        screens[record["image_sha"]].append(record)
    boxes = sorted((record for record in records if record["bbox_xyxy"]), key=lambda record: record["id"])
    stats: Counter[str] = Counter(no_box=len(records) - len(boxes))

    erased = []
    for record in boxes:
        reason = erase_skip_reason(record, screens[record["image_sha"]])
        if reason:
            stats[reason] += 1
        else:
            erased.append({"kind": ERASED, "record": record, "box": record["bbox_xyxy"]})
    rng = random.Random(f"{seed}:{source}:{ERASED}")
    tasks = rng.sample(erased, min((per_source + 1) // 2, len(erased)))

    swapped = []
    used: set[tuple[str, str]] = set()
    rng = random.Random(f"{seed}:{source}:{SWAPPED}")
    for record in rng.sample(boxes, min(per_source // 2, len(boxes))):
        texts = {other["instruction"] for other in screens[record["image_sha"]]}
        donors = [
            donor
            for donor in boxes
            if donor["image_sha"] != record["image_sha"]
            and donor["instruction"] not in texts
            and (record["image_sha"], donor["instruction"]) not in used
        ]
        if not donors:
            stats["no_donor"] += 1
            continue
        donor = rng.choice(donors)
        used.add((record["image_sha"], donor["instruction"]))
        swapped.append({"kind": SWAPPED, "record": record, "donor": donor})
    return tasks + swapped, screens, stats


def negative_record(task: dict[str, Any], image_sha: str, webp: bytes) -> dict[str, Any]:
    """A record without geometry, so train/format.py answers it with not_found.

    source_record_id is the erased record, or for swapped the record the instruction
    comes from; the screenshot is image_sha and image_ref.
    """
    record = task["record"]
    origin = task.get("donor") or record
    identity = [NEGATIVES, task["kind"], record["id"]]
    if origin is not record:
        identity.append(origin["id"])
    return {
        "id": hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
        "source": NEGATIVES,
        "image_ref": record["image_ref"],
        "image_sha": image_sha,
        "image_wh": record["image_wh"],
        "instruction": origin["instruction"],
        "bbox_xyxy": None,
        "point": None,
        "drag_start": None,
        "drag_end": None,
        "action": origin["action"],
        "app": record["app"],
        "platform": record["platform"],
        "lang": origin["lang"],
        "negative_kind": task["kind"],
        "source_record_id": origin["id"],
        "_image_webp": webp,
    }


def crop_around(image: Image.Image, box: list[float]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """The image cropped to the box plus a margin, and the box in crop coordinates."""
    left, top, right, bottom = box_pixels(box)
    margin = max(24, max(right - left, bottom - top) // 2)
    window = (
        max(0, left - margin),
        max(0, top - margin),
        min(image.width, right + margin),
        min(image.height, bottom + margin),
    )
    return image.crop(window), (left - window[0], top - window[1], right - window[0], bottom - window[1])


def erased_sample(original: bytes, erased: bytes, box: list[float]) -> Image.Image:
    """Left: the screenshot around the box, box outlined. Right: the same crop erased."""
    with Image.open(io.BytesIO(original)) as image:
        before, outline = crop_around(image.convert("RGB"), box)
    with Image.open(io.BytesIO(erased)) as image:
        after, _ = crop_around(image.convert("RGB"), box)
    ImageDraw.Draw(before).rectangle(outline, outline=(255, 0, 0), width=2)
    factor = max(1, min(4, 320 // max(1, before.width)))
    if factor > 1:
        size = (before.width * factor, before.height * factor)
        before, after = before.resize(size, Image.Resampling.LANCZOS), after.resize(size, Image.Resampling.LANCZOS)
    sample = Image.new("RGB", (before.width * 2 + 8, before.height), (255, 0, 255))
    sample.paste(before, (0, 0))
    sample.paste(after, (before.width + 8, 0))
    return sample


def swapped_sample(webp: bytes, boxes: list[list[float]]) -> Image.Image:
    """The screenshot at most 1280 px wide, every box the dataset knows on it outlined."""
    with Image.open(io.BytesIO(webp)) as image:
        screen = image.convert("RGB")
    draw = ImageDraw.Draw(screen)
    for box in boxes:
        left, top, right, bottom = box_pixels(box)
        draw.rectangle(
            (max(0, left), max(0, top), min(screen.width - 1, right - 1), min(screen.height - 1, bottom - 1)),
            outline=(255, 0, 0),
            width=max(2, screen.width // 400),
        )
    if screen.width > 1280:
        height = round(screen.height * 1280 / screen.width)
        screen = screen.resize((1280, height), Image.Resampling.LANCZOS)
    return screen


def mark_samples(tasks: list[dict[str, Any]], samples: int, seed: int, source: str) -> None:
    """Flag the tasks whose negative is written as a sample image: a seeded pick, half per kind."""
    rng = random.Random(f"{seed}:{source}:samples")
    for kind, quota in ((ERASED, (samples + 1) // 2), (SWAPPED, samples // 2)):
        of_kind = [task for task in tasks if task["kind"] == kind]
        for task in rng.sample(of_kind, min(quota, len(of_kind))):
            task["sample"] = True


class Sampler:
    """Writes the flagged sample images for viewing, plus samples.json."""

    def __init__(self, directory: Path | None) -> None:
        self.directory = directory
        self.entries: list[dict[str, Any]] = []
        if directory:
            directory.mkdir(parents=True, exist_ok=True)

    def add(self, source: str, task: dict[str, Any], make: Callable[[], Image.Image], **details: Any) -> None:
        """Write the sample of a flagged task; make builds the image only for those."""
        if not task.get("sample"):
            return
        kind = task["kind"]
        name = f"{len(self.entries):02d}_{source}_{kind}_{task['record']['id'][:10]}.png"
        make().save(self.directory / name)
        self.entries.append(
            {
                "file": name,
                "kind": kind,
                "source": source,
                "screen_record_id": task["record"]["id"],
                "instruction": (task.get("donor") or task["record"])["instruction"],
                **details,
            }
        )

    def write_index(self) -> None:
        if self.directory:
            (self.directory / "samples.json").write_text(json.dumps(self.entries, indent=2))


def fetch_source(repo_id: str, source: str, cache_dir: Path) -> tuple[list[Path], list[Path], str]:
    """Download a finished source's shards; returns record paths, image paths and the dataset revision."""
    api = HfApi()
    revision = api.dataset_info(repo_id).sha
    prefix = f"data/{source}/"
    files = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
    if prefix + "_DONE" not in files:
        raise RuntimeError(f"{source} is not finished: {prefix}_DONE is missing in {repo_id}")
    wanted = sorted(name for name in files if name.startswith(prefix) and name.endswith(".parquet"))
    download_paths(repo_id, revision, wanted, cache_dir / source)
    local = [cache_dir / source / name for name in wanted]
    return (
        [path for path in local if path.name.startswith("train-")],
        [path for path in local if path.name.startswith("images-")],
        revision,
    )


def write_negatives(
    tasks: list[dict[str, Any]],
    screens: dict[str, list[dict[str, Any]]],
    image_paths: list[Path],
    source: str,
    writer: SourceWriter,
    sampler: Sampler,
    workers: int = WORKERS,
) -> Counter[str]:
    """Write one source's negatives: a streaming pass over its image shards, erasing in a pool."""
    pending: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {ERASED: [], SWAPPED: []})
    for task in tasks:
        pending[task["record"]["image_sha"]][task["kind"]].append(task)
    produced: Counter[str] = Counter()
    executor = (
        ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        if workers > 1
        else None
    )
    erase = executor.map if executor else map
    try:
        for path in image_paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=IMAGE_BATCH, columns=["image_sha", "image"]):
                hits = [
                    (sha, webp)
                    for sha, webp in zip(batch.column("image_sha").to_pylist(), batch.column("image").to_pylist())
                    if sha in pending
                ]
                if not hits:
                    continue
                # Only screenshots with an erased task go through the pool; the
                # results come back in payload order.
                payloads = [(webp, [task["box"] for task in pending[sha][ERASED]]) for sha, webp in hits if pending[sha][ERASED]]
                results = iter(erase(erase_boxes, payloads))
                for sha, webp in hits:
                    group = pending.pop(sha)
                    erased = next(results) if group[ERASED] else ()
                    for task, (image_sha, image) in zip(group[ERASED], erased):
                        writer.add(negative_record(task, image_sha, image))
                        sampler.add(source, task, lambda webp=webp, image=image, task=task: erased_sample(webp, image, task["box"]), bbox_xyxy=task["box"])
                    boxes = [record["bbox_xyxy"] for record in screens[sha] if record["bbox_xyxy"]]
                    for task in group[SWAPPED]:
                        writer.add(negative_record(task, sha, webp))
                        sampler.add(source, task, lambda webp=webp, boxes=boxes: swapped_sample(webp, boxes), screen_boxes=boxes)
                    produced[ERASED] += len(group[ERASED])
                    produced[SWAPPED] += len(group[SWAPPED])
    finally:
        if executor:
            executor.shutdown()
    # Screenshots that no image shard holds; their tasks are not written.
    produced["missing_images"] = sum(len(group[ERASED]) + len(group[SWAPPED]) for group in pending.values())
    return produced


def run(
    repo_id: str,
    sources: list[str],
    per_source: int,
    work_dir: Path,
    upload: bool = False,
    seed: int = 0,
    shard_size: int = 10_000,
    samples: int = SAMPLES,
    sample_dir: Path | None = Path(SAMPLE_DIR),
    workers: int = WORKERS,
    fetch: Callable[[str, str, Path], tuple[list[Path], list[Path], str]] = fetch_source,
) -> dict[str, Any]:
    output = work_dir / "output" / NEGATIVES
    remote: set[str] = set()
    api = HfApi() if upload else None
    if api:
        api.repo_info(repo_id=repo_id, repo_type="dataset")
        remote = set(api.list_repo_files(repo_id, repo_type="dataset"))
    marker = f"data/{NEGATIVES}/_DONE"
    if marker in remote:
        print(f"SKIP {NEGATIVES}: {marker} already in {repo_id}")
        return {}
    if (output / "_DONE").exists():
        print(f"SKIP {NEGATIVES}: {output / '_DONE'} exists")
        return {}
    if output.exists():
        shutil.rmtree(output)

    sampler = Sampler(sample_dir if samples > 0 and sample_dir is not None else None)
    writer = SourceWriter(output, shard_size, schema=NEGATIVE_SCHEMA)
    report: dict[str, Any] = {"repo_id": repo_id, "seed": seed, "per_source": per_source, "sources": {}}
    for source in sources:
        record_paths, image_paths, revision = fetch(repo_id, source, work_dir / "dataset")
        records = [row for path in record_paths for row in pq.read_table(path).to_pylist()]
        tasks, screens, stats = select_negatives(records, per_source, seed, source)
        mark_samples(tasks, samples, seed, source)
        produced = write_negatives(tasks, screens, image_paths, source, writer, sampler, workers)
        report["sources"][source] = {
            "dataset_revision": revision,
            "records": len(records),
            "unique_images": len(screens),
            **dict(stats),
            "erased": produced[ERASED],
            "swapped": produced[SWAPPED],
            "missing_images": produced["missing_images"],
        }
        print(
            f"{source}: records={len(records)} erased={produced[ERASED]} swapped={produced[SWAPPED]} "
            f"skipped={dict(stats)} missing_images={produced['missing_images']}",
            flush=True,
        )
        shutil.rmtree(work_dir / "dataset" / source, ignore_errors=True)

    paths = writer.close()
    stored = writer.stored_bytes()
    report.update(
        records=writer.records,
        unique_images=len(writer.seen_images),
        stored_bytes=stored,
        stored_gb=round(stored / 1e9, 3),
        shards=[str(path) for path in paths],
    )
    sampler.write_index()
    (output / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (output / "_DONE").write_text("done\n")
    print(
        f"{NEGATIVES}: records={writer.records} unique_images={len(writer.seen_images)} stored={stored / 1e9:.3f} GB"
    )
    if api:
        api.upload_folder(
            folder_path=output,
            path_in_repo=f"data/{NEGATIVES}",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="add negatives shards",
        )
        shutil.rmtree(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--sources", required=True, help="comma-separated finished sources (data/<source>/_DONE)")
    parser.add_argument("--per-source", type=int, default=5_000, help="negatives per source, half erased and half swapped")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/deixis-negatives"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=10_000)
    parser.add_argument(
        "--samples", type=int, default=SAMPLES, help="sample images per source to view, half erased and half swapped"
    )
    parser.add_argument("--sample-dir", type=Path, default=Path(SAMPLE_DIR))
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.repo_id,
                [source.strip() for source in args.sources.split(",") if source.strip()],
                args.per_source,
                args.work_dir,
                not args.no_upload,
                args.seed,
                args.shard_size,
                args.samples,
                args.sample_dir,
            ),
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
