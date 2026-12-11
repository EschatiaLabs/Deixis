"""Data access for stage A SFT.

Reads the private HF dataset (default eschatialabs/deixis-data-v1):
  data/<source>/train-*.parquet   record shards (schema in deixis-data hf_job.py)
  data/<source>/images-*.parquet  image_sha -> WebP bytes

Record coordinates are image pixels; image_wh is the decoded [width, height].
The negatives source (data/negatives.py) adds negative_kind: those records have
no geometry and are answered with {"not_found": true}.
"""

from __future__ import annotations

import hashlib
import io
import random
from collections import deque
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from .format import build_example, is_negative, rendered_length

RECORD_COLUMNS = (
    "id",
    "source",
    "image_sha",
    "image_wh",
    "instruction",
    "bbox_xyxy",
    "point",
    "drag_start",
    "drag_end",
    "action",
    "app",
    "platform",
    "lang",
)


def load_mix(path: str | Path) -> dict[str, float]:
    """Data mix weights per source from a YAML mapping."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("the mix YAML must map source names to positive weights")
    mix = {}
    for source, weight in data.items():
        value = float(weight)
        if value < 0:
            raise ValueError(f"negative weight for {source}")
        if value > 0:
            mix[str(source)] = value
    if not mix:
        raise ValueError("the mix YAML needs at least one positive weight")
    return mix


def shard_files(api: HfApi, repo_id: str, source: str) -> tuple[list[str], list[str]]:
    prefix = f"data/{source}/"
    files = api.list_repo_files(repo_id, repo_type="dataset")
    records = sorted(f for f in files if f.startswith(prefix) and f.rsplit("/", 1)[-1].startswith("train-"))
    images = sorted(f for f in files if f.startswith(prefix) and f.rsplit("/", 1)[-1].startswith("images-"))
    if not records:
        raise RuntimeError(f"no record shards for {source} in {repo_id}")
    if not images:
        raise RuntimeError(f"no image shards for {source} in {repo_id}")
    return records, images


def label_shard_files(api: HfApi, repo_id: str, tag: str, source: str) -> list[str]:
    """Teacher label parts of one source: labels/<tag>/<source>/part-*.parquet."""
    prefix = f"labels/{tag}/{source}/"
    files = api.list_repo_files(repo_id, repo_type="dataset")
    return sorted(
        f
        for f in files
        if f.startswith(prefix) and f.endswith(".parquet") and f.rsplit("/", 1)[-1].startswith("part-")
    )


def download_files(repo_id: str, files: Iterable[str], cache_dir: Path) -> list[Path]:
    return [
        Path(hf_hub_download(repo_id, filename=name, repo_type="dataset", cache_dir=str(cache_dir)))
        for name in files
    ]


class ImageStore:
    """WebP bytes keyed by image_sha, cached one shard at a time per process.

    Record and image shards are written in the same pass, so reads that follow
    the record order stay on one image shard most of the time. Random access
    reloads shards; that cost is accepted for stage A and noted in NOTES.md.
    """

    def __init__(self, image_paths: list[Path]) -> None:
        self._paths = list(image_paths)
        self._index: dict[str, int] | None = None
        self._loaded_shard = -1
        self._images: dict[str, bytes] = {}

    def _build_index(self) -> None:
        self._index = {}
        for position, path in enumerate(self._paths):
            shas = pq.read_table(path, columns=["image_sha"]).column("image_sha").to_pylist()
            for sha in shas:
                self._index[sha] = position

    def get(self, sha: str) -> bytes:
        if self._index is None:
            self._build_index()
        position = self._index.get(sha)
        if position is None:
            raise KeyError(f"image {sha} is not in the store")
        if position != self._loaded_shard:
            table = pq.read_table(self._paths[position])
            self._images = dict(
                zip(table.column("image_sha").to_pylist(), table.column("image").to_pylist())
            )
            self._loaded_shard = position
        return self._images[sha]


def iter_records(record_paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in record_paths:
        # Only data/negatives shards carry negative_kind.
        columns = list(RECORD_COLUMNS)
        if "negative_kind" in pq.read_schema(path).names:
            columns.append("negative_kind")
        for record in pq.read_table(path, columns=columns).to_pylist():
            record.setdefault("negative_kind", None)
            yield record


def filter_langs(records: Iterable[dict[str, Any]], langs: Iterable[str]) -> list[dict[str, Any]]:
    """Keep records whose lang is one of langs, case-insensitively.

    Records with no lang (None or empty) count as "en". An empty langs set
    keeps every record.
    """
    allowed = {code.strip().lower() for code in langs if code.strip()}
    if not allowed:
        return list(records)
    kept = []
    for record in records:
        lang = (record.get("lang") or "").strip().lower() or "en"
        if lang in allowed:
            kept.append(record)
    return kept


def has_target(record: dict[str, Any]) -> bool:
    """True for every record with an SFT answer: a box, a point, a drag pair,
    or a negative (not_found)."""
    return (
        is_negative(record)
        or bool(record.get("bbox_xyxy"))
        or bool(record.get("point"))
        or (bool(record.get("drag_start")) and bool(record.get("drag_end")))
    )


def drop_overlength(
    records_by_source: dict[str, list[dict[str, Any]]],
    processor: Any,
    max_length: int,
    prompt_mode: str = "plain",
) -> dict[str, list[dict[str, Any]]]:
    """Drop records whose rendered sample exceeds max_length tokens.

    Full-resolution screenshots can carry over 10k image tokens; TRL's only
    length handling truncates input_ids while the image features stay intact,
    which crashes the forward pass. Dropping before training keeps every
    surviving sample intact. Logs the count and share dropped per source.
    Targetless records pass through; split_records drops them later.
    """
    kept_by_source = {}
    for source, records in records_by_source.items():
        kept = []
        dropped = 0
        for record in records:
            if has_target(record) and rendered_length(processor, record, prompt_mode) > max_length:
                dropped += 1
                continue
            kept.append(record)
        share = dropped / len(records) if records else 0.0
        print(
            f"DATA {source}: dropped {dropped}/{len(records)} over-length samples "
            f"({share:.1%}) over max_length={max_length}",
            flush=True,
        )
        kept_by_source[source] = kept
    return kept_by_source


def _bucket(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % 10_000


def _app_held_out(source: str, app: str, seed: int, heldout_frac: float) -> bool:
    return _bucket(f"{seed}:{source}:{app}") < heldout_frac * 10_000


def split_records(
    records_by_source: dict[str, list[dict[str, Any]]],
    heldout_frac: float,
    seed: int,
    limit_per_source: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Held-out split by app: every record of one app lands on the same side.

    Records without an app fall back to a seeded per-record split. A source
    that would contribute nothing to the held-out set gives up the record with
    the lowest seeded hash, so held-out is non-empty whenever a source has
    records and heldout_frac > 0. limit_per_source keeps a seeded shuffle of
    the source's records, so the kept subset is a uniform sample and not the
    first shards in file order.
    """
    train: dict[str, list[dict[str, Any]]] = {}
    heldout: list[dict[str, Any]] = []
    for source, records in records_by_source.items():
        rows = list(records)
        if limit_per_source is not None:
            random.Random(seed).shuffle(rows)
        kept: list[dict[str, Any]] = []
        source_heldout: list[dict[str, Any]] = []
        seen = 0
        for record in rows:
            if not has_target(record):
                continue
            if limit_per_source is not None and seen >= limit_per_source:
                break
            seen += 1
            app = record.get("app")
            out = (
                _app_held_out(source, app, seed, heldout_frac)
                if app
                else _bucket(f"{seed}:{source}:{record.get('id')}") < heldout_frac * 10_000
            )
            (source_heldout if out else kept).append(record)
        if heldout_frac > 0 and kept and not source_heldout:
            pick = min(kept, key=lambda r: _bucket(f"{seed}:{source}:{r.get('id')}"))
            kept.remove(pick)
            source_heldout.append(pick)
        train[source] = kept
        heldout.extend(source_heldout)
    return train, heldout


def mix_order(
    train_by_source: dict[str, list[dict[str, Any]]],
    weights: dict[str, float],
    seed: int,
) -> list[dict[str, Any]]:
    """One epoch as a deterministic weighted interleave of the per-source queues."""
    rng = random.Random(seed)
    queues: dict[str, deque] = {}
    for source, records in train_by_source.items():
        weight = weights.get(source, 0.0)
        if weight <= 0 or not records:
            continue
        rows = list(records)
        rng.shuffle(rows)
        queues[source] = deque(rows)
    order: list[dict[str, Any]] = []
    while queues:
        sources = list(queues)
        chosen = rng.choices(sources, weights=[weights[s] for s in sources], k=1)[0]
        order.append(queues[chosen].popleft())
        if not queues[chosen]:
            del queues[chosen]
    return order


class SFTExampleTransform:
    """Batch transform for datasets.Dataset.set_transform: records -> TRL examples.

    The arrow table carries only the record columns; images stay in the
    ImageStore and load lazily when the Trainer pulls a batch. set_transform
    always passes a batch (a dict of lists), even for single-row access.
    With teacher_labels (record id -> cached top-k) each example also carries
    a "kd" entry, None for records that train on CE only.
    """

    def __init__(
        self,
        stores: dict[str, ImageStore],
        teacher_labels: dict[str, Any] | None = None,
        prompt_mode: str = "plain",
    ) -> None:
        self.stores = stores
        self.teacher_labels = teacher_labels
        self.prompt_mode = prompt_mode

    def __call__(self, batch: dict[str, list]) -> dict[str, list]:
        out: dict[str, list] = {"prompt": [], "completion": [], "images": [], "chat_template_kwargs": []}
        if self.teacher_labels is not None:
            out["kd"] = [self.teacher_labels.get(record_id) for record_id in batch["id"]]
        for index in range(len(batch["id"])):
            record = {key: values[index] for key, values in batch.items()}
            webp = self.stores[record["source"]].get(record["image_sha"])
            image = Image.open(io.BytesIO(webp)).convert("RGB")
            example = build_example(record, image, self.prompt_mode)
            if example is None:
                raise ValueError(f"record {record.get('id')} has no click target")
            for key, value in example.items():
                out[key].append(value)
        return out


def build_sft_dataset(
    records: list[dict[str, Any]],
    stores: dict[str, ImageStore],
    teacher_labels: dict[str, Any] | None = None,
    prompt_mode: str = "plain",
) -> Dataset:
    """Map-style datasets.Dataset of TRL prompt-completion vision examples.

    TRL 1.19 rejects torch datasets, so the records go into a real
    datasets.Dataset and the example building rides set_transform; the
    sampler-level resume in the Trainer keeps working on the map-style index.
    teacher_labels (train/kd.py) turns on the distillation inputs of the rows
    it holds; prompt_mode is the train/format.py prompt mode of every example.
    """
    dataset = Dataset.from_list(list(records))
    dataset.set_transform(SFTExampleTransform(stores, teacher_labels, prompt_mode))
    return dataset
