"""Access to the deixis-data parquet shards and the labels output layout.

Input layout (eschatialabs/deixis-data-v1): data/<source>/train-*.parquet
holds records, data/<source>/images-*.parquet holds webp bytes keyed by
image_sha. Output layout: labels/<tag>/<source>/part-*.parquet plus a
_progress.json resume manifest and a _DONE marker once a source is complete.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

DATA_DIR = "data"
LABELS_DIR = "labels"
PROGRESS_FILE = "_progress.json"
DONE_FILE = "_DONE"
IMAGE_BATCH = 256


def download_dataset(repo_id: str, revision: str, cache_dir: Path) -> Path:
    """Snapshot the record and image shards of the dataset repo locally."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=[f"{DATA_DIR}/*"],
            cache_dir=str(cache_dir),
        )
    )


def fetch_remote_json(api: Any, repo_id: str, path_in_repo: str) -> dict[str, Any] | None:
    """Download one JSON file from the dataset repo, None when it is absent."""
    if api is None:
        return None
    from huggingface_hub.errors import EntryNotFoundError, RevisionNotFoundError

    try:
        local = api.hf_hub_download(
            repo_id, filename=path_in_repo, repo_type="dataset"
        )
    except (EntryNotFoundError, RevisionNotFoundError):
        return None
    return json.loads(Path(local).read_text(encoding="utf-8"))


def upload_file(api: Any, repo_id: str, local_path: Path, path_in_repo: str) -> None:
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"label {path_in_repo}",
    )


def list_sources(root: Path) -> list[str]:
    data_dir = root / DATA_DIR
    if not data_dir.is_dir():
        raise RuntimeError(f"No {DATA_DIR}/ directory under {root}.")
    return sorted(
        path.name
        for path in data_dir.iterdir()
        if path.is_dir() and list(path.glob("train-*.parquet"))
    )


def load_records(
    root: Path, source: str, limit: int | None = None
) -> list[dict[str, Any]]:
    """Read the record shards of one source in file order."""
    files = sorted((root / DATA_DIR / source).glob("train-*.parquet"))
    if not files:
        raise RuntimeError(f"No train-*.parquet shards for source {source}.")
    records: list[dict[str, Any]] = []
    for file in files:
        records.extend(pq.read_table(file).to_pylist())
        if limit is not None and len(records) >= limit:
            return records[:limit]
    return records


def group_by_image(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group records by image_sha, keeping the first-seen image order."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["image_sha"], []).append(record)
    return groups


def iter_images(root: Path, source: str, wanted: set[str]) -> Iterator[tuple[str, bytes]]:
    """Yield (image_sha, image bytes) for the wanted shas, in shard order."""
    files = sorted((root / DATA_DIR / source).glob("images-*.parquet"))
    for file in files:
        parquet = pq.ParquetFile(file)
        for batch in parquet.iter_batches(
            batch_size=IMAGE_BATCH, columns=["image_sha", "image"]
        ):
            shas = batch.column("image_sha").to_pylist()
            blobs = batch.column("image").to_pylist()
            for sha, blob in zip(shas, blobs):
                if sha in wanted:
                    yield sha, blob


def source_out_dir(out_root: Path, tag: str, source: str) -> Path:
    return out_root / LABELS_DIR / tag / source


def read_progress(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_progress(path: Path, progress: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
