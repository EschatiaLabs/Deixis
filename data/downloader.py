from __future__ import annotations

import argparse
import fnmatch
import json
import os
import random
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from importlib.util import find_spec
from math import ceil
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from huggingface_hub.utils import filter_repo_objects
from tqdm.contrib.concurrent import thread_map

from .image_cap import MAX_RECORDS_PER_IMAGE

MAX_WORKERS = 16
# HF caps resolver requests at 12,000 per 5 minutes; 16 threads over thousands of
# files exhaust that (the full data job died on GroundCUA's 8,125 files).
MANY_FILES = 2_000
MANY_FILES_WORKERS = 4
RATE_LIMIT_RETRIES = 8
RATE_LIMIT_WAIT_SECONDS = 65.0
# One uncached hf_hub_download costs two resolver requests (HEAD + GET). Keep bulk
# fetches under 16 files per second, about 9,600 resolver requests per 5 minutes
# (80% of the 12,000 cap). The gui_odyssey full build hit HTTP 429 without this.
RESOLVER_FILES_PER_SECOND = 16.0
# A candidate limit selects units worth limit * UNIT_MARGIN records, so the source
# still fills the limit after the adapters and filters drop records.
UNIT_MARGIN = 1.3
UNIT_SEED = 0

# huggingface-hub 1.2.3 downloads Xet-backed repos through hf_xet as soon as it is
# installed (a dependency on x86_64 and arm64). HF_HUB_ENABLE_HF_TRANSFER is unused
# there; the supported switch is HF_XET_HIGH_PERFORMANCE, read by the hf_xet binary.
if find_spec("hf_xet"):
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")


def load_manifest(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def workers_for(file_count: int) -> int:
    return MANY_FILES_WORKERS if file_count > MANY_FILES else MAX_WORKERS


def _retry_after_seconds(exc: HfHubHTTPError) -> float:
    retry_after = exc.response.headers.get("Retry-After") if exc.response is not None else None
    try:
        return float(retry_after)
    except (TypeError, ValueError):
        return RATE_LIMIT_WAIT_SECONDS


def call_with_rate_limit_retry(call: Callable[[], Any]) -> Any:
    """Run `call`, waiting out HF 429 rate limits: Retry-After or 65 s, up to 8 retries."""
    retries = 0
    while True:
        try:
            return call()
        except HfHubHTTPError as exc:
            retries += 1
            if retries > RATE_LIMIT_RETRIES or exc.response is None or exc.response.status_code != 429:
                raise
            delay = _retry_after_seconds(exc)
            print(f"429 rate limited; waiting {delay:.0f} s before retry {retries}/{RATE_LIMIT_RETRIES}")
            time.sleep(delay)


class RateLimiter:
    """Thread-safe spacing of calls to one start per `interval` seconds."""

    def __init__(self, per_second: float) -> None:
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + self.interval
        if delay:
            time.sleep(delay)


_RESOLVER_LIMITER = RateLimiter(RESOLVER_FILES_PER_SECOND)


def snapshot_repo(
    repo_id: str,
    revision: str,
    allow_patterns: list[str],
    ignore_patterns: list[str] | None,
    local_dir: Path,
) -> None:
    """snapshot_download with the worker count sized to the matched file count."""
    files = HfApi().list_repo_files(repo_id, repo_type="dataset", revision=revision)
    matched = filter_repo_objects(files, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns)
    call_with_rate_limit_retry(
        lambda: snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            local_dir=local_dir,
            max_workers=workers_for(len(list(matched))),
        )
    )


def download_entry(
    entry: dict[str, Any],
    destination: Path,
    candidate_limit: int | None = None,
    chosen: dict[str, Any] | None = None,
    max_records_per_image: int = MAX_RECORDS_PER_IMAGE,
) -> Path:
    """Download one source; with a candidate limit, a source with units downloads only what it needs.

    `chosen` receives the units count and the repo path lists the limit selected.
    """
    if entry.get("status") == "MISSING":
        raise ValueError(f"{entry['name']} is marked MISSING")
    if "gcs" in entry:
        return download_gcs(entry, destination)
    root = destination / entry["name"]
    if candidate_limit is not None and entry.get("units"):
        plan = download_units(entry, root, candidate_limit, max_records_per_image)
        if chosen is not None:
            chosen.update(plan)
    else:
        snapshot_repo(
            entry["repo_id"],
            entry["revision"],
            entry["file_patterns"],
            entry.get("exclude_patterns"),
            root,
        )
    supplemental = entry.get("supplemental")
    if supplemental:
        snapshot_repo(
            supplemental["repo_id"],
            supplemental["revision"],
            supplemental["file_patterns"],
            None,
            root / "_supplemental",
        )
    extract_archives(root)
    return root


def download_paths(repo_id: str, revision: str, paths: Iterable[str], local_dir: Path) -> None:
    """Download exactly these repo paths, one hf_hub_download per file as snapshot_download does.

    snapshot_download first matches every repo file against every allow pattern, which
    is quadratic: 2,000 exact paths on GroundCUA's 102,355 files spend 177 s in that
    filter before the first byte.
    """
    paths = sorted(set(paths))

    def fetch(filename: str) -> None:
        # A cached file (pinned revision, metadata match) answers with no request,
        # so resumes stay fast and unthrottled.
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=revision,
                local_dir=local_dir,
                local_files_only=True,
            )
            return
        except LocalEntryNotFoundError:
            pass
        _RESOLVER_LIMITER.wait()
        call_with_rate_limit_retry(
            lambda: hf_hub_download(
                repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision, local_dir=local_dir
            )
        )

    thread_map(fetch, paths, desc=f"Fetching {len(paths)} files", max_workers=workers_for(len(paths)))


def select_units(
    annotations: list[str],
    images: list[str],
    spec: dict[str, Any],
    target: int,
    allowed: set[str] | None = None,
    max_records_per_image: int = MAX_RECORDS_PER_IMAGE,
) -> tuple[list[str], list[str]]:
    """Pick screenshot plus annotation units worth `target` records with a seeded shuffle.

    A unit is the files whose `unit` group matches in the spec's annotation and image
    patterns. Units without an image yield no record and are never picked. A unit is
    worth its images times the records an image yields after the per-image cap.
    """
    annotation_re = re.compile(spec["annotation"])
    image_re = re.compile(spec["image"])
    per_image = min(spec["records_per_image"], max_records_per_image)
    unit_images: dict[str, list[str]] = defaultdict(list)
    for path in images:
        match = image_re.fullmatch(path)
        if match:
            unit_images[match.group("unit")].append(path)
    units = []
    for path in annotations:
        match = annotation_re.fullmatch(path)
        if match and unit_images[match.group("unit")] and (allowed is None or match.group("unit") in allowed):
            units.append((match.group("unit"), path))
    units.sort()
    random.Random(UNIT_SEED).shuffle(units)
    picked: list[str] = []
    picked_images: list[str] = []
    estimated = 0.0
    for unit, path in units:
        if estimated >= target:
            break
        picked.append(path)
        picked_images.extend(unit_images[unit])
        estimated += len(unit_images[unit]) * per_image
    return sorted(picked), sorted(picked_images)


def download_units(
    entry: dict[str, Any], root: Path, candidate_limit: int, max_records_per_image: int = MAX_RECORDS_PER_IMAGE
) -> dict[str, Any]:
    """Download the non-unit files the manifest matches, then a seeded subset of the units."""
    spec = entry["units"]
    repo_id, revision = entry["repo_id"], entry["revision"]
    image_repo = entry.get("image_repo_id")
    image_revision = entry.get("image_revision") or revision
    api = HfApi()
    files = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
    image_files = files
    if image_repo:
        image_files = api.list_repo_files(image_repo, repo_type="dataset", revision=image_revision)
    annotation_re = re.compile(spec["annotation"])
    matched = set(
        filter_repo_objects(files, allow_patterns=entry["file_patterns"], ignore_patterns=entry.get("exclude_patterns"))
    )
    annotations = sorted(path for path in matched if annotation_re.fullmatch(path))
    always = sorted(matched.difference(annotations))
    download_paths(repo_id, revision, always, root)
    allowed = None
    if spec.get("train_split"):
        split = json.loads((root / spec["train_split"]).read_text())
        train = split.get("train") or split.get("training") or []
        allowed = {str(value).removesuffix(".json") for value in train} or None
    annotations, images = select_units(
        annotations, image_files, spec, ceil(candidate_limit * UNIT_MARGIN), allowed, max_records_per_image
    )
    download_paths(repo_id, revision, annotations, root)
    download_paths(image_repo or repo_id, image_revision, images, root)
    downloaded = {repo_id: always + annotations + ([] if image_repo else images)}
    if image_repo:
        downloaded[image_repo] = images
    return {"units": len(annotations), "files": downloaded}


def list_gcs_objects(spec: dict[str, Any]) -> list[str]:
    bucket = spec["bucket"].removeprefix("gs://").split("/", 1)[0]
    prefix = spec["bucket"].removeprefix("gs://").split("/", 1)[1].strip("/") + "/"
    names: list[str] = []
    page_token = ""
    while True:
        query = {"prefix": prefix, "fields": "items(name),nextPageToken"}
        if page_token:
            query["pageToken"] = page_token
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = json.load(response)
        names.extend(
            item["name"]
            for item in payload.get("items", [])
            if any(fnmatch.fnmatch(Path(item["name"]).name, pattern) for pattern in spec["file_patterns"])
        )
        page_token = payload.get("nextPageToken", "")
        if not page_token:
            return sorted(names)


def download_gcs(entry: dict[str, Any], destination: Path) -> Path:
    spec = entry["gcs"]
    root = destination / entry["name"]
    root.mkdir(parents=True, exist_ok=True)
    for name in list_gcs_objects(spec):
        target = root / Path(name).name
        if target.exists():
            continue
        url = f"{spec['https_base']}/{urllib.parse.quote(Path(name).name)}"
        with urllib.request.urlopen(url, timeout=300) as response, target.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    return root


def iter_source_roots(
    entry: dict[str, Any],
    destination: Path,
    candidate_limit: int | None = None,
    chosen: dict[str, Any] | None = None,
    max_records_per_image: int = MAX_RECORDS_PER_IMAGE,
) -> Iterator[Path]:
    """Yield download roots one chunk at a time so large sources fit the job disk.

    Plain sources yield their single snapshot root, limited to what `candidate_limit`
    needs when the source has units. GCS sources yield once per shard (download,
    process, delete). Sources with archive_group_pattern yield once per archive group
    (ScaleCUA data_YYYYMMDD/platform tars).
    """
    if "gcs" in entry:
        yield from _iter_gcs_roots(entry, destination)
        return
    pattern = entry.get("archive_group_pattern")
    if pattern:
        yield from _iter_archive_groups(entry, destination, pattern)
        return
    yield download_entry(entry, destination, candidate_limit, chosen, max_records_per_image)


def _iter_gcs_roots(entry: dict[str, Any], destination: Path) -> Iterator[Path]:
    spec = entry["gcs"]
    root = destination / entry["name"]
    root.mkdir(parents=True, exist_ok=True)
    shard = re.compile(r".*-\d{5}-of-\d+$")
    for name in list_gcs_objects(spec):
        target = root / Path(name).name
        if not target.exists():
            url = f"{spec['https_base']}/{urllib.parse.quote(Path(name).name)}"
            with urllib.request.urlopen(url, timeout=300) as response, target.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
        if shard.fullmatch(target.name):
            try:
                yield root
            finally:
                target.unlink(missing_ok=True)
        # small side files (splits.json) stay for every shard


def _stem_matches(rest: str, stem: str) -> bool:
    """rest is the annotation filename after `annotations/<date>_`; stem is a tar name."""
    if not rest.startswith(f"{stem}_"):
        return False
    tail = rest[len(stem) + 1 :]
    if tail.startswith(("action_grounding", "internvl_grounding")):
        return True
    # qualifier variants: windows_crop_*, iphone_white_*, android_filter_*,
    # windows_augment_data_<date>_concat_* and friends
    return bool(re.match(r"[a-z]+(_[a-z]+)*_(?:action|internvl)_grounding", tail))


def _group_annotations(files: list[str], date: str, stem: str, stems: list[str]) -> list[str]:
    """Grounding annotations of one date whose images ship in this stem's tar."""
    prefix = f"annotations/{date}_"
    selected = []
    for filename in files:
        if not filename.startswith(prefix) or "grounding" not in filename:
            continue
        rest = filename[len(prefix) :]
        if not _stem_matches(rest, stem):
            continue
        # an annotation belongs to the longest matching stem: windows_augment_*
        # must not leak into the plain windows group of the same date
        if any(len(other) > len(stem) and _stem_matches(rest, other) for other in stems):
            continue
        selected.append(filename)
    return sorted(selected)


def _iter_archive_groups(entry: dict[str, Any], destination: Path, pattern: str) -> Iterator[Path]:
    group_re = re.compile(pattern)
    files = HfApi().list_repo_files(entry["repo_id"], repo_type="dataset", revision=entry["revision"])
    groups: dict[str, list[str]] = defaultdict(list)
    for filename in files:
        match = group_re.fullmatch(filename)
        if match:
            groups[match.group(1)].append(filename)
    date_stems: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        if "/" in group:
            date, stem = group.split("/", 1)
            date_stems[date].append(stem)
    # Seeded shuffle: with a candidate limit the job stops after enough groups, and
    # sorted order would fill it with the earliest dates only (select_units precedent).
    ordered = sorted(groups.items())
    random.Random(UNIT_SEED).shuffle(ordered)
    for group, parts in ordered:
        root = destination / entry["name"] / group
        annotations = []
        if "/" in group:
            date, stem = group.split("/", 1)
            annotations = _group_annotations(files, date, stem, date_stems[date])
        call_with_rate_limit_retry(
            lambda parts=parts, annotations=annotations, root=root: snapshot_download(
                repo_id=entry["repo_id"],
                repo_type="dataset",
                revision=entry["revision"],
                allow_patterns=parts + annotations,
                local_dir=root,
                max_workers=workers_for(len(parts) + len(annotations)),
            )
        )
        extract_archives(root)
        try:
            yield root
        finally:
            shutil.rmtree(root, ignore_errors=True)


def extract_archives(root: Path) -> None:
    _join_split_files(root)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".tar" or path.name.endswith(".tar.gz"):
            target = path.parent
            with tarfile.open(path) as archive:
                archive.extractall(target, filter="data")
            path.unlink()
        elif path.suffix == ".zip":
            target = path.parent
            try:
                with zipfile.ZipFile(path) as archive:
                    _safe_extract_zip(archive, target)
            except zipfile.BadZipFile:
                _extract_with_7z(path, target)
            path.unlink()


def _extract_with_7z(path: Path, target: Path) -> None:
    binary = shutil.which("7z")
    if not binary:
        raise RuntimeError(f"7z is required for split archive {path}")
    subprocess.run([binary, "x", "-y", f"-o{target}", str(path)], check=True)


def _safe_extract_zip(archive: zipfile.ZipFile, target: Path) -> None:
    root = target.resolve()
    for member in archive.infolist():
        destination = (target / member.filename).resolve()
        if destination != root and root not in destination.parents:
            raise ValueError(f"archive member escapes destination: {member.filename}")
    archive.extractall(target)


def _join_split_files(root: Path) -> None:
    groups: dict[Path, list[Path]] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if re.search(r"\.part-\d{3}$", path.name):
            output = path.with_name(re.sub(r"\.part-\d{3}$", "", path.name))
            groups.setdefault(output, []).append(path)
        elif re.search(r"\.tar\.gz\d{3}$", path.name):
            output = path.with_name(re.sub(r"\d{3}$", "", path.name))
            groups.setdefault(output, []).append(path)
        elif re.search(r"_(?:part_)?[a-z]{2}$", path.name):
            output = path.with_name(re.sub(r"_(?:part_)?[a-z]{2}$", ".zip", path.name))
            groups.setdefault(output, []).append(path)
    for output, parts in groups.items():
        if output.exists():
            continue
        with output.open("wb") as destination:
            for part in sorted(parts):
                with part.open("rb") as source:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                part.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("sources.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", action="append")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    selected = set(args.source or [])
    for source in manifest["sources"]:
        if selected and source["name"] not in selected:
            continue
        if source.get("status") == "MISSING":
            print(f"SKIP {source['name']}: MISSING")
            continue
        for root in iter_source_roots(source, args.output):
            print(root)


if __name__ == "__main__":
    main()

