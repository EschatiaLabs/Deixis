from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from huggingface_hub.utils import EntryNotFoundError

from .decontam import Decontaminator, build_hashes
from .dedupe import Deduplicator
from .downloader import download_entry, iter_source_roots, load_manifest
from .filter import filter_records
from .image_cap import MAX_RECORDS_PER_IMAGE, ImageCap
from .normalizer import normalize_source

# Variable-size lists, not fixed-size: pyarrow 22 writes fixed-size list columns
# with null entries (every box or drag record has point=None) as unreadable parquet.
SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("image_ref", pa.string()),
        ("image_sha", pa.string()),
        ("image_wh", pa.list_(pa.int64())),
        ("instruction", pa.string()),
        ("bbox_xyxy", pa.list_(pa.float64())),
        ("point", pa.list_(pa.float64())),
        ("drag_start", pa.list_(pa.float64())),
        ("drag_end", pa.list_(pa.float64())),
        ("action", pa.string()),
        ("app", pa.string()),
        ("platform", pa.string()),
        ("lang", pa.string()),
    ]
)

IMAGE_SCHEMA = pa.schema([("image_sha", pa.string()), ("image", pa.binary())])

BENCHMARK_HASHES_FILE = "meta/benchmark_hashes.json"
# imagehash.phash defaults, the parameters decontam.build_hashes hashes with.
HASH_ALGORITHM = {"name": "phash", "hash_size": 8, "highfreq_factor": 4, "bits": 64}


def dump_benchmark_hashes(benchmarks: list[dict[str, Any]], hashes: dict[str, set[int]]) -> dict[str, Any]:
    return {
        "algorithm": HASH_ALGORITHM,
        "benchmarks": {
            benchmark["name"]: {
                "revision": benchmark.get("revision"),
                "hashes": sorted(f"{value:016x}" for value in hashes[benchmark["name"]]),
            }
            for benchmark in benchmarks
        },
    }


def load_benchmark_hashes(payload: dict[str, Any], benchmarks: list[dict[str, Any]]) -> dict[str, set[int]] | None:
    """Return the cached hashes, or None unless they match every manifest benchmark name and revision."""
    if payload.get("algorithm") != HASH_ALGORITHM:
        return None
    cached = payload.get("benchmarks")
    if not isinstance(cached, dict) or not all(isinstance(entry, dict) for entry in cached.values()):
        return None
    expected = {benchmark["name"]: benchmark.get("revision") for benchmark in benchmarks}
    if {name: entry.get("revision") for name, entry in cached.items()} != expected:
        return None
    try:
        return {name: {int(value, 16) for value in entry["hashes"]} for name, entry in cached.items()}
    except (KeyError, TypeError, ValueError):
        return None


def resolve_benchmark_hashes(
    manifest: dict[str, Any], downloads: Path, api: HfApi | None, repo_id: str, rebuild: bool = False
) -> dict[str, set[int]]:
    """Load benchmark hashes cached in the dataset repo, or build them from the benchmarks and re-cache."""
    benchmarks = manifest["benchmarks"]
    if api and not rebuild:
        try:
            cached_path = api.hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=BENCHMARK_HASHES_FILE)
            cached = load_benchmark_hashes(json.loads(Path(cached_path).read_text()), benchmarks)
        except EntryNotFoundError:
            cached = None
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Ignoring unreadable {BENCHMARK_HASHES_FILE}: {exc}")
            cached = None
        if cached is not None:
            print(f"Benchmark hashes loaded from {repo_id}/{BENCHMARK_HASHES_FILE}; benchmark downloads skipped")
            return cached
    hashes: dict[str, set[int]] = {}
    for benchmark in benchmarks:
        root = download_entry(benchmark, downloads / "benchmarks")
        hashes[benchmark["name"]] = build_hashes(root)
        shutil.rmtree(root)
    if api:
        api.upload_file(
            path_or_fileobj=json.dumps(dump_benchmark_hashes(benchmarks, hashes)).encode(),
            path_in_repo=BENCHMARK_HASHES_FILE,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="cache benchmark hashes",
        )
    return hashes


class SourceWriter:
    """Writes one source's record shards and deduplicated WebP image shards."""

    def __init__(
        self,
        directory: Path,
        shard_size: int = 10_000,
        image_shard_size: int = 20_000,
        schema: pa.Schema = SCHEMA,
    ) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.image_shard_size = image_shard_size
        self.schema = schema
        self.rows: list[dict[str, Any]] = []
        self.image_rows: list[dict[str, Any]] = []
        self.seen_images: set[str] = set()
        self.image_records: Counter[str] = Counter()
        self.paths: list[Path] = []
        self.records = 0
        self.record_shards = 0
        self.image_shards = 0

    def add(self, item: dict[str, Any]) -> None:
        sha = item["image_sha"]
        webp = item.pop("_image_webp")
        if sha not in self.seen_images:
            self.seen_images.add(sha)
            self.image_rows.append({"image_sha": sha, "image": webp})
            if len(self.image_rows) >= self.image_shard_size:
                self._flush_images()
        self.image_records[sha] += 1
        self.rows.append({name: item.get(name) for name in self.schema.names})
        self.records += 1
        if len(self.rows) >= self.shard_size:
            self._flush_records()

    def close(self) -> list[Path]:
        self._flush_records()
        self._flush_images()
        return self.paths

    def stored_bytes(self) -> int:
        return sum(path.stat().st_size for path in self.paths)

    def records_per_image(self) -> dict[str, float]:
        """The max and mean record count per image_sha."""
        counts = list(self.image_records.values())
        return {
            "max": max(counts, default=0),
            "mean": round(self.records / len(counts), 3) if counts else 0.0,
        }

    def _flush_records(self) -> None:
        if not self.rows:
            return
        path = self.directory / f"train-{self.record_shards:05d}.parquet"
        pq.write_table(pa.Table.from_pylist(self.rows, schema=self.schema), path, compression="zstd")
        self.paths.append(path)
        self.rows = []
        self.record_shards += 1

    def _flush_images(self) -> None:
        if not self.image_rows:
            return
        path = self.directory / f"images-{self.image_shards:05d}.parquet"
        pq.write_table(pa.Table.from_pylist(self.image_rows, schema=IMAGE_SCHEMA), path, compression="zstd")
        self.paths.append(path)
        self.image_rows = []
        self.image_shards += 1


def run(
    manifest_path: Path,
    work_dir: Path,
    repo_id: str,
    candidate_limit: int | None = 50_000,
    shard_size: int = 10_000,
    upload: bool = True,
    only: str | None = None,
    limit: int | None = None,
    rebuild_benchmark_hashes: bool = False,
    max_records_per_image: int = MAX_RECORDS_PER_IMAGE,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    downloads = work_dir / "downloads"
    output = work_dir / "output"
    downloads.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    api = HfApi() if upload else None
    if api:
        api.repo_info(repo_id=repo_id, repo_type="dataset")

    benchmark_hashes = resolve_benchmark_hashes(manifest, downloads, api, repo_id, rebuild_benchmark_hashes)
    decontaminator = Decontaminator(benchmark_hashes)
    deduper = Deduplicator()

    missing = [source["name"] for source in manifest["sources"] if source.get("status") == "MISSING"]
    report: dict[str, Any] = {
        "missing_sources": missing,
        "benchmark_hashes": {key: len(value) for key, value in benchmark_hashes.items()},
        "sources": {},
    }

    failed: list[str] = []
    for source in manifest["sources"]:
        name = source["name"]
        if source.get("status") == "MISSING":
            continue
        if only and name != only:
            continue
        marker = output / name / "_DONE"
        if upload:
            remote = set(api.list_repo_files(repo_id, repo_type="dataset"))
            if f"data/{name}/_DONE" in remote:
                print(f"SKIP {name}: data/{name}/_DONE already in {repo_id}")
                continue
        elif marker.exists():
            print(f"SKIP {name}: {marker} exists")
            continue

        try:
            cap = limit if limit is not None else candidate_limit
            source_dir = output / name
            if source_dir.exists():
                shutil.rmtree(source_dir)
            writer = SourceWriter(source_dir, shard_size)
            download: dict[str, Any] = {}
            # The image_ref cap bounds each raw key before the image work. The image_sha
            # cap is the real one: one budget per stored image, across every raw key
            # that points at the same image bytes.
            ref_cap = ImageCap(max_records_per_image)
            sha_cap = ImageCap(max_records_per_image, key="image_sha")
            roots = iter_source_roots(source, downloads / "sources", cap, download, max_records_per_image)

            def records(source=source, roots=roots, cap=cap, name=name, ref_cap=ref_cap) -> Iterable[dict[str, Any]]:
                count = 0
                for root in roots:
                    remaining = None if cap is None else cap - count
                    if remaining is not None and remaining <= 0:
                        return
                    produced = 0
                    for item in normalize_source(source, root, remaining, image_cap=ref_cap):
                        produced += 1
                        yield item
                    count += produced
                shutil.rmtree(downloads / "sources" / name, ignore_errors=True)

            deduped = (item for item in records() if deduper.keep(item))
            filtered, filter_stats = filter_records(sha_cap.apply(deduped), cap if cap is not None else 50_000)
            for item in filtered:
                if decontaminator.keep(item):
                    writer.add(item)
            paths = writer.close()

            stored = writer.stored_bytes()
            per_image = writer.records_per_image()
            report["sources"][name] = {
                "records": writer.records,
                "unique_images": len(writer.seen_images),
                "records_per_image": per_image,
                "stored_bytes": stored,
                "stored_gb": round(stored / 1e9, 3),
                "image_cap": {
                    "image_ref": {"before": ref_cap.stats["before"], "after": ref_cap.stats["after"]},
                    "image_sha": {"before": sha_cap.stats["before"], "after": sha_cap.stats["after"]},
                },
                "dedupe": dict(deduper.stats.get(name, {})),
                "filter": {key: dict(value) for key, value in filter_stats.items()},
            }
            if download:
                report["sources"][name]["download"] = download
            print(
                f"{name}: records={writer.records} unique_images={len(writer.seen_images)} "
                f"records_per_image max={per_image['max']} mean={per_image['mean']} "
                f"image_cap ref={ref_cap.stats['before']}->{ref_cap.stats['after']} "
                f"sha={sha_cap.stats['before']}->{sha_cap.stats['after']} "
                f"stored={stored / 1e9:.3f} GB"
            )

            # Limited smoke runs upload real shards but no _DONE marker, so the full
            # run reprocesses and overwrites them instead of skipping the source.
            # A source that breaks the cap gets no marker either, for the same reason.
            over_cap = per_image["max"] > max_records_per_image
            if over_cap:
                print(f"FAIL {name}: max records per image_sha {per_image['max']} exceeds the cap {max_records_per_image}")
                failed.append(name)
            if limit is None and not over_cap:
                marker.write_text("done\n")
            if upload:
                api.upload_folder(
                    folder_path=source_dir,
                    path_in_repo=f"data/{name}",
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"add {name} shards",
                )
                shutil.rmtree(source_dir)
            report["sources"][name]["shards"] = [str(path) for path in paths]
        except Exception as exc:  # noqa: BLE001 - per-source isolation: any failure is reported and the loop continues
            failed.append(name)
            report["sources"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            continue

    report["failed_sources"] = failed
    report["decontam"] = dict(decontaminator.stats)
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    return report


def write_shards(records: Iterable[dict[str, Any]], output: Path, shard_size: int) -> list[Path]:
    paths: list[Path] = []
    rows: list[dict[str, Any]] = []
    for item in records:
        rows.append({name: item.get(name) for name in SCHEMA.names})
        if len(rows) >= shard_size:
            paths.append(_write_shard(rows, output, len(paths)))
            rows = []
    if rows:
        paths.append(_write_shard(rows, output, len(paths)))
    return paths


def _write_shard(rows: list[dict[str, Any]], output: Path, index: int) -> Path:
    path = output / f"train-{index:05d}.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path, compression="zstd")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("sources.yaml"))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/deixis-data"))
    parser.add_argument("--candidate-limit", type=int, default=50_000)
    parser.add_argument("--shard-size", type=int, default=10_000)
    parser.add_argument("--only", help="process a single source")
    parser.add_argument("--limit", type=int, help="cap records per source (smoke runs)")
    parser.add_argument(
        "--max-records-per-image",
        type=int,
        default=MAX_RECORDS_PER_IMAGE,
        help="keep at most this many records per screenshot, distinct elements first",
    )
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument(
        "--rebuild-benchmark-hashes",
        action="store_true",
        help="ignore the cached benchmark hashes in the dataset repo and rebuild them",
    )
    args = parser.parse_args()
    report = run(
        args.manifest,
        args.work_dir,
        args.repo_id,
        args.candidate_limit,
        args.shard_size,
        not args.no_upload,
        args.only,
        args.limit,
        args.rebuild_benchmark_hashes,
        args.max_records_per_image,
    )
    print(json.dumps(report, indent=2, default=str))
    if report["failed_sources"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
