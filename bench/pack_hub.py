"""Pack the synth v1 bench output into the dataset layout train/data.py reads.

Input (read only): <synth-root>/<lang>-<theme>/train/ with records-00000.parquet,
negatives-00000.parquet and images-00000.parquet (PNG bytes, bench image_shas).

Output under <out>/data/, one folder per source, each with report.json and _DONE:
  <source>/          the click, box and drag records, SCHEMA exactly
  <source>_neg/      the negatives, NEGATIVE_SCHEMA (negative_kind kept)
--source names the pair (default deixis_synth); DeixisBench synth v2 was packed
as deixis_synth2 and its Russian runs as deixis_synth2_ru.

Every unique image is re-encoded once to the pipeline's stored form
(data/normalizer.encode_stored_image: WebP quality 90, image_sha = pixel sha256)
and image shards are cut at about --image-shard-bytes. Records are ordered by
image shard so ImageStore reads follow the shards (train/data.py).
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from data.hf_job import IMAGE_SCHEMA, SCHEMA
from data.negatives import NEGATIVE_SCHEMA
from data.normalizer import encode_stored_image

SYNTH = "deixis_synth"
ACTIONS = ("click", "box", "drag")


def input_dirs(synth_root: Path) -> list[Path]:
    dirs = sorted(path for path in synth_root.iterdir() if (path / "train/records-00000.parquet").is_file())
    if not dirs:
        raise RuntimeError(f"no <lang>-<theme>/train/records-00000.parquet under {synth_root}")
    return dirs


def read_records(dirs: list[Path], filename: str) -> list[dict]:
    records = []
    for directory in dirs:
        records.extend(pq.read_table(directory / "train" / filename).to_pylist())
    return records


def read_images(dirs: list[Path]) -> list[tuple[str, bytes]]:
    payloads = []
    for directory in dirs:
        table = pq.read_table(directory / "train" / "images-00000.parquet")
        payloads.extend(zip(table.column("image_sha").to_pylist(), table.column("image").to_pylist()))
    return payloads


def encode_image(payload: tuple[str, bytes]) -> tuple[str, str, bytes]:
    """Pool worker: one bench image (bench sha, PNG bytes) -> (bench sha, pixel sha, WebP)."""
    old_sha, data = payload
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
    new_sha, webp = encode_stored_image(rgb)
    return old_sha, new_sha, webp


def encode_all(payloads: list[tuple[str, bytes]], workers: int) -> dict[str, tuple[str, bytes]]:
    """Map every bench image_sha to its stored (pixel sha, WebP bytes) form."""
    mapping: dict[str, tuple[str, bytes]] = {}
    if workers > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for old_sha, new_sha, webp in pool.map(encode_image, payloads, chunksize=16):
                mapping[old_sha] = (new_sha, webp)
    else:
        for payload in payloads:
            old_sha, new_sha, webp = encode_image(payload)
            mapping[old_sha] = (new_sha, webp)
    return mapping


def write_shard(rows: list[dict], path: Path, schema: pa.Schema) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def pack_source(
    name: str,
    records: list[dict],
    mapping: dict[str, tuple[str, bytes]],
    out_dir: Path,
    schema: pa.Schema,
    image_shard_bytes: int,
    shard_size: int,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    first_seen = list(dict.fromkeys(record["image_sha"] for record in records))
    missing = [sha for sha in first_seen if sha not in mapping]
    if missing:
        raise RuntimeError(f"{name}: {len(missing)} record images have no image row, e.g. {missing[0]}")

    # Image shards in first-seen record order, one row per stored image.
    shard_of: dict[str, int] = {}
    image_paths: list[Path] = []
    rows: list[dict] = []
    shard_bytes = 0
    for sha in first_seen:
        new_sha, webp = mapping[sha]
        if new_sha in shard_of:
            continue
        shard_of[new_sha] = len(image_paths)
        rows.append({"image_sha": new_sha, "image": webp})
        shard_bytes += len(webp)
        if shard_bytes >= image_shard_bytes:
            image_paths.append(out_dir / f"images-{len(image_paths):05d}.parquet")
            write_shard(rows, image_paths[-1], IMAGE_SCHEMA)
            rows, shard_bytes = [], 0
    if rows:
        image_paths.append(out_dir / f"images-{len(image_paths):05d}.parquet")
        write_shard(rows, image_paths[-1], IMAGE_SCHEMA)

    # Records ordered by image shard (stable, so stream order inside a shard).
    order = sorted(range(len(records)), key=lambda index: shard_of[mapping[records[index]["image_sha"]][0]])
    record_paths: list[Path] = []
    rows = []
    for index in order:
        record = records[index]
        record["source"] = name
        record["image_sha"] = mapping[record["image_sha"]][0]
        rows.append({column: record.get(column) for column in schema.names})
        if len(rows) >= shard_size:
            record_paths.append(out_dir / f"train-{len(record_paths):05d}.parquet")
            write_shard(rows, record_paths[-1], schema)
            rows = []
    if rows:
        record_paths.append(out_dir / f"train-{len(record_paths):05d}.parquet")
        write_shard(rows, record_paths[-1], schema)

    report = {
        "source": name,
        "records": len(records),
        "unique_images": len(shard_of),
        "by_action": dict(Counter(record["action"] for record in records)),
        "by_lang": dict(Counter(record["lang"] for record in records)),
        "by_app": dict(Counter(record["app"] for record in records)),
        "record_shards": [path.name for path in record_paths],
        "image_shards": [path.name for path in image_paths],
    }
    kinds = Counter(record["negative_kind"] for record in records if record.get("negative_kind"))
    if kinds:
        report["by_negative_kind"] = dict(kinds)
    stored = sum(path.stat().st_size for path in record_paths + image_paths)
    report["stored_bytes"] = stored
    report["stored_gb"] = round(stored / 1e9, 3)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "_DONE").write_text("done\n")
    print(
        f"{name}: records={report['records']} unique_images={report['unique_images']} "
        f"actions={report['by_action']} stored={stored / 1e9:.3f} GB",
        flush=True,
    )
    return report


def pack(
    synth_root: Path,
    out_root: Path,
    image_shard_bytes: int = 500_000_000,
    shard_size: int = 10_000,
    workers: int = 4,
    source: str = SYNTH,
) -> dict[str, dict]:
    dirs = input_dirs(synth_root)
    print(f"packing {len(dirs)} synth dirs from {synth_root}: {[d.name for d in dirs]}", flush=True)
    mapping = encode_all(read_images(dirs), workers)
    records = [row for row in read_records(dirs, "records-00000.parquet") if row["action"] in ACTIONS]
    negatives = read_records(dirs, "negatives-00000.parquet")
    data_dir = Path(out_root) / "data"
    negative_source = source + "_neg"
    return {
        source: pack_source(source, records, mapping, data_dir / source, SCHEMA, image_shard_bytes, shard_size),
        negative_source: pack_source(
            negative_source, negatives, mapping, data_dir / negative_source,
            NEGATIVE_SCHEMA, image_shard_bytes, shard_size,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synth-root", type=Path, default=Path(__file__).resolve().parent / "out-v1")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "hub-synth-v1")
    parser.add_argument("--image-shard-bytes", type=int, default=500_000_000)
    parser.add_argument("--shard-size", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--source", default=SYNTH, help="Source name; the negatives source is <source>_neg.")
    args = parser.parse_args()
    reports = pack(
        args.synth_root, args.out, args.image_shard_bytes, args.shard_size, args.workers, args.source
    )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
