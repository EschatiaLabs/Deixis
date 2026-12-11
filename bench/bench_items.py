"""Collect the DeixisBench test items of synth runs into two JSONL files.

For every <run>/ directory under --root that holds test/items.jsonl (the
output of synth.py for one locale and theme) this writes:

- items-all.jsonl: the test items of all runs in directory order, each with
  its image path prefixed by the run directory;
- items-nf.jsonl: half of the not_found items of every run. The items of a
  run are sorted by id, one seeded shuffle (default seed 7) runs over all runs
  in directory order, and the first half of each run is kept.

DeixisBench test v2 was assembled this way from twelve runs (six locales by
light and dark, --seeds 30 --test-seeds 5): 810 click, 810 box, 50 drag and
120 not_found items per language in items-all.jsonl, 60 per language in
items-nf.jsonl.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

import render

ALL_NAME = "items-all.jsonl"
NF_NAME = "items-nf.jsonl"
NF_SEED = 7


def run_dirs(root: Path) -> list[Path]:
    dirs = sorted(path for path in root.iterdir() if (path / "test" / "items.jsonl").is_file())
    if not dirs:
        raise RuntimeError(f"no <run>/test/items.jsonl under {root}")
    return dirs


def with_run_prefix(run: Path, item: dict[str, Any]) -> dict[str, Any]:
    return {**item, "image": f"{run.name}/{item['image']}"}


def all_items(runs: list[Path]) -> list[dict[str, Any]]:
    return [
        with_run_prefix(run, item)
        for run in runs
        for item in render.read_jsonl(run / "test" / "items.jsonl")
    ]


def not_found_items(runs: list[Path], seed: int = NF_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    picked = []
    for run in runs:
        found = sorted(
            (item for item in all_items([run]) if item["task"] == "not_found"),
            key=lambda item: item["id"],
        )
        order = list(range(len(found)))
        rng.shuffle(order)
        picked.extend(found[index] for index in order[: len(found) // 2])
    return picked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Folder of the <locale>-<theme> run directories.")
    parser.add_argument("--seed", type=int, default=NF_SEED)
    args = parser.parse_args(argv)

    runs = run_dirs(args.root)
    everything = all_items(runs)
    found = not_found_items(runs, args.seed)
    render.write_jsonl(args.root / ALL_NAME, everything)
    render.write_jsonl(args.root / NF_NAME, found)
    print(f"wrote {len(everything)} items to {args.root / ALL_NAME} from {[run.name for run in runs]}", flush=True)
    print(f"wrote {len(found)} not_found items to {args.root / NF_NAME}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
