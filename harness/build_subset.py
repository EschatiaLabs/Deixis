"""Build subsets/dxb2-baseline.jsonl: the fixed DeixisBench test v2 subset for outside models.

Per language (de, en, ja, ko, tr, zh): 100 click and 100 box items drawn from items-all.jsonl,
all 50 drag items, and all 60 not_found items of items-nf.jsonl (whose ids are all contained in
items-all.jsonl). Seed 2027. Ids only: one {"id": ...} per line. Plan: harness/README.md#outside-baseline-models.

Usage: python build_subset.py <bench-out-v2-dir> [out]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

SEED = 2027
LANGS = ("de", "en", "ja", "ko", "tr", "zh")
# Per-language quotas from items-all.jsonl; not_found comes from items-nf.jsonl (all of it).
QUOTAS = {"click": 100, "box": 100, "drag": 50}


def read_items(path: Path) -> list[dict]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def build_subset(items_all: list[dict], items_nf: list[dict]) -> list[str]:
    """Return the subset ids in a deterministic order (language, then task)."""
    strata: dict[tuple[str, str], list[str]] = {}
    for item in items_all:
        key = (str(item["lang"]), str(item["task"]))
        strata.setdefault(key, []).append(str(item["id"]))
    nf_strata: dict[str, list[str]] = {}
    for item in items_nf:
        nf_strata.setdefault(str(item["lang"]), []).append(str(item["id"]))

    rng = random.Random(SEED)
    picked: list[str] = []
    for lang in LANGS:
        for task in ("click", "box", "drag"):
            ids = sorted(strata.get((lang, task), []))
            rng.shuffle(ids)
            picked.extend(ids[: QUOTAS[task]])
        # All not_found items of the language (60 per language in test v2).
        picked.extend(sorted(nf_strata.get(lang, [])))
    return picked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="DeixisBench test v2 directory (out-v2)")
    parser.add_argument(
        "out",
        type=Path,
        nargs="?",
        default=Path(__file__).parent / "subsets" / "dxb2-baseline.jsonl",
    )
    args = parser.parse_args(argv)

    items_all = read_items(args.source / "items-all.jsonl")
    items_nf = read_items(args.source / "items-nf.jsonl")
    ids = build_subset(items_all, items_nf)
    if len(ids) != len(set(ids)):
        raise ValueError("The subset has duplicate ids.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as output:
        for item_id in ids:
            output.write(json.dumps({"id": item_id}) + "\n")
    print(f"Wrote {len(ids)} ids to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
