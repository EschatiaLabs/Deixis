"""Rewrite instruction text after a template fix, without rendering.

instructions.py changed twice after the first bench and training files were
written: the named three cells are now row-major (the old list put the centre
first, so cells 1 to 5 carried the name of another cell), and every fourrow
template that names a row now says the rows count from the bottom.

Screens, positions, targets and the item order do not depend on the template
text, so the files a fresh run with the same seeds would write differ from the
old ones in the instruction (and the id, a hash that covers it) only. This
script makes that change in place: each old instruction is matched to its
template with the old instructions.py (--old-instructions, for example
`git show 135ee32:bench/games/instructions.py`), and written again with the
current template of the same id. The generator indexed the old cell list by
cell number, so the position of an old cell name in that list is the cell the
item is about; the new name of that cell replaces it.

- bench: out/items.jsonl and out/items-play.jsonl. The old files stay as
  items.v1.jsonl and items-play.v1.jsonl; out/relabel-report.json lists the
  changes per game and template and the old id of every changed item.
- train: out-train2/items.jsonl (old file kept as items.v1.jsonl). The old
  set held the named-cell point and box records for cells 6 to 9 only; a seeded
  5 in 9 of them move to a cell among 1 to 5 of the same screen.
  Run make_train2.py pack afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))

import instructions
import make_train2
import render

ID_KEYS = ("image", "instruction", "task", "target", "targets")
SEED = 20261209


def item_id(item: dict[str, Any]) -> str:
    """make_items.make_item's id: a hash of the fields that define the item."""
    blob = json.dumps({key: item[key] for key in ID_KEYS if key in item}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def new_text(tid: str, fields: dict[str, str]) -> str:
    game, family, lang, index = tid.split(".")
    return instructions.TEMPLATES[game][family][lang][int(index)].format(**fields)


def relabel(item: dict[str, Any], screen: dict[str, Any]) -> str | None:
    """Template id of an old item, or None for a play item with no template.
    Rewrites the instruction and the id when the current template differs."""
    try:
        tid, fields = make_train2.match_template(item["app"], item["lang"], item["instruction"], item["task"])
    except ValueError:
        if item["task"] != "click" or item["instruction"] not in old_play_texts(item["lang"]):
            raise
        return None
    if "cell" in fields:
        index = _OLD.CELLS[item["lang"]].index(fields["cell"])
        if item["target"] is not None and item["task"] != "not_found":
            assert make_train2.three_cell_index(screen, item["target"]) == index, item
        fields["cell"] = instructions.CELLS[item["lang"]][index]
    item["instruction"] = new_text(tid, fields)
    item["id"] = item_id(item)
    return tid


_OLD: Any = None


def old_play_texts(lang: str) -> set[str]:
    """Best-move instructions: PLAY plus the mines play families (no fields)."""
    texts = set(_OLD.PLAY[lang])
    for family in ("play_safe", "play_mine"):
        texts.update(_OLD.TEMPLATES["mines"][family][lang])
    return texts


def rewrite(items: list[dict[str, Any]], screens: dict[str, dict[str, Any]]) -> tuple[Counter, dict[str, str]]:
    """Relabel items in place; returns changed counts per template and new id -> old id."""
    changed: Counter = Counter()
    old_ids: dict[str, str] = {}
    for item in items:
        before = dict(item)
        tid = relabel(item, screens[item["image"]])
        if item["instruction"] == before["instruction"]:
            assert item == before
            continue
        # Only the instruction and the id that hashes it may differ.
        assert {key for key in item if item[key] != before[key]} == {"instruction", "id"}, item
        changed[tid] += 1
        old_ids[item["id"]] = before["id"]
    assert len({item["id"] for item in items}) == len(items), "relabelled ids collide"
    return changed, old_ids


def by_game(changed: Counter, total: Counter) -> dict[str, Any]:
    games: dict[str, Any] = {}
    for tid in sorted(changed):
        game, family, _, _ = tid.split(".")
        entry = games.setdefault(game, {"changed": 0, "items": total[game], "by_family": {}, "by_template": {}})
        entry["changed"] += changed[tid]
        entry["by_family"][family] = entry["by_family"].get(family, 0) + changed[tid]
        entry["by_template"][tid] = changed[tid]
    return games


def keep_old(path: Path) -> Path:
    """Move the first version aside once; later runs start from it again."""
    old = path.with_name(path.name.replace(".jsonl", ".v1.jsonl"))
    if not old.exists():
        if path.is_symlink():
            old.symlink_to(path.resolve())
            path.unlink()
        else:
            shutil.copy2(path, old)
    elif path.is_symlink():
        path.unlink()
    return old


def cmd_bench(args: argparse.Namespace) -> int:
    screens = {screen["image"]: screen for screen in render.read_jsonl(args.dir / "screens.jsonl")}
    report: dict[str, Any] = {"old_instructions": str(args.old_instructions)}
    for name in ("items.jsonl", "items-play.jsonl"):
        old_path = keep_old(args.dir / name)
        items = render.read_jsonl(old_path)
        changed, old_ids = rewrite(items, screens)
        render.write_jsonl(args.dir / name, items)
        report[name] = {
            "old_file": str(old_path),
            "items": len(items),
            "changed": sum(changed.values()),
            "games": by_game(changed, Counter(item["app"] for item in items)),
            "old_id_of": old_ids,
        }
        print(f"{name}: {sum(changed.values())} of {len(items)} items changed (old file: {old_path})")
        for game, entry in report[name]["games"].items():
            print(f"  {game}: {entry['changed']} of {entry['items']} {entry['by_family']}")
    (args.dir / "relabel-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def spread_cells(items: list[dict[str, Any]], screens: dict[str, dict[str, Any]]) -> int:
    """Move a seeded 5 in 9 of the named-cell records to a cell among 1 to 5 of
    the same screen that holds the same content (empty, or the same mark)."""
    used = {(item["image"], item["kind"], item["instruction"], json.dumps(item["target"])) for item in items}
    moved = 0
    for item in items:
        if item["app"] != "three" or item["kind"] == "absent" or "{cell}" not in make_train2._template_text(item["template"]):
            continue
        rng = random.Random(f"{SEED}:{item['id']}")
        if rng.random() >= 5 / 9:
            continue
        screen = screens[item["image"]]
        boxes = {make_train2.three_cell_index(screen, e["bbox"]): e["bbox"] for e in screen["elements"] if e["id"].startswith("three_cell_")}
        fields = make_train2.match_template(item["app"], item["lang"], item["instruction"], item["task"])[1]
        value = {None: 0, "X": 1, "O": 2}[fields.get("mark")]
        cells = [index for index in range(5) if screen["position"]["grid"][index // 3][index % 3] == value]
        rng.shuffle(cells)
        for index in cells:
            text = new_text(item["template"], {**fields, "cell": instructions.CELLS[item["lang"]][index]})
            key = (item["image"], item["kind"], text, json.dumps(boxes[index]))
            if key in used:
                continue
            used.add(key)
            item["instruction"], item["target"] = text, boxes[index]
            item["id"] = item_id(item)
            moved += 1
            break
    return moved


def cmd_train(args: argparse.Namespace) -> int:
    screens = {screen["image"]: screen for screen in render.read_jsonl(args.dir / "screens.jsonl")}
    old_path = keep_old(args.dir / "items.jsonl")
    items = render.read_jsonl(old_path)
    changed, _old_ids = rewrite(items, screens)
    make_train2.use_instructions(instructions)
    moved = spread_cells(items, screens)
    assert len({item["id"] for item in items}) == len(items), "relabelled ids collide"
    for item in items:
        assert make_train2.template_id(item["app"], item["lang"], item["instruction"], item["task"]) == item["template"]
    render.write_jsonl(args.dir / "items.jsonl", items)
    shutil.rmtree(args.dir / "combos", ignore_errors=True)  # cached render results carry the old text
    report_path = args.dir / "report.json"
    report = json.loads(report_path.read_text())
    report["relabel"] = {
        "old_file": str(old_path),
        "changed": sum(changed.values()),
        "games": {game: {key: entry[key] for key in ("changed", "items", "by_family")} for game, entry in by_game(changed, Counter(i["app"] for i in items)).items()},
        "three_cells_moved_to_1_5": moved,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["relabel"], indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    global _OLD
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old-instructions", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bench").add_argument("--dir", type=Path, default=BASE_DIR / "out")
    commands.add_parser("train").add_argument("--dir", type=Path, default=BASE_DIR / "out-train2")
    args = parser.parse_args(argv)
    _OLD = make_train2.load_instructions(args.old_instructions)
    make_train2.use_instructions(_OLD)
    return {"bench": cmd_bench, "train": cmd_train}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
