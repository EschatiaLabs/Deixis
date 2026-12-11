"""Build the per game, locale and template accuracy table for the demo.

Reads the games click evals (<repo>/runs/games/*-click/out.jsonl) and the
bench items (<repo>/bench/games/out/items.jsonl), attributes every item's
instruction to the template that generated it (the templates live in
demo/src/data/instructions.json, exported from bench/games/instructions.py),
and writes demo/src/data/template-table.json: per game, locale and family,
the templates ordered by accuracy (mean over the runs, best first). The demo
picks the first template of the family that names exactly the element whose
click performs the engine's move.

Run: python3 demo/scripts/template-table.py [--repo .] [--runs a0gs2-click,a9gs2-click]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

DEMO = Path(__file__).resolve().parent.parent
INSTRUCTIONS = DEMO / "src" / "data" / "instructions.json"
OUT = DEMO / "src" / "data" / "template-table.json"

# Placeholders that take a number; every other placeholder takes one of the
# locale's words (ordinals, colours, marks, cell names), matched exactly so
# templates of different families cannot collide on a filled instruction.
NUMERIC = {"col", "row", "stick", "n"}


def load_instructions() -> dict:
    return json.loads(INSTRUCTIONS.read_text(encoding="utf-8"))


def word_values(data: dict, lang: str) -> dict[str, list[str]]:
    return {
        "ord_row": data["ord_rows"][lang],
        "ord_stick": data["ord_sticks"][lang],
        "color": list(data["colors"][lang].values()),
        "mark": list(data["marks"].values()),
        "cell": data["cells"][lang],
    }


def template_pattern(template: str, words: dict[str, list[str]]) -> re.Pattern[str]:
    """Compile a template into a full-match regex over its placeholders."""

    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in NUMERIC:
            return r"\d+"
        return "(?:" + "|".join(re.escape(value) for value in words[name]) + ")"

    escaped = re.escape(template)
    return re.compile(re.sub(r"\\\{(\w+)\\\}", repl, escaped))


def build_matchers(data):
    """(game, lang) -> list of (family, template_index, pattern)."""
    matchers = {}
    for game, families in data["templates"].items():
        for family, by_locale in families.items():
            for lang, rows in by_locale.items():
                key = (game, lang)
                bucket = matchers.setdefault(key, [])
                words = word_values(data, lang)
                for index, template in enumerate(rows):
                    bucket.append((family, index, template_pattern(template, words)))
    return matchers


def attribute(items, matchers):
    """item id -> (game, lang, family, template_index); plus unmatched counts."""
    attribution = {}
    unmatched = defaultdict(int)
    collisions = defaultdict(int)
    for item in items:
        key = (item["app"], item["lang"])
        hits = [
            (family, index)
            for family, index, pattern in matchers.get(key, [])
            if pattern.fullmatch(item["instruction"])
        ]
        if len(hits) == 1:
            family, index = hits[0]
            attribution[item["id"]] = (item["app"], item["lang"], family, index)
        elif not hits:
            unmatched[key] += 1
        else:
            collisions[key] += 1
    return attribution, unmatched, collisions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--runs", help="comma list of run names to rank by (default: every *-click run); "
                        "use the runs of the models the Space serves")
    args = parser.parse_args(argv)

    items_path = args.repo / "bench" / "games" / "out" / "items.jsonl"
    run_files = sorted((args.repo / "runs" / "games").glob("*-click/out.jsonl"))
    if args.runs:
        wanted = {name.strip() for name in args.runs.split(",")}
        run_files = [run_file for run_file in run_files if run_file.parent.name in wanted]
    if not run_files:
        print(f"no *-click runs under {args.repo}/runs/games", file=sys.stderr)
        return 1

    data = load_instructions()
    matchers = build_matchers(data)
    items = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines()]
    attribution, unmatched, collisions = attribute(items, matchers)
    if unmatched or collisions:
        print(f"warning: unmatched {dict(unmatched)} collisions {dict(collisions)}", file=sys.stderr)

    # (game, lang, family, template_index) -> run name -> [correct, total]
    counts: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    run_names = []
    for run_file in run_files:
        run_name = run_file.parent.name
        run_names.append(run_name)
        for line in run_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = attribution.get(row["id"])
            if key is None:
                continue
            bucket = counts[key][run_name]
            bucket[1] += 1
            bucket[0] += 1 if row["correct"] else 0

    games: dict[str, dict[str, dict[str, list[dict]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (game, lang, family, index), per_run in sorted(counts.items()):
        total_correct = sum(bucket[0] for bucket in per_run.values())
        total_n = sum(bucket[1] for bucket in per_run.values())
        games[game][lang][family].append(
            {
                "template": data["templates"][game][family][lang][index],
                "accuracy": round(total_correct / total_n, 4),
                "n": total_n,
                "runs": {
                    name: {"accuracy": round(bucket[0] / bucket[1], 4), "n": bucket[1]}
                    for name, bucket in sorted(per_run.items())
                },
            }
        )
    for game in games.values():
        for locales in game.values():
            for family in locales.values():
                # Ties go to the template with more items behind its rate.
                family.sort(key=lambda entry: (-entry["accuracy"], -entry["n"], entry["template"]))

    table = {
        "note": "Generated by demo/scripts/template-table.py from runs/games/*-click and bench/games/out/items.jsonl. "
        "Accuracy per instruction template, mean over the listed runs, best first. Do not edit; rerun the script.",
        "runs": run_names,
        "games": games,
    }
    OUT.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: runs {run_names}, {sum(len(f) for g in games.values() for l in g.values() for f in l.values())} templates")
    for game in ("fourrow", "sticks", "three", "mines"):
        for lang in ("en",):
            for family, entries in sorted(games.get(game, {}).get(lang, {}).items()):
                top = entries[0]
                print(f"  {game}/{lang}/{family}: {top['accuracy'] * 100:.0f}% {top['template']!r} (n={top['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
