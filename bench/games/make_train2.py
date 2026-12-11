"""Games training set 2: per-template gaps and 24,000 gap-weighted records.

Builds on make_train.py (brief 18): same samplers, renderer, bench-overlap
drop and packer, with a new seed base. Four subcommands:

- gaps: no model. Joins the click-track outputs of four runs with the bench
  items and writes out-train/gaps.md and gaps.csv: accuracy per game x
  template x model, plus per locale and per viewport. The csv also carries the
  sampling weight of every point template.
- render: 6,000 records per game (4,380 point, 900 box, 720 absent) over the
  six locales, both themes and the desktop and mobile viewports. Point
  templates are drawn in proportion to their gap weight: a template under 70%
  gets three times the share of a template over 90%. One third of the box
  records use the bench box families (win line, row, 3 x 3 block), the rest
  name one element and take its box. Runs in the bench venv (Playwright).
- pack: three sources in the train/data.py layout under out-train2/hub/data:
  deixis_games2 (click), deixis_games2_box (action box) and deixis_games2_neg
  (absent). Run with the shared train venv (PIL and the data/ dependencies).
- sheet: out-train2/sheet.png, 32 random screens with the target drawn.

A template id is game.family.locale.index, the index into
instructions.TEMPLATES[game][family][locale].
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))

import instructions
import make_items
import make_train
import render

GAMES = make_train.GAMES
LOCALES = make_train.LOCALES
THEMES = make_train.THEMES
VIEWPORTS = make_train.VIEWPORTS
TRAIN_SEED = 20261208  # bench: 20261206, games set 1: 20261207
PER_GAME = {"point": 4380, "box": 900, "absent": 720}
KINDS = ("point", "box", "absent")
SOURCES = {"point": "deixis_games2", "box": "deixis_games2_box", "absent": "deixis_games2_neg"}
BLOCK_SCREENS = 4  # mines screens per combo that must show a boxable 3 x 3 block
WIN_BOX_PER_SCREEN = 2
SHEET_ITEMS = 32

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs" / "games"
MODELS = {
    "base08": "base 0.8B",
    "a0w050": "Deixis-0.8B",
    "base4": "base 4B",
    "a9w050": "Deixis-4B",
}
DEIXIS = ("a0w050", "a9w050")
LOW, HIGH = 0.70, 0.90
MAX_WEIGHT = 3.0
SHRINK = 6  # pseudo-observations at the family accuracy, per template


# ---------------------------------------------------------------- templates

def _alternation(words: Sequence[str]) -> str:
    return "(?:" + "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True)) + ")"


def _field_patterns(lang: str) -> dict[str, str]:
    return {
        "col": r"\d+",
        "row": r"\d+",
        "stick": r"\d+",
        "n": r"\d+",
        "ord_row": _alternation(instructions.ORD_ROWS[lang]),
        "ord_stick": _alternation(instructions.ORD_STICKS[lang]),
        "color": _alternation(list(instructions.COLORS[lang].values())),
        "mark": "[XO]",
        "cell": _alternation(instructions.CELLS[lang]),
    }


def _compile(template: str, lang: str) -> re.Pattern:
    patterns = _field_patterns(lang)
    parts = re.split(r"\{(\w+)\}", template)
    return re.compile(
        "".join(
            re.escape(part) if index % 2 == 0 else f"(?P<{part}>{patterns[part]})"
            for index, part in enumerate(parts)
        )
    )


_MATCHERS: dict[tuple[str, str], list[tuple[str, re.Pattern]]] = {}
# Family prefixes a task can use, in match order. Box records of this set also
# reuse the point families (the element named, its box as the answer).
TASK_PREFIXES = {"click": ("point_",), "box": ("box_", "point_"), "not_found": ("point_", "absent_")}


def template_ids(game: str, lang: str) -> list[str]:
    """Every template id of one game and locale (play families excluded)."""
    return [
        f"{game}.{family}.{lang}.{index}"
        for family, by_lang in instructions.TEMPLATES[game].items()
        if not family.startswith("play_")
        for index in range(len(by_lang[lang]))
    ]


def match_template(game: str, lang: str, instruction: str, task: str) -> tuple[str, dict[str, str]]:
    """The id of the template that produced an instruction, and its field texts."""
    key = (game, lang)
    if key not in _MATCHERS:
        _MATCHERS[key] = [
            (tid, _compile(instructions.TEMPLATES[game][tid.split(".")[1]][lang][int(tid.rsplit(".", 1)[1])], lang))
            for tid in template_ids(game, lang)
        ]
    for prefix in TASK_PREFIXES[task]:
        hits = [
            (tid, found.groupdict())
            for tid, pattern in _MATCHERS[key]
            if tid.split(".")[1].startswith(prefix) and (found := pattern.fullmatch(instruction))
        ]
        if len(hits) > 1:
            raise ValueError(f"ambiguous template for {game} {lang}: {instruction!r} matches {hits}")
        if hits:
            return hits[0]
    raise ValueError(f"no template for {game} {lang} {task}: {instruction!r}")


def template_id(game: str, lang: str, instruction: str, task: str) -> str:
    return match_template(game, lang, instruction, task)[0]


def use_instructions(module: Any) -> None:
    """Match against another version of instructions.py (old bench files)."""
    global instructions
    instructions = module
    _MATCHERS.clear()


def load_instructions(path: Path) -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"instructions_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def family_of(tid: str) -> str:
    return tid.split(".")[1]


def gap_weight(accuracy: float) -> float:
    """Sampling weight of a template: 3 under 70%, 1 over 90%, linear between."""
    if accuracy <= LOW:
        return MAX_WEIGHT
    if accuracy >= HIGH:
        return 1.0
    return MAX_WEIGHT - (MAX_WEIGHT - 1.0) * (accuracy - LOW) / (HIGH - LOW)


def three_cell_index(screen: dict[str, Any], target: Sequence[int]) -> int | None:
    """Row-major index (0 = top-left, 4 = centre) of the three cell at a target box."""
    for element in screen["elements"]:
        if element["id"].startswith("three_cell_") and list(element["bbox"]) == list(target):
            row, col = (int(value) for value in element["id"].split("_")[2:4])
            return (row - 1) * 3 + col - 1
    return None


# ---------------------------------------------------------------- gaps

def _rate(hits: int, total: int) -> str:
    return f"{100.0 * hits / total:.1f}" if total else ""


def cmd_gaps(args: argparse.Namespace) -> int:
    # The four runs answered the v1 bench items, so match them with the v1 templates.
    if args.instructions:
        use_instructions(load_instructions(args.instructions))
    bench = {item["id"]: item for item in render.read_jsonl(args.bench_items) if item["task"] == "click"}
    correct: dict[str, dict[str, bool]] = {}
    for model in MODELS:
        rows = render.read_jsonl(args.runs / f"{model}-click" / "out.jsonl")
        correct[model] = {row["id"]: bool(row["correct"]) for row in rows}
        if set(correct[model]) != set(bench):
            raise SystemExit(f"{model}: run ids do not match the bench click items")

    tids = {item_id: template_id(item["app"], item["lang"], item["instruction"], "click") for item_id, item in bench.items()}

    def table(key_of) -> dict[tuple, dict[str, list[int]]]:
        cells: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: {model: [0, 0] for model in MODELS})
        for item_id, item in bench.items():
            key = key_of(item_id, item)
            if key is None:
                continue
            for model in MODELS:
                cells[key][model][0] += correct[model][item_id]
                cells[key][model][1] += 1
        return cells

    by_game = table(lambda item_id, item: (item["app"],))
    by_family = table(lambda item_id, item: (item["app"], family_of(tids[item_id])))
    by_template = table(lambda item_id, item: (item["app"], tids[item_id]))
    by_locale = table(lambda item_id, item: (item["app"], item["lang"]))
    by_viewport = table(lambda item_id, item: (item["app"], item["viewport"]))
    def deixis(cell: dict[str, list[int]]) -> tuple[int, int]:
        return sum(cell[model][0] for model in DEIXIS), sum(cell[model][1] for model in DEIXIS)

    # Template weight: Deixis accuracy shrunk toward its family, then the ramp.
    weights: dict[str, float] = {}
    shrunk: dict[str, float] = {}
    for game in GAMES:
        for lang in LOCALES:
            for tid in template_ids(game, lang):
                if not family_of(tid).startswith("point_"):
                    continue
                family_hits, family_total = deixis(by_family[(game, family_of(tid))])
                family_rate = family_hits / family_total
                hits, total = deixis(by_template[(game, tid)]) if (game, tid) in by_template else (0, 0)
                shrunk[tid] = (hits + SHRINK * family_rate) / (total + SHRINK)
                weights[tid] = round(gap_weight(shrunk[tid]), 3)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "gaps.csv").open("w", newline="", encoding="utf-8") as sink:
        writer = csv.writer(sink)
        writer.writerow(["level", "game", "key", "n", *MODELS, "deixis_shrunk", "weight"])
        for level, cells in (
            ("game", by_game), ("family", by_family), ("template", by_template),
            ("locale", by_locale), ("viewport", by_viewport),
        ):
            for key in sorted(cells):
                cell = cells[key]
                name = key[1] if len(key) > 1 else ""
                writer.writerow([
                    level, key[0], name, cell["base08"][1],
                    *(_rate(*cell[model]) for model in MODELS),
                    f"{100 * shrunk[name]:.1f}" if level == "template" else "",
                    weights[name] if level == "template" else "",
                ])
        for tid in sorted(set(weights) - {key[1] for key in by_template}):
            writer.writerow(["template", tid.split(".")[0], tid, 0, "", "", "", "", f"{100 * shrunk[tid]:.1f}", weights[tid]])

    lines = [
        "# Games click track: accuracy gaps per template",
        "",
        f"Source: {args.runs}/<run>-click/out.jsonl joined with the {len(bench)} bench click items.",
        "Accuracy in percent; n is the item count per model.",
        "",
    ]

    def emit(title: str, cells: dict, models: Sequence[str], head: str) -> None:
        lines.extend([f"## {title}", "", f"| game | {head} | n | " + " | ".join(MODELS[m] for m in models) + " |",
                      "|---|---|---|" + "---|" * len(models)])
        for key in sorted(cells, key=lambda k: (GAMES.index(k[0]), k[1:])):
            cell = cells[key]
            lines.append(
                f"| {key[0]} | {key[1] if len(key) > 1 else 'all'} | {cell[models[0]][1]} | "
                + " | ".join(_rate(*cell[m]) for m in models) + " |"
            )
        lines.append("")

    emit("Per game", by_game, list(MODELS), "scope")
    emit("Per game x template family", by_family, list(MODELS), "family")
    emit("Per game x locale (Deixis models)", by_locale, DEIXIS, "locale")
    emit("Per game x viewport (Deixis models)", by_viewport, DEIXIS, "viewport")

    low = sorted(
        (key for key in by_template if deixis(by_template[key])[0] / deixis(by_template[key])[1] < LOW),
        key=lambda k: (GAMES.index(k[0]), k[1]),
    )
    lines.extend([
        f"## Templates below 70% (mean of the two Deixis models): {len(low)} of {len(by_template)}",
        "",
        "Per-template counts are small, so the sampling weight uses the accuracy shrunk toward the family",
        f"({SHRINK} pseudo-items): weight 3 at 70% or less, 1 at 90% or more, linear between. Full table: gaps.csv.",
        "",
        "| template | text | n | " + " | ".join(MODELS.values()) + " | weight |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for game, tid in low:
        cell = by_template[(game, tid)]
        lines.append(
            f"| {tid} | {_template_text(tid)} | {cell['base08'][1]} | "
            + " | ".join(_rate(*cell[m]) for m in MODELS) + f" | {weights[tid]} |"
        )
    lines.append("")
    (args.out / "gaps.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


def _template_text(tid: str) -> str:
    game, family, lang, index = tid.split(".")
    return instructions.TEMPLATES[game][family][lang][int(index)]


def load_weights(path: Path) -> dict[str, float]:
    """Point template weights from gaps.csv."""
    with path.open(encoding="utf-8") as source:
        return {row["key"]: float(row["weight"]) for row in csv.DictReader(source) if row["level"] == "template"}


# ---------------------------------------------------------------- rendering

def block_capable(position: dict[str, Any]) -> bool:
    """Position-level twin of make_items.block4_box: one shown 4, off the edge."""
    fours = make_items.shown_numbers(position).get(4, [])
    if len(fours) != 1:
        return False
    row, col = fours[0]
    return 0 < row < position["rows"] - 1 and 0 < col < position["cols"] - 1


def sample_won(rng: random.Random, game: str) -> dict[str, Any]:
    """A finished fourrow or three board with a row or column win (bench rule)."""
    while True:
        if game == "fourrow":
            position = make_items.sample_fourrow(rng, 7, 38, want_win=True)
        else:
            position = make_items.sample_three(rng, want_win=True)
        if make_items.axis_aligned(position["win"]["line"]):
            return position


def weighted_points(rng: random.Random, screen: dict[str, Any], count: int, weights: dict[str, float]) -> list[dict[str, Any]]:
    """Up to count point items of one screen, templates accepted by gap weight."""
    items: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    for _ in range(count * 200):
        if len(items) == count:
            break
        item = make_items.point_items(rng, screen, 1)[0]
        key = (item["instruction"], tuple(item["target"]))
        if key in seen:
            continue
        tid = template_id(screen["game"], screen["locale"], item["instruction"], "click")
        if rng.random() * MAX_WEIGHT >= weights[tid]:
            continue
        seen.add(key)
        item["template"] = tid
        items.append(item)
    return items


def tagged(screen: dict[str, Any], items: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    for item in items:
        item["kind"] = kind
        item.setdefault("template", template_id(screen["game"], screen["locale"], item["instruction"], item["task"]))
    return items


def gen_combo(task: dict[str, Any]) -> dict[str, Any]:
    """One game x locale x theme x viewport combo, in its own browser.

    The result is kept under out/combos/, so a stopped render resumes at the
    first combo that is not done.
    """
    from playwright.sync_api import sync_playwright

    game, locale, theme, viewport = task["game"], task["locale"], task["theme"], task["viewport"]
    done = task["out"] / "combos" / f"{game}__{locale}__{theme}__{viewport['name']}.json"
    if done.is_file():
        return json.loads(done.read_text(encoding="utf-8"))
    quotas, weights, bench_keys, out_dir = task["quotas"], task["weights"], task["bench_keys"], task["out"]
    rng = random.Random(f"{TRAIN_SEED}:{game}:{locale}:{theme}:{viewport['name']}")
    caps = make_items.CAPS[game]
    won_games = game in ("fourrow", "three")
    family_quota = quotas["box"] // 3
    need = {
        "point": quotas["point"],
        "absent": quotas["absent"],
        "element_box": quotas["box"] - family_quota,
        "family_box": 0 if won_games else family_quota,
    }
    live_screens = math.ceil(need["point"] / caps["point"])
    boxes_per_screen = math.ceil(need["element_box"] / live_screens)
    produced: dict[str, dict[str, dict[str, Any]]] = {kind: {} for kind in (*need, "won_box")}
    screens: list[dict[str, Any]] = []
    seen: set[str] = set()
    dropped = 0

    def fresh(sampler) -> dict[str, Any]:
        nonlocal dropped
        for _ in range(20000):
            position = sampler()
            if position is None:
                continue
            key = make_train.canonical(position)
            if key in bench_keys:
                dropped += 1
                continue
            if key in seen:
                continue
            seen.add(key)
            return position
        raise RuntimeError(f"no fresh {game} position for {locale} {theme} {viewport['name']}")

    def shoot(position: dict[str, Any]) -> dict[str, Any]:
        screen = make_items.render_screen(
            browser, game=game, locale=locale, viewport=viewport, theme=theme, position=position,
            screen_id=f"{game}__{locale}__{viewport['name']}__{theme}__u{len(screens)}", out_dir=out_dir,
        )
        screens.append(screen)
        return screen

    def add(kind: str, items: list[dict[str, Any]]) -> None:
        for item in items:
            produced[kind].setdefault(item["id"], item)

    with sync_playwright() as playwright:
        browser = render.launch_browser(playwright)
        try:
            live = 0
            while any(len(produced[kind]) < need[kind] for kind in need):
                if live > 4 * live_screens:
                    raise RuntimeError(f"{game} {locale} {theme} {viewport['name']}: quotas not met")
                if game == "mines" and live < BLOCK_SCREENS:
                    position = fresh(lambda: next(p for p in iter(lambda: make_items.sample_mines(rng), 0) if p and block_capable(p)))
                else:
                    position = fresh(lambda: make_train.sample_position(rng, game))
                screen = shoot(position)
                live += 1
                if len(produced["point"]) < need["point"]:
                    add("point", tagged(screen, weighted_points(rng, screen, caps["point"], weights), "point"))
                if len(produced["absent"]) < need["absent"]:
                    add("absent", tagged(screen, make_items.absent_items(rng, screen, caps["absent"]), "absent"))
                if len(produced["element_box"]) < need["element_box"]:
                    named = weighted_points(rng, screen, boxes_per_screen, weights)
                    boxed = [make_items.make_item(screen, item["instruction"], "box", item["target"]) for item in named]
                    add("element_box", tagged(screen, boxed, "box"))
                if len(produced["family_box"]) < need["family_box"]:
                    add("family_box", tagged(screen, make_items.box_items(rng, screen, 1), "box"))
            if won_games:
                while len(produced["won_box"]) < family_quota:
                    screen = shoot(fresh(lambda: sample_won(rng, game)))
                    add("won_box", tagged(screen, make_items.box_items(rng, screen, WIN_BOX_PER_SCREEN), "box"))
        finally:
            browser.close()

    def trim(kind: str, count: int) -> list[dict[str, Any]]:
        pool = list(produced[kind].values())
        rng.shuffle(pool)
        return pool[:count]

    items = {
        "point": trim("point", quotas["point"]),
        "absent": trim("absent", quotas["absent"]),
        "box": trim("won_box" if won_games else "family_box", family_quota) + trim("element_box", need["element_box"]),
    }
    for kind in KINDS:
        if len(items[kind]) != quotas[kind]:
            raise RuntimeError(f"{game} {locale} {theme} {viewport['name']}: {kind} quota missed")
    print(
        f"{game} {locale} {theme} {viewport['name']}: screens={len(screens)} "
        + " ".join(f"{kind}={len(items[kind])}" for kind in KINDS) + f" dropped={dropped}",
        flush=True,
    )
    result = {"game": game, "locale": locale, "screens": screens, "items": items, "dropped": dropped}
    done.with_suffix(".tmp").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    done.with_suffix(".tmp").rename(done)
    return result


def cmd_render(args: argparse.Namespace) -> int:
    bench_keys = make_train.bench_position_keys(args.bench_screens)
    weights = load_weights(args.gaps)
    tasks = []
    for game in GAMES:
        combos = [(locale, theme, viewport) for locale in LOCALES for theme in THEMES for viewport in VIEWPORTS]
        quota_rng = random.Random(f"{TRAIN_SEED}:{game}:quotas")
        per_kind = {kind: make_items.combo_quotas(PER_GAME[kind], len(combos), quota_rng) for kind in KINDS}
        for index, (locale, theme, viewport) in enumerate(combos):
            tasks.append({
                "game": game, "locale": locale, "theme": theme, "viewport": viewport,
                "quotas": {kind: per_kind[kind][index] for kind in KINDS},
                "weights": {tid: weight for tid, weight in weights.items() if tid.startswith(f"{game}.") and f".{locale}." in tid},
                "bench_keys": bench_keys[game], "out": args.out,
            })
    (args.out / "combos").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(gen_combo, tasks))

    screens = [screen for result in results for screen in result["screens"]]
    items = [item for result in results for kind in KINDS for item in result["items"][kind]]
    counts = {
        game: {**{kind: 0 for kind in KINDS}, "by_locale": {locale: {kind: 0 for kind in KINDS} for locale in LOCALES}}
        for game in GAMES
    }
    for item in items:
        counts[item["app"]][item["kind"]] += 1
        counts[item["app"]]["by_locale"][item["lang"]][item["kind"]] += 1
    dropped = {game: sum(result["dropped"] for result in results if result["game"] == game) for game in GAMES}
    render.write_jsonl(args.out / "screens.jsonl", screens)
    render.write_jsonl(args.out / "items.jsonl", items)
    report = {
        "seed": TRAIN_SEED,
        "bench_screens": str(args.bench_screens),
        "gaps": str(args.gaps),
        "games": list(GAMES),
        "locales": list(LOCALES),
        "themes": list(THEMES),
        "viewports": [viewport["name"] for viewport in VIEWPORTS],
        "per_game": PER_GAME,
        "screens": len(screens),
        "items": len(items),
        "dropped_bench_overlap": sum(dropped.values()),
        "dropped_by_game": dropped,
        "counts": counts,
        "by_template": dict(sorted(Counter(item["template"] for item in items if item["kind"] == "point").items())),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"screens={len(screens)} items={len(items)} dropped_bench_overlap={report['dropped_bench_overlap']} {dropped}")
    print("counts per game x kind x locale:")
    for game in GAMES:
        for kind in KINDS:
            per_locale = " ".join(f"{locale}={counts[game]['by_locale'][locale][kind]}" for locale in LOCALES)
            print(f"  {game} {kind}: {per_locale} (total {counts[game][kind]})")
    return 0


# ---------------------------------------------------------------- packing

def box_record(item: dict[str, Any]) -> dict[str, Any]:
    """A SCHEMA box record, shaped like the synth box records: action box,
    the box as bbox_xyxy, no point."""
    record = make_train.point_record(item)
    record["action"] = "box"
    record["point"] = None
    return record


def cmd_pack(args: argparse.Namespace) -> int:
    import pack_hub

    items = render.read_jsonl(args.out / "items.jsonl")
    builders = {"point": make_train.point_record, "box": box_record, "absent": make_train.negative_record}
    records: dict[str, list[dict[str, Any]]] = {kind: [] for kind in KINDS}
    for item in items:
        records[item["kind"]].append(builders[item["kind"]](item))
    refs = list(dict.fromkeys(item["image"] for item in items))
    mapping = pack_hub.encode_all([(ref, (args.out / ref).read_bytes()) for ref in refs], args.workers)
    data_dir = args.out / "hub" / "data"
    reports = {}
    for kind in KINDS:
        schema = pack_hub.NEGATIVE_SCHEMA if kind == "absent" else pack_hub.SCHEMA
        reports[SOURCES[kind]] = pack_hub.pack_source(
            SOURCES[kind], records[kind], mapping, data_dir / SOURCES[kind], schema, args.image_shard_bytes, args.shard_size
        )
    print(json.dumps(reports, indent=2))
    return 0


# ---------------------------------------------------------------- contact sheet

def cmd_sheet(args: argparse.Namespace) -> int:
    items = [item for item in render.read_jsonl(args.out / "items.jsonl") if item["kind"] != "absent"]
    rng = random.Random(f"{TRAIN_SEED}:sheet")
    picked = []
    for game in GAMES:
        for kind, count in (("point", 6), ("box", 2)):
            picked.extend(rng.sample([item for item in items if item["app"] == game and item["kind"] == kind], count))
    tile_width = make_train.SHEET_TILE_WIDTH
    tiles = []
    for item in picked:
        data = base64.b64encode((args.out / item["image"]).read_bytes()).decode("ascii")
        scale = (tile_width - 16) / item["image_size"][0]
        x1, y1, x2, y2 = (value * scale for value in item["target"])
        box = f"left:{x1:.1f}px;top:{y1:.1f}px;width:{x2 - x1:.1f}px;height:{y2 - y1:.1f}px"
        dot = f"left:{(x1 + x2) / 2:.1f}px;top:{(y1 + y2) / 2:.1f}px" if item["kind"] == "point" else "display:none"
        caption = html.escape(
            f"{item['kind']} | {item['app']} | {item['lang']} | {item['viewport']} | {item['theme']} | {item['instruction']}"
        )
        tiles.append(make_train.SHEET_TILE.format(data=data, box=box, dot=dot, caption=caption))
    page_html = make_train.SHEET_PAGE.format(
        tile=tile_width,
        inner=tile_width - 16,
        title=html.escape(f"games train 2: {SHEET_ITEMS} random screens, target box drawn (centre dot on point records)"),
        tiles="\n".join(tiles),
    )
    from playwright.sync_api import sync_playwright

    target = args.out / "sheet.png"
    with sync_playwright() as playwright:
        browser = render.launch_browser(playwright)
        try:
            page = browser.new_page(viewport={"width": 8 * tile_width + 120, "height": 1000})
            page.set_content(page_html)
            page.wait_for_timeout(300)
            page.screenshot(path=str(target), full_page=True)
            page.close()
        finally:
            browser.close()
    print(f"wrote {target}")
    return 0


# ---------------------------------------------------------------- driver

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=BASE_DIR / "out-train2")
    commands = parser.add_subparsers(dest="command", required=True)
    gaps_parser = commands.add_parser("gaps", help="per-template accuracy report (no model)")
    gaps_parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    gaps_parser.add_argument("--bench-items", type=Path, default=BASE_DIR / "out" / "items.v1.jsonl")
    gaps_parser.add_argument("--instructions", type=Path, help="instructions.py of the bench version the runs used")
    gaps_parser.set_defaults(out=BASE_DIR / "out-train")
    render_parser = commands.add_parser("render", help="sample positions and render screens (bench venv)")
    render_parser.add_argument("--bench-screens", type=Path, default=BASE_DIR / "out" / "screens.jsonl")
    render_parser.add_argument("--gaps", type=Path, default=BASE_DIR / "out-train" / "gaps.csv")
    render_parser.add_argument("--workers", type=int, default=3)
    pack_parser = commands.add_parser("pack", help="write the three hub sources (train venv)")
    pack_parser.add_argument("--workers", type=int, default=4)
    pack_parser.add_argument("--image-shard-bytes", type=int, default=500_000_000)
    pack_parser.add_argument("--shard-size", type=int, default=10_000)
    commands.add_parser("sheet", help="compose the contact sheet (bench venv)")
    args = parser.parse_args(argv)
    return {"gaps": cmd_gaps, "render": cmd_render, "pack": cmd_pack, "sheet": cmd_sheet}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
