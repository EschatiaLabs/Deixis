"""Generate the games GRPO training set.

Same screens, samplers and item phrasings as the DeixisBench games track
(make_items.py), but seeded from a base the bench never uses, and only the
point kinds (named moves and elements) plus the absent kinds for refusal:
no play items, no box items. Every sampled position is compared against the
bench screens (canonical JSON of the position dict) and dropped on a match,
so no training screen shows a bench position.

Target: 4,800 records, 1,200 per game (1,020 point, 180 absent), spread
evenly over the six bench locales, both themes and the desktop (1280 x 800)
and mobile viewports.

Three steps, one subcommand each:

- render: sample positions, render screens, write screens.jsonl,
  items.jsonl and report.json under out-train/. Runs in the bench venv
  (Playwright).
- pack: repack the items as the two sources train/data.py reads,
  data/deixis_games (SCHEMA: click records, the bench target box as
  bbox_xyxy and its centre as point) and data/deixis_games_neg
  (NEGATIVE_SCHEMA: absent records, negative_kind "absent"), reusing
  bench/pack_hub.py's encoders and schemas. Needs PIL and the data/
  dependencies, so run it with the shared train/data venv.
- sheet: compose out-train/sheet.png, 24 random point screens with the
  instruction and the target drawn, in headless Chromium.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))

import instructions
import make_items
import render
import solvers

GAMES = make_items.GAMES
LOCALES = instructions.LOCALES
THEMES = make_items.THEMES
VIEWPORTS = tuple(viewport for viewport in make_items.VIEWPORTS if viewport["name"] in ("desktop", "mobile"))
TRAIN_SEED = 20261207  # the bench seeds every stream from make_items.SEED (20261206)
POINT_PER_GAME = 1020
ABSENT_PER_GAME = 180
POSITIVE_SOURCE = "deixis_games"
NEGATIVE_SOURCE = "deixis_games_neg"
NEGATIVE_KIND = "absent"
PLATFORM = "web"
SHEET_ITEMS = 24
SHEET_TILE_WIDTH = 400


# ---------------------------------------------------------------- positions

def canonical(position: dict[str, Any]) -> str:
    """Canonical JSON of a position dict, the overlap-check key."""
    return json.dumps(position, sort_keys=True, separators=(",", ":"))


def bench_position_keys(path: Path) -> dict[str, set[str]]:
    """Bench positions per game as canonical JSON, from the bench screens.jsonl."""
    keys: dict[str, set[str]] = {game: set() for game in GAMES}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            keys[record["game"]].add(canonical(record["position"]))
    return keys


def sample_position(rng: random.Random, game: str) -> dict[str, Any] | None:
    """One training position from the bench samplers, None when unusable.

    Live positions only (no finished boards): the point and absent kinds of
    the bench come from live screens too. Mines returns None when the board
    came out too open.
    """
    if game == "fourrow":
        return make_items.sample_fourrow(rng, solvers.FOURROW_MIN_DISCS, 36, want_win=False)
    if game == "sticks":
        return make_items.sample_sticks(rng)
    if game == "three":
        return make_items.sample_three(rng, want_win=False)
    return make_items.sample_mines(rng)


# ---------------------------------------------------------------- rendering

def gen_combo(
    browser: Any,
    game: str,
    locale: str,
    theme: str,
    viewport: dict[str, Any],
    quotas: dict[str, int],
    bench_keys: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], int]:
    """One locale x theme x viewport combo: screens plus point and absent items.

    Returns (screens, items, dropped); dropped counts sampled positions that
    matched a bench position. Positions also stay unique inside the combo, so
    no two training screens of a combo are pixel-identical.
    """
    rng = random.Random(f"{TRAIN_SEED}:{game}:{locale}:{theme}:{viewport['name']}")
    caps = make_items.CAPS[game]
    n_screens = max(
        math.ceil(quotas["point"] / caps["point"]),
        math.ceil(quotas["absent"] / caps["absent"]),
    )
    screens = []
    items: dict[str, list[dict[str, Any]]] = {"point": [], "absent": []}
    seen: set[str] = set()
    dropped = 0
    attempts = 0
    while len(screens) < n_screens:
        attempts += 1
        if attempts > 200 * n_screens:
            raise RuntimeError(f"no fresh {game} position for {locale} {theme} {viewport['name']}")
        position = sample_position(rng, game)
        if position is None:
            continue
        key = canonical(position)
        if key in bench_keys:
            dropped += 1
            continue
        if key in seen:
            continue
        seen.add(key)
        screen = make_items.render_screen(
            browser,
            game=game,
            locale=locale,
            viewport=viewport,
            theme=theme,
            position=position,
            screen_id=f"{game}__{locale}__{viewport['name']}__{theme}__t{len(screens)}",
            out_dir=out_dir,
        )
        screens.append(screen)
        items["point"].extend(make_items.point_items(rng, screen, caps["point"]))
        items["absent"].extend(make_items.absent_items(rng, screen, caps["absent"]))
    for kind, produced in items.items():
        unique = {item["id"]: item for item in produced}
        produced = list(unique.values())
        rng.shuffle(produced)
        if len(produced) < quotas[kind]:
            raise RuntimeError(f"{game} {locale} {theme} {viewport['name']}: {kind} quota missed")
        items[kind] = produced[: quotas[kind]]
    return screens, items, dropped


def cmd_render(args: argparse.Namespace) -> int:
    if not args.bench_screens.is_file():
        raise SystemExit(f"bench screens not found: {args.bench_screens}")
    bench_keys = bench_position_keys(args.bench_screens)
    from playwright.sync_api import sync_playwright

    screens_records = []
    all_items = []
    counts: dict[str, dict[str, Any]] = {}
    dropped_total = 0
    with sync_playwright() as playwright:
        browser = render.launch_browser(playwright)
        try:
            for game in GAMES:
                combos = [
                    (locale, theme, viewport)
                    for locale in LOCALES
                    for theme in THEMES
                    for viewport in VIEWPORTS
                ]
                quota_rng = random.Random(f"{TRAIN_SEED}:{game}:quotas")
                per_kind = {
                    kind: make_items.combo_quotas(total, len(combos), quota_rng)
                    for kind, total in (("point", POINT_PER_GAME), ("absent", ABSENT_PER_GAME))
                }
                counts[game] = {"point": 0, "absent": 0, "by_locale": {}}
                dropped_game = 0
                for index, (locale, theme, viewport) in enumerate(combos):
                    quotas = {kind: per_kind[kind][index] for kind in per_kind}
                    screens, produced, dropped = gen_combo(
                        browser, game, locale, theme, viewport, quotas, bench_keys[game], args.out
                    )
                    dropped_game += dropped
                    screens_records.extend(screens)
                    locale_counts = counts[game]["by_locale"].setdefault(locale, {"point": 0, "absent": 0})
                    for kind in ("point", "absent"):
                        all_items.extend(produced[kind])
                        counts[game][kind] += len(produced[kind])
                        locale_counts[kind] += len(produced[kind])
                    print(
                        f"{game} {locale} {theme} {viewport['name']}: "
                        f"point={len(produced['point'])} absent={len(produced['absent'])} dropped={dropped}",
                        flush=True,
                    )
                dropped_total += dropped_game
                print(f"{game}: dropped {dropped_game} positions that matched the bench", flush=True)
        finally:
            browser.close()

    args.out.mkdir(parents=True, exist_ok=True)
    render.write_jsonl(args.out / "screens.jsonl", screens_records)
    render.write_jsonl(args.out / "items.jsonl", all_items)
    report = {
        "seed": TRAIN_SEED,
        "bench_screens": str(args.bench_screens),
        "games": list(GAMES),
        "locales": list(LOCALES),
        "themes": list(THEMES),
        "viewports": [viewport["name"] for viewport in VIEWPORTS],
        "per_game": {"point": POINT_PER_GAME, "absent": ABSENT_PER_GAME},
        "screens": len(screens_records),
        "items": len(all_items),
        "dropped_bench_overlap": dropped_total,
        "counts": counts,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"screens={len(screens_records)} items={len(all_items)} dropped_bench_overlap={dropped_total}")
    print("counts per game x kind x locale:")
    for game in GAMES:
        for kind in ("point", "absent"):
            per_locale = " ".join(
                f"{locale}={counts[game]['by_locale'][locale][kind]}" for locale in LOCALES
            )
            print(f"  {game} {kind}: {per_locale} (total {counts[game][kind]})")
    return 0


# ---------------------------------------------------------------- packing

def point_record(item: dict[str, Any]) -> dict[str, Any]:
    """A SCHEMA record for a point item: bench target box plus its centre point."""
    x1, y1, x2, y2 = (float(value) for value in item["target"])
    return {
        "id": item["id"],
        "source": POSITIVE_SOURCE,
        "image_ref": item["image"],
        "image_sha": item["image"],  # pack_source remaps this to the pixel sha
        "image_wh": list(item["image_size"]),
        "instruction": item["instruction"],
        "bbox_xyxy": [x1, y1, x2, y2],
        "point": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
        "drag_start": None,
        "drag_end": None,
        "action": "click",
        "app": item["app"],
        "platform": PLATFORM,
        "lang": item["lang"],
    }


def negative_record(item: dict[str, Any]) -> dict[str, Any]:
    """A NEGATIVE_SCHEMA record for an absent item: no geometry, not_found answer."""
    return {
        "id": item["id"],
        "source": NEGATIVE_SOURCE,
        "image_ref": item["image"],
        "image_sha": item["image"],
        "image_wh": list(item["image_size"]),
        "instruction": item["instruction"],
        "bbox_xyxy": None,
        "point": None,
        "drag_start": None,
        "drag_end": None,
        "action": "click",
        "app": item["app"],
        "platform": PLATFORM,
        "lang": item["lang"],
        "negative_kind": NEGATIVE_KIND,
        "source_record_id": None,
    }


def cmd_pack(args: argparse.Namespace) -> int:
    # Heavy on purpose: pack_hub pulls PIL and the data/ dependencies, which
    # the bench venv lacks. Run this step with the shared train/data venv.
    import pack_hub

    items = render.read_jsonl(args.out / "items.jsonl")
    point = [point_record(item) for item in items if item["task"] == "click"]
    absent = [negative_record(item) for item in items if item["task"] == "not_found"]
    payloads = []
    seen = set()
    for item in items:
        ref = item["image"]
        if ref in seen:
            continue
        seen.add(ref)
        png = args.out / ref
        if not png.is_file():
            raise RuntimeError(f"missing screen image: {png}")
        payloads.append((ref, png.read_bytes()))
    mapping = pack_hub.encode_all(payloads, args.workers)
    data_dir = args.out / "hub" / "data"
    reports = {
        POSITIVE_SOURCE: pack_hub.pack_source(
            POSITIVE_SOURCE, point, mapping, data_dir / POSITIVE_SOURCE,
            pack_hub.SCHEMA, args.image_shard_bytes, args.shard_size,
        ),
        NEGATIVE_SOURCE: pack_hub.pack_source(
            NEGATIVE_SOURCE, absent, mapping, data_dir / NEGATIVE_SOURCE,
            pack_hub.NEGATIVE_SCHEMA, args.image_shard_bytes, args.shard_size,
        ),
    }
    print(json.dumps(reports, indent=2))
    return 0


# ---------------------------------------------------------------- contact sheet

SHEET_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background: #d7dae0; font-family: system-ui, sans-serif; padding: 18px; }}
h1 {{ font-size: 20px; color: #1c1e21; margin-bottom: 12px; }}
.grid {{ display: flex; flex-wrap: wrap; gap: 12px; }}
.tile {{ background: #ffffff; border: 1px solid #b9bec7; border-radius: 8px; padding: 6px; width: {tile}px; }}
.shot {{ position: relative; }}
.shot img {{ display: block; width: {inner}px; border-radius: 4px; }}
.target {{ position: absolute; border: 3px solid #e11d48; border-radius: 4px; }}
.dot {{ position: absolute; width: 10px; height: 10px; margin: -5px 0 0 -5px; border-radius: 50%; background: #e11d48; }}
.cap {{ font-size: 12px; color: #4b5563; padding-top: 4px; }}
</style></head><body>
<h1>{title}</h1>
<div class="grid">
{tiles}
</div>
</body></html>"""

SHEET_TILE = """<div class="tile"><div class="shot"><img src="data:image/png;base64,{data}">""" \
    """<div class="target" style="{box}"></div><div class="dot" style="{dot}"></div></div>""" \
    """<div class="cap">{caption}</div></div>"""


def cmd_sheet(args: argparse.Namespace) -> int:
    items = render.read_jsonl(args.out / "items.jsonl")
    points = [item for item in items if item["task"] == "click"]
    rng = random.Random(f"{TRAIN_SEED}:sheet")
    picked = []
    for game in GAMES:
        pool = [item for item in points if item["app"] == game]
        picked.extend(rng.sample(pool, SHEET_ITEMS // len(GAMES)))
    tiles = []
    for item in picked:
        data = base64.b64encode((args.out / item["image"]).read_bytes()).decode("ascii")
        width, _height = item["image_size"]
        scale = (SHEET_TILE_WIDTH - 16) / width
        x1, y1, x2, y2 = (value * scale for value in item["target"])
        box = f"left:{x1:.1f}px;top:{y1:.1f}px;width:{x2 - x1:.1f}px;height:{y2 - y1:.1f}px"
        dot = f"left:{(x1 + x2) / 2:.1f}px;top:{(y1 + y2) / 2:.1f}px"
        caption = html.escape(
            f"{item['app']} | {item['lang']} | {item['viewport']} | {item['theme']} | {item['instruction']}"
        )
        tiles.append(SHEET_TILE.format(data=data, box=box, dot=dot, caption=caption))
    page_html = SHEET_PAGE.format(
        tile=SHEET_TILE_WIDTH,
        inner=SHEET_TILE_WIDTH - 16,
        title=html.escape("games train: 24 random point screens, target box and centre drawn"),
        tiles="\n".join(tiles),
    )
    from playwright.sync_api import sync_playwright

    target = args.out / "sheet.png"
    with sync_playwright() as playwright:
        browser = render.launch_browser(playwright)
        try:
            page = browser.new_page(viewport={"width": 4 * SHEET_TILE_WIDTH + 60, "height": 1000})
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
    parser.add_argument("--out", type=Path, default=BASE_DIR / "out-train")
    commands = parser.add_subparsers(dest="command", required=True)
    render_parser = commands.add_parser("render", help="sample positions and render screens (bench venv)")
    render_parser.add_argument("--bench-screens", type=Path, default=BASE_DIR / "out" / "screens.jsonl")
    pack_parser = commands.add_parser("pack", help="write the two hub sources (train/data venv)")
    pack_parser.add_argument("--workers", type=int, default=2)
    pack_parser.add_argument("--image-shard-bytes", type=int, default=500_000_000)
    pack_parser.add_argument("--shard-size", type=int, default=10_000)
    commands.add_parser("sheet", help="compose the contact sheet (bench venv)")
    args = parser.parse_args(argv)
    return {"render": cmd_render, "pack": cmd_pack, "sheet": cmd_sheet}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
