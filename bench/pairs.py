"""Build here / not here pairs: a base screen plus two target-erased variants.

For a chosen element the same screen is rendered twice more, once with the
element removed (display:none) and once with it invisible but layout
preserving (visibility:hidden). Both variants are recorded next to the base.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import render

PAIR_MODES = ("removed", "hidden")


def build_pair(
    browser: Any,
    *,
    app: str,
    target_id: str,
    locale: str,
    viewport: dict[str, Any],
    theme: str,
    out_dir: Path,
    app_strings: dict[str, Any],
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if base is None:
        base = render.render_screen(
            browser,
            app=app,
            locale=locale,
            viewport=viewport,
            theme=theme,
            out_dir=out_dir,
            app_strings=app_strings,
        )
    targets = [el for el in base["elements"] if el["id"] == target_id]
    if not targets:
        raise ValueError(f"Target {target_id} not visible on {base['screen_id']}.")
    target = targets[0]

    variants = {}
    for mode in PAIR_MODES:
        variants[mode] = render.render_screen(
            browser,
            app=app,
            locale=locale,
            viewport=viewport,
            theme=theme,
            out_dir=out_dir,
            app_strings=app_strings,
            screen_id=f"{base['screen_id']}__{target_id}__{mode}",
            hide=(target_id, mode),
        )

    return {
        "pair_id": f"{base['screen_id']}__{target_id}",
        "app": app,
        "locale": locale,
        "viewport": viewport["name"],
        "theme": theme,
        "target_id": target_id,
        "target_role": target["role"],
        "target_text": target["text"],
        "target_bbox": target["bbox"],
        "base": base,
        "removed": variants["removed"],
        "hidden": variants["hidden"],
    }


def sample_targets(base: dict[str, Any], count: int) -> list[str]:
    ids = [el["id"] for el in base["elements"]]
    step = max(1, len(ids) // count)
    return ids[::step][:count]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=render.BASE_DIR / "out")
    parser.add_argument("--app", choices=render.APPS)
    parser.add_argument("--id", dest="target_id")
    parser.add_argument("--locale", choices=render.LOCALES, default="en")
    parser.add_argument(
        "--viewport", choices=list(render.VIEWPORTS_BY_NAME), default="desktop"
    )
    parser.add_argument("--theme", choices=render.THEMES, default="light")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Pick this many targets per app instead of naming one with --app/--id.",
    )
    args = parser.parse_args(argv)
    if (args.app is None) != (args.target_id is None):
        parser.error("--app and --id must be given together")
    if args.app is None and args.sample is None:
        args.sample = 1
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be positive")

    viewport = render.VIEWPORTS_BY_NAME[args.viewport]
    app_strings = render.load_strings(args.locale)

    from playwright.sync_api import sync_playwright

    pairs = []
    with sync_playwright() as playwright:
        browser = render.launch_browser(playwright)
        try:
            if args.app is not None:
                jobs = [(args.app, args.target_id, None)]
            else:
                jobs = []
                for app in render.APPS:
                    base = render.render_screen(
                        browser,
                        app=app,
                        locale=args.locale,
                        viewport=viewport,
                        theme=args.theme,
                        out_dir=args.out,
                        app_strings=app_strings[app],
                    )
                    for target_id in sample_targets(base, args.sample):
                        jobs.append((app, target_id, base))
            for app, target_id, base in jobs:
                pair = build_pair(
                    browser,
                    app=app,
                    target_id=target_id,
                    locale=args.locale,
                    viewport=viewport,
                    theme=args.theme,
                    out_dir=args.out,
                    app_strings=app_strings[app],
                    base=base,
                )
                pairs.append(pair)
                print(f"paired {pair['pair_id']}", flush=True)
        finally:
            browser.close()

    jsonl_path = args.out / "pairs.jsonl"
    render.write_jsonl(jsonl_path, pairs)
    print(f"wrote {len(pairs)} pairs to {jsonl_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
