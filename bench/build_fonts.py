"""Build the local CJK web fonts of the Deixis in-page apps.

Converts the Noto Sans JP, KR and SC subset OTFs (Regular and Bold) of the
notofonts/noto-cjk Sans2.004 release to WOFF2 under apps/fonts/. The source
files stay cached in .cache/fonts/ (gitignored). fontTools is not part of the
shared venvs, so run this through uv:

    uv run --no-project --with "fonttools[woff]" python bench/build_fonts.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/SubsetOTF"
FAMILIES = {"JP": "NotoSansJP", "KR": "NotoSansKR", "SC": "NotoSansSC"}
WEIGHTS = ("Regular", "Bold")
CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "fonts"
FONT_DIR = Path(__file__).resolve().parent / "apps" / "fonts"


def fetch(name: str) -> Path:
    """Return the cached source file, downloading it on first use."""
    path = CACHE_DIR / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=300) as response:
            path.write_bytes(response.read())
    return path


def main() -> int:
    from fontTools.ttLib import TTFont

    FONT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for region, family in FAMILIES.items():
        for weight in WEIGHTS:
            name = f"{family}-{weight}"
            font = TTFont(fetch(f"{region}/{name}.otf"))
            font.flavor = "woff2"
            target = FONT_DIR / f"{name}.woff2"
            font.save(target)
            size = target.stat().st_size
            total += size
            print(f"{target.name} {size} bytes", flush=True)
    print(f"total {total} bytes in {FONT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
