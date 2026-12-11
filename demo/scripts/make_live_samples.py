"""Build the Live page sample gallery from our own generated app screens.

Every sample is one screen with ready requests: a click, a box, a drag where the
screen has one, and an absent target (expected answer not_found). The absent
request comes from a "hidden" pair (the element is set to visibility:hidden, so
every other element keeps its box), and the sample image is that hidden screen;
the present requests are items of the same screen whose target does not touch
the hidden element.

Sources: DeixisBench v2 test screens (editor and sheet, en tr de ja ko zh, light
and dark) and the Russian v2 screens; the four other apps (email, shop,
settings, calendar, light only in en tr de) come from the synthetic training
renders. Images are written as lossless WebP.

Run: python3 demo/scripts/make_live_samples.py
(DEIXIS_BENCH_V2, DEIXIS_BENCH_V2_RU and DEIXIS_SYNTH_OUT point at the rendered
screens; the defaults are the bench output folders of this repo.)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

DEMO = Path(__file__).resolve().parent.parent
BENCH = DEMO.parent / "bench"
V2 = Path(os.environ.get("DEIXIS_BENCH_V2", BENCH / "out-v2"))
V2_RU = Path(os.environ.get("DEIXIS_BENCH_V2_RU", BENCH / "out-v2-ru"))
SYNTH = Path(os.environ.get("DEIXIS_SYNTH_OUT", BENCH / "out"))
OUT_IMAGES = DEMO / "public" / "samples"
OUT_JSON = DEMO / "src" / "data" / "live-samples.json"

# (source, app, lang, viewport, theme)
PICKS = [
    ("v2", "editor", "en", "desktop", "light"),
    ("v2", "sheet", "tr", "desktop", "dark"),
    ("v2", "editor", "de", "mobile", "light"),
    ("v2", "sheet", "ja", "fullhd", "light"),
    ("v2", "editor", "ko", "desktop", "dark"),
    ("v2", "sheet", "zh", "mobile", "light"),
    ("ru", "editor", "ru", "desktop", "light"),
    ("v2", "sheet", "en", "mobile", "dark"),
    ("synth", "email", "en", "desktop", "light"),
    ("synth", "shop", "tr", "desktop", "light"),
    ("synth", "settings", "de", "desktop", "light"),
    ("synth", "calendar", "en", "mobile", "light"),
    ("synth", "shop", "de", "mobile", "light"),
    ("synth", "email", "tr", "mobile", "light"),
    ("synth", "calendar", "tr", "desktop", "light"),
]
MAX_CHARS = 60
HIDDEN = re.compile(r"^(?P<base>.+__s\d+)__(?P<element>.+)__hidden\.png$")


def touches(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def load_v2(root: Path) -> tuple[list[dict], list[dict], dict]:
    items = [json.loads(line) for line in (root / "items-all.jsonl").read_text().splitlines()]
    negatives = [json.loads(line) for line in (root / "items-nf.jsonl").read_text().splitlines()]
    elements = {}
    for screens in root.glob("*/screens.jsonl"):
        for line in screens.read_text().splitlines():
            screen = json.loads(line)
            elements[screen["screen_id"]] = {e["id"]: e["bbox"] for e in screen["elements"]}
    for item in items + negatives:
        item["path"] = root / item["image"]
    return items, negatives, elements


def load_synth() -> tuple[list[dict], list[dict], dict]:
    def rows(name: str) -> list[dict]:
        out = []
        for row in pq.read_table(SYNTH / "train" / name).to_pylist():
            out.append({
                "image": row["image_ref"].removeprefix("deixis_synth/"),
                "path": SYNTH / row["image_ref"].removeprefix("deixis_synth/"),
                "image_size": row["image_wh"],
                "instruction": row["instruction"],
                "task": row["action"] if not row.get("negative_kind") else "not_found",
                "target": row["bbox_xyxy"],
                "drag_start": row["drag_start"],
                "drag_end": row["drag_end"],
                "lang": row["lang"],
                "app": row["app"],
                "negative_kind": row.get("negative_kind"),
            })
        return out

    elements = {}
    for line in (SYNTH / "screens.jsonl").read_text().splitlines():
        screen = json.loads(line)
        elements[screen["screen_id"]] = {e["id"]: e["bbox"] for e in screen["elements"]}
    records = rows("records-00000.parquet")
    # A synthetic drag stores its two end points; the scored regions are the smallest elements holding them.
    for record in records:
        if record["task"] != "drag":
            continue
        boxes = elements[Path(record["image"]).stem].values()
        for key in ("drag_start", "drag_end"):
            x, y = record[key]
            holding = [b for b in boxes if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
            record[key] = min(holding, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if holding else None
        if record["drag_start"] is None or record["drag_end"] is None:
            record["task"] = "skip"
    negatives = [row for row in rows("negatives-00000.parquet") if row["negative_kind"] == "hidden"]
    return records, negatives, elements


def chip(item: dict) -> dict:
    out = {"task": item["task"] if item["task"] != "not_found" else "click", "instruction": item["instruction"]}
    if item["task"] == "not_found":
        out["absent"] = True
    elif item["task"] == "drag":
        out["dragStart"] = [round(v) for v in item["drag_start"]]
        out["dragEnd"] = [round(v) for v in item["drag_end"]]
    else:
        out["target"] = [round(v) for v in item["target"]]
    return out


def pick(items, negatives, elements, app, lang, viewport, theme) -> dict:
    def screen_of(item):
        return Path(item["image"]).stem

    candidates = []
    for negative in negatives:
        name = Path(negative["image"]).name
        match = HIDDEN.match(name)
        base = match and match["base"]
        if not base or f"__{lang}__{viewport}__{theme}__" not in base or not base.startswith(app + "__"):
            continue
        hidden_box = elements.get(base, {}).get(match["element"])
        if hidden_box is None or len(negative["instruction"]) > MAX_CHARS:
            continue
        present = [
            item for item in items
            if screen_of(item) == base and len(item["instruction"]) <= MAX_CHARS
            and all(not touches(box, hidden_box) for box in (item["target"], item["drag_start"], item["drag_end"]) if box)
        ]
        by_task = {}
        for task in ("click", "box", "drag"):
            options = sorted((i for i in present if i["task"] == task), key=lambda i: len(i["instruction"]))
            if options:
                # Click and box on different targets where the screen allows.
                if task == "box" and "click" in by_task:
                    options.sort(key=lambda i: i["target"] == by_task["click"]["target"])
                by_task[task] = options[0]
        if "click" in by_task and "box" in by_task:
            candidates.append((("drag" in by_task), name, negative, by_task))
    if not candidates:
        raise SystemExit(f"no sample for {app} {lang} {viewport} {theme}")
    candidates.sort(key=lambda c: (not c[0], c[1]))
    _, name, negative, by_task = candidates[0]
    return {"negative": negative, "present": [by_task[t] for t in ("click", "box", "drag") if t in by_task]}


def main() -> None:
    sources = {"v2": load_v2(V2), "ru": load_v2(V2_RU), "synth": load_synth()}
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    for old in OUT_IMAGES.glob("*.webp"):
        old.unlink()
    samples = []
    total = 0
    for source, app, lang, viewport, theme in PICKS:
        chosen = pick(*sources[source], app, lang, viewport, theme)
        negative = chosen["negative"]
        sample_id = f"{app}-{lang}-{viewport}-{theme}"
        target = OUT_IMAGES / f"{sample_id}.webp"
        image = Image.open(negative["path"]).convert("RGB")
        image.save(target, "WEBP", lossless=True, method=6)
        total += target.stat().st_size
        samples.append({
            "id": sample_id,
            "app": app,
            "lang": lang,
            "viewport": viewport,
            "theme": theme,
            "image": f"/samples/{target.name}",
            "size": list(image.size),
            "chips": [chip(item) for item in chosen["present"]] + [chip(negative)],
        })
        print(f"{sample_id}: {image.size}, {target.stat().st_size // 1024} KB, {len(samples[-1]['chips'])} requests")
    OUT_JSON.write_text(json.dumps(samples, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(samples)} samples, {total / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
