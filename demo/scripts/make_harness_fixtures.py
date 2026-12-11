"""Sample recorded harness answers and prompts for the demo's parser tests.

Reads the harness prediction files of one run directory (read-only), samples
raw answers per task, parses them with the harness's own parse_task_answer,
and writes demo/fixtures/harness-answers.json. Writes build_prompt outputs
for both prompt modes and all tasks to demo/fixtures/harness-prompts.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

DEMO = Path(__file__).resolve().parent.parent
HARNESS = DEMO.parent / "harness" / "eval_screenspot_pro.py"
# Sampled prediction files: name -> (answer task, path relative to --runs).
DEFAULT_FILES = {
    "click": ("click", "a0w050-click/out.jsonl"),
    "nf": ("click", "a0w050-nf/out.jsonl"),
    "box": ("box", "a0w050-box/out.jsonl"),
    "drag": ("drag", "a9w050-drag/out.jsonl"),
}
TARGETS = [
    "click the button",
    "Drop a disc in column 4",
    "Das Bildschirmfeld rechts oben umranden",
    "Ziehe den Regler nach rechts",
]


def load_harness() -> Any:
    spec = importlib.util.spec_from_file_location("eval_screenspot_pro", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    return value


def shape(answer: str) -> str:
    return re.sub(r"\d+", "N", answer)


def sample(path: Path, name: str, task: str, harness: Any, count: int, rng: random.Random) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for index, row in enumerate(rows):
        groups.setdefault(shape(row["raw_answer"]), []).append({"index": index, "row": row})
    buckets = list(groups.values())
    for bucket in buckets:
        rng.shuffle(bucket)
    cases = []
    while len(cases) < min(count, len(rows)):
        for bucket in buckets:
            if bucket and len(cases) < count:
                item = bucket.pop()
                cases.append(
                    {
                        "file": name,
                        "task": task,
                        "line": item["index"],
                        "raw_answer": item["row"]["raw_answer"],
                        "expected": encode(harness.parse_task_answer(item["row"]["raw_answer"], task)),
                    }
                )
            if len(cases) >= count:
                break
        if not any(buckets):
            break
    cases.sort(key=lambda case: case["line"])
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="directory holding the harness run folders")
    for name, (task, default) in DEFAULT_FILES.items():
        parser.add_argument(f"--{name}", default=default, help=f"{task} predictions ({name} file), relative to --runs")
    parser.add_argument("--count", type=int, default=20, help="sampled answers per task")
    args = parser.parse_args(argv)

    harness = load_harness()
    rng = random.Random(1608)
    cases = []
    for name, (task, _default) in DEFAULT_FILES.items():
        cases.extend(sample(args.runs / getattr(args, name), name, task, harness, args.count, rng))

    fixtures = DEMO / "fixtures"
    answers = {
        "source": {name: {"task": task, "file": getattr(args, name)} for name, (task, _default) in DEFAULT_FILES.items()},
        "cases": cases,
    }
    (fixtures / "harness-answers.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    prompts = {}
    for mode in ("plain", "refusal"):
        for task in ("click", "box", "drag"):
            for index, target in enumerate(TARGETS):
                prompts[f"{mode}:{task}:{index}"] = harness.build_prompt(target, mode, task)
    (fixtures / "harness-prompts.json").write_text(
        json.dumps({"targets": TARGETS, "prompts": prompts}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8"
    )
    kinds: dict[str, int] = {}
    for case in cases:
        name = "null" if case["expected"] is None else ("not_found" if case["expected"] == "not_found" else "value")
        kinds[f"{case['task']}:{name}"] = kinds.get(f"{case['task']}:{name}", 0) + 1
    print(f"wrote {len(cases)} answers and {len(prompts)} prompts to {fixtures}")
    print(json.dumps(kinds, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
