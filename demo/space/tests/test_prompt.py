"""Prompts and parsers of the Space against the recorded harness fixtures."""

import json
from pathlib import Path

import pytest
from deixis_prompt import build_prompt, parse_task_answer

FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures"
PROMPTS = json.loads((FIXTURES / "harness-prompts.json").read_text(encoding="utf-8"))
ANSWERS = json.loads((FIXTURES / "harness-answers.json").read_text(encoding="utf-8"))


def as_jsonable(value):
    if isinstance(value, tuple):
        return [as_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: as_jsonable(item) for key, item in value.items()}
    return value


@pytest.mark.parametrize("mode", ["plain", "refusal"])
@pytest.mark.parametrize("task", ["click", "box", "drag"])
def test_prompts_match_harness(mode, task):
    for index, target in enumerate(PROMPTS["targets"]):
        assert build_prompt(target, mode, task) == PROMPTS["prompts"][f"{mode}:{task}:{index}"]


@pytest.mark.parametrize(
    "case",
    ANSWERS["cases"],
    ids=[f"{case['task']}:{index}" for index, case in enumerate(ANSWERS["cases"])],
)
def test_parser_matches_recorded_answers(case):
    parsed = parse_task_answer(case["raw_answer"], case["task"])
    assert as_jsonable(parsed) == case["expected"]
