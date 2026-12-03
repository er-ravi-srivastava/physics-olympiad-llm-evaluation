"""Unit tests for modular prompt construction (Fig. 1 & Fig. 2)."""

from physics_olympiad_eval.prompts import (
    COT_PROMPT_DE,
    GENERAL_PROMPT_DE,
    SINGLE_SHOT_PROMPT_DE,
    build_prompt,
)


def test_no_prompting_returns_raw_problem():
    prob = "Löse Aufgabe X."
    assert build_prompt(prob, "no_prompting", "de") == prob


def test_modular_prompt_hierarchy():
    prob = "Problemtext"
    gen = build_prompt(prob, "general_prompting", "de")
    cot = build_prompt(prob, "CoT_prompting", "de")
    shot = build_prompt(prob, "few_shot_prompting", "de")

    assert GENERAL_PROMPT_DE in gen
    assert COT_PROMPT_DE not in gen

    assert GENERAL_PROMPT_DE in cot
    assert COT_PROMPT_DE in cot
    assert SINGLE_SHOT_PROMPT_DE not in cot

    assert GENERAL_PROMPT_DE in shot
    assert COT_PROMPT_DE in shot
    assert SINGLE_SHOT_PROMPT_DE in shot
    assert shot.endswith(prob)
