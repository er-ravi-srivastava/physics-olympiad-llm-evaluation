"""OpenAI API solution generation pipeline reproducing Section III.B.

Generates 20 independent solutions per (problem, prompting technique) using
`gpt-4o-2024-08-06` (temperature=0.7) or `o1-preview` (general prompting only).
Note: This module is optional for reproducing analyses on the provided OSF archive
and requires `OPENAI_API_KEY` when invoked to collect new model completions.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from .config import PROBLEM_ORDER, load_problems_and_rubrics
from .prompts import PromptTechnique, build_prompt


def generate_solutions(
    output_dir: Path,
    model: str = "gpt-4o-2024-08-06",
    techniques: Iterable[PromptTechnique] = (
        "no_prompting",
        "general_prompting",
        "CoT_prompting",
        "few_shot_prompting",
    ),
    problems: Iterable[str] = PROBLEM_ORDER,
    n_runs: int = 20,
    temperature: float = 0.7,
) -> list[Path]:
    """Generate independent completions via the OpenAI Chat Completions API."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Install `openai>=1.50.0` to run live LLM generation.") from exc

    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")

    client = OpenAI()
    problem_bank = load_problems_and_rubrics()["problems"]
    saved_paths: list[Path] = []

    for pid in problems:
        spec = problem_bank[pid]
        problem_text = spec.get("problem_text_de", "")
        if not problem_text:
            raise ValueError(f"Problem {pid} is missing `problem_text_de` in problems_and_rubrics.json.")

        for technique in techniques:
            if model.startswith("o1") and technique != "general_prompting":
                continue

            prompt = build_prompt(problem_text, technique=technique, language="de")
            cond_dir = output_dir / pid / ("GPT_o1" if model.startswith("o1") else technique)
            cond_dir.mkdir(parents=True, exist_ok=True)

            for run_idx in range(1, n_runs + 1):
                out_file = cond_dir / f"response_{run_idx}.txt"
                kwargs = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                }
                if not model.startswith("o1"):
                    kwargs["temperature"] = temperature

                response = client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                out_file.write_text(content, encoding="utf-8")
                saved_paths.append(out_file)

    return saved_paths
