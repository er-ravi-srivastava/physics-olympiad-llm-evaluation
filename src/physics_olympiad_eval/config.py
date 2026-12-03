"""Study configuration, constants, and metadata loaders."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent

PROBLEM_ORDER: tuple[str, ...] = ("HEL", "ICE", "EXO", "ROC", "INS", "SLE")

CONDITION_ORDER: tuple[str, ...] = (
    "no_prompting",
    "general_prompting",
    "CoT_prompting",
    "few_shot_prompting",
    "GPT_o1",
)

CONDITION_LABELS: dict[str, str] = {
    "no_prompting": "No prompting (GPT-4o)",
    "general_prompting": "General prompting (GPT-4o)",
    "CoT_prompting": "CoT prompting (GPT-4o)",
    "few_shot_prompting": "Single-shot CoT prompting (GPT-4o)",
    "GPT_o1": "General prompting (o1-preview)",
}

PROBLEM_MAX_POINTS: dict[str, float] = {
    "HEL": 10.0,
    "ICE": 10.0,
    "EXO": 5.0,
    "ROC": 14.0,
    "INS": 5.0,
    "SLE": 4.0,
}

MAX_EXAM_POINTS: float = sum(PROBLEM_MAX_POINTS.values())  # 48.0


@dataclass(frozen=True)
class ProblemSpec:
    """Metadata for one of the six German Physics Olympiad problems."""

    id: str
    name: str
    german_folder: str
    zip_name: str
    stage_year: str
    max_points: float
    difficulty: float
    modified_for_text: bool


@dataclass(frozen=True)
class StudyConfig:
    """Top-level configuration mirroring the experimental parameters in Tschisgale et al. (2025)."""

    title: str
    doi: str
    osf_doi: str
    max_total_points: float
    n_solutions_per_condition: int
    n_monte_carlo_samples: int
    random_seed: int
    alpha: float
    problems: tuple[ProblemSpec, ...]


def load_study_config(path: Path | None = None) -> StudyConfig:
    """Load `configs/study_config.yaml` into a typed StudyConfig object."""
    cfg_path = path or (REPO_ROOT / "configs" / "study_config.yaml")
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    study = raw["study"]
    problems = tuple(ProblemSpec(**item) for item in raw["problems"])
    return StudyConfig(
        title=study["title"],
        doi=study["doi"],
        osf_doi=study["osf_doi"],
        max_total_points=float(study["max_total_points"]),
        n_solutions_per_condition=int(study["n_solutions_per_condition"]),
        n_monte_carlo_samples=int(study["n_monte_carlo_samples"]),
        random_seed=int(study["random_seed"]),
        alpha=float(study["alpha"]),
        problems=problems,
    )


def load_problems_and_rubrics(path: Path | None = None) -> dict[str, Any]:
    """Load `data/problems_and_rubrics.json` containing problem texts and official rubrics."""
    json_path = path or (REPO_ROOT / "data" / "problems_and_rubrics.json")
    with json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_paper_benchmarks(path: Path | None = None) -> dict[str, Any]:
    """Load `data/paper_benchmarks.json` containing published paper statistics."""
    json_path = path or (REPO_ROOT / "data" / "paper_benchmarks.json")
    with json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
