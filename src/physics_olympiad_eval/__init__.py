"""Reproducible evaluation suite for GPT-4o and o1-preview on Physics Olympiad problems.

Implements the methodology and analyses from:
Tschisgale, P., Maus, H., Kieser, F., Kroehs, B., Petersen, S., & Wulff, P. (2025).
Evaluating GPT- and reasoning-based large language models on Physics Olympiad problems:
Surpassing human performance and implications for educational assessment.
Physical Review Physics Education Research, 21, 020115.
"""

__version__ = "1.0.0"

from .config import (
    CONDITION_LABELS,
    CONDITION_ORDER,
    PROBLEM_ORDER,
    StudyConfig,
    load_paper_benchmarks,
    load_problems_and_rubrics,
    load_study_config,
)

__all__ = [
    "__version__",
    "CONDITION_LABELS",
    "CONDITION_ORDER",
    "PROBLEM_ORDER",
    "StudyConfig",
    "load_paper_benchmarks",
    "load_problems_and_rubrics",
    "load_study_config",
]
