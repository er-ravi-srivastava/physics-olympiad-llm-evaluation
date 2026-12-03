"""Official Physics Olympiad scoring rubrics from Supplemental Part A."""

from __future__ import annotations

from dataclasses import dataclass

from .config import load_problems_and_rubrics


@dataclass(frozen=True)
class RubricItem:
    """Single scoring criterion in an official Physics Olympiad rubric."""

    id: str
    subtask: str
    description: str
    max_points: float


@dataclass(frozen=True)
class ProblemRubric:
    """Complete scoring scheme for one Olympiad problem."""

    problem_id: str
    name: str
    max_points: float
    items: tuple[RubricItem, ...]

    def validate(self) -> None:
        """Verify that item weights sum to the problem's maximum points."""
        total = round(sum(item.max_points for item in self.items), 6)
        if abs(total - self.max_points) > 1e-6:
            raise ValueError(
                f"Rubric item sum ({total}) != max_points ({self.max_points}) for {self.problem_id}"
            )


def load_rubrics() -> dict[str, ProblemRubric]:
    """Load and validate all six problem rubrics from `data/problems_and_rubrics.json`."""
    raw = load_problems_and_rubrics()["problems"]
    rubrics: dict[str, ProblemRubric] = {}
    for pid, spec in raw.items():
        items = tuple(RubricItem(**item) for item in spec["rubric"])
        rubric = ProblemRubric(
            problem_id=pid,
            name=spec["name"],
            max_points=float(spec["max_points"]),
            items=items,
        )
        rubric.validate()
        rubrics[pid] = rubric
    return rubrics
