"""Unit tests for official Physics Olympiad rubric definitions."""

from physics_olympiad_eval.config import MAX_EXAM_POINTS, PROBLEM_MAX_POINTS, PROBLEM_ORDER
from physics_olympiad_eval.rubrics import load_rubrics


def test_rubric_totals_match_paper_table1():
    rubrics = load_rubrics()
    assert set(rubrics.keys()) == set(PROBLEM_ORDER)
    total = 0.0
    for pid, expected in PROBLEM_MAX_POINTS.items():
        rubric = rubrics[pid]
        assert rubric.max_points == expected
        item_sum = round(sum(item.max_points for item in rubric.items), 6)
        assert item_sum == expected
        total += rubric.max_points
    assert total == MAX_EXAM_POINTS == 48.0
