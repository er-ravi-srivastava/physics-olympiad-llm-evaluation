"""Unit tests for statistical methods (Section III.D, Table II, Table III)."""

import numpy as np
import pandas as pd

from physics_olympiad_eval.config import CONDITION_ORDER, PROBLEM_ORDER
from physics_olympiad_eval.statistics import (
    cohens_d,
    compute_interrater_mad,
    sawilowsky_label,
    simulate_exam_scores,
)


def test_cohens_d_and_sawilowsky():
    a = np.array([10.0, 12.0, 14.0, 16.0])
    b = np.array([10.0, 12.0, 14.0, 16.0])
    assert cohens_d(a, b) == 0.0
    assert sawilowsky_label(0.0) == "negligible"
    assert sawilowsky_label(0.65) == "medium"
    assert sawilowsky_label(1.25) == "very large"
    assert sawilowsky_label(2.28) == "huge"


def test_interrater_mad():
    r1 = [0.8, 0.6, 1.0]
    r2 = [0.7, 0.6, 0.8]
    mad = compute_interrater_mad(r1, r2)
    assert abs(mad - 0.1) < 1e-9


def test_simulate_exam_scores_deterministic():
    rows = []
    for cond in CONDITION_ORDER:
        for pid in PROBLEM_ORDER:
            for run in range(1, 21):
                rows.append({"condition": cond, "problem_id": pid, "raw_score": 2.0})
    df = pd.DataFrame(rows)
    sim = simulate_exam_scores(df, n_samples=500, seed=42)
    assert set(sim.keys()) == set(CONDITION_ORDER)
    assert np.allclose(sim["no_prompting"], 12.0)
