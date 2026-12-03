"""Statistical analyses reproducing Section III.D, Section IV.A, and Supplemental Part B."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from .config import CONDITION_LABELS, CONDITION_ORDER, PROBLEM_ORDER


def sawilowsky_label(d: float) -> str:
    """Classify absolute Cohen's d according to Sawilowsky (2009) rules of thumb."""
    ad = abs(d)
    if ad < 0.01:
        return "negligible"
    if ad < 0.20:
        return "very small"
    if ad < 0.50:
        return "small"
    if ad < 0.80:
        return "medium"
    if ad < 1.20:
        return "large"
    if ad < 2.00:
        return "very large"
    return "huge"


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute absolute Cohen's d using pooled sample standard deviation."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n1, n2 = len(a_arr), len(b_arr)
    if n1 < 2 or n2 < 2:
        raise ValueError("At least 2 observations per group are required for Cohen's d.")
    var1 = np.var(a_arr, ddof=1)
    var2 = np.var(b_arr, ddof=1)
    pooled_sd = math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_sd == 0.0:
        return 0.0
    return float(abs(np.mean(a_arr) - np.mean(b_arr)) / pooled_sd)


def cohens_d_from_summary(mean1: float, std1: float, n1: int, mean2: float, std2: float, n2: int) -> float:
    """Compute absolute Cohen's d from summary statistics (used for human benchmark comparison)."""
    pooled_sd = math.sqrt(((n1 - 1) * (std1**2) + (n2 - 1) * (std2**2)) / (n1 + n2 - 2))
    if pooled_sd == 0.0:
        return 0.0
    return float(abs(mean1 - mean2) / pooled_sd)


def simulate_exam_scores(
    scores_df: pd.DataFrame,
    n_samples: int = 100_000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Sample N=100,000 six-problem exam combinations per condition (Section III.D).

    Each problem has 20 independent solutions, yielding 20^6 = 64,000,000 possible
    exam combinations per condition. Sampling uniformly at random estimates the
    total exam score distribution out of 48 points.
    """
    rng = np.random.default_rng(seed)
    simulated: dict[str, np.ndarray] = {}

    for cond in CONDITION_ORDER:
        cond_df = scores_df[scores_df["condition"] == cond]
        total = np.zeros(n_samples, dtype=float)
        for pid in PROBLEM_ORDER:
            prob_scores = cond_df[cond_df["problem_id"] == pid]["raw_score"].to_numpy(dtype=float)
            if len(prob_scores) == 0:
                raise ValueError(f"No scores found for condition={cond}, problem={pid}")
            indices = rng.integers(0, len(prob_scores), size=n_samples)
            total += prob_scores[indices]
        simulated[cond] = total

    return simulated


def summarize_exam_distributions(simulated: dict[str, np.ndarray]) -> pd.DataFrame:
    """Compute mean, SD, median, IQR, min, and max for simulated exam distributions."""
    rows = []
    for cond in CONDITION_ORDER:
        arr = simulated[cond]
        rows.append(
            {
                "condition": cond,
                "label": CONDITION_LABELS[cond],
                "n": len(arr),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)),
                "median": float(np.median(arr)),
                "q25": float(np.percentile(arr, 25)),
                "q75": float(np.percentile(arr, 75)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
        )
    return pd.DataFrame(rows)


def compute_pairwise_exam_stats(
    simulated: dict[str, np.ndarray],
    human_benchmark: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute pairwise two-sided Welch's t-tests and Cohen's d (Table II)."""
    rows = []
    conds = list(CONDITION_ORDER)

    for i in range(len(conds)):
        for j in range(i + 1, len(conds)):
            c1, c2 = conds[i], conds[j]
            a, b = simulated[c1], simulated[c2]
            t_stat, p_val = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
            d_val = cohens_d(a, b)
            rows.append(
                {
                    "group_1": CONDITION_LABELS[c1],
                    "group_2": CONDITION_LABELS[c2],
                    "mean_1": float(np.mean(a)),
                    "mean_2": float(np.mean(b)),
                    "welch_t": float(t_stat),
                    "p_value": float(p_val),
                    "cohens_d": d_val,
                    "effect_size_label": sawilowsky_label(d_val),
                    "significant_05": bool(p_val < 0.05),
                }
            )

    if human_benchmark is not None:
        h_mean = float(human_benchmark["mean"])
        h_std = float(human_benchmark["std"])
        h_n = int(human_benchmark.get("n", len(next(iter(simulated.values())))))
        for c in conds:
            arr = simulated[c]
            d_val = cohens_d_from_summary(
                h_mean, h_std, h_n, float(np.mean(arr)), float(np.std(arr, ddof=1)), len(arr)
            )
            rows.append(
                {
                    "group_1": "Physics Olympiad participants (paper benchmark)",
                    "group_2": CONDITION_LABELS[c],
                    "mean_1": h_mean,
                    "mean_2": float(np.mean(arr)),
                    "welch_t": np.nan,
                    "p_value": np.nan,
                    "cohens_d": d_val,
                    "effect_size_label": sawilowsky_label(d_val),
                    "significant_05": True,
                }
            )

    return pd.DataFrame(rows)


def compute_problem_mann_whitney(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise two-sided Mann-Whitney U tests per problem (Table III)."""
    rows = []
    conds = list(CONDITION_ORDER)
    for pid in PROBLEM_ORDER:
        sub = scores_df[scores_df["problem_id"] == pid]
        for i in range(len(conds)):
            for j in range(i + 1, len(conds)):
                c1, c2 = conds[i], conds[j]
                x = sub[sub["condition"] == c1]["relative_score"].to_numpy(dtype=float)
                y = sub[sub["condition"] == c2]["relative_score"].to_numpy(dtype=float)
                u_stat, p_val = stats.mannwhitneyu(x, y, alternative="two-sided")
                rows.append(
                    {
                        "problem_id": pid,
                        "condition_1": c1,
                        "condition_2": c2,
                        "label_1": CONDITION_LABELS[c1],
                        "label_2": CONDITION_LABELS[c2],
                        "u_statistic": float(u_stat),
                        "p_value": float(p_val),
                        "significant_05": bool(p_val < 0.05),
                    }
                )
    return pd.DataFrame(rows)


def compute_problem_summary(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-problem, per-condition descriptive statistics (used in Fig. 4)."""
    rows = []
    for pid in PROBLEM_ORDER:
        for cond in CONDITION_ORDER:
            sub = scores_df[(scores_df["problem_id"] == pid) & (scores_df["condition"] == cond)]
            rel = sub["relative_score"].to_numpy(dtype=float)
            raw = sub["raw_score"].to_numpy(dtype=float)
            rows.append(
                {
                    "problem_id": pid,
                    "condition": cond,
                    "label": CONDITION_LABELS[cond],
                    "n": len(sub),
                    "raw_mean": float(np.mean(raw)),
                    "raw_std": float(np.std(raw, ddof=1)),
                    "rel_mean": float(np.mean(rel)),
                    "rel_std": float(np.std(rel, ddof=1)),
                    "rel_median": float(np.median(rel)),
                    "rel_q25": float(np.percentile(rel, 25)),
                    "rel_q75": float(np.percentile(rel, 75)),
                    "rel_min": float(np.min(rel)),
                    "rel_max": float(np.max(rel)),
                }
            )
    return pd.DataFrame(rows)


def compute_interrater_mad(
    rater1_relative: Iterable[float],
    rater2_relative: Iterable[float],
) -> float:
    """Compute Mean Absolute Difference (MAD) of relative scores between two raters (Section III.C)."""
    a = np.asarray(list(rater1_relative), dtype=float)
    b = np.asarray(list(rater2_relative), dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Rater score arrays must be non-empty and of equal length.")
    return float(np.mean(np.abs(a - b)))


def compute_temporal_variability(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Compare runs 1..10 (`initial`) vs 11..20 (`six_weeks_later`) via Mann-Whitney U (Part B)."""
    rows = []
    for pid in PROBLEM_ORDER:
        for cond in CONDITION_ORDER:
            sub = scores_df[(scores_df["problem_id"] == pid) & (scores_df["condition"] == cond)]
            b1 = sub[sub["temporal_batch"] == "initial"]["relative_score"].to_numpy(dtype=float)
            b2 = sub[sub["temporal_batch"] == "six_weeks_later"]["relative_score"].to_numpy(dtype=float)
            if len(b1) == 0 or len(b2) == 0:
                continue
            u_stat, p_val = stats.mannwhitneyu(b1, b2, alternative="two-sided")
            rows.append(
                {
                    "problem_id": pid,
                    "condition": cond,
                    "label": CONDITION_LABELS[cond],
                    "mean_initial": float(np.mean(b1)),
                    "mean_six_weeks": float(np.mean(b2)),
                    "u_statistic": float(u_stat),
                    "p_value": float(p_val),
                    "significant_05": bool(p_val < 0.05),
                }
            )
    return pd.DataFrame(rows)
