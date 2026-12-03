"""Table export and reproduction comparison report generator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CONDITION_LABELS, CONDITION_ORDER, PROBLEM_ORDER, load_paper_benchmarks


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:.4g}")
            else:
                cells.append(str(val))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *body])


def write_reproduction_report(
    exam_summary_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    problem_summary_df: pd.DataFrame,
    mann_whitney_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Write `results/reproduction_report.md` comparing reproduced metrics vs paper benchmarks."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    benchmarks = load_paper_benchmarks()
    paper_fig3 = benchmarks["fig3_exam_distributions"]["conditions"]

    comp_rows = []
    for _, row in exam_summary_df.iterrows():
        cond = row["condition"]
        p_ref = paper_fig3.get(cond, {})
        comp_rows.append(
            {
                "Condition": row["label"],
                "Reproduced Mean": round(row["mean"], 2),
                "Paper Mean (Fig. 3)": p_ref.get("mean", "N/A"),
                "Reproduced SD": round(row["std"], 2),
                "Paper SD (Fig. 3)": p_ref.get("std", "N/A"),
            }
        )
    human_ref = paper_fig3["Physics Olympiad participants"]
    comp_rows.append(
        {
            "Condition": "Physics Olympiad participants (paper benchmark)",
            "Reproduced Mean": "Not in OSF archive",
            "Paper Mean (Fig. 3)": human_ref["mean"],
            "Reproduced SD": "Not in OSF archive",
            "Paper SD (Fig. 3)": human_ref["std"],
        }
    )
    comp_df = pd.DataFrame(comp_rows)

    lines = [
        "# Reproduction Report: Tschisgale et al. (PRPER 2025)",
        "",
        "Automated rubric-based evaluation of the 600 LLM solutions in OSF archive `10.17605/OSF.IO/HBC3P`.",
        "",
        "> **Scope Note**: The OSF archive contains the 600 raw LLM-generated solutions (`6 problems × 5 conditions × 20 runs`), ",
        "> while the official scoring rubrics are published in APS Supplemental Material Part A (`10.1103/6fmx-bsnl`). ",
        "> Assigned human-rater spreadsheets and German Physics Olympiad student scores are not publicly distributed in the OSF archive ",
        "> and are referenced from the published paper benchmarks (`data/paper_benchmarks.json`).",
        "",
        "## 1. Simulated Full-Exam Score Distributions (Fig. 3, N = 100,000, Max = 48 pts)",
        "",
        _df_to_markdown(comp_df),
        "",
        "## 2. Pairwise Welch's t-Tests and Cohen's d Effect Sizes (Table II)",
        "",
        _df_to_markdown(pairwise_df),
        "",
        "## 3. Problem-Wise Relative Score Summary (Fig. 4)",
        "",
        _df_to_markdown(
            problem_summary_df[
                ["problem_id", "label", "raw_mean", "rel_mean", "rel_median", "rel_min", "rel_max"]
            ]
        ),
        "",
        "## 4. Problem-Wise Mann-Whitney U Tests (Table III)",
        "",
        _df_to_markdown(
            mann_whitney_df[
                ["problem_id", "label_1", "label_2", "u_statistic", "p_value", "significant_05"]
            ]
        ),
        "",
        "## 5. Temporal Variability Analysis: Runs 1–10 vs 11–20 (Supplemental Part B)",
        "",
        _df_to_markdown(temporal_df),
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
