"""Command-line interface for the Physics Olympiad LLM evaluation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pypdf import PdfWriter

from .config import REPO_ROOT, load_paper_benchmarks, load_study_config
from .grader import grade_all_solutions, graded_to_dicts
from .ingest import load_all_solutions, save_solutions_jsonl
from .report import write_reproduction_report
from .statistics import (
    compute_pairwise_exam_stats,
    compute_problem_mann_whitney,
    compute_problem_summary,
    compute_temporal_variability,
    simulate_exam_scores,
    summarize_exam_distributions,
)
from .visualization import (
    plot_cohens_d_heatmap,
    plot_error_taxonomy,
    plot_exam_distributions,
    plot_problem_boxplots,
    plot_temporal_variability,
)


def run_pipeline(
    archive_path: Path | None = None,
    output_dir: Path | None = None,
    n_samples: int | None = None,
    seed: int | None = None,
) -> None:
    """Execute end-to-end ingestion, rubric grading, statistical reproduction, and plotting."""
    cfg = load_study_config()
    benchmarks = load_paper_benchmarks()

    out_root = output_dir or (REPO_ROOT / "results")
    processed_dir = REPO_ROOT / "data" / "processed"
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ingest 600 solutions from OSF archive
    records = load_all_solutions(archive_path=archive_path)
    save_solutions_jsonl(records, processed_dir / "solutions_600.jsonl")

    # 2. Grade against official Physics Olympiad rubrics
    graded = grade_all_solutions(records)
    scores_df = pd.DataFrame(graded_to_dicts(graded))
    scores_df.to_csv(processed_dir / "graded_solutions_600.csv", index=False)

    # 3. Monte Carlo exam simulation & Welch's t / Cohen's d (Fig. 3 & Table II)
    mc_n = n_samples or cfg.n_monte_carlo_samples
    mc_seed = seed if seed is not None else cfg.random_seed
    simulated = simulate_exam_scores(scores_df, n_samples=mc_n, seed=mc_seed)
    exam_summary_df = summarize_exam_distributions(simulated)
    exam_summary_df.to_csv(tables_dir / "exam_summary_fig3.csv", index=False)

    human_ref = benchmarks["fig3_exam_distributions"]["conditions"]["Physics Olympiad participants"]
    pairwise_df = compute_pairwise_exam_stats(simulated, human_benchmark=human_ref)
    pairwise_df.to_csv(tables_dir / "pairwise_welch_cohens_d_table2.csv", index=False)

    # 4. Problem-wise summaries, Mann-Whitney U (Table III), and Temporal Variability (Part B)
    problem_summary_df = compute_problem_summary(scores_df)
    problem_summary_df.to_csv(tables_dir / "problem_summary_fig4.csv", index=False)

    mann_whitney_df = compute_problem_mann_whitney(scores_df)
    mann_whitney_df.to_csv(tables_dir / "problem_mann_whitney_table3.csv", index=False)

    temporal_df = compute_temporal_variability(scores_df)
    temporal_df.to_csv(tables_dir / "temporal_variability_part_b.csv", index=False)

    # 5. Generate publication figures (PNG + vector PDFs + combined multi-page PDF)
    pdf_paths = []
    for ext in ("png", "pdf"):
        p3 = plot_exam_distributions(
            simulated,
            figures_dir / f"fig3_exam_distributions.{ext}",
            human_benchmark=human_ref,
            max_points=cfg.max_total_points,
        )
        p4 = plot_problem_boxplots(scores_df, figures_dir / f"fig4_problem_boxplots.{ext}")
        ph = plot_cohens_d_heatmap(pairwise_df, figures_dir / f"fig_cohens_d_heatmap.{ext}")
        pt = plot_temporal_variability(scores_df, figures_dir / f"fig_temporal_variability.{ext}")
        pe = plot_error_taxonomy(scores_df, figures_dir / f"fig_error_taxonomy.{ext}")
        if ext == "pdf":
            pdf_paths = [p3, p4, ph, pt, pe]

    combined_pdf = figures_dir / "physics_olympiad_all_figures.pdf"
    writer = PdfWriter()
    for p in pdf_paths:
        writer.append(str(p))
    with combined_pdf.open("wb") as handle:
        writer.write(handle)

    # 6. Write Markdown report
    write_reproduction_report(
        exam_summary_df=exam_summary_df,
        pairwise_df=pairwise_df,
        problem_summary_df=problem_summary_df,
        mann_whitney_df=mann_whitney_df,
        temporal_df=temporal_df,
        out_path=out_root / "reproduction_report.md",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Tschisgale et al. (PRPER 2025) Physics Olympiad LLM evaluation."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Path to hbc3p-osfstorage-archive.zip (defaults to data/hbc3p-osfstorage-archive.zip)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for tables, figures, and report (defaults to results/)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Number of Monte Carlo exam combinations per condition (default: 100000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for Monte Carlo sampling (default: 42)",
    )
    args = parser.parse_args()
    run_pipeline(
        archive_path=args.archive,
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
