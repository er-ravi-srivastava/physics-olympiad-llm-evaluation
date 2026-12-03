"""Publication-grade visualizations reproducing Fig. 3, Fig. 4, Table II, and Part B."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

if not os.environ.get("DISPLAY") and matplotlib.get_backend().lower() not in (
    "agg",
    "inline",
    "module://matplotlib_inline.backend_inline",
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import CONDITION_LABELS, CONDITION_ORDER, PROBLEM_ORDER, load_problems_and_rubrics

_COLORS = {
    "human": "#1f77b4",
    "no_prompting": "#ff7f0e",
    "general_prompting": "#2ca02c",
    "CoT_prompting": "#d62728",
    "few_shot_prompting": "#9467bd",
    "GPT_o1": "#8c564b",
}


def plot_exam_distributions(
    simulated: dict[str, np.ndarray],
    out_path: Path,
    human_benchmark: dict[str, float] | None = None,
    max_points: float = 48.0,
) -> Path:
    """Reproduce Fig. 3: density curves and fitted normal distributions of simulated exam scores."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    x_grid = np.linspace(5.0, max_points, 500)

    if human_benchmark is not None:
        h_mu = float(human_benchmark["mean"])
        h_sd = float(human_benchmark["std"])
        ax.plot(
            x_grid,
            stats.norm.pdf(x_grid, h_mu, h_sd),
            color=_COLORS["human"],
            linewidth=2.2,
            linestyle="-",
            label=f"Physics Olympiad participants (paper): μ = {h_mu:.1f}, σ = {h_sd:.1f}",
        )

    for cond in CONDITION_ORDER:
        arr = simulated[cond]
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        color = _COLORS[cond]

        # Empirical density histogram
        ax.hist(
            arr,
            bins=24,
            density=True,
            histtype="step",
            linewidth=1.1,
            alpha=0.65,
            color=color,
        )
        # Fitted normal curve
        ax.plot(
            x_grid,
            stats.norm.pdf(x_grid, mu, sd),
            color=color,
            linewidth=2.0,
            label=f"{CONDITION_LABELS[cond]}: μ = {mu:.1f}, σ = {sd:.1f}",
        )

    ax.set_xlabel("Simulated overall score across all six problems (max = 48)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_xlim(5, 48)
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=True, fontsize=8.8, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_problem_boxplots(scores_df: pd.DataFrame, out_path: Path) -> Path:
    """Reproduce Fig. 4: 2x3 problem-wise boxplots with mean diamonds, full whiskers, and jitter."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = load_problems_and_rubrics()["problems"]
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(3, 2, figsize=(11.5, 13.5), dpi=300)
    axes_flat = axes.ravel()

    short_labels = [CONDITION_LABELS[c] for c in CONDITION_ORDER]

    for idx, pid in enumerate(PROBLEM_ORDER):
        ax = axes_flat[idx]
        sub = scores_df[scores_df["problem_id"] == pid]
        data_groups = [
            sub[sub["condition"] == cond]["relative_score"].to_numpy(dtype=float)
            for cond in CONDITION_ORDER
        ]

        bp = ax.boxplot(
            data_groups,
            positions=np.arange(1, len(CONDITION_ORDER) + 1),
            widths=0.52,
            whis=(0, 100),  # Full min-max whiskers as in Fig. 4
            patch_artist=False,
            medianprops={"color": "black", "linewidth": 1.8},
            boxprops={"color": "black", "linewidth": 1.1},
            whiskerprops={"color": "black", "linewidth": 1.0},
            capprops={"color": "black", "linewidth": 1.0},
            showfliers=False,
        )
        _ = bp

        for pos, vals in enumerate(data_groups, start=1):
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                np.full(len(vals), pos) + jitter,
                vals,
                color="#7f7f7f",
                alpha=0.65,
                s=14,
                zorder=2,
            )
            ax.scatter(
                [pos],
                [np.mean(vals)],
                marker="D",
                color="black",
                s=28,
                zorder=4,
            )

        pinfo = meta[pid]
        ax.set_title(f"{pinfo['name']} ({pinfo['stage_year']})", fontsize=10.5, pad=6)
        ax.set_ylim(-0.04, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xticks(np.arange(1, len(CONDITION_ORDER) + 1))
        ax.set_xticklabels(short_labels, rotation=32, ha="right", fontsize=8.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cohens_d_heatmap(pairwise_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Table II Cohen's d effect-size matrix across all conditions."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [CONDITION_LABELS[c] for c in CONDITION_ORDER]
    n = len(labels)
    mat = np.zeros((n, n), dtype=float)

    lookup = {}
    for _, row in pairwise_df.iterrows():
        lookup[(row["group_1"], row["group_2"])] = row["cohens_d"]
        lookup[(row["group_2"], row["group_1"])] = row["cohens_d"]

    for i in range(n):
        for j in range(n):
            if i == j:
                mat[i, j] = 0.0
            else:
                mat[i, j] = lookup.get((labels[i], labels[j]), 0.0)

    fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=300)
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=max(2.6, float(np.max(mat))))
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            txt = f"{val:.2f}" if i != j else "—"
            color = "white" if val > 1.4 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("Pairwise Effect Sizes (Cohen's d) on Simulated Exam Scores", fontsize=11.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cohen's d")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_temporal_variability(scores_df: pd.DataFrame, out_path: Path) -> Path:
    """Visualize initial (runs 1-10) vs six-weeks-later (runs 11-20) mean scores (Part B)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 12.0), dpi=300)
    axes_flat = axes.ravel()
    x = np.arange(len(CONDITION_ORDER))
    width = 0.36

    for idx, pid in enumerate(PROBLEM_ORDER):
        ax = axes_flat[idx]
        sub = scores_df[scores_df["problem_id"] == pid]
        m1 = [
            sub[(sub["condition"] == c) & (sub["temporal_batch"] == "initial")]["relative_score"].mean()
            for c in CONDITION_ORDER
        ]
        m2 = [
            sub[(sub["condition"] == c) & (sub["temporal_batch"] == "six_weeks_later")]["relative_score"].mean()
            for c in CONDITION_ORDER
        ]
        ax.bar(x - width / 2, m1, width, label="Initial (runs 1–10)", color="#4c72b0")
        ax.bar(x + width / 2, m2, width, label="Six weeks later (runs 11–20)", color="#dd8452")
        ax.set_title(f"{pid}: Temporal Batch Comparison", fontsize=10.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER], rotation=30, ha="right", fontsize=8)
        if idx == 0:
            ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_error_taxonomy(scores_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot prevalence of qualitative LLM error flags identified in Section IV.B."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for _, row in scores_df.iterrows():
        raw_val = row.get("error_flags_str", "")
        flags_raw = "" if pd.isna(raw_val) else str(raw_val)
        if not flags_raw:
            continue
        for flag in flags_raw.split(";"):
            if flag:
                records.append({"condition": row["condition"], "error_flag": flag})

    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=300)
    if not records:
        ax.text(0.5, 0.5, "No error flags detected.", ha="center", va="center")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return out_path

    err_df = pd.DataFrame(records)
    pivot = (
        err_df.groupby(["error_flag", "condition"]).size().unstack(fill_value=0)
    )
    for c in CONDITION_ORDER:
        if c not in pivot.columns:
            pivot[c] = 0
    pivot = pivot[list(CONDITION_ORDER)]
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=True).index]

    pivot.plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=[_COLORS[c] for c in CONDITION_ORDER],
    )
    ax.set_xlabel("Count across 20 runs per condition", fontsize=10.5)
    ax.set_ylabel("Error Pattern (Section IV.B)", fontsize=10.5)
    ax.set_title("Prevalence of Recurring LLM Physics & Reasoning Errors", fontsize=11.5)
    ax.legend([CONDITION_LABELS[c] for c in CONDITION_ORDER], fontsize=8.5, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
